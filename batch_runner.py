"""batch_runner — isolated batch morphing for the wizard.

Batch morphing: the wizard's batch mode uploads 2–10 files (even count),
engine/source_analysis pairs them off and recommends an algorithm per
pair (READ-ONLY calls — no engine edits), the user picks the morph
curves, and this module renders pairs × curves on a worker thread.

Deliberately a top-level module, not engine/: it composes the engine's
public pieces (SpectralMorpher, source_analysis) the way the suite
scripts did, and owns nothing DSP.

ISOLATION RULE: a running batch must never touch the
interactive session. Job specs are built up-front from copies of the
upload bytes; the worker holds no reference to ui_state, and it does NOT
use engine.render_cancel (that token is the interactive session's —
aborting a batch must not kill a studio render). Abort stops after the
in-flight job.

Output: $TM_OUTPUT_DIR/batch_<stamp>/<a>__<b>__<env>__<alg>.wav, or
~/Documents/TRANSMUTATION/batches/batch_<stamp>/... by default, plus manifest.csv
(pair, env, alg, fft, overlap, length, confidence, listen_for) — the
suite scripts' manifest shape.
"""
import csv
import io
import os
import threading
import time
import traceback
from pathlib import Path
from uuid import uuid4

import numpy as np
import soundfile as sf
from math import gcd as _gcd
from scipy.signal import resample_poly

from engine import source_analysis as _sa
from engine.config import SR_TARGET
from engine.algorithms.base import RenderAborted
from engine.morph import SpectralMorpher

# Morph curves the batch UI offers: the studio's MSEG
# presets plus the suite's PLATEAU_ENV.
ENVELOPES = {
    'ramp_up': [{'x': 0.0, 'y': 0.0, 'tension': 0.0},
                {'x': 1.0, 'y': 1.0, 'tension': 0.0}],
    'swell':   [{'x': 0.0, 'y': 0.5, 'tension': -0.8},
                {'x': 1.0, 'y': 1.0, 'tension': 0.0}],
    'plateau': [{'x': 0.00, 'y': 0.00, 'tension': 0.80},
                {'x': 0.24, 'y': 0.50, 'tension': 0.00},
                {'x': 0.76, 'y': 0.50, 'tension': -0.75},
                {'x': 1.00, 'y': 1.00, 'tension': 0.00}],
    'decay':   [{'x': 0.0, 'y': 0.5, 'tension': -0.8},
                {'x': 1.0, 'y': 0.0, 'tension': 0.0}],
}

MAX_FILES = 10      # owner v1 spec: maximum 10 samples, even count
_MAX_WARN_ROWS = 20    # distinct warning texts surfaced live; the rest are in
                       # manifest.csv, which the fragment points at


def output_root(base_dir=None) -> Path:
    """Resolved batch destination root.

    Explicit ``base_dir`` keeps tests/embedders in control. Normal app callers
    use TM_OUTPUT_DIR when set, otherwise a user-owned Documents location —
    never the process CWD (which may be a read-only app bundle).
    """
    chosen = (base_dir if base_dir is not None
              else os.environ.get('TM_OUTPUT_DIR')
              or (Path.home() / 'Documents' / 'TRANSMUTATION' / 'batches'))
    return Path(chosen).expanduser().resolve()

# Batch state used to be one module-level
# _PROGRESS/_ABORT/_THREAD triple: tab B's queue poll reported tab A's job,
# tab B's ABORT stopped tab A's batch, and tab B could not start its own
# while A's ran. Jobs are now a registry keyed by tab id (same isolation
# model as ui_state / render_cancel). tab_id=None keys the legacy record so
# direct callers and pre-existing tests keep their exact behaviour. This
# module still deliberately imports no flask — routes resolve and pass the
# tab id explicitly.
_LOCK = threading.Lock()
_LEGACY_TAB = '__batch_legacy__'
_MAX_JOBS = 16          # bounded registry: idle records evicted oldest-first


class _BatchJob:
    """One tab's batch lifecycle: progress snapshot, abort flag, worker."""
    __slots__ = ('progress', 'abort_evt', 'thread')

    def __init__(self):
        # `warned` / `warnings` added 2026-08-08. The
        # 2026-07-26 fix that added warning columns landed in the CSV and NEVER
        # REACHED THE SCREEN: this dict had no warning key at all, so a batch in
        # which every single row came back `warned` reported "done — 4 / 4
        # rendered" and nothing else. The header comment on _MANIFEST_FIELDS
        # states the motivation exactly — "a batch of 20 could contain 20
        # silently degraded renders and say nothing" — and on screen that was
        # still true. Affects every degradation the engine reports: CQT->STFT
        # fallback, NMF non-convergence, WAVELET / NEURAL / TRANSPORT
        # fallbacks, non-finite frame repairs, source truncation.
        self.progress = {'running': False, 'done': 0, 'processed': 0,
                         'total': 0,
                         'current': '', 'root_dir': '', 'out_dir': '',
                         'error': '',
                         'errors': [], 'warned': 0, 'warnings': [],
                         'aborted': False}
        self.abort_evt = threading.Event()
        self.thread = None


_JOBS: dict = {}        # tab_id -> _BatchJob


def _job_locked(key, create=True):
    """Registry lookup/create. CALLER MUST HOLD _LOCK. With create=True the
    record is made (and registered) if absent — evicting EVERY idle record
    first and refusing (None) when all _MAX_JOBS slots hold RUNNING
    batches. With create=False, absent tabs return None untouched.

    The first version evicted at most ONE
    idle record and then inserted unconditionally, so the "bounded"
    registry grew past its cap whenever records were running (measured
    high-water 17 with cap 16) — and every progress/abort poll for an
    unknown tab minted a record. Eviction now loops, saturation refuses,
    and read-only callers can't create.

    Split out of _job() so start() can hold
    ONE critical section across lookup/creation AND the running=True
    transition — a record obtained under one lock hold could otherwise be
    evicted by another tab's create between start()'s two lock windows,
    leaving a live worker whose tab was absent from the registry
    (progress lied, abort couldn't reach it)."""
    job = _JOBS.get(key)
    if job is not None or not create:
        return job
    if len(_JOBS) >= _MAX_JOBS:
        for k in [k for k, j in _JOBS.items()
                  if not j.progress['running']]:
            del _JOBS[k]
            if len(_JOBS) < _MAX_JOBS:
                break
    if len(_JOBS) >= _MAX_JOBS:
        return None            # every slot is a live batch
    job = _BatchJob()
    _JOBS[key] = job
    return job


def _job(tab_id=None, create=True):
    """Lock-acquiring wrapper around _job_locked — for callers that need
    only the lookup itself to be atomic (tests, simple reads)."""
    with _LOCK:
        return _job_locked(tab_id or _LEGACY_TAB, create)


# ── analysis (read-only source_analysis calls) ──────────────────────────

def decode(raw: bytes):
    """Decode upload bytes → (mono float64 buffer, sr)."""
    d, sr = sf.read(io.BytesIO(raw))
    if d.ndim > 1:
        # Energy-preserving downmix — parity with the studio ingest
        # (engine/downmix.py, 2026-08-18).
        from engine.downmix import downmix_mono
        d = downmix_mono(d)
    return d.astype(np.float64), int(sr)


def _canonical(buf, sr, length=None):
    """The analysis buffer `source_analysis` documents: resampled to SR_TARGET
    and clipped to the render window.

    Batch's counterpart to the studio's `_resolve_analysis_buffers`. The
    source_analysis module docstring makes the ROUTE layer responsible for
    handing the right buffer to the right call, and batch was handing over raw
    native-rate, full-length audio — see match_pairs for what that cost.
    """
    sr = int(sr)
    if sr != SR_TARGET:
        g = _gcd(int(SR_TARGET), sr)
        buf = resample_poly(buf, SR_TARGET // g, sr // g)
    if length:
        n = int(float(length) * SR_TARGET)
        if n > 0:
            buf = buf[:n]
    return np.asarray(buf, dtype=np.float64)


def match_pairs(files, length=None):
    """Greedy max-confidence pairing over an even set of decoded files.

    files: list of {'name': str, 'buf': ndarray, 'sr': int}. Returns a list
    of pair dicts (a/b indexes + names, confidence, recommended algorithm,
    fft, overlap, headline deltas, excluded=False).

    `length` is the batch render length. Passing it clips the analysis to the
    window that will actually be rendered; omitting it analyses whole files,
    which is the old behaviour and is kept working for the existing tests.

    NO 70% floor — with an even set
    the owner wants everything paired off; low confidence is surfaced on
    the pair row (the user can exclude it), not used to orphan files.

    ── This function was three defects in four lines ──

    It was `_sa.recommend(files[i]['buf'], files[j]['buf'], files[i]['sr'])`
    per pair. Measured wall time of the single /wizard/batch/match POST:

        files   pairwise analyses   wall
          2            1             3.65 s
          4            6            17.94 s
          6           15            39.79 s
          8           28           128.09 s
         10           45           197.57 s      <- step 1 invites 10 files

    Over three minutes, synchronously, with no spinner and no disabled submit —
    indistinguishable from a hang, and step 1's own copy says "pick 2-10 audio
    files in one go".

    `recommend` re-extracts BOTH buffers on every call, so 10 files cost
    90 extractions where 10 would do — 89% redundant. Features are extracted
    once per file now and paired through `recommend_from_features`.

    ONE `sr` — file i's — was applied to BOTH buffers, so a 192 kHz file
    was analysed at 44.1 kHz depending on picker ORDER. Measured on the owner's
    own `wet perxz.wav` against a 44.1 k file, the two orderings:
        as files[i]: conf=0.603  primary=hpss       fft=2048
        as files[j]: conf=0.514  primary=transport  fft=8192
    A different engine, decided by which slot the file landed in. Its centroid
    read 1204 Hz against a true 5244 Hz — off by 4.35x — and `_recommend_rules`
    keys on exactly those features. A documented contract violation, not an
    ambiguity: the studio obeys the same contract via `_resolve_analysis_buffers`
    with the SR_TARGET constant.

    The analysis window was not the render window. Whole files were
    analysed and only the first `length` seconds rendered — in the recorded run
    a 24.79 s source analysed, 3.0 s rendered, so the engine was chosen from
    ~21.8 s of audio that never reached the output, and every job came back
    warned for truncation.

    All three have one root cause — batch never built a canonical analysis
    buffer — and one fix. Measured after: 10 files in 1.78 s, of which 0.02 s is
    resample/clip prep. 111x.
    """
    n = len(files)
    feats = [_sa.extract_source_features(_canonical(f['buf'], f['sr'], length),
                                         SR_TARGET)
             for f in files]
    recs = {}
    for i in range(n):
        for j in range(i + 1, n):
            recs[(i, j)] = _sa.recommend_from_features(
                feats[i], feats[j], SR_TARGET, keys=('a', 'b'))
    remaining = set(range(n))
    pairs = []
    while remaining:
        best = max(((i, j) for (i, j) in recs
                    if i in remaining and j in remaining),
                   key=lambda ij: recs[ij]['confidence'])
        rec = recs[best]
        i, j = best
        pf = rec.get('pair_features', {})
        pairs.append({
            'a': i, 'b': j,
            'a_name': files[i]['name'], 'b_name': files[j]['name'],
            'confidence': round(float(rec['confidence']), 3),
            'algo': rec['recommended_algorithms']['primary'],
            'fft': int(rec['recommended_fft']),
            'overlap': int(rec['recommended_overlap']),
            'level_delta_db': round(float(pf.get('rms_diff_db', 0.0)), 1),
            'centroid_delta': round(float(pf.get('centroid_ratio',
                                                 pf.get('centroid_diff', 0.0)) or 0.0), 2),
            'reasons': list(rec.get('reasons', []))[:2],
            'excluded': False,
        })
        remaining -= {i, j}
    return pairs


# ── job specs (built directly — never through the session setters) ──────

def _default_alg_params():
    """The algorithm params the studio would send at defaults.

    Batch passed `alg_params: {}`, so every algorithm fell
    through to whatever its own code does when a key is absent. That is not the
    same thing as the shipped default, and for TRANSPORT it is a different
    sound: `_ALGORITHM_DEFS` sets domain='ENERGY', while `transport.py` reads
    `alg_params.get('trn_domain', 'magnitude')` — so batch rendered MAGNITUDE
    against a studio default of ENERGY. Exactly the half-fix shape as the
    trn_warp fallback that was already corrected.

    This still honours "the batch never reads SESSION state": `_ALGORITHM_DEFS`
    is the canonical bank definition, not a user's edited bank. It goes through
    the studio's own flattener rather than a second copy of the code→prefix
    mapping, because two mappings that must agree is how this drifted.

    Imported lazily: ui_routes imports batch_runner inside its functions, so a
    module-level import here would close the loop.
    """
    from engine.ui_state import _ALGORITHM_DEFS
    from engine.ui_routes import _alg_params_flat
    return _alg_params_flat(_ALGORITHM_DEFS)


def _morph_params(algo, env_nodes, fft, overlap, length, alg_params=None):
    """A self-contained 2-way param dict mirroring ui_routes._build_morph_params
    at engine defaults (transient/AGC off, conform=loudness, static pad). Kept flat
    here so the batch never reads session state.

    `alg_params` defaults to the canonical shipped defaults (see
    `_default_alg_params`); pass an explicit dict to override."""
    return {
        'mode': algo,
        'fft_size': int(fft),
        'overlap': int(overlap),
        'length': float(length),
        'morph_type': '2way',
        'xy_pairing': 'xy',
        'amp_amount': 1.0,
        'crossfade': 0.0,
        'morph_envelope': [dict(n) for n in env_nodes],
        'transient': {'enabled': False, 'strength': 0.7, 'protection_ms': 30.0},
        'alg_mix': {algo: 1.0},
        'alg_params': _default_alg_params() if alg_params is None else dict(alg_params),
        # mode 'loudness' default since 2026-08-18 — parity with the studio
        # default (ui_state preprocess.conform_mode); see that comment.
        'conform': {
            'enabled': True, 'mode': 'loudness', 'reference': 'middle',
            'strength': 0.5, 'loudness_attack_ms': 50.0,
            'loudness_release_ms': 200.0, 'tone_release_ms': 200.0,
            'pitch_strategy': 'center', 'pitch_sensitivity': 5.0,
            'pitch_protect_source': True, 'time_axis': 'seconds',
        },
        'agc_balance': {'enabled': False, 'max_db': 0,
                        'attack_ms': 50.0, 'release_ms': 200.0},
        'xy_position': {'x': 0.5, 'y': 0.5},
        'xy_automation': False,
        'xy_envelopes': {'x': [], 'y': []},
    }


_FLAT_SOURCE = {
    'reverse': False,
    'adsr': {'attack': 0.0, 'decay': 0.0, 'sustain': 1.0, 'release': 0.0,
             'attack_tension': 0.0, 'release_tension': 0.0},
    'pitch_cents': 0,
    'gain_db': 0.0,
}


def build_jobs(files, pairs, envs, length):
    """pairs × envs → job specs. Each job owns COPIES of its audio buffers
    (isolation). The pair's recommended algorithm/fft/overlap ride along."""
    jobs = []
    for p in pairs:
        if p.get('excluded'):
            continue
        for env in envs:
            if env not in ENVELOPES:
                continue
            jobs.append({
                'a_name': p['a_name'], 'b_name': p['b_name'],
                'a_buf': np.array(files[p['a']]['buf'], copy=True),
                'a_sr': files[p['a']]['sr'],
                'b_buf': np.array(files[p['b']]['buf'], copy=True),
                'b_sr': files[p['b']]['sr'],
                'env': env,
                'algo': p['algo'],
                'fft': p['fft'],
                'overlap': p['overlap'],
                'length': float(length),
                'confidence': p['confidence'],
                'listen_for': ' · '.join(p.get('reasons', [])),
            })
    return jobs


# ── worker ───────────────────────────────────────────────────────────────

def _safe(text):
    return ''.join(ch if (ch.isalnum() or ch in '-_') else '_'
                   for ch in str(text))[:48]


def _error_text(exc):
    text = f'{type(exc).__name__}: {exc}'
    return text if len(text) <= 500 else text[:497] + '...'


# `warnings` and `warning_count` added.
# The worker bound the engine's warning list to `_warnings` and dropped it,
# and `error` was only ever populated from a Python exception, so a job that
# DECLARED a failure and recovered was recorded as a clean 'ok'. That covers
# every declared fallback in the engine: CQT -> STFT (morph._declared_stft_
# fallback), NMF non-convergence, WAVELET / NEURAL / TRANSPORT fallbacks,
# non-finite frame repairs, source truncation and short-source notices, and
# the NMF 8192-FFT smearing note. A batch of 20 could contain 20 silently
# degraded renders and say nothing.
_MANIFEST_FIELDS = [
    'pair', 'env', 'alg', 'fft', 'overlap', 'length', 'confidence',
    'listen_for', 'status', 'file', 'warning_count', 'warnings', 'error',
]


def _run(jobs, out_dir, rec):
    """Worker loop. `rec` is this tab's _BatchJob record — all progress and
    abort state live there, never in module globals."""
    manifest = []
    try:
        for job_index, job in enumerate(jobs):
            if rec.abort_evt.is_set():
                with _LOCK:
                    rec.progress['aborted'] = True
                break
            stem = (f"{_safe(job.get('a_name', 'source_a'))}"
                    f"__{_safe(job.get('b_name', 'source_b'))}"
                    f"__{_safe(job.get('env', 'curve'))}"
                    f"__{_safe(job.get('algo', 'algorithm'))}")
            base_row = {
                'pair': f"{job.get('a_name', '?')} + {job.get('b_name', '?')}",
                'env': job.get('env', ''), 'alg': job.get('algo', ''),
                'fft': job.get('fft', ''), 'overlap': job.get('overlap', ''),
                'length': job.get('length', ''),
                'confidence': job.get('confidence', ''),
                'listen_for': job.get('listen_for', ''),
            }
            with _LOCK:
                rec.progress['current'] = stem
            try:
                params = _morph_params(job['algo'], ENVELOPES[job['env']],
                                       job['fft'], job['overlap'], job['length'])
                sources = {'a': (job['a_buf'], job['a_sr']),
                           'b': (job['b_buf'], job['b_sr'])}
                source_params = {'a': dict(_FLAT_SOURCE),
                                 'b': dict(_FLAT_SOURCE)}
                # Pass the abort event as the
                # cancel token. Without it cfg.cancel was None and every
                # check_cancel() in the engine was a no-op, so ABORT only took
                # effect at a JOB boundary: with CQT's Griffin-Lim (or a slow
                # GRANULAR / RESONATOR primary) that is minutes of an
                # apparently dead button with the bar frozen on `current`.
                # rec.abort_evt is already a threading.Event and check_cancel
                # duck-types on .is_set(), so this is the whole change.
                out, sr, warnings, _envs = SpectralMorpher(
                    params, cancel=rec.abort_evt).process(
                    sources, source_params, [])
                # process() output is already limited
                # by the engine; the private _soft_limit copy that re-shaped
                # it here double-compressed every peak above 0.95.
                out = np.asarray(out, dtype=np.float64)
                filename = f'{stem}.wav'
                sf.write(str(out_dir / filename), out.astype(np.float32), sr,
                         format='WAV', subtype='FLOAT')
                warnings = [str(w) for w in (warnings or [])]
                manifest.append({**base_row,
                                 'status': 'warned' if warnings else 'ok',
                                 'file': filename,
                                 'warning_count': len(warnings),
                                 'warnings': ' | '.join(warnings),
                                 'error': ''})
                with _LOCK:
                    rec.progress['done'] += 1
                    if warnings:
                        rec.progress['warned'] += 1
                        # A bounded sample of DISTINCT texts, mirroring the
                        # shape of progress['errors']. Bounded because 20
                        # identical truncation notices are one fact, not
                        # twenty rows; distinct because that is what makes
                        # the cap informative rather than arbitrary.
                        seen = {w['text'] for w in rec.progress['warnings']}
                        for w in warnings:
                            if len(rec.progress['warnings']) >= _MAX_WARN_ROWS:
                                break
                            if w not in seen:
                                seen.add(w)
                                rec.progress['warnings'].append(
                                    {'job': stem, 'text': w})
            except RenderAborted:
                # Now that the abort event is
                # a live cancel token, ABORT interrupts the render itself
                # rather than waiting for the job boundary. That is a user
                # action, not a failure: record the row as aborted, no
                # traceback, and leave the loop so the remaining jobs are not
                # attempted. The partial output file is never written because
                # the raise happens before sf.write.
                manifest.append({**base_row, 'status': 'aborted', 'file': '',
                                 'warning_count': 0, 'warnings': '',
                                 'error': ''})
                with _LOCK:
                    rec.progress['aborted'] = True
                # `processed` is incremented by the finally block below, which
                # runs before this break takes effect — do not double-count.
                break
            except Exception as exc:                           # noqa: BLE001
                traceback.print_exc()
                error = _error_text(exc)
                manifest.append({**base_row, 'status': 'error', 'file': '',
                                 'warning_count': 0, 'warnings': '',
                                 'error': error})
                with _LOCK:
                    rec.progress['errors'] = list(
                        rec.progress.get('errors') or []) + [{
                            'index': job_index + 1,
                            'job': stem,
                            'error': error,
                        }]
            finally:
                with _LOCK:
                    rec.progress['processed'] += 1
    except Exception as exc:                                   # noqa: BLE001
        traceback.print_exc()
        with _LOCK:
            rec.progress['error'] = _error_text(exc)
    finally:
        # Always leave a valid manifest, including error rows or a header-only
        # file when abort wins before job 1. Bundle download can therefore keep
        # one stable contract for done, stopped, and partially failed batches.
        try:
            with open(out_dir / 'manifest.csv', 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=_MANIFEST_FIELDS)
                w.writeheader()
                w.writerows(manifest)
        except Exception as exc:                               # noqa: BLE001
            traceback.print_exc()
            with _LOCK:
                rec.progress['error'] = (
                    f'could not write manifest ({_error_text(exc)})')
        with _LOCK:
            rec.progress['running'] = False
            rec.progress['current'] = ''


def start(jobs, base_dir=None, tab_id=None):
    """Kick the worker for this tab. Returns (ok, message). Refuses if a
    batch is already running IN THIS TAB (other tabs are independent).

    Lookup/creation and the running=True
    transition are ONE critical section. The previous version released
    _LOCK between _job() and marking the record running; at registry
    capacity another tab's create could evict the still-idle record in
    that gap — start() then succeeded with a live worker whose tab was
    absent from _JOBS (progress reported not-running, abort couldn't
    signal it, and the registry stayed "full" while an untracked batch
    ran)."""
    with _LOCK:
        rec = _job_locked(tab_id or _LEGACY_TAB)
        if rec is None:            # registry saturated with live batches
            return False, (f'{_MAX_JOBS} batches are already running — '
                           'wait for one to finish')
        if rec.progress['running']:
            return False, 'a batch is already running'
        if not jobs:
            return False, 'nothing to render — no pairs/curves selected'
        stamp = time.strftime('%Y%m%d-%H%M%S')
        root_dir = output_root(base_dir)
        out_dir = root_dir / f'batch_{stamp}'
        # An unwritable working directory
        # (packaged app, managed install, restricted folder) made this
        # mkdir raise straight through the route as an HTML 500. Fail as
        # (False, message) instead so the wizard's existing error surface
        # renders something actionable.
        #
        # Second-resolution names with
        # exist_ok=True let two tabs starting within the same second share
        # ONE directory: their WAVs could overwrite each other and both
        # workers raced to replace manifest.csv. exist_ok=False makes
        # creation atomic-unique; a same-second collision retries once with
        # a random suffix.
        try:
            try:
                out_dir.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                out_dir = root_dir / f'batch_{stamp}_{uuid4().hex[:6]}'
                out_dir.mkdir(parents=True, exist_ok=False)
        except OSError as e:
            reason = getattr(e, 'strerror', None) or str(e)
            return False, (f'cannot create the output folder “{out_dir}” '
                           f'({reason}) — run TRANSMUTATION from a '
                           'writable TM_OUTPUT_DIR')
        rec.abort_evt.clear()
        rec.progress.update(running=True, done=0, processed=0,
                            total=len(jobs), errors=[],
                            current='', root_dir=str(root_dir),
                            out_dir=str(out_dir), error='',
                            aborted=False)
    # Launch rollback. If Thread creation/start
    # raises (thread exhaustion, interpreter shutdown), the record was
    # already marked running with NO worker alive: the tab was wedged
    # forever ("a batch is already running" on every retry), progress lied
    # and abort signalled nobody. Roll the running-claim back and surface
    # the failure through the normal (False, message) contract. The claimed
    # output dir is still empty at this point — best-effort rmdir so a
    # failed launch leaves no debris.
    try:
        rec.thread = threading.Thread(target=_run, args=(jobs, out_dir, rec),
                                      daemon=True)
        rec.thread.start()
    except Exception as exc:                                   # noqa: BLE001
        detail = _error_text(exc)
        with _LOCK:
            rec.thread = None
            rec.progress.update(running=False, current='', root_dir='',
                                out_dir='',
                                error=f'could not start the batch worker '
                                      f'({detail})')
        try:
            out_dir.rmdir()
        except OSError:
            pass
        return False, f'could not start the batch worker ({detail})'
    return True, str(out_dir)


def abort(tab_id=None):
    """Stop THIS tab's batch after its in-flight job (no longer a
    process-global event, so it cannot kill another tab's run). Read-only
    on the registry — an unknown tab is a no-op, not a new record."""
    rec = _job(tab_id, create=False)
    if rec is not None:
        rec.abort_evt.set()


def progress(tab_id=None):
    """Snapshot THIS tab's progress. Read-only on the registry — an
    unknown tab gets the idle default without minting a record (polling
    N tabs must not grow the registry). Lookup + snapshot are one lock
    hold (same single-critical-section rule as start)."""
    with _LOCK:
        rec = _job_locked(tab_id or _LEGACY_TAB, create=False)
        if rec is None:
            snap = dict(_BatchJob().progress)
            snap['abort_requested'] = False
            return snap
        snap = dict(rec.progress)
        snap['errors'] = [dict(e) for e in (rec.progress.get('errors') or [])]
        snap['abort_requested'] = bool(rec.abort_evt.is_set()
                                           and rec.progress['running'])
        return snap
