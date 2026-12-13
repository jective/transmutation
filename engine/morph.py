# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
TRANSMUTATION — Spectral Morphing Engine  v0.7

Eight algorithms, parallel OLA, mod matrix, transient snapping, AGC balance,
envelope follower, onset-aligned temporal mapping, IF-tracked phase synthesis.

Architecture
------------
SpectralMorpher is now a thin dispatcher.  All algorithm logic lives in
engine/algorithms/ — one file per algorithm, a shared base class, a single
reusable thread pool, and a central config module.

Algorithm registry
------------------
This block said "Seven algorithms" and listed
seven, of which one description belonged to a different algorithm: `neural`
was documented as "CDF-based frequency-axis warping", which is what TRANSPORT
does. `neural` is a PCA latent-space path. Documentation drift
of this kind led to bugs, so the list is now
generated from what is actually in REGISTRY.

    stft        IF-tracked phase vocoder (primary) + peak-locked fallback;
                POWER param = SIN's spectral sharpening, folded 2026-08-01
    sms         Sinusoidal + residual peak-shifting
    formant     LPC spectral envelope morphing
    transport   CDF-based frequency-axis warping (optimal transport)
    nmf         Non-negative matrix factorisation basis interpolation
    granular    Feature-matched grain selection and overlap
    erb         ERB critical-band psychoacoustic envelope transfer
    partial     Sinusoidal partial tracking + residual (in REGISTRY, NOT yet
                in the picker — see _ALGORITHM_DEFS; reachable from tests and
                tools only until the UI registration lands)
"""

# engine.config MUST be imported first — sets BLAS env vars before numpy.
# MAX_WORKERS was imported here and never used — the pool lives in
# algorithms/base.py. Dropped 2026-08-08 rather than left as a false signal
# that this module has anything to say about concurrency.
from engine.config import (SR_TARGET, MIN_FRAMES, NORM_FLOOR_FACTOR,
                           DEFAULT_FFT, DEFAULT_OVERLAP)

import numpy as np
from fractions import Fraction
from numpy.fft import rfft, irfft
from scipy.signal import get_window, resample_poly, resample
from scipy.ndimage import uniform_filter1d
from concurrent.futures import ThreadPoolExecutor
import traceback, warnings, shutil

try:
    import pyrubberband as pyrb
    _PYRB = True
except ImportError:
    _PYRB = False

_RUBBERBAND_BIN = shutil.which('rubberband') is not None

# A source counts as SHORTER THAN THE RENDER below this fraction of the render
# length — 2% of slack so that a source which is nominally the right length is
# not called short by a rounding error.
#
# Promoted to module scope 2026-08-14. It was a local inside process(), and
# ui_routes._autoset_loop_modes had already grown its own `* 0.98` with the
# comment "Same 2% slack morph.py's SHORT_THRESHOLD uses, so the UI and the
# engine agree" — a comment is not a mechanism, and the two were free to drift
# the moment either was tuned. The source-card ping-pong preview would have
# been the third copy. Three readers now, one number.
SHORT_SOURCE_RATIO = 0.98

try:
    import pyloudnorm as pyln
    _PYLN = True
except ImportError:
    _PYLN = False

try:
    import sklearn
    _SKLEARN = True
except ImportError:
    _SKLEARN = False

try:
    import pywt
    _PYWT = True
except ImportError:
    _PYWT = False

from engine.adsr       import generate_adsr, apply_envelope
from engine.transients import transient_envelope
from engine.modmatrix  import ModMatrix, compute_envelope

from engine.algorithms          import REGISTRY
from engine.algorithms.base     import (
    AlgConfig, ola as _ola, stft_analyze as _stft_analyze,
    energy_match as _energy_match, energy_match_n as _energy_match_n,
    trim_pad as _trim_pad,
    build_onset_warp, peak_locked_phase as _peak_locked_phase,
    RenderAborted, check_cancel,
    frame_interp as _frame_interp, arr_interp as _arr_interp,
    PairWarp, AlgorithmRenderError as _AlgRenderError,
    HeadRoll as _HeadRoll,
)


# Truncation-cut fade (2026-09-14, owner consent). 10 ms is one hop at
# 4096/8 and 44.1 kHz — long enough that the closing ramp is not itself a
# click, short enough to leave the programme alone. A source counts as
# "sounding at the cut" when its last fade-length peak is within 26 dB of its
# whole-buffer peak.
_CUT_FADE_MS = 10.0
_CUT_FADE_N = max(2, int(SR_TARGET * _CUT_FADE_MS / 1000.0))
_CUT_SOUNDING_REL = 0.05


def soft_limit(out, thr: float = 0.95):
    """Soft-clip limiter — NOT a normalizer.

    Samples with |x| <= thr pass through UNCHANGED (gain preserved); above
    thr a tanh knee smoothly saturates into the remaining headroom so |out|
    stays < 1.0. C1-continuous at the threshold.

    THE single implementation. batch_runner and
    ui_routes each carried a private copy of this curve, and both applied
    it to process() output that _soft_output_guard had ALREADY shaped —
    every peak above 0.95 went through the knee twice on every render.
    Callers: process() output (here), ui_routes Stage-2 effects output
    (via its delegating _soft_limit). Returns (out, stats); stats are
    measured on the INPUT so the "limited N" notice is truthful."""
    out = np.asarray(out, dtype=np.float64)
    over = np.abs(out) > thr
    touched = int(np.count_nonzero(over))
    stats = {
        'samples': touched,
        'percent': (100.0 * touched / out.size) if out.size else 0.0,
        'input_peak': float(np.max(np.abs(out))) if out.size else 0.0,
        'threshold': float(thr),
    }
    if touched:
        out  = out.copy()
        sign = np.sign(out[over])
        head = 1.0 - thr
        out[over] = sign * (thr + head * np.tanh((np.abs(out[over]) - thr) / head))
    return out, stats


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

class SpectralMorpher:
    """
    Main morph engine.  Constructed fresh for each render request.

    params dict keys (all optional, sensible defaults):
        mode, fft_size, overlap, length, phase_interp, morph_type,
        morph_envelope, xy_position, direction,
        alg_params, transient, align_onsets,
        onset_align_amount, env_follow, agc_balance, amp_amount

    (`alpha_response` and `crossfade` were removed 2026-08-09 — see
    `_build_env` and the note where the crossfade offset was applied.)
    """

    def __init__(self, params: dict, cancel=None) -> None:
        """
        params : UI parameter dict (see class docstring).
        cancel : optional threading.Event. When set mid-render, raises
                 RenderAborted from the next loop checkpoint. /api/morph
                 catches it and returns HTTP 499.
        """
        self.p          = params
        # ⚠ These fall back to engine.config, not to literals.
        # The old literals were `4096` and `4` while
        # DEFAULT_OVERLAP was 8 — a THIRD disagreeing default, of exactly the
        # class the 4096/8 commit claimed to have eliminated by moving the
        # value into engine.config. Latent rather than live (the render path
        # populates both keys explicitly), which is why no test saw it: the
        # guard test scans ui_state / render_estimate / ui_routes and cannot
        # reach here.
        self.fft_size   = int  (params.get('fft_size', DEFAULT_FFT))
        self.overlap    = int  (params.get('overlap',  DEFAULT_OVERLAP))
        self.mode       = params.get('mode', 'stft')
        self.ph_interp  = bool (params.get('phase_interp', True))
        self.length     = float(params.get('length',   2.0))
        self.alg_params = params.get('alg_params', {})
        self.hop        = self.fft_size // max(self.overlap, 1)
        self.warnings   = []
        # 2026-09-14 (owner consent): True when this render's length cut a
        # source that was still sounding, so a short fade closed the cut.
        self.truncation_fade_applied = False
        self.cancel     = cancel

        # Rubberband availability warning is now emitted lazily in _prep_stage2
        # only when a source actually requests pitch shifting. Firing it here
        # on every render — even when no source has pitch_cents != 0 — was
        # the source of the "lots of rubberband warnings" UI spam.

        # The invisible
        # per-source -23 LUFS input normalizer is gone (see _prep_stage1),
        # so the pyloudnorm-missing warning went with it.


        if not _SKLEARN:
            self.warnings.append("Neural: scikit-learn missing; using STFT fallback")

        # Instantiate one instance of every algorithm (cheap — no analysis yet)
        cfg = AlgConfig(
            fft_size   = self.fft_size,
            overlap    = self.overlap,
            length     = self.length,
            alg_params = self.alg_params,
            params     = params,
            warnings   = self.warnings,
            cancel     = self.cancel,
        )
        self._cfg = cfg   # kept so process() can attach the per-render mm
        self._algs: dict = {name: cls(cfg) for name, cls in REGISTRY.items()}

    # ── Main entry point ──────────────────────────────────────────────────────

    def process(self, sources: dict, source_params: dict,
                mod_routes=None):
        """
        sources       : {key: (audio_f64, sr)}  key ∈ {a,b,c,d}
        source_params : {key: {reverse, adsr, pitch_cents, trim, gain_db,
                               loop_mode}}
        mod_routes    : list of mod-matrix route dicts
        Returns       : (output_f32, SR_TARGET, warnings, envelopes)

        ⚠ That Returns line said `(output_f32, SR_TARGET)` until 2026-08-14 —
        two of the four values it has actually returned for a long time. Doc rot
        on the signature of the engine's entry point; found by a new caller
        unpacking what the docstring promised and getting a ValueError.

        Processing order (two-stage):
          Stage 1 — resample · trim · normalise · input gain
            → envelope follower operates here (input-level dynamics, pre-ADSR)
            → ModMatrix envelopes extracted here
            → AGC RMS reference captured here
          Stage 2 — pitch shift · reverse · ADSR
            → applied after all the above
        """
        # Keep source_params reachable from _morph_2way so the
        # transient onset refs can be reversed per-source (reverse fidelity).
        self._source_params = source_params or {}
        # ── Stage 1: resample, trim, normalise ───────────────────────────────
        check_cancel(self.cancel)
        # Progress: coarse stage labels so the UI shows what
        # the engine is doing. set_progress is duck-typed; bare
        # threading.Event passes silently.
        _setp = getattr(self.cancel, 'set_progress', None) if self.cancel else None
        if _setp is not None:
            _setp(0.0, 'prep')
        stage1: dict = {}
        for key, (audio, sr) in sources.items():
            stage1[key] = self._prep_stage1(audio, sr, source_params.get(key, {}))
            check_cancel(self.cancel)

        # ── Defensive: restrict to the sources that actually morph ────────────
        # The 2-way pair is POSITIONAL (slot order) — the morph
        # operands are the first two keys _build_sources emitted (slot 0 / slot
        # 1), NOT literal a/b. The old filter kept only {'a','b'}; an enabled
        # pair like {B,D} arrived as {'b','d'}, so 'd' was silently dropped and
        # the morph ran B→B (single source) plus a misleading "stale state"
        # warning. Keep the first two keys in slot order
        # for 2-way; keep the four corners for 4-way (which still indexes
        # processed['a'..'d'] by literal letter). Must run BEFORE env-follow so
        # the follower sees the resolved pair.
        morph_type = self.p.get('morph_type', '2way')
        if morph_type == '2way':
            keep = list(stage1.keys())[:2]
        else:
            keep = [k for k in ('a', 'b', 'c', 'd') if k in stage1]
        ignored = [k for k in stage1 if k not in keep]
        if ignored:
            self.warnings.append(
                "Sources %s were uploaded but are not part of the %s morph set "
                "— ignored. (2-way morphs the two enabled slots; reload or clear "
                "sources if this is unexpected.)"
                % (sorted(k.upper() for k in ignored), morph_type))
            stage1 = {k: stage1[k] for k in keep}

        # Conform (pre-morph matching) supersedes the old env-follow block here.
        # It is applied LATER — after ModMatrix envelope extraction — so the two
        # sources' modulation envelopes are measured PRE-conform and stay
        # independent.
        # See _apply_conform below.

        # ── Auto-truncate sources longer than the render length ──────────────
        # Without this, STFT-family algorithms (stft/sms/formant/
        # transport/nmf) time-compress the longer source via their
        # linear frame-index mapping (ia = i * nfa // nf), so a 20s source
        # against a 2s render sounds 10× sped up. Granular already
        # truncates naturally. Auto-truncating here unifies the
        # behaviour: every source contributes its first `length` seconds,
        # no time-warping. Use the per-source trim UI to pick a different
        # region of a long source.
        out_n_samples = int(self.length * SR_TARGET)
        truncated = []
        genuine_cut = False
        for k, v in stage1.items():
            if len(v) > out_n_samples:
                truncated.append((k.upper(), len(v) / SR_TARGET))
                stage1[k] = v[:out_n_samples]
                # 2026-09-14 (owner consent): is this a GENUINE cut — the
                # source still sounding where the render ends? Measured
                # 2026-09-13: TRANSPORT ended -5.2 dB below its steady peak on
                # such a cut, a natural end finishes at -352 dB; 46 of the
                # baseline's 174 truncated renders ended above -30 dBFS. Only a
                # cut that lands on sound gets the fade below; a long source
                # that has already stopped, or a REVERSED one (its cut becomes
                # the head, an onset), is left exactly as before.
                tail = stage1[k][-_CUT_FADE_N:]
                whole_peak = float(np.max(np.abs(stage1[k]))) if len(stage1[k]) else 0.0
                sounding = (whole_peak > 0.0 and
                            float(np.max(np.abs(tail))) > whole_peak * _CUT_SOUNDING_REL)
                reversed_ = bool((source_params or {}).get(k, {}).get('reverse', False))
                if sounding and not reversed_:
                    genuine_cut = True
        self._genuine_cut = genuine_cut
        if truncated:
            parts = ', '.join(f"{k} ({d:.1f}s)" for k, d in truncated)
            self.warnings.append(
                f"Truncated to render length ({self.length:.1f}s): {parts}. "
                "Use the per-source trim if you want a specific region of a "
                "long source rather than its head."
                + (f" The cut landed on sound; a {_CUT_FADE_MS:.0f} ms fade "
                   "closes it." if genuine_cut else "")
            )

        # ── Source-shorter-than-render warning ──
        #
        # The mirror of the auto-truncate block above. When trim + load
        # produce stage1 audio SHORTER than the render length, each
        # algorithm reconstructs the tail past natural content
        # differently — STFT-family WOLA-pads from zero-padded analysis
        # frames (audible as filtered-noise decay or silence), NMF
        # hard-zeros after the boundary taper, PCA / Wavelet
        # similar. Pre-this-warning the user saw a 10 s render that
        # was 5 s of content + 5 s of "silence" and reasonably wondered
        # if the algorithm was broken (this is exactly what triggered
        # the earlier PCA / WAV misdiagnosis). Better to
        # tell the user up-front.
        #
        # Threshold: 2% slack so resample / SR-rounding noise on a
        # nominally-length-matched source doesn't false-warn. With
        # length=10s and SR=44.1kHz, out_n_samples=441000; a source
        # at 440000 samples (~99.77%) is treated as full-length.
        #
        # Warn when the source is too short. Auto-
        # adjustment to the shortest source was
        # rejected because changing the render length silently surprises
        # users who explicitly typed a target length.
        #
        # If automatic shortening is revisited,
        # mutating self.length late in
        # process() is NOT enough — every algorithm instance in
        # self._algs was constructed in __init__() with its own
        # self.length / self.out_n captured from cfg at that point.
        # A retro-clamp would need to either (a) rebuild the algorithm
        # instances after the clamp, (b) update each instance's
        # .length / .out_n / .cfg in-place, or (c) move the clamp into
        # __init__() / a pre-process step BEFORE the algorithm dict is
        # built. Option (c) is the cleanest if ever pursued.
        SHORT_THRESHOLD = SHORT_SOURCE_RATIO

        # ── Ping-pong: fill a short source by REFLECTING it ──────────────────
        # Owner 2026-08-13: "a function that allows a sample to loop - but not
        # loop back to the start i want scrub back and forth."
        #
        # HERE, and not in _prep_stage1 as the spec sketched it, for one
        # reason: `out_n_samples` is computed once, ten lines up. Extending
        # inside _prep_stage1 would mean recomputing the render length in
        # samples per source — a second copy of the one number every source has
        # to agree about, which is the defect this branch keeps re-committing.
        # The placement is also right on its own terms: after trim and gain
        # (so the reflection is of the material the user actually chose),
        # before conform and before the ModMatrix envelopes below (so a
        # ping-ponged source modulates across the whole render rather than
        # falling silent two thirds of the way through its own envelope).
        #
        # Opt-in per source and 'off' by default, so every existing render is
        # bit-identical — verified by test, not by inspection.
        # NO WARNING IS EMITTED HERE. The first version announced "material was
        # synthesised by reflection, not played" on every ping-pong render, by
        # analogy with the existing "Truncated to render length" notice. Owner
        # verdict on hearing it, 2026-08-14: "noise". The analogy was wrong —
        # truncation is something the engine does TO you when your source does
        # not fit, whereas ping-pong is a per-source switch you deliberately
        # turned on, and a warning that fires because you got what you asked
        # for trains people to stop reading warnings.
        for k in sorted(stage1.keys()):
            stage1[k] = self.pingpong_to_length(
                stage1[k], out_n_samples,
                source_params.get(k, {}).get('loop_mode'))

        # The shorter-than-render warning below needs no ping-pong exemption:
        # an extended source IS out_n_samples long by the time it gets there,
        # so it fails the `n < out_n * SHORT_THRESHOLD` test on its own. The
        # first version tracked a `pinged` list to suppress it explicitly —
        # bookkeeping to restate a fact the data already carried.
        short = []
        for k in sorted(stage1.keys()):
            n = len(stage1[k])
            if n > 0 and n < out_n_samples * SHORT_THRESHOLD:
                short.append((k.upper(), n / SR_TARGET))
        if short:
            parts = ', '.join(f"{k} ({d:.1f}s)" for k, d in short)
            # This used to lump Wavelet in with
            # "NMF / PCA hard-stop", which is the opposite of what it does:
            # wavelet.py::loop_to TILES a short source to fill the render, so
            # the tail repeats rather than stopping. Telling a user their
            # Wavelet tail fades to silence sends them looking for the wrong
            # thing. NMF genuinely hard-zeroes past its content end.
            self.warnings.append(
                f"Source(s) shorter than render: {parts} vs "
                f"{self.length:.1f}s render. What happens past the source "
                "content depends on the engine: NMF / PCA hard-stop to "
                "silence, Wavelet LOOPS the source to fill the render, and "
                "the STFT family decays from zero-padded frames. "
                "Reduce render LENGTH to match your shortest source, "
                "or load longer material."
            )

        # ── ModMatrix envelopes from natural audio ────────────────────────────
        # Skip empty stage-1 sources — they would crash compute_envelope and
        # have no envelope to contribute anyway. Surfaces a warning so the
        # user knows a loaded source vanished during preprocessing (typically
        # an over-aggressive trim, or a near-silent source after LUFS-normalise).
        envelopes = {}
        for k, v in stage1.items():
            sp_k = source_params.get(k, {})
            # Reverse/gain fidelity for modulation sources:
            #  • Mute (gain_db <= -60): contribute NO modulation. Source-card
            #    gain is an input gain, so muted input must be "fully out" before
            #    it can drive morph_alpha / amp_amount / FX routes.
            #  • Reverse: compute the envelope from the REVERSED audio so the
            #    modulation timing matches the reversed render (previously the
            #    envelope ran forward while the source played backward).
            if float(sp_k.get('gain_db', 0.0)) <= -60.0:
                envelopes[k] = np.array([], dtype=np.float64)
                continue
            if v.size == 0:
                self.warnings.append(
                    f"Source {k.upper()}: empty after preprocessing — "
                    "envelope follower skipped. Check trim coordinates "
                    "and source duration.")
                envelopes[k] = np.array([], dtype=np.float64)
                continue
            env_audio = v[::-1] if sp_k.get('reverse', False) else v
            # Align the modulation envelope to RENDER
            # time, not source time. The source plays 1:1 (grid-matched / auto-
            # truncated), occupying the first len(v) samples of the out_n render
            # and decaying to silence after; but compute_envelope over the raw
            # source length, mapped proportionally by ModMatrix.get, STRETCHED a
            # short source's dynamics across the whole render — modulation events
            # fired where nothing audible happened (e.g. a 5 s source ducking a
            # delay across a 10 s render). Zero-pad to out_n so the envelope's
            # time axis matches what's heard; the padded tail reads as silence
            # (≈0 modulation), the musically-correct result. Full-length sources
            # (len(v) ≈ out_n) are unchanged. Reverse already mirrored env_audio
            # above, so its content sits at the head and the pad lands on the
            # (silent) tail — same as forward.
            if 0 < len(env_audio) < out_n_samples:
                env_audio = np.pad(env_audio, (0, out_n_samples - len(env_audio)))
            envelopes[k] = compute_envelope(env_audio, SR_TARGET)
        mm = ModMatrix(mod_routes, envelopes)
        # Expose mm to the algorithm instances (shared cfg) so
        # NMF/VOC can make their continuous depth params time-varying. No-route
        # mm.get() returns the base unchanged → byte-identical when unrouted.
        self._cfg.mm = mm

        # ── Conform (pre-morph matching) ──────────────────────────────────────
        # Reshape the 2-way slot pair toward each other (loudness/tone/pitch)
        # BEFORE the morph dispatch, but AFTER the mod-matrix envelopes above —
        # so a loudness match (which converges the two amplitude envelopes) can
        # never couple the modulation sources. Inert (returns stage1 unchanged)
        # unless conform is enabled and the render is 2-way.
        stage1 = self._apply_conform(stage1, morph_type, source_params)

        # ── Stage 2: pitch shift, reverse, ADSR ──────────────────────────────
        check_cancel(self.cancel)
        if _setp is not None:
            _setp(0.05, 'algorithms')
            # Partition the algorithm work into 5–95 % of the bar.
            # The token clamps and remaps each set_progress(local_frac)
            # call inside ola() / granular into this slice. After
            # dispatch we reset to (0,1) and write the post-mix value.
            self.cancel.set_partition(0.05, 0.90)
        processed = {k: self._prep_stage2(v, source_params.get(k, {}))
                     for k, v in stage1.items()}
        check_cancel(self.cancel)

        # Both branches return just the audio array — the per-source amplitude
        # envelopes computed in Stage 1 (mm.envelopes) are forwarded so the
        # effects-stage mod matrix can track the *natural* per-source dynamics
        # rather than the morphed-output envelope as a stand-in.
        if self.p.get('morph_type', '2way') == '4way' and len(processed) >= 2:
            out = self._morph_4way(processed, mm)
        else:
            out = self._morph_2way(processed, mm, stage1)

        # Reset the progress partition before final mix; write 1.0 at
        # the very end so the UI reads a clean 100 % on completion.
        if _setp is not None:
            self.cancel.set_partition(0.0, 1.0)
            _setp(1.0, 'done')

        envelopes_out = {
            k: mm.envelopes.get(k, np.array([])).tolist()
            for k in ('a', 'b', 'c', 'd')
        }
        # This is THE stage-1 limiter. Callers must not
        # re-limit process() output — the render route used to, which shaped
        # every peak above 0.95 through the tanh knee twice. Stats are stashed
        # so the route can report "limited N" without re-running the curve.
        # 2026-09-14 — close a genuine truncation cut (see the Stage-1 block
        # that sets _genuine_cut). Raised-cosine over the last _CUT_FADE_MS,
        # BEFORE the limiter so the limiter never sees the step. Natural ends
        # and silent cuts are untouched: this branch is the only change.
        if getattr(self, '_genuine_cut', False) and len(out) >= 2 * _CUT_FADE_N:
            ramp = 0.5 + 0.5 * np.cos(np.pi * np.arange(1, _CUT_FADE_N + 1) / _CUT_FADE_N)
            out = np.asarray(out, dtype=np.float64).copy()
            out[-_CUT_FADE_N:] *= ramp
            self.truncation_fade_applied = True
        out, self.limit_stats = soft_limit(out, 0.95)
        out = np.where(np.isfinite(out), out, 0.0).astype(np.float32)
        return out, SR_TARGET, self.warnings, envelopes_out

    # ── Pre-processing ────────────────────────────────────────────────────────

    @staticmethod
    def _nearest_zero_crossing(audio: np.ndarray, idx: int,
                                search: int = 4096) -> int:
        """Return the sample index of the zero crossing nearest to idx."""
        lo = max(0, idx - search)
        hi = min(len(audio) - 1, idx + search)
        if hi <= lo:
            return idx
        signs      = np.sign(audio[lo:hi + 1])
        crossings  = lo + np.where(np.diff(signs) != 0)[0]
        if len(crossings) == 0:
            return idx
        return int(crossings[np.argmin(np.abs(crossings - idx))])

    def _prep_stage1(self, audio: np.ndarray, sr: int, sp: dict) -> np.ndarray:
        """Resample → trim → peak-limit → user gain.  No ADSR — preserves
        natural dynamics.

        The invisible
        -23 LUFS per-source input normalizer is GONE. Raw file level plus
        the user's gain knob is now the truth on the render path — the same
        semantics the source-card preview always had, which also makes
        Level Match's written gains mean the same thing in the render as on
        the cards (pre-fix they were computed from raw levels and then
        inverted by the hidden normalizer). Loudness safety is served by
        the surfaced tools instead: Level Match / MATCH LOUDNESS, the
        Analyze Δlevel warning, opt-in AGC, and the hard peak limiter
        below, which is retained as a pure ≤1.0 clamp.

        Trim coords from the UI are in *currently-displayed* waveform space.
        When `reverse` is also requested, the displayed waveform is mirrored
        relative to the original audio, so the trim coords are in reversed-time
        space — but Stage 1 trims the original (un-reversed) audio and Stage 2
        reverses afterwards.  Mirror the trim coords here so the user-selected
        region is preserved end-to-end.
        """
        if sr != SR_TARGET:
            audio = resample_poly(audio, SR_TARGET, sr,
                                  padtype='line').astype(np.float64)
        else:
            audio = audio.astype(np.float64)

        trim    = sp.get('trim', {})
        t_start = float(trim.get('start', 0.0))
        t_end   = float(trim.get('end',   1.0))
        if sp.get('reverse', False):
            # UI trim is in reversed-display coords; map back to original-time
            t_start, t_end = 1.0 - t_end, 1.0 - t_start
        if t_start > 0.001 or t_end < 0.999:
            n  = len(audio)
            si = self._nearest_zero_crossing(audio, int(t_start * n))
            ei = self._nearest_zero_crossing(audio, int(t_end   * n))
            if ei > si + 100:
                audio = audio[si:ei]

        # Fix C — no hidden loudness normalization. Peak-limit the raw
        # audio to <= 1.0 (float sources can exceed full scale), then apply
        # the user's gain. Same protection point the old chain had; the
        # output-side _soft_output_guard still covers post-gain sums.
        audio = self._peak_limit_post_lufs(audio)
        return self._apply_source_gain(audio, sp)

    @staticmethod
    def _pingpong_extend(audio: np.ndarray, n_out: int) -> np.ndarray:
        """Extend `audio` to `n_out` samples by reflecting it back and forth.

        Prefer `pingpong_to_length()` — it owns the DECISION as well as the
        arithmetic, and the source-card preview needs both.

        A triangle traversal of the buffer, not a tile: the read head runs to
        the end, turns, runs back to the start, turns again. That is the
        owner's "scrub back and forth", and unlike tiling it has no seam — the
        signal is continuous at every turn because the sample either side of a
        turn is the same sample's neighbour.

        ⚠ THE BOUNDARY SAMPLES. Both ends have to be dropped from the return
        leg, not one. For x = [0,1,2,3]:

            x + x[::-1]     → 0 1 2 3 3 2 1 0   — 3 doubled AND 0 doubled
            x + x[-2::-1]   → 0 1 2 3 2 1 0     — clean once, but the NEXT
                              repetition starts at 0 again, so every cycle
                              boundary doubles it
            x + x[-2:0:-1]  → 0 1 2 3 2 1 | 0 1 2 3 2 1 …   ✓

        `x[-2::-1]` is correct for a single
        there-and-back and wrong the moment the cycle repeats — the case this
        function exists for. A doubled sample at a turn is a held sample: a
        one-sample flat spot, i.e. an impulse in the derivative, which is
        precisely the cause of the periodic tick.

        Degenerate inputs return unchanged: nothing to reflect (n <= 1), or
        already long enough. Callers gate on the render length anyway; this is
        the belt.
        """
        n = len(audio)
        if n == 0 or n >= n_out:
            return audio
        if n == 1:
            return np.repeat(audio, n_out)
        # One full period of the triangle: out and back, each turn traversed
        # once. For n == 2 the return leg is empty and the period is [a, b],
        # which IS the correct 2-sample triangle.
        cycle = np.concatenate([audio, audio[-2:0:-1]])
        reps = -(-n_out // len(cycle))          # ceil division
        return np.tile(cycle, reps)[:n_out]

    @classmethod
    def pingpong_to_length(cls, audio, n_out, loop_mode):
        """Ping-pong `audio` up to `n_out` samples if this source asked for it
        and is short enough to need it. Otherwise return it untouched.

        THE DECISION LIVES HERE, not just the arithmetic, and that is the whole
        point of the function. Owner 2026-08-14: "this should be previewable in
        the source card (e.g play and it loop backs)" — so the render path and
        the source-card preview both have to answer "does this source ping-pong,
        and to what length" and they have to answer identically. Two copies of
        that test is exactly how a preview comes to disagree with its render,
        which is the divergence `ui_routes._apply_source_edits` was written to
        end ("that divergence is what let the FX path feed the raw, unedited
        source").

        `n_out` is in the CALLER's sample rate: SR_TARGET on the render path,
        the source file's own rate in the preview. Nothing here is rate-aware —
        a reflection is an index operation — so passing samples rather than
        seconds is what keeps it that way.
        """
        if loop_mode != 'pingpong':
            return audio
        n = len(audio)
        if n <= 0 or n_out <= 0 or n >= n_out * SHORT_SOURCE_RATIO:
            return audio
        return cls._pingpong_extend(audio, int(n_out))

    @staticmethod
    def _peak_limit_post_lufs(audio: np.ndarray) -> np.ndarray:
        """Hard-limit post-LUFS peak to <= 1.0.

        The +12 dB gain cap in _prep_stage1 prevents over-amplification
        of quiet sources, but LUFS targets *perceptual* loudness (≈ RMS-
        weighted). Transient-heavy material (kick drums, percussive
        synths, anything with a crest factor > ~10) can still clip:
        the gain to hit -23 LUFS on the RMS-ish loudness term pushes
        the transient peaks past 1.0. Same applies to the RMS fallback.

        This hard-limit clamps the post-gain peak to exactly 1.0 (no
        headroom — Stage 2 effects have their own internal headroom
        management where needed). Silent / sub-threshold input is
        passed through unchanged.
        """
        if audio.size == 0:
            return audio
        peak = float(np.max(np.abs(audio)))
        if peak > 1.0:
            audio = audio * (1.0 / peak)
        return audio

    @staticmethod
    def _soft_output_guard(out: np.ndarray, thr: float = 0.95) -> np.ndarray:
        """Final soft-clip guard; preserves samples below threshold.

        Delegates to the module-level soft_limit so the curve has
        ONE implementation (this project's recurring defect is duplicated
        math — batch_runner and ui_routes each carried their own copy)."""
        out, _ = soft_limit(out, thr)
        return np.where(np.isfinite(out), out, 0.0).astype(np.float32)

    def _onset_align_active(self) -> bool:
        """True when _build_pair_warp will build a warp (align_onsets on and
        amount > 0). ONE predicate, two readers: _build_pair_warp's early-out
        and the 4-way simplex dispatch — the simplex has no pair concept, so
        when the user asks for pair onset alignment (and the leader select
        that rides on it) the cascade must render. Gate F's full run caught
        exactly this: the simplex silently ignored the leader control and
        test_corner_leader_changes_the_render failed — the test was right."""
        if not self.p.get('align_onsets', False):
            return False
        try:
            amt = float(self.p.get('onset_align_amount', 1.0))
        except (TypeError, ValueError):
            amt = 1.0
        return max(0.0, min(1.0, amt)) > 0.0

    def _build_pair_warp(self, a: np.ndarray, b: np.ndarray,
                         leader_second: bool = False):
        """Onset-align warp for one A→B pair, or None.

        align_onsets now
        defaults FALSE — it was a hidden missing-key True since the feature
        landed, silently time-warping B's read position on every render
        whose sources both had detectable onsets. onset_align_amount (0–1)
        blends warped vs linear read position; 1.0 = the old behavior.

        leader_second=False keeps the
        legacy direction — A leads, B's read position warps to A's onsets —
        and returns the legacy bare callable, so every legacy consumer
        stays byte-identical. leader_second=True reverses it — B leads, A's
        read position warps to B's onsets — returned as PairWarp(a=fn) so
        only split_warp-adopted read sites consume it.
        """
        if not self._onset_align_active():
            return None
        try:
            amt = float(self.p.get('onset_align_amount', 1.0))
        except (TypeError, ValueError):
            amt = 1.0
        amt = max(0.0, min(1.0, amt))
        # build_onset_warp(x, y) maps leader x's timeline onto follower y's
        # read position — swapping the operands swaps the leader.
        lead, follow = (b, a) if leader_second else (a, b)
        try:
            # Render-window anchors so
            # onsets live on the render timeline (sources play 1:1).
            warp = build_onset_warp(lead, follow, SR_TARGET, self.hop,
                                    out_n=int(round(self.length * SR_TARGET)))
        except Exception:
            return None
        if warp is None:
            return None
        if amt < 1.0:
            _full = warp

            def warp(t: float, _w=_full, _amt=amt) -> float:
                return (1.0 - _amt) * float(t) + _amt * _w(t)
        return PairWarp(a=warp) if leader_second else warp

    def _leader_second_2way(self) -> bool:
        """2-way: does the second operand (alpha-1 end) lead the timing?

        onset_align_leader is operand-positional in 2-way mode: 'a' = the
        alpha-0 end (keys[0]), 'b' = the alpha-1 end (keys[1]) — matching
        the A→B mental model of the morph, whatever slot letters are
        loaded. 4-way corner values ('c'/'d') left over from a 4-way
        session fall back to the legacy first-operand leader.
        """
        return str(self.p.get('onset_align_leader', 'a')).lower() == 'b'

    @staticmethod
    def _leader_passes(leader: str, pairing: str):
        """4-way pick-1-leader → per-pass leader positions.

        Corners: a=(0,0) b=(1,0) c=(0,1) d=(1,1). For any pair pass along
        axis X the second operand leads iff the leader sits on the x=1
        side (b, d); along Y iff on the y=1 side (c, d). This single rule
        reproduces the approved semantics: the leader leads its own pair,
        the corner on the leader's side of the pairing axis leads the
        opposite pair, and the leader-descended intermediate leads the
        final pass.

        Returns (edge_second, final_second): whether the second operand
        leads in the two first-stage pair passes and in the final pass.
        """
        leader = str(leader).lower()
        if leader not in ('a', 'b', 'c', 'd'):
            leader = 'a'
        x1 = leader in ('b', 'd')
        y1 = leader in ('c', 'd')
        # 'xy' pairing: edge passes run along X, final along Y; 'yx' is the
        # transpose.
        return (y1, x1) if pairing == 'yx' else (x1, y1)

    def _apply_source_gain(self, audio: np.ndarray, sp: dict) -> np.ndarray:
        """Apply per-source input gain during Stage 1.

        gain_db semantics (from source dict):
          0.0 dB  → unity (bypass — multiply skipped, ref-equal returned)
         +12 dB  → ~3.98x boost (max)
          -60 dB → true mute (audio zeroed); slider hits 'MUTE' chip
         (-60, 0) → 10**(gain_db/20) attenuation
         (0, +12] → 10**(gain_db/20) boost

        Placement: after import hygiene (resample / trim / loudness safety) and
        before every musical process. These source-card controls are input gains:
        AGC, conform, modulation envelopes, algorithms, and energy matching must
        all see the gained source level.
        """
        # Engine-side clamp. The UI form handler
        # at engine/ui_routes.py::source_action already clamps to
        # [-60, +12], but presets, the JSON-loadable API path, and any
        # direct test caller (audio/render_test_matrix.py) can bypass
        # the UI handler. Clamp here so the engine never multiplies by
        # 10**(±999/20). Mute branch still catches anything <= -60.
        gain_db = float(sp.get('gain_db', 0.0))
        gain_db = max(-60.0, min(12.0, gain_db))
        if abs(gain_db) < 1e-6:
            # A defensive .copy() is unnecessary.
            # No downstream caller mutates the
            # stage-2 output in-place; the non-bypass branches happen
            # to return fresh arrays from `audio * scalar`, but that
            # asymmetry has no observable effect because everyone
            # downstream treats the return as read-only. Saving the
            # copy is microoptimization but the symmetry argument
            # alone doesn't justify any CPU spend. If a future change
            # adds in-place mutation to a stage-output consumer
            # (_morph_*way, _apply_fx_chain, etc.), reinstate the
            # .copy() here AND add a test that catches the aliasing.
            return audio
        if gain_db <= -60.0:
            return audio * 0.0   # true mute (matches MUTE label in UI)
        return audio * (10.0 ** (gain_db / 20.0))

    def _prep_stage2(self, audio: np.ndarray, sp: dict) -> np.ndarray:
        """Pitch shift → reverse → ADSR. Applied after envelope analysis.

        ADSR scaling uses the *pre-pitch-shift* length so the UI ADSR values
        produce the same audible envelope regardless of pitch (otherwise the
        resample fallback couples pitch to envelope timing).
        """
        pitch_cents = float(sp.get('pitch_cents', 0))
        if abs(pitch_cents) > 0.5:
            shifted_successfully = False
            if _PYRB and _RUBBERBAND_BIN:
                try:
                    # Rubber Band pitch shift (high quality, preserves length/transients)
                    audio = pyrb.pitch_shift(audio, SR_TARGET, pitch_cents / 100.0)
                    shifted_successfully = True
                except Exception:
                    self.warnings.append("Pitch: rubberband crashed; using resample fallback")
            else:
                # Rubberband unavailable AND pitch shift requested → emit a
                # one-time-per-render warning so the user knows the resample
                # fallback (length-altering, lower quality) is in use.
                msg = ("Pitch: pyrubberband missing; using resample fallback"
                       if not _PYRB
                       else "Pitch: rubberband binary missing; using resample fallback")
                if msg not in self.warnings:
                    self.warnings.append(msg)

            if not shifted_successfully:
                # Resample fallback (slower, length-altering).
                # Polyphase (resample_poly) instead of
                # FFT-based resample. scipy.signal.resample assumes periodicity and
                # rings (Gibbs) at the signal edges on non-periodic audio;
                # resample_poly uses a windowed-sinc FIR with no wrap-around. Use a
                # rational up/down (denominator bounded so the filter stays cheap)
                # approximating 1/ratio, then trim/pad to the original length as
                # before. Audio differs from the old path (less edge ringing) but
                # only in this fallback (pyrubberband missing/crashed).
                ratio     = 2.0 ** (pitch_cents / 1200.0)
                orig_len  = len(audio)
                shifted_n = max(1, int(round(orig_len / ratio)))
                frac      = Fraction(shifted_n, orig_len).limit_denominator(2000)
                up, down  = max(1, frac.numerator), max(1, frac.denominator)
                shifted   = resample_poly(audio, up, down)
                if len(shifted) >= orig_len:
                    audio = shifted[:orig_len]
                else:
                    audio = np.pad(shifted, (0, orig_len - len(shifted)))

        if sp.get('reverse', False):
            audio = audio[::-1].copy()

        adsr = sp.get('adsr', {})
        if adsr and any(adsr.get(k, 0) > 0 for k in ('attack', 'decay', 'release')):
            # ADSR times are SECONDS of the source,
            # applied 1:1. Grid-matched analysis (n_frames=nf) plays each source
            # 1:1 onto the output (longer sources are auto-truncated upstream,
            # shorter ones play at their natural rate), so a dialled 0.4 s attack
            # must occupy 0.4 s of source = 0.4 s of output. The old
            # stretch_ratio = pre_pitch_len/(length*SR) assumed the pre-grid-
            # matching time-stretch and SHORTENED the envelope for any source
            # shorter than the render (a 0.4 s attack on a 0.5 s source in a 1 s
            # render landed at 0.2 s). Pitch independence is already guaranteed:
            # both the rubberband and the resample-fallback pitch paths restore
            # len(audio) to the pre-pitch length, so the envelope length is
            # pitch-invariant without rescaling.
            env = generate_adsr(
                len(audio), SR_TARGET,
                attack          = float(adsr.get('attack',          0.0)),
                decay           = float(adsr.get('decay',           0.0)),
                sustain         = float(adsr.get('sustain',         1.0)),
                release         = float(adsr.get('release',         0.0)),
                attack_tension  = float(adsr.get('attack_tension',  0.0)),
                release_tension = float(adsr.get('release_tension', 0.0)),
            )
            audio = apply_envelope(audio, env)

        return audio

    # ── Amplitude envelope follower ───────────────────────────────────────────

    def _envelope_follow(self, follower: np.ndarray, leader: np.ndarray,
                         smooth_ms: float) -> np.ndarray:
        """Reshape follower's RMS amplitude envelope to match leader's.

        Sources may differ in length.  We compute a smoothed RMS curve for each
        and time-stretch the leader's curve onto the follower's timeline via
        linear interpolation — this preserves the *shape* of the leader's
        dynamics regardless of duration mismatch and avoids the discontinuity
        spike caused by edge-padding the gain ratio.
        """
        win_n = max(1, int(smooth_ms * SR_TARGET / 1000.0))
        n     = len(follower)
        m     = len(leader)
        if n == 0 or m == 0:
            return follower

        # `np.convolve(mode='same')` zero-pads at the boundaries,
        # which depresses the envelope estimate at the start and end of
        # the signal by ~50% over the half-kernel window — effectively
        # ~5-25 ms of degraded envelope tracking at each edge for
        # typical smooth_ms values (10-50 ms). `scipy.ndimage
        # .uniform_filter1d(mode='reflect')` does the same moving-
        # average smoothing but reflects the signal at the boundary,
        # preserving the local energy estimate. Net effect: the
        # follow-leader matching stays accurate end-to-end, no
        # transient-suppressed onsets at t=0 and no dropped tails at
        # t=duration.
        f_rms = np.sqrt(uniform_filter1d(follower ** 2, size=win_n, mode='reflect') + 1e-14)
        l_rms = np.sqrt(uniform_filter1d(leader   ** 2, size=win_n, mode='reflect') + 1e-14)

        # Time-stretch leader's RMS shape onto the follower's timeline.
        if m != n:
            l_rms = np.interp(
                np.linspace(0.0, 1.0, n, endpoint=False),
                np.linspace(0.0, 1.0, m, endpoint=False),
                l_rms)

        # Smooth the gain ratio one more time to suppress sample-rate-fast
        # gain jumps that would manifest as zipper noise. Same boundary
        # treatment as above — reflect mode prevents edge gain drops.
        gain = np.clip(l_rms / (f_rms + 1e-10), 0.05, 20.0)
        if win_n > 1:
            gain = uniform_filter1d(gain, size=win_n, mode='reflect')
        return follower * gain

    # ── Conform (pre-morph matching) ───────────────────────────────────────────

    def _apply_conform(self, stage1: dict, morph_type: str,
                       source_params: dict = None) -> dict:
        """Reshape the 2-way slot pair's natural stage-1 audio toward each other
        (loudness / tone / pitch) before the morph dispatch.

        Delegates to the isolated engine.prematch module. Operates on the pair
        in SLOT ORDER (keys[0] = alpha-0 end, keys[1] = alpha-1 end), like the
        env-follow it replaces, so it works for any enabled pair (e.g. {B,D}).
        Called AFTER ModMatrix envelope extraction so a loudness match cannot
        couple the two sources' modulation envelopes (locked design decision).
        Length-preserving — conformed audio replaces stage1 in place; downstream
        out_n / _prep_stage2 logic is unaffected. Inert unless conform is
        enabled and the render is 2-way.

        REVERSE-AWARE since 2026-08-18. Conform runs before
        _prep_stage2's `audio[::-1]`, so a reversed source used to be matched
        against its partner on the WRONG timeline: the loudness and tone
        lanes are time-varying envelope matches, and the matched dynamics
        then played backwards against the partner. The ModMatrix envelope
        extraction 40 lines up already flips per-source (`v[::-1] if
        reverse`), and transient_envelope does too; conform was the one
        consumer that didn't. Fix, same pattern: hand prematch play-oriented
        copies, flip each conformed result back to stored orientation."""
        cf = self.p.get('conform', {})
        if (not cf.get('enabled', False) or morph_type != '2way'
                or len(stage1) < 2):
            return stage1
        keys   = list(stage1.keys())
        k0, k1 = keys[0], keys[1]
        if stage1[k0].size == 0 or stage1[k1].size == 0:
            return stage1
        sp  = source_params or {}
        rev = {k: bool((sp.get(k) or {}).get('reverse', False))
               for k in (k0, k1)}
        play = {k: (stage1[k][::-1] if rev[k] else stage1[k])
                for k in (k0, k1)}
        # Lazy import keeps the isolated, scipy-heavy module off the no-conform
        # render path (matches the prematch module's own lazy-import discipline).
        from engine.prematch import PreMatchSettings, prematch_pair
        settings = PreMatchSettings(
            enabled=True,
            mode=cf.get('mode', 'off'),
            reference=cf.get('reference', 'middle'),
            strength=float(cf.get('strength', 0.5)),
            loudness_attack_ms=float(cf.get('loudness_attack_ms', 10.0)),
            loudness_release_ms=float(cf.get('loudness_release_ms', 80.0)),
            tone_release_ms=float(cf.get('tone_release_ms', 120.0)),
            pitch_strategy=cf.get('pitch_strategy', 'center'),
            pitch_sensitivity=float(cf.get('pitch_sensitivity', 5.0)),
            pitch_protect_source=bool(cf.get('pitch_protect_source', True)),
            pitch_stable_ms=float(cf.get('pitch_stable_ms', 160.0)),
            pitch_curve_smooth_ms=float(cf.get('pitch_curve_smooth_ms', 180.0)),
            pitch_ramp_ms=float(cf.get('pitch_ramp_ms', 50.0)),
            pitch_max_slew_st_per_sec=float(cf.get('pitch_max_slew_st_per_sec', 24.0)),
            pitch_track_window_ms=float(cf.get('pitch_track_window_ms', 120.0)),
            pitch_track_hop_ms=float(cf.get('pitch_track_hop_ms', 5.0)),
            pitch_render_window_ms=float(cf.get('pitch_render_window_ms', 220.0)),
            pitch_render_hop_ms=float(cf.get('pitch_render_hop_ms', 55.0)),
            pitch_harmonics=int(cf.get('pitch_harmonics', 5)),
            # Absolute-time alignment: sources play 1:1 after the grid alignment changes, so
            # a normalized contour would land on the wrong span of a short source.
            time_axis=cf.get('time_axis', 'seconds'),
        )
        result = prematch_pair(
            {k0: play[k0], k1: play[k1]},
            (k0, k1), SR_TARGET, settings, cancel=self.cancel,
        )
        for k in (k0, k1):
            conformed = result.audio.get(k)
            if conformed is not None and conformed.size:
                conformed = np.asarray(conformed, dtype=np.float64)
                # Back to stored orientation — _prep_stage2 reverses later.
                stage1[k] = conformed[::-1] if rev[k] else conformed
        # Surface prematch diagnostics (e.g. a low-confidence pitch skip) so the
        # user sees why a lane did nothing — same warning channel as the engine.
        for w in result.report.warnings:
            if w not in self.warnings:
                self.warnings.append(w)
        return stage1

    # ── AGC balance ───────────────────────────────────────────────────────────

    def _agc_balance(self, a: np.ndarray, b: np.ndarray, env: np.ndarray,
                     max_db: float = 3.0, attack_ms: float = 50.0,
                     release_ms: float = 200.0,
                     a_ref: np.ndarray = None, b_ref: np.ndarray = None):
        """
        Symmetrically pull A and B toward their shared average RMS.
        Gain is weighted by the morph envelope (peaks at alpha=0.5).
        a_ref / b_ref : gained pre-ADSR audio used for RMS measurement so that
                        source-card input gain is visible but envelope shaping
                        does not bias the gain decision.
        """
        out_n  = int(self.length * SR_TARGET)
        nf     = len(env)
        def _rms(x):
            # np.mean of an empty source is nan and would poison the shared
            # AGC target (and thus the PARTNER's gain). Empty measures as
            # silent → caught by the mute floor below → both gains unity.
            x = np.asarray(x)
            return float(np.sqrt((np.mean(x ** 2) if x.size else 0.0) + 1e-14))
        rms_a  = _rms(a_ref if a_ref is not None else a)
        rms_b  = _rms(b_ref if b_ref is not None else b)

        # Exclude a MUTED
        # source from the AGC target. Source-card gain is now an input gain
        # (Stage 1), so a muted source (gain_db <= -60) arrives here as all-zero
        # (rms ~= sqrt(1e-14) ~= 1e-7). Left in the (rms_a+rms_b)/2 target it
        # halves the target and ducks the SURVIVING audible source by up to
        # max_db (the regression the prior Stage-2 gain placement avoided). The
        # 1e-6 floor sits well below any real audio (-60 dBFS content ~= 1e-3)
        # so genuinely quiet-but-present sources are still balanced normally;
        # only true mutes are excluded. With one live source AGC has nothing to
        # balance, so both gains stay at unity ("a mute shall not move the
        # other source"). Owner decision 2026-06-19: exclude-muted-from-AGC.
        _MUTE_FLOOR = 1e-6
        if rms_a < _MUTE_FLOOR or rms_b < _MUTE_FLOOR:
            g_a = g_b = 1.0
        else:
            target = (rms_a + rms_b) * 0.5
            ml     = 10.0 ** (max_db / 20.0)
            g_a    = float(np.clip(target / (rms_a + 1e-10), 1.0 / ml, ml))
            g_b    = float(np.clip(target / (rms_b + 1e-10), 1.0 / ml, ml))

        w_raw = 1.0 - np.abs(2.0 * np.asarray(env, dtype=np.float64) - 1.0)
        atk_c = np.exp(-self.hop / max(1.0, attack_ms  * SR_TARGET / 1000.0))
        rel_c = np.exp(-self.hop / max(1.0, release_ms * SR_TARGET / 1000.0))
        ws    = np.empty(nf); ws[0] = w_raw[0]
        for i in range(1, nf):
            c     = atk_c if w_raw[i] > ws[i - 1] else rel_c
            ws[i] = c * ws[i - 1] + (1.0 - c) * w_raw[i]

        w_out  = np.interp(np.arange(out_n), np.linspace(0, out_n - 1, nf), ws)
        gain_a = 1.0 + (g_a - 1.0) * w_out
        gain_b = 1.0 + (g_b - 1.0) * w_out

        def _apply(src, gain):
            n = len(src)
            if n >= out_n: return src[:out_n] * gain
            if n == 0:
                # Empty source (fully-trimmed /
                # failed decode) hit np.max on an empty fade slice.
                return np.zeros(out_n) * gain
            # Edge-padding repeated the final
            # sample for the rest of the render — a held DC/tone tail on any
            # short source that doesn't end at zero, contradicting the
            # short-source policy (content ends, remainder is silent). Zero-
            # pad instead, with a short half-cosine fade into the pad when
            # the source end is materially non-zero so the truncation itself
            # doesn't click. Full-length sources never enter this branch.
            src = np.pad(src, (0, out_n - n))
            # Fade at most half the source: a
            # source shorter than the nominal 5 ms would otherwise be
            # tapered over its entire length, attenuating the attack too.
            fade_n = max(1, min(n // 2, max(8, int(0.005 * SR_TARGET))))
            tail = src[n - fade_n:n]
            if float(np.max(np.abs(tail))) > 1e-5:
                # linspace excludes the 0-angle point.
                # With fade_n=1 the old linspace(0, pi, 1)
                # yielded angle 0 → multiplier 1.0 and the final sample
                # kept its full value — the click survived on 1–3 sample
                # fades. The ramp must always reach the zero endpoint.
                src[n - fade_n:n] = tail * (
                    0.5 + 0.5 * np.cos(
                        np.linspace(0.0, np.pi, fade_n + 1)[1:]))
            return src * gain
        return _apply(a, gain_a), _apply(b, gain_b)

    # ── 2-way morph dispatch ──────────────────────────────────────────────────

    def _morph_2way(self, processed: dict, mm: ModMatrix,
                    stage1: dict = None) -> np.ndarray:
        # The 2-way morph pair is the first two sources in SLOT ORDER.
        # _build_sources emits the enabled pair as true-letter keys in
        # source_slots order, so keys[0] = slot 0 (alpha-0 end), keys[1] = slot 1
        # (alpha-1 end). Using positional keys (not literal 'a'/'b') means any
        # enabled pair morphs correctly — e.g. {B,D} → B→D, not B→B.
        # ('direction' removed 2026-06-02 — the morph envelope sets direction.)
        keys = list(processed.keys())
        a = processed[keys[0]]
        b = processed[keys[1]] if len(keys) > 1 else processed[keys[0]]

        env = self._build_env()

        # Transient alpha-snapping
        tp = self.p.get('transient', {})
        if tp.get('enabled', False):
            tr_report = {}
            # Onset detection on PRE-ADSR audio.
            # Previously fed `a, b` which carry pitch/reverse/ADSR. A
            # steep ADSR attack registers as a first-sample onset,
            # displacing true musical onset detection. Use stage1
            # (post-trim pre-stage2) waveforms when available; fall back
            # to processed if stage1 absent (defensive — /api/morph
            # always provides it). Same direction-swap logic as above
            # to keep a_pre/b_pre aligned with the morph direction.
            # Key the onset refs by SLOT ORDER (keys[0]/keys[1]), the
            # same positional pair the morph uses, not literal 'a'/'b'.
            s1     = stage1 or {}
            k0     = keys[0]
            k1     = keys[1] if len(keys) > 1 else keys[0]
            a_pre  = s1.get(k0, a)
            b_pre  = s1.get(k1, b)
            # Reverse the onset refs for reversed sources so the
            # transient snap lands at the positions you HEAR. stage1 is pre-reverse
            # (deliberately, to avoid ADSR-attack false onsets); reversing it here
            # restores reverse fidelity without reintroducing the ADSR artefact.
            _sp = getattr(self, '_source_params', {}) or {}
            if _sp.get(k0, {}).get('reverse', False):
                a_pre = a_pre[::-1]
            if _sp.get(k1, {}).get('reverse', False):
                b_pre = b_pre[::-1]
            env = transient_envelope(
                env, a_pre, b_pre, SR_TARGET, len(env),
                strength      = float(tp.get('strength',      0.7)),
                protection_ms = float(tp.get('protection_ms', 40)),
                out_duration  = self.length,
                report        = tr_report,
            )
            na = tr_report.get('onsets_a', 0)
            nb = tr_report.get('onsets_b', 0)
            if na == 0 and nb == 0:
                self.warnings.append(
                    "Transient Aware: no onsets detected in either source — "
                    "snapping had no effect. Disable Transient Aware for "
                    "sustained material.")
            elif na == 0:
                self.warnings.append(
                    "Transient Aware: no onsets in A; snapping applied to B only.")
            elif nb == 0:
                self.warnings.append(
                    "Transient Aware: no onsets in B; snapping applied to A only.")

        # Mod-matrix alpha override
        if mm.has_target('morph_alpha'):
            nf  = len(env)
            env = np.clip(
                np.array([mm.get('morph_alpha', env[i], i, nf)
                          for i in range(nf)]),
                0, 1)

        # `crossfade` (the UI's "Bias" slider) was applied here: a constant
        # additive offset on the morph envelope, clipped to [0,1], with a mod
        # route able to move it per frame. DELETED 2026-08-09 on owner
        # instruction — "the morph envelope already is literally a big bias
        # controller", which is exactly what it was: env + c. Any static
        # offset is a redraw of the envelope, and the per-frame case is
        # covered strictly better by the `morph_alpha` mod target directly
        # above, which OVERRIDES env per frame rather than offsetting it.
        # Default was 0.0 and the branch was skipped at 0.0, so removing it
        # leaves every default render bit-identical.

        # AGC balance — RMS measured from gained pre-ADSR stage1 audio.
        agc = self.p.get('agc_balance', {})
        if agc.get('enabled', False) and float(agc.get('max_db', 0)) > 0:
            s1 = stage1 or {}
            # RMS references keyed POSITIONALLY to the
            # slot pair (keys[0]/keys[1]), not literal a/b. With a pair like
            # [B,A] the old literal refs were swapped (B's gain computed from
            # A's RMS); with a {C,D} pair s1.get('a') was None, silently
            # falling back to measuring post-ADSR audio and violating the input
            # gain contract.
            a, b = self._agc_balance(
                a, b, env,
                max_db     = float(agc.get('max_db',     3.0)),
                attack_ms  = float(agc.get('attack_ms',  50.0)),
                release_ms = float(agc.get('release_ms', 200.0)),
                a_ref      = s1.get(keys[0]),
                b_ref      = s1.get(keys[1] if len(keys) > 1 else keys[0]),
            )

        # Compute onset warp once (shared by all algorithms)
        # Pass the render window so onset
        # anchors live on the render timeline (sources play 1:1);
        # per-source normalization time-stretched short sources' anchors.
        # Onset alignment is
        # now a SURFACED control: default OFF (was a hidden missing-key True),
        # with a 0–1 amount that blends the warped read position against the
        # linear timeline. Amount 1.0 reproduces the old always-on behavior.
        # onset_align_leader picks WHICH operand's timing leads.
        # The warp is built from PRE-ADSR stage1
        # audio (reversed to the heard timeline for reversed sources), the
        # exact treatment the transient snapper above uses
        # with a comment explaining why: a steep ADSR attack registers as a
        # first-sample onset. Both consumers call the same detector; only
        # one had been fixed.
        s1w = stage1 or {}
        k0 = keys[0]
        k1 = keys[1] if len(keys) > 1 else keys[0]
        wa_src = s1w.get(k0, a)
        wb_src = s1w.get(k1, b)
        _spw = getattr(self, '_source_params', {}) or {}
        if _spw.get(k0, {}).get('reverse', False):
            wa_src = wa_src[::-1]
        if _spw.get(k1, {}).get('reverse', False):
            wb_src = wb_src[::-1]
        warp = self._build_pair_warp(wa_src, wb_src,
                                     leader_second=self._leader_second_2way())

        # Dispatch — ONE engine, always.
        #
        # The Advanced
        # blend mixer is gone. It rendered 2–3 algorithms in full and summed
        # them, which is the app's own crossfade generator — independent
        # renders of the same source pair share the magnitude-lerp baseline
        # and differ only in their perturbations, so averaging CANCELS what
        # made each engine distinct and regresses the sum toward exactly the
        # "both noises at once" result.
        # It also silently downgraded STFT from `_if_morph` to its
        # peak-locked `get_frame_fn` frames, so blending *demoted* the very
        # engine it blended. `mode` — resolve_active_engine()'s answer — is
        # now the only thing that picks the engine; `alg_mix` is no longer
        # read here.
        alg = self._algs.get(self.mode, self._algs['stft'])
        try:
            out = alg.morph(a, b, env, warp_fn=warp)
        except RenderAborted:
            # A user cancel must propagate, not
            # be downgraded to a spurious STFT-fallback render.
            raise
        except Exception as e:
            traceback.print_exc()
            out = self._declared_stft_fallback(
                a, b, env, warp, self.mode.upper(), e)

        return self._apply_output_amp(out, mm)

    def _declared_stft_fallback(self, a, b, env, warp, label: str,
                                err: Exception) -> np.ndarray:
        """Run the declared STFT fallback and only THEN record it.

        The fallback warning used to be
        appended BEFORE the fallback ran, so a double failure left a
        warning claiming an STFT render that never happened. A declared
        failure (base.AlgorithmRenderError — frame exception / widespread
        non-finite) reads differently from an unclassified crash: its
        message already names the algorithm, frame, and cause. On a double
        failure the composite record is appended and the second error
        propagates — a doubly broken render fails loudly.
        """
        verb = ("declared render failure"
                if isinstance(err, _AlgRenderError) else "render crashed")
        try:
            out = self._algs['stft'].morph(a, b, env, warp_fn=warp)
        except RenderAborted:
            raise
        except Exception as e2:
            self.warnings.append(
                f"{label}: {verb} ({str(err)}); STFT fallback ALSO failed "
                f"({str(e2)}).")
            raise
        self.warnings.append(
            f"{label}: {verb} ({str(err)}); rendered with STFT fallback.")
        return out

    def _apply_output_amp(self, out: np.ndarray, mm: ModMatrix) -> np.ndarray:
        """Apply final amplitude scaling and mod-matrix amp_amount modulation."""
        base_amp = float(self.p.get('amp_amount', 1.0))
        if not (mm.has_target('amp_amount') or abs(base_amp - 1.0) > 1e-6):
            return out
        out_n = len(out)
        if out_n == 0:
            return out
        bs = 512
        n_blocks = (out_n + bs - 1) // bs
        block_amp = np.array(
            [max(0.0, mm.get('amp_amount', base_amp, bi, n_blocks))
             for bi in range(n_blocks)], dtype=np.float64)
        if n_blocks == 1:
            out *= block_amp[0]
            return out
        # Interpolate the per-block gain to
        # per-sample instead of holding it flat across each 512-sample block.
        # The old block-step applied a new gain abruptly every 512 samples, an
        # audible ~86 Hz zipper (44.1 kHz / 512) whenever amp_amount is
        # modulated. Anchor each block value at its block CENTRE and linearly
        # interpolate. With no modulation block_amp is constant → flat → the
        # result is byte-identical to the old per-block multiply.
        centers = np.arange(n_blocks) * bs + bs / 2.0
        amp_per_sample = np.interp(np.arange(out_n), centers, block_amp)
        out *= amp_per_sample.astype(out.dtype, copy=False)
        return out

    # (The Advanced blend mixer's _mix_algorithms / _upsample lived here
    #  until 2026-08-01 — removed with the mixer.
    #  Summing independent full renders of the same pair cancels each
    #  engine's perturbations back toward the shared magnitude-lerp
    #  baseline; see the dispatch comment in _morph_2way.)

    # (The _coherent_blend_ola method lived here until 2026-07-30 —
    # removed with the blend_phase fork above; it was a sequential re-render
    # of the identical per-frame target.)

    # ── 4-way morph ───────────────────────────────────────────────────────────

    def _morph_4way(self, processed: dict, mm: ModMatrix) -> np.ndarray:
        """
        4-Way XY morph dispatcher.

        With all four corners loaded → the user's selected algorithm(s) are
        applied across both XY axes via a 3-pass pair morph (algorithmic path).

        With fewer than four → falls back to a bilinear STFT magnitude+phase
        crossfade.  The fallback ignores the algorithm-mix sliders because
        each pair-morph needs a real second source; we surface a warning so
        the user knows their algorithm choice is being bypassed for partial
        corner loads.
        """
        n_fr = max(MIN_FRAMES, int(self.length * SR_TARGET / self.hop))

        # ── Build X and Y envelopes (static or recorded automation) ───────────
        is_auto   = self.p.get('xy_automation', False)
        xy_static = self.p.get('xy_position', {'x': .5, 'y': .5})
        if is_auto:
            env_map = self.p.get('xy_envelopes', {})
            env_x = self._build_mseg(env_map.get('x', []), n_fr,
                                     float(xy_static.get('x', .5)))
            env_y = self._build_mseg(env_map.get('y', []), n_fr,
                                     float(xy_static.get('y', .5)))
        else:
            env_x = np.full(n_fr, float(xy_static.get('x', .5)))
            env_y = np.full(n_fr, float(xy_static.get('y', .5)))

        if mm.has_target('xy_x'):
            env_x = np.clip(
                np.array([mm.get('xy_x', env_x[i], i, n_fr) for i in range(n_fr)]),
                0.0, 1.0)
        
        if mm.has_target('xy_y'):
            env_y = np.clip(
                np.array([mm.get('xy_y', env_y[i], i, n_fr) for i in range(n_fr)]),
                0.0, 1.0)

        # The global alpha-response curve ("Lin▸Log") shaped both XY axes
        # here, via the centre-preserving `_shape_alpha_sym`. DELETED
        # 2026-08-09 with the knob — see `_build_env`. The pad axes carry
        # their own MSEGs in auto mode, and in static mode warping the
        # puck's position is the same gesture as moving the puck, so the
        # curvature was reachable both ways without a global knob.

        loaded  = set(processed.keys())
        missing = {'a', 'b', 'c', 'd'} - loaded

        # ── Algorithmic path: requires all 4 corners ──────────────────────────
        if not missing:
            out = self._morph_4way_algorithmic(processed, env_x, env_y)
        else:
            # ── Fallback bilinear STFT crossfade (partial corners) ────────────────
            self.warnings.append(
                f"4-Way XY: source(s) {sorted(missing)} not loaded — algorithm "
                "selection is bypassed for partial corner loads (using bilinear "
                "STFT crossfade). Load all 4 sources to apply the selected "
                "algorithm(s) across the XY space.")
            out = self._morph_4way_crossfade(processed, env_x, env_y, n_fr)
        return self._apply_output_amp(out, mm)

    def _morph_4way_algorithmic(self, processed: dict,
                                env_x: np.ndarray,
                                env_y: np.ndarray) -> np.ndarray:
        """
        3-pass pair morph using the user's selected algorithm:

            top    = algorithm(A, B, env_x)        — top edge along X
            bottom = algorithm(C, D, env_x)        — bottom edge along X
            final  = algorithm(top, bottom, env_y) — top↔bottom along Y

        Every pass runs `mode` unless a per-pass route overrides it, so
        2-way and 4-way resolve the engine the same way. Render cost scales
        3× the 2-way cost — acceptable per project tenet.
        """
        out_n = int(self.length * SR_TARGET)

        # The blend mixer is gone, so every pass runs
        # ONE engine: `mode`, unless a per-pass route overrides it below.
        single_alg = self._algs.get(self.mode, self._algs['stft'])

        # Per-pass routing (owner-approved feature, 2026-07-30). Where a
        # true 4-way sum is not possible, the cascade IS the morph, so its
        # per-pass engines are an explicit creative control. 'global' (the
        # default, and any junk/unknown value — same rule as the route
        # layer's whitelist) keeps the shared dispatch below, which is
        # byte-identical to the pre-routing behaviour.
        def _pass_override(key):
            name = str(self.p.get(key, 'global') or 'global').lower()
            return name if (name != 'global' and name in self._algs) else None

        ov_pass1 = _pass_override('xy_alg_pass1')
        ov_pass2 = _pass_override('xy_alg_pass2')
        ov_final = _pass_override('xy_alg_final')

        # Single-pass simplex 4-way (owner-approved, 2026-07-30) — STFT
        # primitive only. Taken exactly when the cascade would have run the
        # STFT primitive in all three passes anyway: mode resolves to stft
        # and no per-pass routing (setting a route is an explicit request
        # for the cascade). One analysis per corner, ONE synthesis: the
        # pairing ambiguity is gone by construction, the double
        # vocoding with it, at ~1/3 the cost. Falls back to the
        # cascade on failure, declared. (The `len(active_mix) <= 1` clause
        # went with the blend mixer on 2026-08-01 — it is now always true.)
        # ── XY RENDER MODE (2026-08-03) ──────────────────────────────────
        # 'true4'   — one simultaneous pass over all four corners, where the
        #             engine implements morph4(). No pairing order, no
        #             re-vocoded intermediate, corners stay transparent.
        # 'cascade' — force the historical 2x2-way cascade even for engines
        #             that could do better. It is a different SOUND, not a
        #             worse one: the engine's character is applied twice and
        #             per-pass routing becomes available.
        # Default is 'true4', which preserves STFT's shipped behaviour (the
        # simplex was already its default when the conditions held) and
        # promotes TRN / FMT / ERB / SMS onto their new true-4-way paths.
        xy_render = str(self.p.get('xy_render_mode', 'true4') or 'true4').lower()
        if xy_render not in ('true4', 'cascade'):
            xy_render = 'true4'
        has_true4 = callable(getattr(single_alg, 'morph4', None))
        routed = (ov_pass1 is not None or ov_pass2 is not None
                  or ov_final is not None)
        # Onset-align (and its leader select) is a PAIR feature — it warps one
        # side's timing onto the other's, which has no meaning in a
        # simultaneous four-corner blend. Requesting it therefore requests the
        # cascade. Per-pass ROUTING does NOT force the cascade: it is a
        # cascade-only control, greyed out in the UI whenever TRUE 4-WAY is
        # selected, so a stored value is stale state rather than a live
        # request — honouring it would silently override the mode the user
        # just picked. Same reasoning for xy_pairing, which is inert here by
        # construction.
        simplex_ok = (xy_render == 'true4' and has_true4
                      and not self._onset_align_active())

        if xy_render == 'true4' and not has_true4:
            # Deferred: ui_state is a UI-layer module and the engine must not
            # depend on it at import time. The roster is DERIVED there
            # (registry -> which engines have morph4, bank -> their CODEs) so
            # this sentence cannot drift out of step with the dispatch.
            from engine.ui_state import true_4way_roster
            self.warnings.append(
                f"4-Way: {self.mode.upper()} has no true 4-way path — "
                "rendered as a 2x2-way cascade (its corners therefore pass "
                "through two rounds of analysis/resynthesis). "
                f"{true_4way_roster()} render all four corners in one pass.")
        elif xy_render == 'true4' and has_true4 and self._onset_align_active():
            self.warnings.append(
                "4-Way: TRUE 4-WAY was requested but Onset-Align is a PAIR "
                "feature — rendered as the 2x2-way cascade. Turn Onset-Align "
                "off to get the single-pass path.")
        elif simplex_ok and routed:
            self.warnings.append(
                "4-Way: per-pass algorithm routing applies to the 2x2-way "
                f"cascade only — this render used {self.mode.upper()} across "
                "all four corners in one pass. Switch to 2x2-WAY if you want "
                "the routes back.")

        if simplex_ok:
            try:
                out4 = single_alg.morph4(processed, env_x, env_y)
                if str(self.p.get('xy_pairing', 'xy')).lower() == 'yx':
                    # The user flipped PAIR; in a simultaneous pass the
                    # corner weights are all that enter, so it cannot matter.
                    self.warnings.append(
                        f"4-Way {self.mode.upper()} renders all four corners "
                        "in a single simultaneous pass — the PAIR order has "
                        "no effect on this engine.")
                return _trim_pad(np.asarray(out4), out_n).astype(np.float32)
            except RenderAborted:
                raise
            except Exception as e:
                traceback.print_exc()
                self.warnings.append(
                    f"4-Way: single-pass {self.mode.upper()} failed "
                    f"({str(e)}); rendered with the 3-pass cascade.")

        def pair_morph(a: np.ndarray, b: np.ndarray, env: np.ndarray,
                       leader_second: bool = False,
                       override: str = None) -> np.ndarray:
            """Run one pair morph — the routed engine, or `mode`."""
            # Surfaced control, shared with the 2-way site.
            # leader_second per pass (see _leader_passes).
            warp = self._build_pair_warp(a, b, leader_second=leader_second)
            # The warning is only recorded after the
            # fallback actually renders; see
            # _declared_stft_fallback.
            try:
                if override is not None:
                    return self._algs[override].morph(a, b, env, warp_fn=warp)
                return single_alg.morph(a, b, env, warp_fn=warp)
            except RenderAborted:
                raise   # Propagate cancel (don't fall back), as above
            except Exception as e:
                traceback.print_exc()
                label = (override.upper() if override is not None
                         else self.mode.upper())
                return self._declared_stft_fallback(a, b, env, warp, label, e)

        # Corner pairing is an exposed control (xy_pairing). Morphing is
        # non-commutative, so the order changes the sonic result.
        #   'xy' (default): morph the X-edges first (A·B and C·D along X),
        #                   then morph those two results along Y.
        #   'yx':           morph the Y-edges first (A·C and B·D along Y),
        #                   then morph those two results along X.
        # Each first-stage pair differs in exactly one axis, so the env that
        # drives it is unambiguous; the final pass uses the remaining axis.
        pairing = str(self.p.get('xy_pairing', 'xy')).lower()
        # Pick one leader among the four corners; per-pass leader
        # positions derived in _leader_passes (default 'a' = legacy: first
        # operand leads every pass).
        edge_2nd, final_2nd = self._leader_passes(
            self.p.get('onset_align_leader', 'a'), pairing)
        # Route overrides are POSITIONAL: pass 1 = the first-rendered pair,
        # pass 2 = the second, final = the between-pass — the UI's labels
        # follow the pairing (AB·CD vs AC·BD) so the user always sees which
        # corners each select governs.
        if pairing == 'yx':
            first_a = pair_morph(processed['a'], processed['c'], env_y,
                                 edge_2nd, ov_pass1)
            first_b = pair_morph(processed['b'], processed['d'], env_y,
                                 edge_2nd, ov_pass2)
            final   = pair_morph(first_a.astype(np.float64),
                                 first_b.astype(np.float64), env_x,
                                 final_2nd, ov_final)
        else:  # 'xy' — the established default
            first_a = pair_morph(processed['a'], processed['b'], env_x,
                                 edge_2nd, ov_pass1)
            first_b = pair_morph(processed['c'], processed['d'], env_x,
                                 edge_2nd, ov_pass2)
            final   = pair_morph(first_a.astype(np.float64),
                                 first_b.astype(np.float64), env_y,
                                 final_2nd, ov_final)
        return _trim_pad(np.asarray(final), out_n).astype(np.float32)

    def _morph_4way_crossfade(self, processed: dict,
                              env_x: np.ndarray, env_y: np.ndarray,
                              n_fr: int) -> np.ndarray:
        """Bilinear STFT magnitude+phase crossfade (used for partial corners).

        Same semantics as the original 4-way path: at each frame, weights are
        computed from the XY position via bilinear interpolation, missing
        corners are redistributed to loaded ones so audio is never silenced
        purely by an unloaded corner.
        """
        out_n  = int(self.length * SR_TARGET)
        N, hop = self.fft_size, self.hop
        win    = get_window('hann', N, fftbins=True)
        # Head pre-roll (2026-09-14, owner consent) — see base.HeadRoll. Every
        # 2-way WOLA engine got this on 2026-09-07 (30553b5); this fallback ran
        # un-padded, so a 2- or 3-corner load opened on a partial-window head:
        # sample 0 forced to zero by the normaliser floor and the first 10 ms
        # 1.1 dB off the body at A=B (test_fourway_fallback_head_2026_09_14).
        # The level target below keeps averaging the ORIGINAL frames, so
        # energy_match_n's result is unchanged by the pre-roll.
        roll     = _HeadRoll(N, hop, n_fr)
        n_fr0    = n_fr
        n_fr     = roll.nf
        env_x    = roll.env(env_x)
        env_y    = roll.env(env_y)
        padded   = {k: roll.pad(v) for k, v in processed.items()}
        # Analysis grid forced to match the synthesis grid (n_fr from caller).
        # See engine/algorithms/base._stft_frames for why this matters.
        fa     = {k: _stft_analyze(padded[k], N, hop, win, n_frames=n_fr)
                  for k in processed}
        nf     = max((len(v) for v in fa.values()), default=1)

        # Drive the OLA loop at the env's frame count (n_fr), matching the
        # 2-way pattern. The old code ran OLA at `nf` (max source frame
        # count, ~overlap-1 short of n_fr) and then mapped output index
        # back to env index via integer divide, producing both env-value
        # duplication AND source-frame clamping. With float interp and
        # an n_fr-paced outer loop, env access is direct and source
        # frames are pulled fractionally — no comb-filter, no frozen tail.
        def corner_weights(i):
            """Bilinear corner weights at frame i, missing corners
            redistributed to loaded ones. ONE implementation — the frame
            loop renders with it and the level target below averages it;
            two copies of this math is how the target drifts from the
            render (this project's recurring defect)."""
            x = float(env_x[i])
            y = float(env_y[i])
            raw    = {'a': (1 - x) * (1 - y), 'b': x * (1 - y),
                      'c': (1 - x) * y,       'd': x * y}
            active = {k: v for k, v in raw.items() if k in processed}
            total  = sum(active.values())
            if total < 1e-10:
                return ({k: 1.0 / len(active) for k in active}
                        if active else {})
            return {k: v / total for k, v in active.items()}

        def frame(i):
            weights = corner_weights(i)
            if not weights:
                return np.zeros(N) * win

            wm = None; cx = np.zeros(N // 2 + 1); cy = np.zeros_like(cx)
            for key, w in weights.items():
                # Float-frame interp per source. Old `fi = min(i, len(frames)-1)`
                # would 1:1-map for i < nfb then clamp at end, producing a
                # frozen tail for shorter sources. Float interp spreads the
                # source content evenly across the output regardless of its
                # individual frame count.
                mag, ph = _frame_interp(fa[key], i, n_fr)
                wm = w * mag if wm is None else wm + w * mag
                # Magnitude-weighted phase — same rule as
                # the algorithm-mix blends; a quiet corner must not rotate
                # a loud corner's phase at the same bin.
                wmag = w * mag
                cx += wmag * np.cos(ph); cy += wmag * np.sin(ph)
            return irfft(wm * np.exp(1j * np.arctan2(cy, cx)), n=N)[:N] * win

        out = _ola(frame, n_fr, N, hop, win, out_n, cancel=self.cancel,
                   warnings=self.warnings, alg_name='4-WAY CROSSFADE',
                   pre_frames=roll.pre_f)
        # This was the
        # ONLY render path that skipped level matching — every algorithm ends
        # in energy_match, so a 2-corner load at the X midpoint sat measured
        # 2.87 dB quiet and JUMPED when the 4th corner loaded and the
        # algorithmic path took over. Target = time-average of the same
        # corner_weights the frames rendered with, applied to source RMS —
        # the N-source analogue of energy_match's morph-weighted target.
        if processed and n_fr0 > 0:
            w_sum = {k: 0.0 for k in processed}
            for i in range(roll.pre_f, n_fr):          # the caller's own frames
                for k, w in corner_weights(i).items():
                    w_sum[k] += w
            keys = sorted(processed)
            out = _energy_match_n(
                out, [processed[k] for k in keys],
                [w_sum[k] / n_fr0 for k in keys],
                warnings=self.warnings, alg_name='4-WAY CROSSFADE')
        return out

    # ── Morph envelope builder ────────────────────────────────────────────────

    def _build_mseg(self, pts: list, n_fr: int, default_val: float) -> np.ndarray:
        if not pts:
            return np.full(n_fr, default_val)
        pts  = sorted(pts, key=lambda p: p['x'])
        t    = np.linspace(0.0, 1.0, n_fr)
        env  = np.zeros(n_fr)
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            mask   = (t >= p0['x']) & (t <= p1['x'])
            if not mask.any():
                continue
            seg  = (t[mask] - p0['x']) / max(p1['x'] - p0['x'], 1e-10)
            tens = float(p0.get('tension', 0.0))
            if abs(tens) > 1e-6:
                seg = seg ** np.clip(2.0 ** (-tens * 2.0), 0.1, 10.0)
            env[mask] = p0['y'] + (p1['y'] - p0['y']) * seg
        if pts:
            env[t < pts[0]['x']] = pts[0]['y']
            env[t > pts[-1]['x']] = pts[-1]['y']
        return np.clip(env, 0.0, 1.0)

    # `_shape_alpha` / `_shape_alpha_sym` and the `alpha_response` knob that
    # drove them ("Lin▸Log") were DELETED 2026-08-09 on owner instruction:
    # "linlog is the same [as bias]. its acheiveable through the envelope."
    # It is — the curve was a monotone reshaping of the morph envelope,
    # `(1-c)·env + c·log1p(99·env)/log1p(99)`, and the envelope is an MSEG
    # the user draws. Both functions early-returned `env` unchanged at the
    # default 0.0, so their removal leaves every default render
    # bit-identical; renders that SET the knob change, which is the point.
    #
    # Two open items die with it: the 2-way asymmetry (g(0.5)=0.85 at knob 1,
    # so the midpoint played 85% B) that was awaiting a second opinion, and
    # the 4-way compounding it was corrected for in `b49fade`.

    def _build_env(self) -> np.ndarray:
        """
        Build the per-frame morph alpha array from the UI envelope points.
        Each point: x (0-1 time), y (0-1 alpha), tension (curve shape).
        """
        n_fr = max(MIN_FRAMES, int(self.length * SR_TARGET / self.hop))
        pts  = self.p.get('morph_envelope', [])
        if not pts:
            return np.linspace(0.0, 1.0, n_fr)
        return self._build_mseg(pts, n_fr, 0.5)
