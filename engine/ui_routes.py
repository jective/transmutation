# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
import copy, hashlib as _hashlib, io as _io, json, logging as _logging, math
import threading as _threading, time, traceback
from urllib.parse import urlsplit, parse_qs
from uuid import uuid4
import numpy as np
import soundfile as sf
from flask import (request, redirect, url_for, render_template,
                   send_file, jsonify, Response)
from markupsafe import Markup
from engine.ui_state import (PARAM_BOUNDS,
                             get_state, build_context, waveform_bars,
                              io_curve_path_compressor, _default_fx_chain,
                              SOURCE_WAVEFORM_BARS)
from engine.morph import SpectralMorpher, soft_limit as _morph_soft_limit
from engine.downmix import downmix_mono
from engine.effects import apply_effects_chain
from engine.modmatrix import compute_envelope
from engine.algorithms.base import RenderAborted
from engine import presets as _presets
from engine import render_cancel as _render_cancel
from engine import ui_state as _ui_state
from engine import render_estimate
from engine import guide as _guide
from engine import source_analysis as _sa
from engine.config import SR_TARGET, DEFAULT_FFT, DEFAULT_OVERLAP


# The Advanced blend mixer is gone,
# and with it the 3-algorithm cap (MAX_ACTIVE_ALGS), the
# 3-slot model (N_ALG_SLOTS / DEFAULT_MIX_ON_ADD / alg_slots) and the
# set_alg_slot route. The picker is single-select, so at most one engine can
# ever be audible and there is nothing left to cap or to slot.
# ALG_ACTIVE_THRESHOLD survives: `live_algorithms` still reads it to answer
# "is anything audible at all", which is what render_stage_1 refuses on.
ALG_ACTIVE_THRESHOLD = 0.01

# One bounded undo history per browser tab. The state store itself is
# tab-scoped, so keeping the stack inside state makes isolation automatic.
_UNDO_LIMIT = 8


def _alg_by_code(s, code):
    """Find an algorithm dict in the canonical bank (a LIST, not a dict)
    by its uppercase CODE. Returns the dict or None. This is the
    accessor the 3-slot model resolves slots through — slots store
    only CODEs; mix + params always live on the bank object (the
    anti-desync rule)."""
    if not code:
        return None
    for alg in s['algorithms']:
        if alg['code'] == code:
            return alg
    return None


def _alg_codes(s):
    """Set of valid algorithm CODEs in the bank."""
    return {a['code'] for a in s['algorithms']}


def _get_alg_mix(s, code):
    alg = _alg_by_code(s, code)
    return float(alg['mix']) if alg else 0.0


def _set_alg_mix(s, code, value):
    alg = _alg_by_code(s, code)
    if alg is not None:
        alg['mix'] = max(0.0, min(1.0, float(value)))


def _collapse_alg_mix(s):
    """Force the bank to the single-engine invariant: one engine at 1.0,
    every other at 0.0 — or all-zero, untouched.

    The Advanced blend mixer was the
    only producer of two-or-more non-zero mixes, and it is gone; the engine
    now dispatches on `mode` alone, so a surviving multi-mix would be a
    weight nothing honours. Restoring a legacy preset is the one path that
    can still deliver one, so it collapses here to exactly the engine
    `resolve_active_engine` already returns — the same answer the picker
    highlights and the render log prints, all using the same
    implementation.

    All-zero is deliberately preserved: `live_algorithms` reads it as "no
    algorithms active" and render_stage_1 refuses, which is the owner's
    2026-07-28 decision and not something a load should quietly repair."""
    if not _ui_state.live_algorithms(s):
        return
    code, _key = _ui_state.resolve_active_engine(s)
    for alg in s.get('algorithms') or []:
        alg['mix'] = 1.0 if alg.get('code') == code else 0.0


def set_algorithm():
    """POST /set/algorithm — pick THE single morph engine (radiogroup).

    body: algorithm=<engine_key>   (e.g. 'transport', 'stft', 'granular')

    Choosing an engine sets its mix=1 and clears every other engine's mix,
    and records the CODE in state.morph_algorithm (the picker's source of
    truth). Since the Advanced blend mixer was removed (2026-08-01) this is
    the ONLY way an engine becomes audible, so mix is now a two-valued
    field — 1.0 for the pick, 0.0 for everything else — that
    resolve_active_engine and `live_algorithms` both still read. Returns
    the #algorithms-panel-body fragment."""
    s = get_state()
    key = (request.form.get('algorithm') or '').strip().lower()
    code = next((a['code'] for a in s['algorithms']
                 if (a.get('engine_key') or '').lower() == key), None)
    if code is None:
        return ('', 400)                  # reject an unknown engine_key
    changed = (s.get('morph_algorithm') != code
               or any(float(a.get('mix', 0.0)) != (1.0 if a['code'] == code else 0.0)
                      for a in s['algorithms']))
    if changed:
        _push_undo(s, 'algorithm_pick', 'algorithm pick', {
            'algorithms': copy.deepcopy(s['algorithms']),
            'morph_algorithm': s.get('morph_algorithm'),
            'stage1_stale': s['fx'].get('stage1_stale', False),
        })
    # Single-select: chosen engine audible at mix=1, every other silent.
    for a in s['algorithms']:
        _set_alg_mix(s, a['code'], 1.0 if a['code'] == code else 0.0)
    s['morph_algorithm'] = code
    if changed:
        s['fx']['stage1_stale'] = True
    # Fragments only to fragment-capable callers (same discriminator as
    # source_action's upload branch): the studio's picker buttons are
    # non-boosted hx-post with an explicit hx-target, so they consume the
    # panel fragment. The wizard's step-2 cards are plain BOOSTED forms
    # targeting the id-less <body> — handing THEM the fragment rendered the
    # bare algorithms panel as the entire page (owner QA 2026-07-15:
    # "flicks to a close-up of the algorithm selection panel"). Target-less
    # boosted submits fall through to the redirect contract instead.
    if request.headers.get('HX-Request') and (
            not request.headers.get('HX-Boosted')
            or request.headers.get('HX-Target')):
        panel = render_template('_algorithms_panel.html', **build_context('morph'))
        return Markup(panel)
    return _resp('morph')


def _clamp_alg_param(s, code, p, raw):
    """Clamp a numeric algorithm param to its declared
    [min, max] bounds (from the _ALGORITHM_DEFS schema) and snap
    integer params (step == 1) to whole numbers. When the requested
    value is out of range, the value is clamped AND a warning is
    appended to s['stage1']['_warnings'] so the user gets explicit
    rejection feedback rather than a silently-accepted nonsense value
    (e.g. GRN jitter = 999).

    Params with no declared min/max (none currently, but defensive)
    pass through unclamped. Returns the final float to store."""
    lo = p.get('min')
    hi = p.get('max')
    new_v = raw
    if lo is not None and new_v < lo:
        new_v = lo
    if hi is not None and new_v > hi:
        new_v = hi
    # Integer params snap to whole numbers (PEAKS, LEVEL, ORDER, BANDS,
    # RANK, SIZE, MODES). Float params keep their precision.
    if p.get('step') == 1:
        new_v = float(int(round(new_v)))
    if abs(new_v - raw) > 1e-9:
        lo_s = ('%g' % lo) if lo is not None else '-∞'
        hi_s = ('%g' % hi) if hi is not None else '∞'
        s['stage1']['_warnings'] = list(s['stage1'].get('_warnings', [])) + [
            f"{code} {p['label']}: {raw:g} out of range "
            f"[{lo_s}, {hi_s}] — clamped to {new_v:g}."]
    return new_v


# Shared 501 response for routes whose only failure mode is
# `import sounddevice` raising ImportError (no audio backend in env).
# HX-Trigger fires `transmutation:toast` in the browser so the user
# sees a clear toast instead of silent failure.
def _sd_unavailable_response():
    payload = json.dumps({
        'transmutation:toast': {
            'level': 'error',
            'msg': 'sounddevice not installed · run `pip install sounddevice` in your venv',
        }
    })
    resp = jsonify({'error': 'sounddevice not installed'})
    resp.status_code = 501
    resp.headers['HX-Trigger'] = payload
    return resp


def _invalidate_stage2(s):
    """Mark Stage-2 cached audio stale.

    Called from every route that mutates FX chain composition, FX params,
    or playback ADSR. Owner-confirmed (2026-05-23): ANY change invalidates
    rather than only structural changes. Cost: occasional re-render of
    cheap chains; benefit: users never hear stale output after a tweak.
    """
    s2 = s.get('stage2')
    if s2 is None:
        return
    s2['ready'] = False
    s2['_audio_bytes'] = None
    # The cached dry side goes with the wet one. Leaving it would
    # let the next crossfade mix a fresh wet render against the PREVIOUS
    # render's input.
    s2['_dry_bytes'] = None


def _stage2_came_from_the_morph(s):
    """True when the cached Stage-2 render was built from the morph output.

    `render_stage_2` records where its
    input came from in `stage2['_root']`: 'morph', 'source' (a raw source
    A-D) or 'clip' (a loaded clip). A feedback pass inherits the root of the
    render it fed on, so a feedback chain that began at the morph is still a
    render OF that morph. A missing key reads as 'morph' — the default
    selector, and the answer that errs toward dropping a stale render rather
    than keeping one.
    """
    return (s.get('stage2') or {}).get('_root', 'morph') == 'morph'


# Heavy per-algorithm value-tier thresholds (warn, slow),
# SINGLE source of truth, shared by the `lever_badge` Jinja global
# (initial render) and the /set/param OOB live-update so the inline
# ⚠/🐌 badge can never drift between the two paths.
_HEAVY_PARAM_THRESHOLDS = {
    'NMF': {'max_iter': (1500, 3000)},
}


def lever_badge_html(code, key, value, oob=False):
    """Return the inline value-tier badge slot for a heavy per-algo param as
    Markup. Empty slot (no symbol) below the warn threshold. Heavy params get a
    stable id so /set/param can hx-swap-oob just the badge — never the input the
    user is editing. Non-heavy params render nothing. Registered as the
    `lever_badge` Jinja global (see transmutation.py)."""
    th = _HEAVY_PARAM_THRESHOLDS.get(code, {}).get(key)
    if th is None:
        return Markup('')
    warn, slow = th
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = 0.0
    inner = ''
    if v >= slow:
        inner = ('<span class="lever-badge slow" title="Heavy setting — '
                 'multi-minute renders likely on long sources.">🐌</span>')
    elif v >= warn:
        inner = ('<span class="lever-badge warn" title="Heavier setting — '
                 'more analysis detail, slower render.">⚠</span>')
    oob_attr = ' hx-swap-oob="true"' if oob else ''
    return Markup(f'<span id="badge-{code}-{key}" class="badge-slot"'
                  f'{oob_attr}>{inner}</span>')


# (blend_toggle_html rendered the IN-DOMAIN / COHERENT buttons for the
#  Advanced blend mixer. COHERENT went 2026-07-30 as measurably inert;
#  IN-DOMAIN and the helper itself went 2026-08-01 with the mixer.)


# The ⚠ render-warning dot and its `#render-warning-slot` OOB fragment were
# removed 2026-08-03 by owner ruling — see templates/_morph_output_panel.html.
# The warnings themselves are unchanged and still reach the user: `_warnings`
# feeds the generation log's per-render count, and the envelope warning is
# still computed by
# render_estimate.estimate() as `envelope_warning`.


def _alg_param_value(s, code, key):
    """Current (clamped) value of a single algorithm param, or None."""
    for alg in s['algorithms']:
        if alg['code'] == code:
            for p in alg.get('params', []):
                if p['key'] == key:
                    return p['value']
    return None


# PARTIAL folds two pairs of engine params behind one UI control each, so the
# picker shows five controls instead of seven booleans and two enums. These
# tables are the ONLY definition of what a fold means; `_expand_partial_folds`
# applies them and nothing else may.
#
# Both are TOTAL over their declared options and fall back to the default row
# on anything else, because `set_param` stores a select's value verbatim —
# there is no server-side check that it is one of `options` (see the
# `p['kind'] == 'number'` branch: every other kind is `new_v = value`). A
# preset, a stale tab, or a hand-edited JSON can therefore deliver any string.
_PARTIAL_TRAVEL_FOLD = {
    # UI value      → (partial_matched_travel, partial_unmatched)
    'off':          (False, 'fade'),
    'matched':      (True,  'fade'),     # default
    'matched+free': (True,  'migrate'),  # Unmatched migration, off by default
}
_PARTIAL_RESIDUAL_FOLD = {
    # UI value    → (partial_residual, partial_residual_mode)
    'transport':  (True,  'transport'),  # default
    'crossfade':  (True,  'crossfade'),
    'off':        (False, 'transport'),  # mode is moot when the lane is off
}


def _expand_partial_folds(flat):
    """Rewrite PARTIAL's folded UI keys into the keys the engine reads.

    `partial_travel` and `partial_residual_lane` exist only in the UI schema —
    `PartialMorph.morph` never looks them up. Without this step they would ride
    along in `alg_params` doing nothing while the engine used its own defaults,
    which is the silent-no-op failure mode that made PCA's lever inert for a
    month (see the mapping dict below).

    Mutates and returns `flat`. Absent keys are left absent rather than
    defaulted, so a caller that never had PARTIAL in the bank is unchanged and
    the engine's own defaults still apply.
    """
    travel = flat.pop('partial_travel', None)
    if travel is not None:
        matched, unmatched = _PARTIAL_TRAVEL_FOLD.get(
            str(travel).strip().lower(), _PARTIAL_TRAVEL_FOLD['matched'])
        flat['partial_matched_travel'] = matched
        flat['partial_unmatched'] = unmatched
    lane = flat.pop('partial_residual_lane', None)
    if lane is not None:
        enabled, mode = _PARTIAL_RESIDUAL_FOLD.get(
            str(lane).strip().lower(), _PARTIAL_RESIDUAL_FOLD['transport'])
        flat['partial_residual'] = enabled
        flat['partial_residual_mode'] = mode
    return flat


def _alg_params_flat(algorithms):
    """Flat dict of alg params in the format the engine expects."""
    flat = {}
    mapping = {
        # STFT gains its first param (the SIN
        # fold's POWER). STFT had no entry because it had no params; an
        # unmapped code silently discards every control (the PCA/PAR trap,
        # third occurrence — caught by inspection this time, pinned below).
        'STFT': 'stft',
        'SMS': 'sms', 'FMT': 'fmt',
        'TRN': 'trn', 'NMF': 'nmf', 'GRN': 'grn',
        'ERB': 'erb',   # ERB envelope morph
        # Same trap as PCA above. The loop
        # below `continue`s on an unmapped code, so PARTIAL could have shipped
        # visible in the picker with all five controls live and every one of
        # them silently discarded.
        'PAR': 'partial',
    }
    for alg in algorithms:
        prefix = mapping.get(alg['code'])
        if not prefix:
            continue
        for p in alg.get('params', []):
            flat[f"{prefix}_{p['key']}"] = p['value']
    return _expand_partial_folds(flat)


def _smooth_to_ballistics(smooth):
    """Map the single 0..1 Conform "Smooth" macro to the loudness follower's
    asymmetric attack/release (ms).

    Owner spec 2026-06-12: one knob, but release stays much slower than attack
    (≈6-8× at the default) so loudness matching catches quickly and relaxes
    slowly — equal attack/release pumps or flattens oddly. The 1.4 exponent
    keeps the low end punchy and lets the top end level slowly:
        smooth 0.0  → ~3 / 25 ms   (fast, follows transients)
        smooth 0.35 → ~10 / 80 ms  (UI default ≈ the old ENV-Follow feel)
        smooth 1.0  → ~45 / 350 ms (slow leveling, ignores wiggles)
    """
    sm = max(0.0, min(1.0, float(smooth)))
    shape = sm ** 1.4
    attack_ms  = 3.0 + (45.0 - 3.0) * shape
    release_ms = 25.0 + (350.0 - 25.0) * shape
    return attack_ms, release_ms




def _smooth_to_f0_params(smooth):
    sm = max(0.0, min(1.0, float(smooth)))
    return {
        'pitch_stable_ms': 80.0 + 220.0 * sm,
        'pitch_curve_smooth_ms': 70.0 + 330.0 * sm,
        'pitch_ramp_ms': 25.0 + 95.0 * sm,
        'pitch_max_slew_st_per_sec': 60.0 - 48.0 * sm,
    }

def _build_conform_params(s):
    """Translate the pair-level Conform UI state into the flat settings the
    engine hands to engine.prematch.PreMatchSettings. 2-way only (a 4-corner XY
    space has no single pair to conform); the loudness mode supersedes the
    retired ENV Follow. Absolute-time alignment (time_axis='seconds') because
    sources play 1:1 after the grid alignment changes — a normalized contour would land on
    the wrong span of a short source."""
    pp = s['preprocess']
    mode = pp.get('conform_mode', 'off')
    enabled = (mode != 'off') and (s.get('channels', 2) == 2)
    smooth = pp.get('conform_smooth', 0.35)
    attack_ms, release_ms = _smooth_to_ballistics(smooth)
    f0_params = _smooth_to_f0_params(smooth)
    pitch_f0 = 'f0' in str(mode).lower()
    return {
        'enabled': enabled,
        'mode': mode,
        'reference': pp.get('conform_reference', 'middle'),
        'strength': float(pp.get('conform_strength', 0.5)),
        'loudness_attack_ms': attack_ms,
        'loudness_release_ms': release_ms,
        # Tone release tracks the same macro so "Smooth" feels consistent across
        # lanes; tone attack keeps its fast default for dynamic-EQ transients.
        'tone_release_ms': release_ms,
        'pitch_strategy': 'f0' if pitch_f0 else 'center',
        'pitch_sensitivity': float(pp.get('conform_pitch_sensitivity', 5.0)),
        'pitch_protect_source': bool(pp.get('conform_pitch_protect', True)),
        **f0_params,
        'time_axis': 'seconds',
    }


_CONFORM_MODES = {'off', 'loudness', 'tone', 'pitch', 'pitch_f0', 'pitch_tone', 'pitch_f0_tone'}
_CONFORM_REFS = {'middle', 'first', 'second'}
_CONFORM_WARNING_PREFIXES = (
    'Conform Pre-render',
    'Pitch Match:',
    'Pitch F0:',
)


def _clear_conform_warnings(s):
    warns = s.get('stage1', {}).get('_warnings') or []
    s['stage1']['_warnings'] = [
        w for w in warns
        if not any(str(w).startswith(prefix) for prefix in _CONFORM_WARNING_PREFIXES)
    ]


def _autoset_length(s):
    """Retune the render length to the shortest active source, unless the
    user has set a length themselves.

    Owner QA 2026-07-26: the 2.0 s default is a placeholder. Loading a 30 s
    field recording and rendering 2 s of it is never what was wanted, and
    the number sits in the utility bar where nothing prompts you to change
    it.

    ACTIVE sources, not merely loaded ones: the active set is exactly what
    the morph consumes, so the default matches what a render will actually
    produce. A loaded-but-unslotted source does not drag the length down.
    A freshly loaded source is auto-enabled, so the common case (drop
    a file, get its length) still works on the first upload.

    Clamped through _norm_length like every other length write, so display
    and engine agree — material longer than _LENGTH_MAX pins there.

    2026-08-14, TRIMMED duration, not file duration (owner decision). This read
    `src['duration']` — the whole file — which was harmless while trims were only
    ever set by hand, and became actively wrong the moment auto-trim shipped:
    auto-trimming 4 s of head silence off a 10 s file still produced a 10 s
    render, so the trimmed source was short against its own render length and
    morph.py's "Source(s) shorter than render" warning fired on every load. The
    feature would have shipped generating the warning it exists to prevent.

    Called on LOAD (and on the settings toggles), never on a trim-handle drag.
    Recomputing while a handle is moving would slide the length field under a
    user who is looking at the waveform, which is the exact surprise
    `length_user_set` was introduced to prevent.

    2026-08-14, `length_default` (owner: "default shortest / default longest
    source time (longest wraps audio)"). 'shortest' is the default and is what
    this has always done. 'longest' takes the longest active source instead and
    relies on ping-pong to fill the shorter ones — `_sync_pingpong_for_length`
    is what turns their loop_mode on, and lives next to this for that reason.
    """
    if s.get('length_user_set'):
        return
    durations = [
        _trimmed_duration(src)
        for src in s.get('sources', {}).values()
        if src.get('_audio_bytes') and src.get('is_active')
    ]
    durations = [d for d in durations if d > 0.0]
    if not durations:
        return
    from engine.ui_state import _APP_SETTINGS
    pick = max if _APP_SETTINGS.get('length_default') == 'longest' else min
    # Round UP to the field's 0.1 s step. _norm_length snaps to the nearest,
    # which would round a 0.25 s source down to 0.2 and truncate 50 ms of the
    # very material this is trying to fit. Ceil, then normalize — the value is
    # already on the step so the normalizer only clamps.
    import math as _math
    s['length'] = _norm_length(_math.ceil(pick(durations) * 10.0) / 10.0,
                               s['length'])
    _sync_pingpong_for_length(s)


def _trimmed_duration(src) -> float:
    """Seconds of a source that survive its trim handles.

    One implementation, because the length default, the ping-pong sync and the
    tests all need this number and three copies of `(end - start) * duration` is
    how they would come to disagree — the duplicated-math defect this branch
    keeps re-committing.
    """
    dur = float(src.get('duration', 0.0) or 0.0)
    if dur <= 0.0:
        return 0.0
    ts = float(src.get('trim_start', 0.0) or 0.0)
    te = float(src.get('trim_end', 1.0) if src.get('trim_end') is not None else 1.0)
    return max(0.0, min(1.0, te) - max(0.0, ts)) * dur


def _sync_pingpong_for_length(s):
    """Under `length_default = longest`, switch short active sources to ping-pong.

    Owner decision 2026-08-14: choosing 'longest' IS the instruction to fill —
    "longest wraps audio" — so the shorter sources ping-pong automatically
    rather than silently running short and tripping the shorter-than-render
    warning. The per-source control still exists and still shows the truth; this
    writes it, it does not bypass it.

    Only ever turns loop_mode ON, and only on sources that are actually short.
    Turning it back OFF when a source stops being short would fight a user who
    set it deliberately, and there is no way to tell the two apart after the
    fact. `_LOOP_AUTO` records which ones this function set so the notice can
    say so.
    """
    from engine.ui_state import _APP_SETTINGS
    if _APP_SETTINGS.get('length_default') != 'longest':
        return
    target = float(s.get('length', 0.0) or 0.0)
    if target <= 0.0:
        return
    for src in s.get('sources', {}).values():
        if not (src.get('_audio_bytes') and src.get('is_active')):
            continue
        # Read the engine's own constant rather than restating its value. This
        # was a literal `* 0.98` under a comment promising it matched
        # morph.py — which held only for as long as nobody tuned either one.
        from engine.morph import SHORT_SOURCE_RATIO
        if _trimmed_duration(src) < target * SHORT_SOURCE_RATIO:
            if src.get('loop_mode', 'off') == 'off':
                src['loop_mode'] = 'pingpong'
                src['_loop_auto'] = True


def _reset_conform_cards(s):
    for src in s.get('sources', {}).values():
        src['conform_status'] = 'raw'
        src['conform_note'] = ''


def _mark_conform_changed(s):
    s['fx']['stage1_stale'] = True
    _reset_conform_cards(s)
    _clear_conform_warnings(s)


def _conform_lane_summary(report, key, requested_mode=None, cfg=None):
    """Source-card summary for both real renders and analysis-only preflight.

    In analysis mode prematch_pair deliberately does not populate *_applied, so
    infer readiness from the profiles/tracks it did measure. Real render reports
    still prefer the applied flags.
    """
    mode = str(requested_mode or '').lower()
    lanes = []
    if report.loudness_applied.get(key) or ('loudness' in mode and key in report.loudness_profiles):
        lanes.append('loudness')
    if report.tone_applied.get(key) or ('tone' in mode and key in report.tone_profiles):
        lanes.append('tone')
    pitch_requested = ('pitch' in mode) or report.pitch_applied.get(key)
    if pitch_requested and key in report.pitch_tracks:
        tr = report.pitch_tracks.get(key)
        min_v = getattr(cfg, 'min_voiced_fraction', 0.18) if cfg is not None else 0.18
        label = 'f0' if 'f0' in mode else 'pitch'
        if report.pitch_applied.get(key) or tr.voiced_fraction >= min_v:
            lanes.append(f"{label} {tr.voiced_fraction:.0%}")
    elif report.pitch_applied.get(key):
        lanes.append('pitch')
    return ' · '.join(lanes)


def _run_conform_prerender_status(s):
    """Analysis-only Conform pre-render. It updates source-card status chips;
    actual audio is recomputed non-destructively during render."""
    _reset_conform_cards(s)
    _clear_conform_warnings(s)
    pp = s['preprocess']
    if pp.get('conform_mode', 'off') == 'off' or s.get('channels', 2) != 2:
        return
    sources = _build_sources(s)
    if len(sources) < 2:
        s['stage1']['_warnings'] = list(s['stage1'].get('_warnings', [])) + [
            'Conform Pre-render: load and enable two 2-way sources first.']
        return
    try:
        from engine.prematch import PreMatchSettings, prematch_pair
        conform_params = _build_conform_params(s)
        requested_mode = conform_params.get('mode', 'off')
        analysis_params = dict(conform_params)
        analysis_params['mode'] = 'analysis'
        cfg = PreMatchSettings(**analysis_params)
        # _build_sources returns each source
        # at its OWN file rate; the engine resamples per source inside
        # morph._prep_stage1, so the render path is correct. This preflight
        # used the FIRST source's rate for both, so a 48 kHz A against a
        # 44.1 kHz B analysed B 8.8% sharp (~1.5 semitones): the pitch track,
        # voiced fraction, ERB band edges and the "pitch 82%" / "pitch
        # unreliable" chips were all wrong, silently, for any mixed-rate pair.
        # Resample here exactly as the engine does, so the status the cards
        # show is the status the render will produce.
        from scipy.signal import resample_poly
        audio = {}
        for k, (buf, sr) in sources.items():
            if int(sr) != SR_TARGET and len(buf) > 1:
                buf = resample_poly(buf, SR_TARGET, int(sr), padtype='line')
            audio[k] = np.asarray(buf, dtype=np.float64)
        pair = tuple(audio.keys())[:2]
        result = prematch_pair(audio, pair, SR_TARGET, cfg)
    except Exception as e:
        s['stage1']['_warnings'] = list(s['stage1'].get('_warnings', [])) + [
            f'Conform Pre-render failed: {type(e).__name__}: {e}']
        traceback.print_exc()
        return

    report = result.report
    warning_text = ' '.join(str(w) for w in report.warnings).lower()
    for key in pair:
        src = s['sources'].get(key.upper())
        if not src:
            continue
        note = _conform_lane_summary(report, key, requested_mode, cfg)
        if note:
            src['conform_status'] = 'prematched'
            src['conform_note'] = note
        elif key in warning_text or key.upper() in warning_text:
            src['conform_status'] = 'skipped'
            src['conform_note'] = (
                'pitch unreliable - tone only'
                if 'tone' in str(requested_mode).lower() and key in report.tone_profiles
                else 'pitch unreliable'
            )
        else:
            src['conform_status'] = 'skipped'
            src['conform_note'] = 'not enough reliable material'


def _build_morph_params(s):
    # This was:
    #     best_alg = max(s['algorithms'], key=lambda a: a['mix'])
    #     mode = best_alg['engine_key'] if best_alg['mix'] > 0 else 'stft'
    # The `else 'stft'` is the defect: dragging the selected engine's blend
    # mix to 0.00 left `morph_algorithm` alone, so the picker went on showing
    # TRN while the render was STFT and the generation log recorded TRN. The
    # resolver returns the identical answer whenever any mix > 0 — so no
    # working render changes — and names the picked engine instead of a
    # literal when they are all zero. It is the same function the picker and
    # the render log now read.
    mode = _ui_state.resolve_active_engine(s)[1]

    agc_max_db = 0
    if s['preprocess']['agc'] == '3dB':  agc_max_db = 3
    elif s['preprocess']['agc'] == '6dB': agc_max_db = 6

    return {
        'mode': mode,
        'fft_size': int(s['fft']),
        'overlap': int(s['overlap']),
        'length': float(s['length']),
        'morph_type': '2way' if s['channels'] == 2 else '4way',
        # 4-way corner pairing order (xy = AB·CD→Y, yx = AC·BD→X).
        'xy_pairing': s['engine'].get('xy_pairing', 'xy'),
        # 4-way render mode (2026-08-03): 'true4' = one simultaneous pass
        # over all four corners where the engine supports it; 'cascade' =
        # the historical 2x2-way morph of morphs.
        'xy_render_mode': s['engine'].get('xy_render_mode', 'true4'),
        # Per-pass 4-way routing (2026-07-30). 'global' = the shared
        # dispatch; anything else names the engine that renders that pass.
        'xy_alg_pass1': s['engine'].get('xy_alg_pass1', 'global'),
        'xy_alg_pass2': s['engine'].get('xy_alg_pass2', 'global'),
        'xy_alg_final': s['engine'].get('xy_alg_final', 'global'),
        'amp_amount': float(s['engine']['amp']),
        # engine.mode is one of {'pad', 'mseg'} after
        # the curve-mode removal. In 2-way mode the active mode is 'mseg'
        # and the envelope is the MSEG segments. In 4-way mode the active
        # mode is 'pad' and the morph is driven by xy_position /
        # xy_envelopes; morph_envelope is unused by _morph_4way so the
        # value here is irrelevant for 4-way renders. Either way the
        # envelope source is unconditionally mseg.segments. _build_mseg
        # consumes the {x, y, tension} list shape directly.
        'morph_envelope': s['engine'].get('mseg', {}).get('segments', []),
        'transient': {
            'enabled': bool(s['engine']['transient_aware']),
            'strength': float(s['engine']['transient_strength']),
            'protection_ms': float(s['engine']['transient_protect'])
        },
        # Onset alignment surfaced; the key is now ALWAYS
        # passed explicitly so the engine's missing-key default never decides
        # a normal app render again.
        'align_onsets': bool(s['engine'].get('onset_align', False)),
        'onset_align_amount': float(s['engine'].get('onset_align_amount', 1.0)),
        # Timing leader ('a'–'d'; 2-way reads it operand-positionally,
        # 4-way as the corner whose timing leads every pair pass).
        'onset_align_leader': str(s['engine'].get('onset_align_leader', 'a')),
        'alg_mix': {alg['engine_key']: alg['mix'] for alg in s['algorithms'] if alg['mix'] > 0},
        'alg_params': _alg_params_flat(s['algorithms']),
        # Conform supersedes the old env_follow param (2026-06-12). The loudness
        # mode is the migrated ENV Follow; tone/pitch lanes are new. Engine runs
        # this on the slot pair AFTER mod-matrix envelope extraction so the
        # modulation sources stay independent (locked: mod-envs are pre-conform).
        'conform': _build_conform_params(s),
        'agc_balance': {
            'enabled': s['preprocess']['agc'] != 'off',
            'max_db': agc_max_db,
            'attack_ms': float(s['preprocess']['agc_atk']),
            'release_ms': float(s['preprocess']['agc_rel'])
        },
        # (`spectral_blend`/IN-DOMAIN removed 2026-08-01 and `blend_phase`
        #  2026-07-30 — both were blend-mixer controls; the engine reads
        #  neither. `alg_mix` below is now single-entry by construction and
        #  is kept only as the render-log / preset display surface — the
        #  engine dispatches on `mode`.)
        # XY pad position. UI stores `pad_x` / `pad_y` under
        # state['engine']; engine reads `xy_position` dict. Map here so
        # the puck actually drives the XY axes.
        'xy_position': {
            'x': float(s['engine'].get('pad_x', 0.5)),
            'y': float(s['engine'].get('pad_y', 0.5)),
        },
        # Recorded XY automation envelopes. Engine
        # already accepts `xy_automation` (bool) + `xy_envelopes`
        # ({x: segments, y: segments}) in morph.py::_morph_4way; the
        # v0.99 UI port had lost the wiring. When automation is False
        # the engine ignores the envelopes and uses the static
        # xy_position above. Envelopes are validated through
        # `_sanitize_mseg_segments` at the POST boundary, so we can
        # forward them straight to the engine.
        'xy_automation': bool(s['engine'].get('xy_automation', False)),
        'xy_envelopes': {
            'x': list(s['engine'].get('xy_envelopes', {}).get('x', [])),
            'y': list(s['engine'].get('xy_envelopes', {}).get('y', [])),
        },
    }


def _downmix_warning_messages(stereo_notices):
    if not stereo_notices:
        return []
    if len(stereo_notices) == 1:
        k, ch = stereo_notices[0]
        return [
            f"Source {k}: {ch}-channel input downmixed to mono. "
            "Load a pre-summed mono source if you need control "
            "over the channel mix."
        ]
    keys = ", ".join(k for k, _ in stereo_notices)
    return [
        f"Sources {keys}: multi-channel input downmixed to "
        "mono. Load pre-summed mono sources if you need "
        "control over the channel mix."
    ]


def _soft_limit(out, thr=0.95, *, return_stats=False):
    """Soft-clip limiter — NOT a normalizer.

    Replaces the old global peak-normalize (`out *= 0.92/peak`), which scaled the
    WHOLE signal down whenever it crossed 0.92 — that's what made per-source gain
    boosts "not take" (the boost was real inside the morph but the output got
    globally attenuated). Instead: samples with |x| <= thr pass through UNCHANGED
    (gain preserved), and above thr a tanh knee smoothly saturates into the
    remaining headroom so |out| stays < 1.0. C1-continuous at the threshold
    (unit slope there), so no audible kink — a gentle soft clip on peaks only.

    Pass return_stats=True to also get
    a dict {samples, percent, input_peak, threshold} reporting how much limiting
    engaged. The sample MATH is unchanged; stats are pure reporting so the two
    render routes can surface a truthful "limited N" notice.

    The curve now lives in engine.morph.soft_limit —
    ONE implementation. This wrapper keeps the historical signature. It is
    applied to the STAGE-2 effects output only; process() output arrives
    already limited by the engine and must NOT be shaped again."""
    out, stats = _morph_soft_limit(out, thr)
    return (out, stats) if return_stats else out


def _recompute_active(s):
    """Recompute each source's COMPUTED `is_active` ("in the render
    set") from `enabled` + `source_slots` + channel mode. 2-way: active iff
    loaded AND occupying a morph slot. 4-way: active iff loaded (all four corners
    participate; the letter button is inert). Also clears slots whose source is
    no longer loaded."""
    channels = s.get('channels', 2)
    slots = list(s.get('source_slots') or [None, None])
    # Drop stale slot entries (source unloaded).
    slots = [k if (k and s['sources'].get(k, {}).get('_audio_bytes')) else None
             for k in slots]
    s['source_slots'] = slots
    for k in ['A', 'B', 'C', 'D']:
        src = s['sources'][k]
        loaded = bool(src.get('_audio_bytes'))
        if channels == 4:
            src['enabled'] = loaded
            src['is_active'] = loaded
        else:
            in_slot = k in slots
            src['enabled'] = loaded and in_slot
            src['is_active'] = loaded and in_slot


def _slot_enable_source(s, k):
    """Place source k into the first open 2-way morph slot. Returns a warning
    string if it can't (no audio / no open slot), else None. No-op in 4-way."""
    src = s['sources'].get(k)
    if not src or not src.get('_audio_bytes'):
        return f'Source {k}: load audio before enabling.'
    if s.get('channels', 2) == 4:
        return None
    slots = list(s.get('source_slots') or [None, None])
    if k in slots:
        return None
    if None not in slots:
        return (f'2-way morphs 2 sources. Disable one before enabling {k}.')
    slots[slots.index(None)] = k
    s['source_slots'] = slots
    return None


def _slot_disable_source(s, k):
    """Free source k's 2-way morph slot (if any)."""
    slots = list(s.get('source_slots') or [None, None])
    if k in slots:
        slots[slots.index(k)] = None
        s['source_slots'] = slots


def _drop_routes_for_source(s, k):
    """When a source is disabled, DROP any mod-matrix
    routes that use it as a source (morph + FX matrices)."""
    ku = str(k).upper()
    for store in (s.get('modmatrix'),
                  s.get('fx', {}).get('modmatrix')):
        if isinstance(store, dict) and isinstance(store.get('routes'), list):
            store['routes'] = [r for r in store['routes']
                               if str(r.get('source', '')).upper() != ku]


def _reverse_aware_trim(d, src):
    """Slice decoded mono audio `d` to the source's trim region, accounting for
    REV. The UI trim handles live in the
    *currently-displayed* waveform space; when REV is on the display is mirrored,
    so the displayed coords map to original-time as [1-te, 1-ts]. Slicing the
    raw audio with the un-mirrored coords selected the wrong region for reversed
    sources. Mirror here so the user-selected region is honoured end-to-end."""
    ts = float(src.get('trim_start', 0.0) or 0.0)
    te = float(src.get('trim_end',   1.0) or 1.0)
    if src.get('reversed'):
        ts, te = 1.0 - te, 1.0 - ts
    if ts > 0.0 or te < 1.0:
        n  = len(d)
        i0 = max(0, min(n, int(round(ts * n))))
        i1 = max(i0 + 1, min(n, int(round(te * n))))
        d = d[i0:i1]
        # 2 ms raised-cosine at each CUT edge: the
        # bare slice is a step discontinuity — a broadband click smeared
        # across the first/last analysis frames of every engine — and
        # auto-trim now writes trims on every load, so nearly every source
        # carried one. Only the edges the trim actually cut are faded; an
        # edge at the file boundary is the file's own start/end. (The
        # engine's zero-crossing snap is unreachable from this path —
        # _build_source_params emits no 'trim' key.)
        fade_n = min(int(round(0.002 * 44100)), len(d) // 4)
        if fade_n > 1:
            ramp = 0.5 - 0.5 * np.cos(
                np.pi * np.arange(fade_n) / float(fade_n))
            d = np.asarray(d, dtype=np.float64).copy()
            if i0 > 0:
                d[:fade_n] *= ramp
            if i1 < n:
                d[-fade_n:] *= ramp[::-1]
    return d


def _apply_source_edits(d, src, sr=None, length=None):
    """Decoded mono audio → reverse-aware trim + reverse + per-source gain, i.e.
    the edits the source PREVIEW auditions. Pitch/ADSR are intentionally NOT
    applied here (they are morph-render-specific, and the preview skips pitch to
    avoid preview/render drift). Single source of truth shared by the preview
    (play_source) and the FX-source-card A/B/C/D input, so they can't diverge —
    that divergence is what let the FX path feed the raw, unedited source.

    PING-PONG IS APPLIED when `sr` and `length` are both supplied. Owner
    2026-08-14: "this should be previewable in the source card (e.g play and it
    loop backs)". It sits at the end, after trim/reverse/gain, because that is
    where it sits on the render path too — the reflection is of the material
    the user actually chose, not of the raw file.

    Unlike pitch, ping-pong does NOT risk preview/render drift, because both
    sides call `SpectralMorpher.pingpong_to_length` and neither owns a copy of the
    "is this source short enough" test. Callers that have no render length to
    offer (the FX source-card input, which feeds a chain, not a render) simply
    omit the arguments and get the old behaviour exactly."""
    d = np.asarray(d, dtype=np.float64)
    d = _reverse_aware_trim(d, src)
    if src.get('reversed'):
        d = d[::-1]
    try:
        gain_db = max(-60.0, min(12.0, float(src.get('gain_db', 0.0))))
    except (TypeError, ValueError):
        gain_db = 0.0
    if gain_db <= -60.0:
        d = np.zeros_like(d)
    elif abs(gain_db) > 1e-6:
        d = d * (10.0 ** (gain_db / 20.0))
    if sr and length:
        from engine.morph import SpectralMorpher
        d = SpectralMorpher.pingpong_to_length(
            d, int(round(float(length) * float(sr))), src.get('loop_mode'))
    return d


def _processed_source_bytes(src):
    """Decode a source's raw `_audio_bytes`, apply the audition edits
    (_apply_source_edits), and re-encode to WAV bytes — so the FX-source-card
    A/B/C/D option feeds the CONFIGURED source (reverse/gain/trim), not the raw
    file. Returns None if the source has no audio."""
    raw = src.get('_audio_bytes')
    if not raw:
        return None
    try:
        d, sr = sf.read(_io.BytesIO(raw))
        if d.ndim > 1:
            d = downmix_mono(d)   # same downmix as the render ingest
        d = _apply_source_edits(d, src)
        buf = _io.BytesIO()
        sf.write(buf, d.astype(np.float32), int(sr), format='WAV', subtype='FLOAT')
        return buf.getvalue()
    except Exception:
        traceback.print_exc()
        return raw   # fall back to raw rather than dropping the input entirely


def _build_sources(s, stereo_notices=None):
    """Read each loaded source's audio bytes, downmix to mono, and slice
    by the per-source trim handles (trim_start, trim_end in 0..1).

    Only `is_active` sources are passed to the morpher. In 2-way the
    pair is emitted in SLOT ORDER (source_slots) so the engine's first-two-keys
    selection morphs slot0 → slot1; in 4-way all active corners A..D are emitted.
    Keys are the true source letter (lowercased) so mod-matrix identity holds."""
    _recompute_active(s)
    out = {}
    if s.get('channels', 2) == 4:
        order = ['A', 'B', 'C', 'D']
    else:
        order = [k for k in (s.get('source_slots') or []) if k]
    for k in order:
        src = s['sources'][k]
        if src['_audio_bytes'] and src.get('is_active'):
            try:
                d, sr = sf.read(_io.BytesIO(src['_audio_bytes']))
                if d.ndim > 1:
                    if stereo_notices is not None:
                        stereo_notices.append((k, int(d.shape[1])))
                    # Energy-preserving downmix (2026-08-18) — a plain mean
                    # comb-filters wide/anti-correlated stereo BEFORE any
                    # engine analyses it (measured -2..-6 dB, unevenly, on
                    # 4/14 library files). See engine/downmix.py.
                    d = downmix_mono(d)
                d = d.astype(np.float64)
                # Reverse-aware trim. Only trim
                # here — the morph engine applies reverse + gain in _prep_stage2,
                # so we must NOT double-apply them. The mirror makes the trim
                # region correct for reversed sources.
                d = _reverse_aware_trim(d, src)
                # Pre-morph denoise (owner request 2026-08-16). HERE, after the
                # trim and before anything else, is the whole point: every
                # engine analyses this buffer, and a noise floor is not treated
                # as noise by any of them — TRANSPORT transports it as mass,
                # PARTIAL re-noises it into its residual, NMF can learn it as a
                # basis. See engine/denoise.py for why the floor is worse after
                # a morph than before one.
                #
                # RENDER PATH ONLY, so the waveform thumbnails, the analysis
                # cards and audition playback still show and play the untouched
                # source. Deliberate for this first cut (owner: "least chance of
                # any breakage") — the cards would otherwise need to re-render
                # on a settings change, a far wider blast radius than one buffer
                # on one code path.
                #
                # `denoise` never raises and returns the input unchanged when
                # disabled, so the default-off case costs one dict lookup.
                try:
                    from engine import denoise as _dn
                    from engine import ui_state as _us
                    _dncfg = _us._APP_SETTINGS
                    if _dncfg.get('denoise_enabled'):
                        d = _dn.denoise(
                            d, int(sr),
                            method=_dncfg.get('denoise_method',
                                              _dn.DEFAULT_METHOD),
                            enabled=True)
                except Exception:
                    traceback.print_exc()
                out[k.lower()] = (d, int(sr))
            except Exception:
                traceback.print_exc()
    return out


def _build_source_params(s):
    out = {}
    for k in ['A', 'B', 'C', 'D']:
        src = s['sources'][k]
        if src['is_active']:
            out[k.lower()] = {
                'reverse': src['reversed'],
                'adsr': {
                    'attack': float(src['adsr']['atk']),
                    'decay': float(src['adsr']['dcy']),
                    'sustain': float(src['adsr']['sus']),
                    'release': float(src['adsr']['rel']),
                    'attack_tension': float(src['adsr']['a_tn']),
                    'release_tension': float(src['adsr']['r_tn'])
                },
                'pitch_cents': int(src['pitch']),
                # Per-source gain_db. Engine clamps
                # internally; we forward raw and let _apply_source_gain
                # handle the mute/unity/boost branches.
                'gain_db': float(src.get('gain_db', 0.0)),
                # 2026-08-14 — 'off' | 'pingpong'. Only consulted for a source
                # SHORTER than the render; the engine ignores it otherwise.
                # Normalised here rather than trusted: anything that is not
                # exactly 'pingpong' is 'off', so a stale preset key or a
                # mistyped value fails safe to today's behaviour instead of
                # reaching the engine as an unknown mode.
                'loop_mode': ('pingpong'
                              if src.get('loop_mode') == 'pingpong' else 'off'),
            }
    return out


def _set_if_changed(container, key, new_value, s, tol=1e-9):
    """Diff-aware setter — only marks fx.stage1_stale when the value
    actually changed. Float comparison uses an absolute tolerance to
    suppress representation noise (e.g. 1.5 vs 1.5000000001 from a
    drag-scrubbed input)."""
    old = container.get(key)
    if isinstance(old, float) and isinstance(new_value, float):
        if abs(old - new_value) < tol:
            # Within tolerance — write the new value (so the field
            # snaps to clean precision next render) but do NOT mark
            # stale, because the render output is bit-equivalent.
            container[key] = new_value
            return
    if old != new_value:
        container[key] = new_value
        s['fx']['stage1_stale'] = True


def _apply_param(s, name, value):
    """Dispatch a single name→value pair into the global state.

    Every branch marks fx.stage1_stale = True only when the new value
    differs from the cached one — see _set_if_changed."""
    # preprocess scalars
    # Live setters now clamp with _finite to the
    # SAME ranges the preset-restore path uses (smooth [0,1000], agc_atk
    # [1,2000], agc_rel [1,5000]), so a malformed/extreme/NaN live POST can't
    # store a value a loaded preset would have rejected. Bad input keeps the
    # current value.
    # Stage-2 tail (seconds, clamped [0, 10]). This only affects the
    # Stage-2 render, so it invalidates Stage 2 and deliberately does NOT mark
    # Stage 1 stale (no _set_if_changed).
    if name == 'fx_tail_seconds':
        new = _finite(value, *PARAM_BOUNDS['fx_tail_seconds'], s['fx'].get('tail_seconds', 0.0))
        if new != s['fx'].get('tail_seconds', 0.0):
            s['fx']['tail_seconds'] = new
            _invalidate_stage2(s)
        return
    # The audition crossfade. Deliberately NOT wired to
    # _invalidate_stage2 or stage1_stale: it re-mixes two buffers that are
    # already rendered, which is the entire claim the control makes about
    # itself ("audition · no re-render · bakes on export").
    if name == 'output_wet':
        s['output_wet'] = _finite(value, *PARAM_BOUNDS['output_wet'], s.get('output_wet', 1.0))
        return
    if name == 'preprocess_smooth':
        _set_if_changed(s['preprocess'], 'smooth',
                        _finite(value, *PARAM_BOUNDS['preprocess_smooth'], s['preprocess']['smooth']), s); return
    if name == 'conform_strength':
        before = dict(s['preprocess'])
        _set_if_changed(s['preprocess'], 'conform_strength',
                        _finite(value, *PARAM_BOUNDS['conform_strength'], s['preprocess']['conform_strength']), s)
        if before != s['preprocess']:
            _reset_conform_cards(s)
            _clear_conform_warnings(s)
        return
    if name == 'conform_smooth':
        before = dict(s['preprocess'])
        _set_if_changed(s['preprocess'], 'conform_smooth',
                        _finite(value, *PARAM_BOUNDS['conform_smooth'], s['preprocess']['conform_smooth']), s)
        if before != s['preprocess']:
            _reset_conform_cards(s)
            _clear_conform_warnings(s)
        return
    if name == 'conform_pitch_sensitivity':
        before = dict(s['preprocess'])
        _set_if_changed(s['preprocess'], 'conform_pitch_sensitivity',
                        _finite(value, *PARAM_BOUNDS['conform_pitch_sensitivity'], s['preprocess'].get('conform_pitch_sensitivity', 5.0)), s)
        if before != s['preprocess']:
            _reset_conform_cards(s)
            _clear_conform_warnings(s)
        return
    if name == 'agc_atk':
        _set_if_changed(s['preprocess'], 'agc_atk',
                        _finite(value, *PARAM_BOUNDS['agc_atk'], s['preprocess']['agc_atk']), s); return
    if name == 'agc_rel':
        _set_if_changed(s['preprocess'], 'agc_rel',
                        _finite(value, *PARAM_BOUNDS['agc_rel'], s['preprocess']['agc_rel']), s); return
    # engine scalars
    # Route through _finite to match
    # the preset-restore clamps. The old min()/max() let NaN through
    # (min(1.0, nan)==nan), injecting NaN into the engine config from a
    # malformed live POST; _finite rejects NaN/±inf and clamps to the same
    # ranges the preset path uses.
    if name == 'engine_amp':
        _set_if_changed(s['engine'], 'amp',
                        _finite(value, *PARAM_BOUNDS['engine_amp'], s['engine']['amp']), s); return
    if name == 'transient_strength':
        _set_if_changed(s['engine'], 'transient_strength',
                        _finite(value, *PARAM_BOUNDS['transient_strength'], s['engine']['transient_strength']), s); return
    if name == 'onset_align_amount':
        _set_if_changed(s['engine'], 'onset_align_amount',
                        _finite(value, *PARAM_BOUNDS['onset_align_amount'],
                                s['engine'].get('onset_align_amount', 1.0)), s); return
    # ('engine_bias' and 'alpha_response' had branches here; both were
    # deleted 2026-08-09 with their sliders. An unknown `name` already falls
    # through to the no-op at the end of this function, so a stale POST from
    # a cached page is inert rather than an error.)
    if name == 'transient_protect':
        _set_if_changed(s['engine'], 'transient_protect',
                        _finite(value, *PARAM_BOUNDS['transient_protect'], s['engine']['transient_protect']), s); return
    # `in_domain` (spectral vs audio
    # blending) and `alg_<CODE>_mix` (per-engine blend weight) were both
    # controls on the Advanced blend mixer. With one engine rendering there
    # is nothing to blend and nothing to weight, so both posts are now
    # accepted and ignored rather than writing state no render reads.
    # `set_algorithm` is the only writer of an engine's mix.
    if name == 'in_domain' or (name.startswith('alg_')
                               and name.endswith('_mix')):
        return
    # algorithm param: alg_<CODE>_<key>
    if name.startswith('alg_') and not name.endswith('_mix'):
        parts = name.split('_')
        if len(parts) >= 3:
            code = parts[1]
            key = '_'.join(parts[2:])
            for alg in s['algorithms']:
                if alg['code'] == code:
                    for p in alg.get('params', []):
                        if p['key'] == key:
                            if p['kind'] == 'number':
                                new_v = _clamp_alg_param(s, code, p, float(value))
                            else:
                                new_v = value
                            _set_if_changed(p, 'value', new_v, s)
                            return


# ─── Route handlers ──────────────────────────────────────────────────────────

def morph_view():
    return render_template('morph.html', **build_context('morph'))


def effects_view():
    active = request.args.get('active', 'compressor')
    get_state()['fx']['active'] = active
    return render_template('effects.html', **build_context('effects'))


def guide_view():
    """GET /guide — the user guide, rendered from docs/USER_GUIDE.md.

    Owner 2026-08-11: "have we baked that into a browsable link in the ui..? -
    we should". We had not: the guide shipped as a .docx and a .pdf under
    docs/ and nothing in the app pointed at either.

    Reads the SAME markdown tools/md2docx_guide.py generates the .docx from,
    so the page and the document are one source with two renderers rather than
    two copies that drift. It takes no state and mutates none — deliberately,
    so opening it can never disturb a studio tab mid-session.
    """
    body, toc = _guide.guide_html()
    return render_template('guide.html', body=body, toc=toc,
                           state=get_state())


def fx_card():
    """GET /fx/card?active=<slot>. The whole of Effects
    lives inline in workspace col 4; clicking a chain row selects its
    pane WITHOUT navigating. Sets fx.active and returns the #fx-inline
    fragment (chain + inline pane editor + collapsing FX tiers) for an
    hx-swap outerHTML into the card. Additive route; no existing handler
    or engine code touched."""
    active = request.args.get('active')
    if active:
        get_state()['fx']['active'] = active
    return render_template('_fx_inline.html', **build_context('morph'))


def wizard_view():
    """GET /wizard. Drives the real engine through the
    existing setters; the only wizard-owned state is the step/mode cursor."""
    import batch_runner as _br
    s = get_state()
    _wiz, batch = _wiz_batch(s)
    batch['destination'] = str(_br.output_root())
    # Step 4's 2 s poll used to run forever on
    # every step-4 view, including tabs where no batch had ever been started.
    # Published here because this is the SINGLE funnel for rendering the wizard:
    # _resp() redirects and HTMX re-GETs /wizard, so START and ABORT both come
    # back through this line and the flag is never stale by more than one
    # request. A terminal fragment still receives one `load` tick, which is what
    # paints the final row.
    batch['progress_running'] = bool(
        _br.progress(tab_id=_ui_state._resolve_tab_id()).get('running'))
    return render_template('wizard.html', **build_context('wizard'))


def wizard_step():
    """POST /wizard/step — move the wizard cursor (fields: step, mode).
    Server-side because boosted posts re-render the whole page. Junk is
    clamped, never 400s — the wizard must not be able to strand itself."""
    s = get_state()
    wiz = s.setdefault('wizard', {'step': 1, 'mode': 'single'})
    try:
        step = int(request.form.get('step', wiz['step']))
    except (TypeError, ValueError):
        step = wiz['step']
    if request.form.get('mode') in ('single', 'batch'):
        new_mode = request.form.get('mode')
        # The rail's mode buttons post `mode`
        # with NO `step`, so the cursor was kept and merely clamped to the new
        # maximum: single step 5 → BATCH landed on batch step 4, the render
        # queue, with no files loaded. Switching mode now starts that mode.
        # Only when the caller supplied no step of its own: a form that posts
        # both (the nav, and any caller restoring a position) still wins, and
        # an explicit step is never silently overridden.
        if new_mode != wiz.get('mode') and 'step' not in request.form:
            step = 1
        wiz['mode'] = new_mode
    # batch mode has 4 stages (Load → Matches → Curves → Render Queue)
    _max = 4 if wiz.get('mode') == 'batch' else 5
    wiz['step'] = min(_max, max(1, step))

    # The single-source flow is a 2-way
    # flow end to end: step 1 loads only A and B, step 3 embeds the MSEG
    # curve editor, and the five curve presets write engine.mseg.segments.
    # Nothing forced `channels`, so entering the wizard from a 4-way studio
    # session silently broke the whole thing: _engine_canvas gates the curve
    # editor on channels == 2 (so step 3 showed the XY pad under copy telling
    # the user to drag nodes), _morph_4way never reads engine.mseg.segments
    # (so step 3's work was discarded), and step 4 rendered the partial-corner
    # branch — a bilinear STFT crossfade with algorithm selection bypassed, so
    # step 2's engine was discarded too. Mirrors the same derivation
    # set_globals does on a channel change.
    if wiz.get('mode') == 'single' and s.get('channels') != 2:
        s['channels'] = 2
        s['engine']['mode'] = 'mseg'
        s['fx']['stage1_stale'] = True
    return _resp('wizard')


# ── Batch mode (owner v1 spec 2026-07-10) ──────────────
# Multi-select upload (2–10, even) → source_analysis auto-pairs + recommends
# the algorithm per pair → user picks morph curves → batch_runner renders
# pairs × curves on a worker thread. Upload bytes live under the private
# top-level key '_batch_raw' (never enters template context).

def _wiz_batch(s):
    wiz = s.setdefault('wizard', {'step': 1, 'mode': 'batch'})
    batch = wiz.setdefault('batch', {})
    # Seed the batch's own render length here — this is the one funnel every
    # batch route and the wizard GET all pass through, so the key always exists
    # by the time a template reads it. That matters: a Jinja-side
    # `_batch.length|default(state.length)` would be the SAME fallback written
    # twice, which is the duplicated-default defect this repo keeps re-learning
    # (see engine.config's DEFAULT_FFT note). One seed, one place.
    batch.setdefault('length', float(s.get('length', _LENGTH_DEFAULT)))
    return wiz, batch


# Batch OWNS its render
# length; it no longer posts to the studio's /set/globals.
#
# What it used to do, measured with two real sources loaded and active — typing
# 8.0 into the step-3 LENGTH box:
#
#   studio BEFORE: length=24.8  stage1_stale=False  length_user_set=False
#                  A trim=(0.0, 1.0)      B trim=(0.0, 1.0)
#   studio AFTER : length=8.0   stage1_stale=True   length_user_set=True
#                  A trim=(0.0, 0.3227)   B trim=(0.0, 0.2166)   BOTH REWRITTEN
#
# Three mutations from one batch-only decision: the per-source trim windows were
# auto-rewritten to match the new length (the code calls trim_start the user's
# "musical phrase choice"), the studio's rendered stage 1 was invalidated, and
# `length_user_set` was latched permanently. All under step-4 copy that says
# "your session, sources and settings are untouched while it renders" — a claim
# that was true of the RENDER, which is genuinely isolated, and false of the
# SETUP.
#
# Option B (keep it shared, fix the copy) was rejected by the owner: it leaves
# the trim destruction in place, merely documented. Option C (shared value,
# guarded write) was rejected here: a "which caller am I" branch inside a
# much-used studio route to serve one caller is the shape that rots.
# Seeded from the studio's length on first use (see _wiz_batch) rather than
# defaulted to a constant, so the first visit to step 3 shows the number the
# user already had in front of them. After that the two are independent in both
# directions.
def batch_set_length():
    """POST /wizard/batch/length — writes ONLY the batch's length.

    Deliberately not `set_globals`. It shares `_norm_length` so batch and studio
    clamp and snap identically (one normalizer), and
    touches nothing else: no trims, no stage1_stale, no length_user_set.
    """
    s = get_state()
    _wiz, batch = _wiz_batch(s)
    batch['length'] = _norm_length(request.form.get('length'),
                                   batch['length'])
    return _resp('wizard')


def batch_load():
    """POST /wizard/batch/load — the multi-select picker (field `files`,
    multiple). Owner v1: 2–10 files, MUST be an even count."""
    import batch_runner as _br
    s = get_state()
    wiz, batch = _wiz_batch(s)
    files = [f for f in request.files.getlist('files') if f and f.filename]

    # Fail CLOSED. Error branches used to set
    # only batch['error'], leaving the PREVIOUSLY committed files/pairs/raw
    # bytes intact and START runnable: a user who replaced their set with a
    # bad selection could then unknowingly render the old files. Any failed
    # (re)load now invalidates the committed batch; the new set is published
    # only after every file decodes.
    def _fail_closed(msg):
        batch.update(files=[], pairs=[], error=msg)
        s['_batch_raw'] = []
        return _resp('wizard')

    if not (2 <= len(files) <= _br.MAX_FILES):
        return _fail_closed(f'select 2–{_br.MAX_FILES} audio files '
                            f'({len(files)} chosen)')
    if len(files) % 2:
        return _fail_closed(f'{len(files)} files can\'t pair off — '
                            'choose an even number')
    metas, raws = [], []
    for f in files:
        raw = f.read()
        try:
            buf, sr = _br.decode(raw)
        except Exception:
            return _fail_closed(f'could not decode “{f.filename}”')
        metas.append({'name': f.filename,
                      'duration': round(len(buf) / sr, 2), 'sr': sr})
        raws.append(raw)
    batch.update(files=metas, pairs=[], error='')
    batch.setdefault('envs', ['ramp_up'])
    s['_batch_raw'] = raws
    wiz['mode'] = 'batch'
    return _resp('wizard')


def _batch_decoded(s):
    import batch_runner as _br
    batch = s.get('wizard', {}).get('batch') or {}
    raws = s.get('_batch_raw') or []
    out = []
    for meta, raw in zip(batch.get('files') or [], raws):
        buf, sr = _br.decode(raw)
        out.append({'name': meta['name'], 'buf': buf, 'sr': sr})
    return out


def batch_match():
    """POST /wizard/batch/match — auto-pair + per-pair algorithm
    recommendation (read-only source_analysis). Deterministic for a
    given file set; re-match after exclusions just recomputes."""
    s = get_state()
    _wiz, batch = _wiz_batch(s)
    import batch_runner as _br
    decoded = _batch_decoded(s)
    if len(decoded) < 2:
        batch['error'] = 'load your files first (step 1)'
        return _resp('wizard')
    try:
        batch['pairs'] = _br.match_pairs(decoded, batch['length'])
        batch['error'] = ''
    except Exception as exc:                                   # noqa: BLE001
        traceback.print_exc()
        batch['error'] = f'analysis failed: {type(exc).__name__}'
    return _resp('wizard')


def batch_pair_toggle(i):
    """POST /wizard/batch/pair/<i>/toggle — exclude/include a pair."""
    s = get_state()
    _wiz, batch = _wiz_batch(s)
    pairs = batch.get('pairs') or []
    if 0 <= i < len(pairs):
        pairs[i]['excluded'] = not pairs[i].get('excluded')
    return _resp('wizard')


def batch_passes():
    """POST /wizard/batch/passes — the morph curves the user picked
    (checkboxes `envs`, or a CSV string for API callers)."""
    import batch_runner as _br
    s = get_state()
    _wiz, batch = _wiz_batch(s)
    envs = request.form.getlist('envs')
    if len(envs) == 1 and ',' in envs[0]:
        envs = [e.strip() for e in envs[0].split(',')]
    envs = [e for e in envs if e in _br.ENVELOPES]
    batch['envs'] = envs
    batch['error'] = '' if envs else 'pick at least one curve'
    return _resp('wizard')


def batch_start():
    """POST /wizard/batch/start — build the job list (copies of the
    upload buffers — a running batch never reads session state) and hand
    it to the batch_runner worker thread."""
    import batch_runner as _br
    s = get_state()
    _wiz, batch = _wiz_batch(s)
    decoded = _batch_decoded(s)
    pairs = batch.get('pairs') or []
    envs = [e for e in (batch.get('envs') or []) if e in _br.ENVELOPES]
    live = [p for p in pairs if not p.get('excluded')]
    if not (decoded and live and envs):
        batch['error'] = 'load files, match pairs and pick curves first'
        return _resp('wizard')
    jobs = _br.build_jobs(decoded, pairs, envs, batch['length'])
    # Batch jobs are keyed by tab (same
    # isolation model as ui_state / render_cancel), so all three batch
    # routes pass the bound tab id explicitly (batch_runner deliberately
    # imports no flask).
    root = _br.output_root()
    batch['destination'] = str(root)
    ok, msg = _br.start(jobs, base_dir=root,
                        tab_id=_ui_state._resolve_tab_id())
    batch['error'] = '' if ok else msg
    # `batch['started']` used to be written here
    # and read NOWHERE in engine/ or templates/. It was the natural gate for the
    # always-live ABORT button, but that is now gated on bp.running,
    # which is the authoritative fact rather than a shadow copy of it. Removed
    # rather than wired up: two sources of truth for "is a batch running" is how
    # the first one goes stale.
    if ok:
        batch['out_dir'] = msg
    return _resp('wizard')


def batch_abort():
    """POST /wizard/batch/abort — stops THIS tab's batch after the
    in-flight job (cannot touch another tab's run)."""
    import batch_runner as _br
    _br.abort(tab_id=_ui_state._resolve_tab_id())
    return _resp('wizard')


def batch_progress():
    """GET /api/batch/progress — {running, done, total, current, …} for
    THIS tab's batch. HTMX callers (the queue panel's 2 s poll) get the
    HTML fragment."""
    import batch_runner as _br
    snap = _br.progress(tab_id=_ui_state._resolve_tab_id())
    if request.headers.get('HX-Request'):
        return render_template('_batch_progress.html', bp=snap)
    return jsonify(snap)


def batch_bundle():
    """GET /wizard/batch/download — stream this tab's finished batch as ZIP.

    The client never supplies a path. We use the runner's per-tab record, reject
    live workers, resolve the output beneath the root captured at start, ignore
    symlinks, and stream flat files through a spooled temporary file.
    """
    import os as _os
    import shutil as _shutil
    import tempfile as _tempfile
    import zipfile as _zipfile
    from pathlib import Path as _Path
    import batch_runner as _br

    snap = _br.progress(tab_id=_ui_state._resolve_tab_id())
    if snap.get('running'):
        return ('Batch is still running', 409)
    if not snap.get('out_dir') or not snap.get('root_dir'):
        return ('No completed batch', 404)
    try:
        root = _Path(snap['root_dir']).resolve(strict=True)
        out_dir = _Path(snap['out_dir']).resolve(strict=True)
        out_dir.relative_to(root)
        if not out_dir.is_dir() or not out_dir.name.startswith('batch_'):
            raise ValueError('not a batch directory')
    except (OSError, ValueError):
        return ('Batch output is no longer available', 404)

    files = sorted((p for p in out_dir.iterdir()
                    if p.is_file() and not p.is_symlink()),
                   key=lambda p: p.name)
    if not files:
        return ('Batch output is empty', 404)

    spool = _tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024,
                                           mode='w+b')
    try:
        with _zipfile.ZipFile(spool, 'w', _zipfile.ZIP_DEFLATED,
                              allowZip64=True) as bundle:
            for path in files:
                flags = _os.O_RDONLY | getattr(_os, 'O_NOFOLLOW', 0)
                fd = _os.open(path, flags)
                with _os.fdopen(fd, 'rb') as source, \
                        bundle.open(path.name, 'w', force_zip64=True) as target:
                    _shutil.copyfileobj(source, target, length=1024 * 1024)
        spool.seek(0)

        def stream_bundle():
            try:
                while True:
                    chunk = spool.read(1024 * 1024)
                    if not chunk:
                        break
                    yield chunk
            finally:
                spool.close()

        response = Response(stream_bundle(), mimetype='application/zip',
                            direct_passthrough=True)
        response.headers.set('Content-Disposition', 'attachment',
                             filename=f'{out_dir.name}.zip')
        # Generator exhaustion/disconnect closes the spool; this also covers a
        # response explicitly closed before the generator is first advanced.
        response.call_on_close(spool.close)
        return response
    except Exception:
        spool.close()
        raise


# Treatment recipes. Each entry: enabled slots in
# CHAIN ORDER with param overrides on top of the slot defaults; every
# other slot is bypassed. One atomic route (not a client-side chain of
# /fx/* posts) so a mid-sequence failure can't leave a half-built chain.
# NOTE 'motion': the design says "dotted-1/8th" but the app has no tempo —
# 330 ms is that feel at ~80 BPM; the studio delay pane has the exact ms.
_WIZ_FX_PRESETS = {
    'dry':    [],
    'space':  [('reverb',      {'room_size': 0.60, 'mix': 0.30})],
    'warm':   [('saturation',  {'mode': 'tape', 'drive': 0.35, 'mix': 0.60}),
               ('compressor',  {'thr': -18.0, 'ratio': 2.0})],
    'motion': [('tapedelay',   {'time_ms': 330.0, 'feedback': 0.35, 'mix': 0.25})],
    'deep':   [('subharmonic', {'amount': 0.40}),
               ('reverb',      {'room_size': 0.35, 'damping': 0.70, 'mix': 0.22})],
}


_WIZ_FX_SUMMARIES = {
    # Was "vintage"; there is no vintage modelling in the
    # DSP (feed-forward, soft knee, optional auto make-up). Name the mechanism.
    'compressor':  lambda p: f"soft knee · {p['thr']:.0f} dB · {p['ratio']:.0f}:1 · auto-gain",
    'filter':      lambda p: f"{p.get('mode', 'lpf')} · {p.get('cutoff', 1000):.0f} Hz",
    'saturation':  lambda p: f"{p['mode']} · {p['drive']:.2f} drive",
    'reverb':      lambda p: f"room {p['room_size']:.2f} · mix {p['mix']:.2f}",
    'tapedelay':   lambda p: f"{p['time_ms']:.0f} ms · fb {p['feedback']:.2f} · mix {p['mix']:.2f}",
    'subharmonic': lambda p: f"{p['mode']} · amt {p['amount']:.2f}",
}


def _wiz_fx_summary(item):
    fmt = _WIZ_FX_SUMMARIES.get(item['slot_id'])
    return fmt(item['params']) if fmt else item['summary']


def wizard_fx_preset():
    """POST /wizard/fx_preset — apply a treatment recipe atomically.
    body: name = dry | space | warm | motion | deep. Rebuilds the chain
    from the slot defaults (recipes are absolute looks, not deltas):
    recipe slots enabled + reordered to the recipe's sequence, everything
    else bypassed."""
    name = (request.form.get('name') or '').strip().lower()
    recipe = _WIZ_FX_PRESETS.get(name)
    if recipe is None:
        return ('', 400)
    s = get_state()
    order_map = {slot: i for i, (slot, _p) in enumerate(recipe)}
    overrides = dict(recipe)
    enabled, rest = [], []
    for item in _default_fx_chain():
        sid = item['slot_id']
        if sid in order_map:
            item['bypassed'] = False
            # REGRESSION from ad04621, which
            # made _default_fx_chain seed every slot hidden=True so the studio
            # chain opens empty. This branch cleared `bypassed` only, and the
            # Stage-2 filter requires BOTH flags clear, so every wizard
            # treatment (Space / Warm / Motion / Deep) rendered with no
            # effects at all — while enabled_count and the summary string
            # reported them as active.
            item['hidden'] = False
            item['params'].update(overrides[sid])
            item['summary'] = _wiz_fx_summary(item)
            enabled.append(item)
        else:
            item['bypassed'] = True
            item['hidden'] = True      # invisible AND silent, per remove_fx
            rest.append(item)
    enabled.sort(key=lambda it: order_map[it['slot_id']])
    chain = enabled + rest
    for i, item in enumerate(chain):
        item['order'] = i
    fx = s['fx']
    wizard = s.setdefault('wizard', {})
    changed = (fx.get('chain') != chain
               or fx.get('enabled_count') != len(enabled)
               or fx.get('active') != (enabled[0]['slot_id'] if enabled else 'compressor')
               or wizard.get('fx_preset') != name)
    if changed:
        _push_undo(s, 'fx_recipe', 'FX recipe', {
            'chain': copy.deepcopy(fx['chain']),
            'enabled_count': fx.get('enabled_count'),
            'active': fx.get('active'),
            'stage1_stale': fx.get('stage1_stale', False),
            'wizard_had_preset': 'fx_preset' in wizard,
            'wizard_fx_preset': wizard.get('fx_preset'),
        })
        # The studio's chain and parameter routes all
        # invalidate Stage 2; this one never did, so picking Dry after
        # rendering Space lit the Dry card while Play and WAV still gave
        # Space. Inside `if changed`: re-clicking the selected card is not a
        # change and must not cost the user their render.
        _invalidate_stage2(s)
    fx['chain'] = chain
    fx['enabled_count'] = len(enabled)
    fx['active'] = enabled[0]['slot_id'] if enabled else 'compressor'
    wizard['fx_preset'] = name
    return _resp('wizard')


def shutdown():
    """POST /shutdown.

    Stops the local Flask server so the user can quit the desktop app
    (Mac .app / Windows .exe) without resorting to Activity Monitor /
    Task Manager. Returns a small goodbye page first, then exits the
    process on a short delay so the response flushes to the browser.

    Why os._exit rather than werkzeug's shutdown hook:
    werkzeug.server.shutdown was removed in Werkzeug 2.1+, so the old
    `request.environ['werkzeug.server.shutdown']()` pattern raises. For
    a single-user local app the bluntest reliable stop is os._exit(0)
    on a daemon timer — it tears down the process (and the daemon
    browser-open thread) cleanly enough for a desktop quit. We first
    try to stop any in-flight audio playback so the user isn't left
    with a dangling sounddevice stream after the window closes.
    """
    import os as _os
    import threading as _threading

    # Best-effort: stop audio so playback doesn't outlive the window.
    try:
        import sounddevice as _sd
        _sd.stop()
    except Exception:
        pass

    def _die():
        # Small delay so the goodbye response reaches the browser
        # before the socket dies. os._exit skips atexit/cleanup (none
        # of ours are load-bearing) and is immune to Flask's threaded
        # request handling holding the interpreter open.
        import time as _t
        _t.sleep(0.4)
        _os._exit(0)

    _threading.Thread(target=_die, daemon=True).start()
    # Goodbye page matches the app-wide theme (the server is still alive
    # while this renders; no client-side theme storage exists).
    from engine.ui_state import _APP_SETTINGS
    return render_template('shutdown.html',
                           theme=_APP_SETTINGS.get('theme', 'light')), 200


def _resp(url_name=None, **url_kwargs):
    """Pick the right response for a setter route.

    Three caller modes:
      1. hx-boost form submit (HX-Boosted=true)  — return redirect; HTMX
         GETs the new URL and swaps <body>, so toggle buttons / selects
         reflect their new is-active state.
      2. Explicit silent HTMX call (HX-Request without HX-Boosted, e.g.
         a slider drag posting via hx-post hx-swap=none, or a direct
         fetch() with HX-Request header) — return 204, no DOM change.
      3. Legacy form post (no HTMX) — return redirect; full page reload.
    """
    is_htmx     = bool(request.headers.get('HX-Request'))
    is_boosted  = bool(request.headers.get('HX-Boosted'))
    if is_htmx and not is_boosted:
        return ('', 204)
    target = request.referrer
    if not target and url_name:
        target = url_for(url_name, **url_kwargs)
    return redirect(target or url_for('morph'))


def _safe_int(form_val, default):
    """Coerce a form-posted string to int; fall back to default on garbage.
    Tolerates trailing units (e.g. '4×', '16384 ', '4x') by stripping
    non-digit suffixes."""
    if form_val is None:
        return default
    try:
        return int(form_val)
    except (ValueError, TypeError):
        try:
            digits = ''.join(c for c in str(form_val) if c.isdigit() or c == '-')
            return int(digits) if digits not in ('', '-') else default
        except (ValueError, TypeError):
            return default


def _safe_float(form_val, default):
    if form_val is None:
        return default
    try:
        return float(form_val)
    except (ValueError, TypeError):
        return default


def _norm_length(val, default):
    """THE length normalizer — clamp to the legal range AND snap to the
    field's 0.1 s display step. Finer values
    (0.35) made every display show one thing ('0.3') while the engine
    sized off another (int(0.35*44100)=15434). Both write paths — the
    /set/globals form AND preset restore — must round-trip through this
    one function so display == engine everywhere."""
    return round(_finite(val, _LENGTH_MIN, _LENGTH_MAX, default), 1)


def _finite(val, min_v, max_v, default):
    """Coerce to a finite float clamped to [min_v, max_v].
    Reject NaN / ±inf / non-numeric — return default in those cases.
    Used to sanitize untrusted preset values before they reach the
    morph engine."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float('inf'), float('-inf')):
        return default
    return max(min_v, min(max_v, f))


def _finite_int(val, min_v, max_v, default):
    """Integer variant of _finite. Coerce via float first to absorb
    JSON values that arrive as numeric strings."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float('inf'), float('-inf')):
        return default
    return int(max(min_v, min(max_v, f)))


# `_QUALITY_PRESETS` is DELETED. It mapped four names
# onto (fft, overlap) pairs, which the panel now puts on screen as the two values
# they always were, one card away from the estimate they drive. The mapping
# only ever added a way for the label and the numbers to disagree: a manual
# FFT edit flipped it to CUSTOM, so the control spent most of its life
# describing its own irrelevance.
#
# ⚠ It looked load-bearing in exactly one place and was not: NMF's internal
# FFT gate keys off the FFT VALUE (N), never the preset name — see
# algorithms/nmf.py and render_estimate.effective_fft(). MAX's own comment
# said "the tier that lifts NMF's internal FFT to 8192", which was true of
# the FFT it set, not of the tier.


# Central render-param bounds. Pre-fix, set_globals
# used unbounded _safe_int/_safe_float for fft/overlap/length while
# _apply_preset_to_state clamped them to specific ranges. A hostile UI
# POST could push fft=999999999 / length=1e9 etc. into state and trigger
# a render attempt with pathological allocation. These constants are
# the single source of truth — both the live UI form path and the
# preset-restore path use them, so the two surfaces stay in sync.
# ⚠ The DEFAULTS are engine.config's, not literals. Found 2026-08-08 in the
# post-session stale-comment sweep: these read 16384 and 4 — the grid retired on
# 2026-08-06 — while DEFAULT_FFT/DEFAULT_OVERLAP were 4096/8. A FOURTH
# disagreeing default, after the three the 4096/8 commit fixed and the one in
# morph.py.
#
# Latent, but reachable: _apply_preset_to_state passes these to _finite_int as
# the fallback for a malformed preset value, so importing a preset with a junk
# fft would have silently landed the user on the OLD default rather than the
# current one. The MIN/MAX bounds are this module's own business and stay here.
#
# The guard test (test_layout_stability.test_no_module_restates_the_old_default)
# did not catch it because it looks for `get('fft', N)` call-site fallbacks, and
# this is a bare module constant — a different shape of the same defect. Pinned
# separately below rather than by widening that regex into something unreadable.
_FFT_MIN, _FFT_MAX, _FFT_DEFAULT             = 256, 131072, DEFAULT_FFT
_OVERLAP_MIN, _OVERLAP_MAX, _OVERLAP_DEFAULT = 1, 32, DEFAULT_OVERLAP
_LENGTH_MIN, _LENGTH_MAX, _LENGTH_DEFAULT    = 0.05, 60.0, 2.0
_CHANNELS_MIN, _CHANNELS_MAX                 = 2, 4

# Preset import bounds. Pre-fix, preset_action's
# import branch did `json.loads(f.read())` with no size or count cap,
# then saved every dict that walked in. The 512 MiB MAX_CONTENT_LENGTH
# stops a 1 GB payload at the Flask wall, but presets are JSON config —
# never large in practice. Anything bigger than this is either a
# misclick uploading the wrong file or a hostile fuzz attempt.
_MAX_PRESET_FILE_BYTES   = 1 * 1024 * 1024   # 1 MiB per uploaded file
_MAX_PRESETS_PER_IMPORT  = 100               # presets unpacked per import

# Per-source upload cap. Was an inline constant
# inside source_action; lifted to module scope so the test suite and
# any future caller can reference the same ceiling.
_MAX_SOURCE_UPLOAD_BYTES = 500 * 1024 * 1024   # 500 MiB


def set_globals():
    s = get_state()
    prev_fft     = s['fft']
    prev_overlap = s['overlap']
    prev_length  = s['length']
    # Clamp through the central bounds so the live UI form path
    # matches _apply_preset_to_state's preset-restore path. _finite_int /
    # _finite reject NaN/inf and clamp to the documented range; previous
    # _safe_int / _safe_float happily accepted any integer/float.
    s['fft']     = _finite_int(request.form.get('fft'),
                               _FFT_MIN, _FFT_MAX, s['fft'])
    s['overlap'] = _finite_int(request.form.get('overlap'),
                               _OVERLAP_MIN, _OVERLAP_MAX, s['overlap'])
    s['length']  = _norm_length(request.form.get('length'), s['length'])
    # Owner QA 2026-07-26 — latch the "user chose this" flag that stops
    # _autoset_length retuning the length under them. Keyed on the value
    # CHANGING, not on the field being present: the utility bar is one form,
    # so every button in it posts `length` on every press, and presence alone
    # would latch on the first click of anything at all.
    if abs(s['length'] - prev_length) > 1e-6:
        s['length_user_set'] = True
    if (s['fft'] != prev_fft or s['overlap'] != prev_overlap
            or abs(s['length'] - prev_length) > 1e-6):
        s['fx']['stage1_stale'] = True

    # Auto-trim active sources to match new render length so
    # the bars visually represent the slice that will actually feed
    # the morph engine. Preserves trim_start (musical phrase choice)
    # and pushes trim_end such that the trimmed duration equals the
    # new render length. If render length >= source duration the
    # trim_end clamps to 1.0 (use the whole file). Min slice width of
    # 0.01 prevents zero-length renders.
    if abs(s['length'] - prev_length) > 1e-6:
        for k in ('A', 'B', 'C', 'D'):
            src = s['sources'].get(k)
            if not src or not src.get('is_active'):
                continue
            dur = float(src.get('duration', 0.0) or 0.0)
            if dur <= 0.0:
                continue
            ts = float(src.get('trim_start', 0.0) or 0.0)
            target_end = ts + (s['length'] / dur)
            src['trim_end'] = max(ts + 0.01, min(1.0, target_end))

    # When Quality changes, the preset wins — apply its FFT + overlap even

    # Channel count parity. Pre-fix
    # the live form used unbounded _safe_int, so POST channels=999
    # landed verbatim in state['channels'] and only got normalized at
    # preset-save → restore time. The branches below then evaluated
    # `new_channels == 2` vs implicit 4-way for any non-2 value,
    # silently treating arbitrary integers as "4-way" for routing
    # decisions. Clamp through the same `_finite_int` + 2-or-4
    # normalization that _apply_preset_to_state uses, so the two
    # surfaces stay in sync by construction.
    _raw_ch = _finite_int(request.form.get('channels'),
                          _CHANNELS_MIN, _CHANNELS_MAX, s['channels'])
    new_channels = 4 if _raw_ch >= 4 else 2
    if new_channels != s['channels']:
        s['channels'] = new_channels
        s['fx']['stage1_stale'] = True
        # Auto-flip engine.mode to whichever mode is
        # valid for the new channel count. 2-way only exposes the MSEG
        # editor; 4-way only exposes the XY pad. Keeping the old mode
        # would leave the user staring at a hidden panel after the
        # channel toggle. set_engine_mode is still callable for explicit
        # transitions, but the channel switch is the dominant trigger.
        s['engine']['mode'] = 'mseg' if new_channels == 2 else 'pad'
        if new_channels == 2:
            # Entering 2-way: seed the two morph slots from loaded
            # sources (prefer A,B then C,D). Any beyond the first two load but
            # stay disabled until the user swaps them in.
            #
            # 2026-06-07 fix — PRESERVE a still-valid prior 2-way pair across a
            # 4↔2 round-trip. Previously this unconditionally reseeded to the
            # first two loaded sources, silently clobbering a [C,D] selection
            # every time the user dipped into 4-way and back (the "switching
            # back/forth from 4-way" symptom). 4-way keeps source_slots intact,
            # so the pre-4-way pick is still here to honour. Falls back to the
            # old A,B-first seed when there's no valid prior pair.
            loaded = [k for k in ['A', 'B', 'C', 'D']
                      if s['sources'][k].get('_audio_bytes')]
            prior  = [k for k in (s.get('source_slots') or [])
                      if k and k in loaded]
            if len(prior) == 2:
                s['source_slots'] = prior
            else:
                seed = prior + [k for k in loaded if k not in prior]
                s['source_slots'] = (seed[:2] + [None, None])[:2]
        _recompute_active(s)
        # A 2 <-> 4 switch changes WHICH sources are active, so the shortest
        # active duration can change with it.
        _autoset_length(s)
        # Prune mod-routes that reference now-invalid sources/targets and
        # surface a warning so the user knows their preset was edited.
        # 'LFO' is a synthetic source valid in both
        # channel modes (it doesn't depend on a loaded audio source),
        # so it survives a channel-count change. #3 — 'ENV' (independent
        # envelope) is likewise synthetic and channel-independent.
        # 'SRC' (effects source card envelope) is synthetic/always-available
        # like LFO/ENV and only used in the FX matrix.
        # The 2-way valid-source set is the ACTIVE SLOT
        # PAIR (∪ synthetic), not literal {A,B}. The 2026-06-07 "preserve [C,D]
        # across 4↔2" fix means the pair can be C/D; the old literal {A,B} set
        # silently deleted those very routes on the round-trip. source_slots is
        # already reseeded above and _recompute_active has run, so it reflects
        # the post-switch pair.
        if new_channels == 2:
            _active_src = {k for k in (s.get('source_slots') or []) if k}
            valid_sources = _active_src | {'LFO','ENV','SRC'}
        else:
            valid_sources = {'A','B','C','D','LFO','ENV','SRC'}
        # The morph store carries MORPH-stage
        # targets only now (FX targets moved to s['fx']['modmatrix']).
        # The channel-INDEPENDENT morph targets (amp_amount + the
        # destinations nmf_timbre_alpha / nmf_rhythm_alpha / /
        # alg_<key>_mix) survive a channel switch in BOTH modes; only the
        # morph_alpha/crossfade (2-way) ↔ xy_x/xy_y (4-way) pairs are
        # channel-specific. Sourced from _MORPH_MOD_TARGETS so the list can't
        # drift from the registry-driven destination set again.
        _chan_specific = {'morph_alpha', 'xy_x', 'xy_y'}
        _chan_indep    = _MORPH_MOD_TARGETS - _chan_specific
        valid_targets_2way = {'morph_alpha'} | _chan_indep
        valid_targets_4way = {'xy_x','xy_y'} | _chan_indep
        valid_targets = valid_targets_2way if new_channels == 2 else valid_targets_4way
        kept, dropped = [], []
        for r in s['modmatrix']['routes']:
            if r.get('source') in valid_sources and r.get('target') in valid_targets:
                kept.append(r)
            else:
                dropped.append(f"{r.get('source','?')}→{r.get('target','?')}")
        s['modmatrix']['routes'] = kept
        # The FX matrix can now use audio sources A/B/C/D too;
        # prune C/D from the FX store when dropping to 2-way (LFO/ENV are
        # synthetic and survive; FX targets are channel-independent).
        fx_store = s['fx'].setdefault('modmatrix', {'routes': []})
        fx_kept = []
        for r in fx_store['routes']:
            if r.get('source') in valid_sources:
                fx_kept.append(r)
            else:
                dropped.append(f"FX {r.get('source','?')}→{r.get('target','?')}")
        fx_store['routes'] = fx_kept
        if dropped:
            s['stage1']['_warnings'] = list(s['stage1'].get('_warnings', [])) + [
                f"Channel change: dropped {len(dropped)} mod route(s) " +
                f"referencing invalid source/target: {', '.join(dropped)}"]

    # preset_name input also rides this form
    if 'preset_name' in request.form:
        s['preset_name'] = request.form['preset_name']

    return _resp('morph')


def set_preprocess():
    s = get_state()
    pp = s['preprocess']
    before = dict(pp)

    if 'conform_mode' in request.form:
        mode = request.form.get('conform_mode', pp['conform_mode'])
        if mode in _CONFORM_MODES:
            pp['conform_mode'] = mode
    if 'conform_reference' in request.form:
        ref = request.form.get('conform_reference', pp['conform_reference'])
        if ref in _CONFORM_REFS:
            pp['conform_reference'] = ref
    if 'conform_pitch_protect' in request.form:
        pp['conform_pitch_protect'] = request.form.get('conform_pitch_protect') == '1'

    # Retired from UI, but kept for old callers/tests until preset history ages out.
    pp['smooth']     = _finite_int(request.form.get('preprocess_smooth'), 0, 1000, pp['smooth'])
    pp['agc']        = request.form.get('agc', pp['agc'])
    pp['agc_atk']    = _finite_int(request.form.get('agc_atk'), 1, 2000, pp['agc_atk'])
    pp['agc_rel']    = _finite_int(request.form.get('agc_rel'), 1, 5000, pp['agc_rel'])

    if before != pp:
        _mark_conform_changed(s)
    # Owner QA 2026-07-26 — the global RAW button. This is the same work the
    # per-card REVERT chip did (it was never per-source: it reset every card
    # and switched the mode off), relocated to where it reads honestly.
    # Ordered BEFORE the prerender branch so a form that somehow carried both
    # ends up raw rather than half-analysed.
    if request.form.get('conform_revert') == '1':
        pp['conform_mode'] = 'off'
        _mark_conform_changed(s)
    elif request.form.get('conform_prerender') == '1':
        _run_conform_prerender_status(s)
    return _resp('morph')


def set_param():
    """Generic AJAX param updater — dispatches on field name.

    Returns hx-swap-oob fragments so the render-time
    estimate and any heavy ⚠/🐌 badge update LIVE the moment a lever changes,
    rather than going stale until the next full render — that liveness is the
    whole point of the anti-"it's frozen" safety UX. The triggering controls
    post with hx-swap="none", so only these out-of-band swaps are applied; the
    edited input itself is never re-rendered (no cursor jump)."""
    s = get_state()
    heavy_changed = []
    # Owner QA 2026-08-09 — one POST is one undoable gesture. Snapshot BEFORE
    # the loop so a multi-field post is a single entry, and let
    # _push_param_undo decide whether anything actually moved.
    _undo_before = _param_undo_snapshot(s)
    _undo_names = []
    for name, value in request.form.items():
        try:
            _apply_param(s, name, value)
            _undo_names.append(name)
        except (ValueError, TypeError):
            pass
        # Track changed heavy alg params for a targeted badge OOB swap.
        if name.startswith('alg_') and not name.endswith('_mix'):
            parts = name.split('_')
            if len(parts) >= 3:
                code = parts[1]
                key = '_'.join(parts[2:])
                if key in _HEAVY_PARAM_THRESHOLDS.get(code, {}):
                    heavy_changed.append((code, key))

    _push_param_undo(s, _undo_before, _undo_names)

    # OOB: the estimate readout always reflects current settings; plus any
    # heavy badge whose value just moved. Missing targets (e.g. on the effects
    # tab) are simply ignored by HTMX.
    est = render_estimate.estimate(s)
    frags = [render_template('_render_estimate.html', est=est, oob=True)]
    for code, key in heavy_changed:
        frags.append(lever_badge_html(code, key,
                                      _alg_param_value(s, code, key), oob=True))
    # Re-arm the FORMANT coverage
    # readout when the ORDER it describes has just moved. This route posts with
    # hx-swap="none", so nothing on the page re-renders on its own; every OTHER
    # trigger the readout has (FFT, overlap, a source load, an engine change)
    # goes through a full or panel repaint and re-arms it by construction. The
    # OOB payload is the SHELL, not the answer: the shell fetches itself on
    # `load`, so the analysis stays off this request's critical path and the
    # ORDER field keeps answering at the speed it always did.
    if _fmt_coverage_stale(request.form):
        frags.append(render_template('_formant_coverage.html',
                                     **formant_coverage_shell(oob=True)))
    return (Markup('\n').join(Markup(f) for f in frags), 200)


# ── FORMANT LSF coverage readout ─────────────────────────────────────────
#
# "expose effective
# conversion coverage; failed conversion is not extra detail", and §"Disclosure
# is not interaction design" — the coverage number belongs BEFORE the expensive
# render, not in a warning after it. `formant.lsf_coverage` is the measurement
# (pure, no AlgConfig, no envelope, no render); this is the surface.
#
# The readout is a SHELL that fetches itself. A full page render must not pay
# for the analysis — it runs on the sources at the current ORDER/FFT/overlap and
# costs up to ~0.5 s per source — so `_algorithms_panel.html` emits the shell,
# the shell's `hx-trigger="load"` GETs this route, and the answer replaces it.
# That gives one event model, not two: anything that repaints the panel re-arms
# the shell, and /set/param OOB-swaps the shell back for the one trigger that
# repaints nothing.
FMT_COVERAGE_WINDOW_S = 10.0

# Frames the whole readout may convert, across every source it describes.
#
# `formant.LSF_COVERAGE_MAX_FRAMES` (192) is the per-source stride whose
# accuracy is pinned in tests/test_formant_coverage_2026_09_07.py. This is a
# TOTAL, and the per-source cap is derived from it, so one or two sources keep
# the pinned 192 untouched (`min`) and only 3- and 4-way trade stride for
# latency. One rule, no branch on channel mode — a second code path for 4-way
# is how two surfaces start disagreeing.
#
# ⚠ MEASURED, so that the next reader does not over-credit it. At the DEFAULT
# FFT 16384 / overlap 4 a 10 s source has 107 frames, which is already under
# the 192 a one- or two-source readout gets: in the 2-way case this budget
# changes NOTHING (0.49-0.61 s end to end at ORDER 48 across runs, with or
# without it — the spread is machine load, not the budget). Where it bites is
# 3- and 4-way, and at small FFT / high overlap, where the grid is 861 frames
# at FFT 2048 / 4 and thousands above that. Four 10 s sources at ORDER 48 /
# FFT 16384 went 1.03 s → 0.63-0.69 s.
#
# What is left is conversion, not I/O: `_resolve_analysis_buffers` costs 0.002 s
# for the pair (measured), and essentially all of the 0.49 s is the two
# `lsf_coverage` calls. Cutting it further means striding harder than the
# accuracy pinned in tests/test_formant_coverage_2026_09_07.py, which is a
# trade to make deliberately and not a free win.
FMT_COVERAGE_FRAME_BUDGET = 384


def _fmt_coverage_stale(form):
    """Did this /set/param post move something the coverage readout describes?

    Only the FMT ORDER field does: the readout's other inputs (FFT, overlap,
    which sources are loaded) do not arrive through /set/param at all.
    """
    return any(name == 'alg_FMT_order' for name in form)


def formant_coverage_shell(oob=False):
    """Template context for the un-run readout: the box, armed to fetch."""
    return {'cov': None, 'pending': True, 'oob': oob}


def _formant_coverage_context(s):
    """Run `lsf_coverage` on the current sources at the current settings.

    Per source, never pooled: the render's own warning pools A and B, but a
    pooled percentage cannot say WHICH file will dissolve, and that is the
    decision the user is making at this control. `seconds` is the measured wall
    time of the whole readout, so a latency claim about it is measured rather
    than asserted.

    Degrades, never raises. A 500 here would take out the algorithms panel —
    and this is a disclosure, so the honest failure state is "unavailable", not
    a page that will not paint.
    """
    from engine.algorithms.formant import (lsf_coverage,
                                           LSF_COVERAGE_MAX_FRAMES)

    t0 = time.perf_counter()
    order = int(round(float(_alg_param_value(s, 'FMT', 'order') or 40)))
    fft = int(s.get('fft') or DEFAULT_FFT)
    overlap = max(1, int(s.get('overlap') or DEFAULT_OVERLAP))
    hop = max(1, fft // overlap)
    # The window the readout speaks for. `lsf_coverage` strides to 192 frames
    # whatever it is handed, so this is not about cost — it is about not
    # describing audio the render will never reach: the render only ever sees
    # the first `length` seconds of each source. Capped at 10 s because the
    # frame grid past that adds nothing the stride would keep.
    window = min(FMT_COVERAGE_WINDOW_S, max(0.1, float(s.get('length') or 0.0)))
    keys = _analysis_pair_keys(s)
    keys = [k for k in keys if s['sources'][k].get('_audio_bytes')]
    if not keys:
        return {'cov': None, 'pending': False, 'oob': False}
    rows, cropped, unavailable = [], False, False
    max_frames = min(LSF_COVERAGE_MAX_FRAMES,
                     max(1, FMT_COVERAGE_FRAME_BUDGET // len(keys)))
    try:
        buffers = _resolve_analysis_buffers(s, keys)
        limit = int(window * SR_TARGET)
        for k in keys:
            x = buffers[k]
            if len(x) > limit:
                x = x[:limit]
                cropped = True
            r = lsf_coverage(x, SR_TARGET, order, fft, hop,
                             max_frames=max_frames)
            rows.append({
                'key': k,
                'percent': int(round(100.0 * float(r['accepted_fraction']))),
                'fallback': bool(r['fallback']),
                'frames': int(r['frames']),
                'total_frames': int(r['total_frames']),
                'order': int(r['order']),
            })
    except Exception:
        # Never a 500. Print the error so it is visible in the logs,
        # but the panel still has to paint.
        traceback.print_exc()
        unavailable = True
        rows = []
    return {'cov': {
        'rows': rows,
        'order': order,
        'clamped_order': rows[0]['order'] if rows else order,
        'cropped': cropped,
        'window': window,
        'unavailable': unavailable,
        'any_fallback': any(r['fallback'] for r in rows),
        'seconds': time.perf_counter() - t0,
    }, 'pending': False, 'oob': False}


def formant_coverage():
    """GET /formant/coverage — the readout fragment (all callers, by contract).

    A component resource like /fx/card: there is exactly one right answer to
    this URL and it is the same fragment for a plain request, a boosted one and
    a bare HTMX one.
    """
    s = get_state()
    return Markup(render_template('_formant_coverage.html',
                                  **_formant_coverage_context(s)))


def set_engine():
    s = get_state()
    eng = s['engine']
    # .get(): a preset that predates a key must not KeyError the snapshot.
    before = {k: eng.get(k) for k in (
        'amp','transient_aware','onset_align','onset_align_leader',
        'transient_strength','transient_protect','pad_x','pad_y',
        'xy_pairing','xy_render_mode',
        'xy_alg_pass1','xy_alg_pass2','xy_alg_final')}
    # (blend_phase POSTs are ignored since 2026-07-30 — control removed,
    # the coherent/fast fork was measured bit-equivalent.)
    # Per-pass 4-way routing (2026-07-30) — whitelist against the LIVE bank
    # plus 'global'; junk resolves to 'global' so a stale tab or malformed
    # POST can never route a pass to an engine that does not exist.
    _valid_route = ({'global'}
                    | {str(a.get('engine_key')) for a in s.get('algorithms', [])})
    for _rk in ('xy_alg_pass1', 'xy_alg_pass2', 'xy_alg_final'):
        if _rk in request.form:
            _rv = str(request.form[_rk]).lower()
            eng[_rk] = _rv if _rv in _valid_route else 'global'
    # 4-way corner pairing order (whitelist; default 'xy' on junk).
    if 'xy_pairing' in request.form:
        eng['xy_pairing'] = ('yx' if request.form['xy_pairing'] == 'yx'
                             else 'xy')
    # 4-way render mode (whitelist; default 'true4' on junk, matching the
    # engine-side resolver in morph._morph_4way_algorithmic).
    if 'xy_render_mode' in request.form:
        eng['xy_render_mode'] = (
            'cascade' if str(request.form['xy_render_mode']).lower() == 'cascade'
            else 'true4')
    if 'amp' in request.form:
        eng['amp'] = max(0.0, float(request.form['amp']))
    if 'transient_aware' in request.form:
        eng['transient_aware'] = request.form['transient_aware'] == '1'
    # Onset-align toggle (amount rides /set/param like
    # the other sliders).
    if 'onset_align' in request.form:
        eng['onset_align'] = request.form['onset_align'] == '1'
    # Timing leader (whitelist a–d; default 'a' on junk).
    if 'onset_align_leader' in request.form:
        v = str(request.form['onset_align_leader']).lower()
        eng['onset_align_leader'] = v if v in ('a', 'b', 'c', 'd') else 'a'
    if 'transient_strength' in request.form:
        eng['transient_strength'] = float(request.form['transient_strength'])
    if 'transient_protect' in request.form:
        eng['transient_protect'] = float(request.form['transient_protect'])
    # XY pad coords. Clamp to [0,1] silently; the puck drag
    # JS guarantees in-range but a malformed POST can't sneak NaN through.
    if 'pad_x' in request.form:
        try:
            eng['pad_x'] = max(0.0, min(1.0, float(request.form['pad_x'])))
        except (ValueError, TypeError):
            pass
    if 'pad_y' in request.form:
        try:
            eng['pad_y'] = max(0.0, min(1.0, float(request.form['pad_y'])))
        except (ValueError, TypeError):
            pass
    after = {k: eng.get(k) for k in before}
    if before != after:
        s['fx']['stage1_stale'] = True
    # (The COHERENT-toggle OOB response lived here until 2026-07-30 —
    # removed with the blend_phase control.)
    return _resp('morph')


# Valid envelope-engine
# modes. set_engine_mode clamps a POSTed mode to this set; channel-
# transitions in set_globals auto-flip mode when the active value is
# wrong for the new channel count; _apply_preset_to_state clamps preset
# values to the same whitelist. The legacy 'curve' mode was retired in
# Its UX overlapped fully with 'mseg' (identical _build_mseg
# math). The two remaining modes are channel-coupled: 'mseg' is the
# 2-way envelope editor, 'pad' is the 4-way XY surface.
_VALID_ENGINE_MODES = ('pad', 'mseg')


def set_engine_mode():
    """POST /set/engine/mode — only meaningful for cross-channel mode
    transitions (the seg control inside the engine card was retired
    since each channel count now has exactly one valid mode). Kept
    as an endpoint for back-compat callers and for future extensibility
    (e.g. if 4-way grows a non-pad alternative). Keep this guard:
    change-detect + whitelist + stale-flag on actual transition."""
    s = get_state()
    requested = request.form.get('mode', 'mseg')
    new_mode = requested if requested in _VALID_ENGINE_MODES else 'mseg'
    if s['engine'].get('mode') != new_mode:
        s['engine']['mode'] = new_mode
        s['fx']['stage1_stale'] = True
    return _resp('morph')


# MSEG segment cap. 64 keeps the canvas + path renderer fast
# and the UI uncluttered. Beyond ~32 segments the editor stops being
# meaningfully different from drawing a freeform curve.
_MSEG_MAX_SEGMENTS = 64


def _sanitize_mseg_segments(raw):
    """Coerce a raw JSON segments list into the canonical MSEG schema.
    Drops malformed entries, clamps numerics to [0,1] / [-1,1], sorts
    by x, dedupes endpoint x-collisions, and enforces the segment cap.
    Always returns at least 2 segments so morph.py::_build_mseg has
    something to interpolate."""
    if not isinstance(raw, list):
        return [
            {'x': 0.0, 'y': 0.0, 'tension': 0.0},
            {'x': 1.0, 'y': 0.0, 'tension': 0.0},
        ]
    cleaned = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        try:
            x = max(0.0, min(1.0, float(entry.get('x', 0.0))))
            y = max(0.0, min(1.0, float(entry.get('y', 0.0))))
            t = max(-1.0, min(1.0, float(entry.get('tension', 0.0))))
        except (TypeError, ValueError):
            continue
        cleaned.append({'x': x, 'y': y, 'tension': t})
    cleaned.sort(key=lambda p: p['x'])
    deduped = []
    for point in cleaned:
        if deduped and point['x'] == deduped[-1]['x']:
            deduped[-1] = point
        else:
            deduped.append(point)
    cleaned = deduped
    # Endpoint-preserving downsample. Old code did `raw[:64]`
    # before sort/dedupe, which silently truncated long XY recordings
    # (a 10 s, 100-node take ended at x=0.636 and the engine held the
    # last value to the render end). Now: if we're over the cap, keep
    # the first and last points and (cap-2) evenly-spaced interior
    # samples, so the envelope still spans [0, 1].
    if len(cleaned) > _MSEG_MAX_SEGMENTS:
        n = _MSEG_MAX_SEGMENTS
        step = (len(cleaned) - 1) / (n - 1)
        kept = [cleaned[int(round(i * step))] for i in range(n)]
        kept[0] = cleaned[0]
        kept[-1] = cleaned[-1]
        cleaned = kept
    if len(cleaned) < 2:
        cleaned = [
            {'x': 0.0, 'y': 0.0, 'tension': 0.0},
            {'x': 1.0, 'y': 0.0, 'tension': 0.0},
        ]
    return cleaned


def set_mseg_segments():
    """Accept a JSON segments list; sanitize; persist; mark stage1 stale."""
    try:
        raw = json.loads(request.form.get('segments', '[]'))
        s = get_state()
        s['engine'].setdefault('mseg', {})
        segments = _sanitize_mseg_segments(raw)
        if s['engine']['mseg'].get('segments') != segments:
            _push_undo(s, 'mseg_change', 'MSEG change', {
                'mseg': copy.deepcopy(s['engine']['mseg']),
                'stage1_stale': s['fx'].get('stage1_stale', False),
            })
            s['engine']['mseg']['segments'] = segments
            s['fx']['stage1_stale'] = True
    except Exception:
        traceback.print_exc()
    return ('', 204)


# Envelope presets for the 2-way MSEG morph editor. Segments use the same
# {x, y, tension} schema as state.engine.mseg.segments; tension < 0 = ease-in
# (slow start), 0 = linear (see ui_state.mseg_sample: k = 2**(-2*tension)).
# Endpoints are as-drawn — Swell/Decay start at the midpoint (0.5), not 0/1.
# ⚠ `tension` shapes the segment that STARTS at the point carrying it, via
# `morph.py::_build_mseg`: `seg ** (2 ** (-tension * 2))`. So POSITIVE tension
# is ease-OUT (fast away from this point, then flattening) and NEGATIVE is
# ease-IN (slow away, then accelerating). Getting that backwards mirrors the
# curve, which is why it is written down here rather than re-derived per preset.
from engine.fusion.alpha_map import (as_mseg as _alpha_as_mseg,  # noqa: E402
                                     dwell_shape as _dwell_shape)

_MSEG_PRESETS = {
    'ramp_up': [{'x': 0.0, 'y': 0.0, 'tension': 0.0},  {'x': 1.0, 'y': 1.0, 'tension': 0.0}],
    'ramp_dn': [{'x': 0.0, 'y': 1.0, 'tension': 0.0},  {'x': 1.0, 'y': 0.0, 'tension': 0.0}],
    'swell':   [{'x': 0.0, 'y': 0.5, 'tension': -0.8}, {'x': 1.0, 'y': 1.0, 'tension': 0.0}],
    'decay':   [{'x': 0.0, 'y': 0.5, 'tension': -0.8}, {'x': 1.0, 'y': 0.0, 'tension': 0.0}],
    'hold':    [{'x': 0.0, 'y': 0.5, 'tension': 0.0},  {'x': 1.0, 'y': 0.5, 'tension': 0.0}],
    # ── Owner request 2026-08-13, drawn rather than described ─────────────
    # S 1 "vertical bend" — fast, slow, fast. Leaves A quickly, loiters in the
    # blend, then commits to B just as quickly. The two ends are where the
    # sound is least interesting, so it spends its time in the middle.
    's1':      [{'x': 0.00, 'y': 0.00, 'tension':  0.8},
                {'x': 0.31, 'y': 0.41, 'tension':  0.0},
                {'x': 0.68, 'y': 0.54, 'tension': -0.8},
                {'x': 1.00, 'y': 1.00, 'tension':  0.0}],
    # S 2 "horizontal bend" — slow, fast, slow. The mirror of S 1: it holds
    # near each SOURCE and crosses the blend quickly. Use it when the two ends
    # are the point and the middle is a transition rather than a destination.
    's2':      [{'x': 0.00, 'y': 0.00, 'tension': -0.8},
                {'x': 0.38, 'y': 0.23, 'tension':  0.0},
                {'x': 0.62, 'y': 0.74, 'tension':  0.8},
                {'x': 1.00, 'y': 1.00, 'tension':  0.0}],
    # Narrow ramp — a linear sweep that never reaches either source. It stays
    # inside the middle third, so both sources are audible for the whole render
    # and neither ever wins. NOT a subtle Ramp ↗: the endpoints are the change.
    'narrow':  [{'x': 0.0, 'y': 0.35, 'tension': 0.0},
                {'x': 1.0, 'y': 0.65, 'tension': 0.0}],
    # Dwell — owner verdict 2026-10-25 on the PARTIAL bellbirds→water renders:
    # it "gives the 'where it's both' stretch", the 45 % centre hold is "about
    # right", ship it. DERIVED from `alpha_map.dwell_shape`, not restated:
    # smoothstep out of A, hold for `flat` of the render, smoothstep into B.
    # 21 linear nodes, tension 0 — a power-law tension cannot make an ease-OUT
    # without a vertical tangent, and a slope corner in an alpha curve is the
    # click alpha_map's docstring warns about.
    # ⚠ This is the GENERIC shape: it holds at alpha 0.5. The render the owner
    # approved was additionally linearised for that pair (its hold sat at
    # alpha 0.23, because on bellbirds→water alpha 0.5 already sounds 77 % of
    # the way to water). A per-pair fit needs `alpha_map.probe_pair`, which
    # costs nine renders and is not wired to the UI.
    'dwell':   _alpha_as_mseg(_dwell_shape(np.linspace(0.0, 1.0, 21), flat=0.45)),
}


def _segments_match(got, want, tol=1e-6):
    """Do two MSEG segment lists describe the same shape?

    ONE comparison for both preset tables. A 2-way curve is one envelope and a
    4-way path is two, so the difference between them is that a path runs this
    twice — not that it needs its own copy of the arithmetic. Duplicated math is
    this branch's recurring defect, and "are these the same curve"
    is exactly the kind of thing that gets written twice and then drifts on the
    tension field only.
    """
    if not got or not want or len(got) != len(want):
        return False
    for a, b in zip(got, want):
        for k in ('x', 'y', 'tension'):
            try:
                if abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) > tol:
                    return False
            except (TypeError, ValueError):
                return False
    return True


def active_mseg_preset(segments):
    """Which envelope preset the 2-way curve currently IS — '' for none of them.

    DERIVED at render time, never stored. Owner 2026-08-14 overruled the
    original menus, which cleared themselves the instant a preset was applied:
    "i pick 'hold' preset in 2 way [and] the menu shows 'curve' when its a flat
    line". So the menu now holds its selection — and the only honest way to do
    that is to compute it from the curve, because a STORED "active preset" name
    is a second copy of the shape that one node drag makes false.

    That is the same repair the wizard's DETAIL ladder already got: which rung
    is lit is computed by comparing state.fft / state.overlap to the rungs,
    "so nothing can go stale, because nothing is stored".

    Dragging a node simply stops matching and the menu falls back to its
    placeholder. That is not a lost selection; it is the menu declining to claim
    a shape the curve no longer has.
    """
    for name, preset in _MSEG_PRESETS.items():
        if _segments_match(segments, preset):
            return name
    return ''


def active_xy_preset(envelopes):
    """Which pad path the recorded XY automation currently IS — '' for none.

    The 4-way counterpart of `active_mseg_preset`, and it lives here beside it
    rather than in `engine/xy_paths.py` for two reasons: it needs
    `_segments_match`, and xy_paths is deliberately pure geometry that reads no
    state at all — importing UI comparison helpers into it would start eroding
    the property its own docstring is built on.

    Both stored envelopes have been through `_sanitize_mseg_segments`, which
    clamps, sorts and dedupes; `test_every_preset_survives_the_sanitizer_
    unchanged` is what makes an equality check legitimate here rather than
    hopeful.
    """
    if not envelopes:
        return ''
    from engine.xy_paths import XY_PATH_PRESETS
    for name, preset in XY_PATH_PRESETS.items():
        if (_segments_match(envelopes.get('x'), preset['x'])
                and _segments_match(envelopes.get('y'), preset['y'])):
            return name
    return ''


def set_mseg_preset():
    """POST /set/mseg/preset — apply a named envelope preset to the 2-way
    MSEG morph curve. body: name=<preset key>.

    Replaces the current segments and records the old envelope in the tab's
    bounded undo stack. Returns the #engine-canvas fragment so the
    curve + draggable nodes repaint. app_v2.js reads MSEG state from the
    DOM, so the new nodes are picked up on the next drag/scroll with no JS
    changes. 2-way only (4-way uses the XY pad)."""
    s = get_state()
    name = (request.form.get('name') or '').strip().lower()
    preset = _MSEG_PRESETS.get(name)
    if preset is None:
        return ('', 400)
    s['engine'].setdefault('mseg', {})
    segments = [dict(seg) for seg in preset]
    if s['engine']['mseg'].get('segments') != segments:
        _push_undo(s, 'mseg_change', 'MSEG preset', {
            'mseg': copy.deepcopy(s['engine']['mseg']),
            'stage1_stale': s['fx'].get('stage1_stale', False),
        })
        s['engine']['mseg']['segments'] = segments
        s['fx']['stage1_stale'] = True
    return render_template('_engine_canvas.html', **build_context('morph'))


def set_mseg_loop():
    """Toggle MSEG loop_enabled / set loop_start. Schema-only this
    round — audio loop integration deferred to a polish commit."""
    s = get_state()
    mseg = s['engine'].setdefault('mseg', {})
    if 'enabled' in request.form:
        mseg['loop_enabled'] = request.form.get('enabled', '0') == '1'
    if 'start' in request.form:
        try:
            mseg['loop_start'] = max(0, int(request.form.get('start', 0)))
        except (ValueError, TypeError):
            pass
    return _resp('morph')


def set_xy_envelopes():
    """Accept the two MSEG arrays produced by the XY
    pad recording (one for the X axis, one for Y). Each axis is
    sanitized through the same `_sanitize_mseg_segments` helper that
    validates the 1D MSEG envelope (handles non-numeric values,
    duplicate-x dedupe, segment cap, and the default 2-point
    fallback if fewer than 2 unique x positions survive). Setting
    `xy_automation = True` enables the engine's time-varying
    `_morph_4way` path; setting `automation = '0'` disables it
    without clearing the recorded envelopes so the user can A/B."""
    s = get_state()
    eng = s['engine'].setdefault('xy_envelopes', {'x': [], 'y': []})
    try:
        raw_x = json.loads(request.form.get('x', '[]'))
        raw_y = json.loads(request.form.get('y', '[]'))
        eng['x'] = _sanitize_mseg_segments(raw_x)
        eng['y'] = _sanitize_mseg_segments(raw_y)
        s['engine']['xy_automation'] = True
        s['fx']['stage1_stale'] = True
    except Exception:
        traceback.print_exc()
    return _resp('morph')


def set_xy_preset():
    """POST /set/xy/preset — apply a named 4-way pad path. body: name=<key>.

    Owner request 2026-08-13: 2-way had envelope presets, 4-way had nothing but
    the record button, so every four-corner move had to be performed by hand
    with a mouse and could not be reproduced.

    The geometry lives in `engine/xy_paths.py` and is in NORMALISED time, so a
    path scales with render length for free — the same reason `_MSEG_PRESETS`
    does. Both envelopes go through `_sanitize_mseg_segments`, the same gate the
    recorder uses: a preset is not more trusted than a recording just because we
    wrote it.

    Mirrors `set_mseg_preset` deliberately — undo push, stage1 invalidation, and
    a re-rendered `#engine-canvas` — with one addition: it turns
    `xy_automation` ON, because a path the user cannot hear is not a preset.

    ⚠ The response is `_engine_xy_preset_response.html`, not the bare canvas.
    Applying a path changes three regions, and answering with one of them was
    the owner's 2026-08-14 report ("4 way presets dont show in the xy
    automation lanes unless i switch to 2 way and back"). The other two ride
    along as out-of-band swaps. See that template for why they target wrappers.
    """
    from engine.xy_paths import XY_PATH_PRESETS

    s = get_state()
    name = (request.form.get('name') or '').strip().lower()
    preset = XY_PATH_PRESETS.get(name)
    if preset is None:
        return ('', 400)
    env_x = _sanitize_mseg_segments([dict(p) for p in preset['x']])
    env_y = _sanitize_mseg_segments([dict(p) for p in preset['y']])
    eng = s['engine'].setdefault('xy_envelopes', {'x': [], 'y': []})
    if (eng.get('x') != env_x or eng.get('y') != env_y
            or not s['engine'].get('xy_automation')):
        _push_undo(s, 'xy_change', 'XY path preset', {
            'xy_envelopes': copy.deepcopy(eng),
            'xy_automation': s['engine'].get('xy_automation', False),
            'stage1_stale': s['fx'].get('stage1_stale', False),
        })
        eng['x'] = env_x
        eng['y'] = env_y
        s['engine']['xy_automation'] = True
        s['fx']['stage1_stale'] = True
    return render_template('_engine_xy_preset_response.html',
                           **build_context('morph'))


def set_xy_automation():
    """Toggle xy_automation without clearing the
    recorded envelopes. Used by the engine UI to enable/disable the
    recorded motion playback while keeping the recording around."""
    s = get_state()
    enabled = request.form.get('enabled', '1') == '1'
    s['engine']['xy_automation'] = bool(enabled)
    s['fx']['stage1_stale'] = True
    return _resp('morph')


def set_device():
    get_state()['device_out'] = request.form.get('device', 'System Default')
    return _resp('morph')


def set_theme():
    """POST /set/theme. App-wide light/dark persist; the
    client flips <html data-theme> instantly before this lands, so the
    response is always a silent 204."""
    from engine import ui_state as _us
    # 'auto' joined the pair. It is the default, and
    # means "follow prefers-color-scheme"; base.html resolves it before
    # first paint. 'light' / 'dark' are explicit choices that stop
    # tracking the OS.
    t = (request.form.get('theme') or '').strip()
    if t in ('light', 'dark', 'auto'):
        _us._APP_SETTINGS['theme'] = t
        # And now it survives a restart. Nothing reached disk
        # before this line, so an explicit choice silently reverted to
        # 'auto' on every launch. Best-effort: save_settings never raises
        # and returns False rather than sinking the request.
        try:
            from engine import app_settings as _as
            data = _as.load_settings()
            data['theme'] = t
            _as.save_settings(data)
        except Exception:
            pass
    return ('', 204)


def _persist_app_setting(key, value):
    """Write one preference to both the live dict and disk. Best-effort on the
    disk half, exactly like the theme: a read-only config dir costs the user
    persistence, never the request."""
    from engine import ui_state as _us
    _us._APP_SETTINGS[key] = value
    try:
        from engine import app_settings as _as
        data = _as.load_settings()
        data[key] = value
        _as.save_settings(data)
    except Exception:
        pass


def set_auto_trim():
    """POST /set/auto-trim — the auto-trim-silence preference.

    Owner 2026-08-13: togglable, **default OFF**. Owner 2026-08-14: turning it
    ON also applies it to sources already loaded, as ONE undo entry covering
    every card it moved.

    Unknown / missing `enabled` is a 400 rather than a silent no-op. This
    project's most-repeated defect is the silent-discard trap — a mistyped key
    that loads as a no-op — and a new route is the cheapest possible place to
    not add another one.
    """
    raw = (request.form.get('enabled') or '').strip().lower()
    if raw not in ('0', '1', 'true', 'false', 'on', 'off'):
        return ('auto-trim: enabled must be one of 0/1/true/false/on/off', 400)
    enabled = raw in ('1', 'true', 'on')
    _persist_app_setting('auto_trim_silence', enabled)

    s = get_state()
    if enabled:
        keys = [k for k, src in sorted((s.get('sources') or {}).items())
                if src.get('_audio_bytes')]
        before = _auto_trim_payload(s, keys)
        moved = _auto_trim_loaded_sources(s)
        if moved:
            _autoset_length(s)
            s['fx']['stage1_stale'] = True
            _push_undo(s, 'auto_trim',
                       'Auto-trim silence · %s' % ', '.join(moved), before)
            s['undo_hint'] = ('Auto-trimmed %d source%s — undo to restore'
                              % (len(moved), '' if len(moved) == 1 else 's'))
    # Full re-render, not _resp()'s 204: this moves trim masks on the source
    # cards and can move the length field, and a silent 204 would leave every
    # one of those stale until the next navigation.
    return _refresh_response()


def set_denoise():
    """POST /set/denoise — the pre-morph denoise preference (on/off + method).

    Owner 2026-08-16: both controls in the settings modal, **default OFF**.
    Two independent fields so the switch and the method select can post
    without either clobbering the other's value.

    Follows `set_auto_trim` directly above on the silent-discard trap: an
    unknown value is a 400, never a silent no-op and never a silent fallback
    to the default. A stale or mistyped method string must not switch the
    user's algorithm underneath them.

    ⚠ RETURNS 204, NOT `_refresh_response()`. The first version returned a
    refresh, copying the auto-trim row above, and it CLOSED THE SETTINGS MODAL
    every time the switch was touched (owner, 2026-08-16). `_refresh_response`
    sets `HX-Refresh: true`, which makes htmx reload the whole page — and the
    modal is a CSS-only disclosure built on an UNNAMED checkbox, so a reload
    resets it to closed by construction. Auto-trim gets away with it because it
    is a one-shot action; denoise is not, because the user's next move is to
    pick a method in the row underneath.

    The refresh was only ever there to repaint two things: the switch's own
    label and the method select's disabled state. The label now flips
    client-side (the theme toggle does exactly this) and the select is no
    longer disabled at all, so nothing needs a server repaint.
    """
    changed = False
    if 'enabled' in request.form:
        raw = (request.form.get('enabled') or '').strip().lower()
        if raw not in ('0', '1', 'true', 'false', 'on', 'off'):
            return ('denoise: enabled must be one of '
                    '0/1/true/false/on/off', 400)
        _persist_app_setting('denoise_enabled', raw in ('1', 'true', 'on'))
        changed = True
    if 'method' in request.form:
        from engine import denoise as _dn
        m = (request.form.get('method') or '').strip()
        if m not in _dn.METHODS:
            return ('denoise: method must be one of %s'
                    % ', '.join(_dn.METHODS), 400)
        _persist_app_setting('denoise_method', m)
        changed = True
    if not changed:
        return ('denoise: send `enabled` and/or `method`', 400)
    return ('', 204)


def set_length_default():
    """POST /set/length-default — 'shortest' | 'longest'.

    Owner's words: "default shortest / default longest source time (longest
    wraps audio)". The wrapping is the ping-pong work in morph.py; choosing
    'longest' turns it on for the sources that need it (see
    `_sync_pingpong_for_length`), which is the owner's 2026-08-14 decision.

    Re-runs `_autoset_length`, which is a no-op when `length_user_set` has
    latched — a preset load or a typed length still wins, so this setting can
    never fight a length the user chose.
    """
    mode = (request.form.get('mode') or '').strip().lower()
    if mode not in ('shortest', 'longest'):
        return ('length-default: mode must be "shortest" or "longest"', 400)
    _persist_app_setting('length_default', mode)
    s = get_state()
    _autoset_length(s)
    s['fx']['stage1_stale'] = True
    return _refresh_response()


def source_action(id):
    # Safety net for history entries that carry this URL from a pre-fix
    # boosted POST (base.html hx-push-url) — refresh/back must land on
    # the app, not a 405 page.
    if request.method == 'GET':
        return redirect(url_for('morph'))
    s = get_state()
    src = s['sources'].get(id)
    if not src:
        return redirect(request.referrer or url_for('morph'))

    action = request.form.get('action')

    # Track whether this request carried a file upload so we
    # can return a multi-fragment OOB partial instead of redirecting
    # back through the full /morph render. The hx-select-oob list on
    # the upload form (see _source_card.html) picks up #source-card-*,
    # #action-rail, #morph-output-panel from the response — those IDs
    # exist in both the partial and the full page, so client-side the
    # behaviour is identical, just much cheaper server-side.
    was_upload = False

    if 'file' in request.files:
        f = request.files['file']
        if f and f.filename:
            was_upload = True
            try:
                file_bytes = f.read()
                # Friendly guards before passing to soundfile — soundfile
                # raises generic RuntimeError on bad input; we want a clear
                # message in the warnings panel instead.
                # Per-source byte ceiling lifted to the module
                # constant _MAX_SOURCE_UPLOAD_BYTES so the test suite +
                # any future caller share the same value.
                if len(file_bytes) == 0:
                    raise ValueError('Empty file — nothing to load')
                if len(file_bytes) > _MAX_SOURCE_UPLOAD_BYTES:
                    raise ValueError(
                        f'File is {len(file_bytes)/(1024*1024):.0f} MiB · '
                        f'limit is {_MAX_SOURCE_UPLOAD_BYTES//(1024*1024)} MiB. '
                        'Bounce / trim it externally before loading.')
                d, sr = sf.read(_io.BytesIO(file_bytes))
                channels = 1 if d.ndim == 1 else int(d.shape[1])
                # Finish every fallible decode/analysis step before recording
                # history: a rejected upload must not consume an undo slot.
                waveform = waveform_bars(
                    file_bytes, n=SOURCE_WAVEFORM_BARS, normalize=False)
                _push_undo(s, 'source_replace', f'source {id} replace', {
                    'source_id': id,
                    'source': copy.deepcopy(src),
                    'conform': {
                        key: (item.get('conform_status', 'raw'),
                              item.get('conform_note', ''))
                        for key, item in s['sources'].items()
                    },
                    'source_slots': copy.deepcopy(s.get('source_slots')),
                    'stage1_ready': s['stage1'].get('ready', False),
                    'stage1_warnings': copy.deepcopy(
                        s['stage1'].get('_warnings', [])),
                    'stage1_stale': s['fx'].get('stage1_stale', False),
                    'source_analysis': copy.deepcopy(s.get('source_analysis')),
                })
                src.update({
                    'filename': f.filename,
                    'duration': len(d) / sr,
                    'sample_rate': sr,
                    'channels': channels,
                    'sample_count': len(d),
                    # Source bars show TRUE amplitude
                    # so the gain slider's effect on bar height is visible.
                    # Output-bar callers (lines below) keep normalize=True.
                    'waveform': waveform,
                    '_audio_bytes': file_bytes,
                    'trim_start': 0.0,
                    'trim_end':   1.0,
                    'loop_mode': 'off',
                    '_loop_auto': False,
                })
                s['stage1']['ready'] = False
                s['fx']['stage1_stale'] = True
                _reset_conform_cards(s)
                _clear_conform_warnings(s)
                # Auto-trim BEFORE _autoset_length: the length default now reads
                # the TRIMMED duration, so the order decides whether a
                # freshly-trimmed source gets a render length that fits it.
                # `d` is the decoded audio already in hand — no second decode.
                _at_before = _auto_trim_payload(s, [id])
                _at_moved = _apply_auto_trim(src, d, sr)
                # Auto-enable into an open morph slot (2-way) / all
                # corners (4-way). If both 2-way slots are full the source loads
                # but stays disabled until the user frees a slot.
                _slot_enable_source(s, id)
                _recompute_active(s)
                _autoset_length(s)
                if _at_moved:
                    # A SECOND entry, on top of the source_replace one this
                    # block already pushed. Spec: "push one undo entry so the
                    # user can revert the auto-trim without reloading" — one
                    # undo restores the whole file, a second removes the source.
                    # Folding it into the load entry would make those the same
                    # keystroke and there would be no way back to the untrimmed
                    # source at all.
                    _push_undo(s, 'auto_trim',
                               f'Auto-trim silence · {id}', _at_before)
            except ValueError as ve:
                s['stage1']['_warnings'] = list(s['stage1'].get('_warnings', [])) + [
                    f'Source {id}: {ve}']
            except Exception as e:
                s['stage1']['_warnings'] = list(s['stage1'].get('_warnings', [])) + [
                    f'Source {id}: could not read "{f.filename}" — '
                    f'{type(e).__name__}: {e}']
                traceback.print_exc()

    if action == 'conform_revert':
        s['preprocess']['conform_mode'] = 'off'
        _reset_conform_cards(s)
        _clear_conform_warnings(s)
        s['fx']['stage1_stale'] = True
    elif action == 'pitch_up':
        src['pitch'] = min(2400, src['pitch'] + 100)
    elif action == 'pitch_down':
        src['pitch'] = max(-2400, src['pitch'] - 100)
    elif action == 'reverse':
        src['reversed'] = not src['reversed']
        s['fx']['stage1_stale'] = True
    elif action == 'loop_mode':
        # Two states today. Written as an explicit flip between two named
        # values rather than a boolean so a third mode (a plain forward loop,
        # say) is a new value here and nowhere else.
        src['loop_mode'] = ('off' if src.get('loop_mode') == 'pingpong'
                            else 'pingpong')
        # A deliberate press outranks `_sync_pingpong_for_length`: once the
        # user has touched this chip, the length default stops claiming
        # authorship of it.
        src['_loop_auto'] = False
        s['fx']['stage1_stale'] = True
    elif action == 'trim_reset':
        src['trim_start'] = 0.0
        src['trim_end']   = 1.0
        s['fx']['stage1_stale'] = True
    elif action == 'toggle_enabled':
        # Letter-button enable toggle. 2-way: free/fill a morph slot
        # (refuse a 3rd with a warning). 4-way: inert (corners fixed A..D).
        if s.get('channels', 2) != 4:
            slots = s.get('source_slots') or [None, None]
            if id in slots:
                _slot_disable_source(s, id)
                _drop_routes_for_source(s, id)   # decision: drop stale routes
            else:
                warn = _slot_enable_source(s, id)
                if warn:
                    s['stage1']['_warnings'] = list(
                        s['stage1'].get('_warnings', [])) + [warn]
        _recompute_active(s)
        _autoset_length(s)
        s['fx']['stage1_stale'] = True

    # Accept a directly-posted pitch. Owner QA 2026-07-26 removed the ▲▼
    # stepper pair and made the field itself a drag-scrub number input, so
    # pitch now arrives as a value rather than only as a ±100 action. The
    # pitch_up / pitch_down branches above are kept for back-compat with
    # anything still posting them; the guard stops a stepper post being
    # overwritten by the field value that rides along in the same form.
    if 'pitch' in request.form and action not in ('pitch_up', 'pitch_down'):
        try:
            src['pitch'] = max(-2400, min(2400, int(round(
                float(request.form['pitch'])))))
            s['fx']['stage1_stale'] = True
        except (ValueError, TypeError):
            pass

    # Accept normalized trim handles. Clamp to [0,1] and enforce
    # start < end with a minimum slice width to avoid zero-length renders.
    _MIN_SLICE = 0.01
    # The card's new numeric TRIM fields post
    # PERCENTAGES, because that is what a user reads off a waveform; the
    # drag handles and this route's stored contract are normalized 0..1.
    # Fold percent into the normalized shape here, BEFORE the clamp, so both
    # inputs share one set of rules instead of growing a second clamp path.
    # Skipped for trim_reset: that form submits its number fields too, and
    # their stale values would immediately undo the reset the action just
    # performed.
    trim_form = {}
    if action != 'trim_reset':
        for _k in ('trim_start', 'trim_end'):
            if _k in request.form:
                trim_form[_k] = request.form.get(_k)
            elif (_k + '_pct') in request.form:
                try:
                    trim_form[_k] = str(
                        float(request.form.get(_k + '_pct')) / 100.0)
                except (ValueError, TypeError):
                    pass
    if 'trim_start' in trim_form or 'trim_end' in trim_form:
        try:
            ts = float(trim_form.get('trim_start', src['trim_start']))
            te = float(trim_form.get('trim_end',   src['trim_end']))
            ts = max(0.0, min(1.0, ts))
            te = max(0.0, min(1.0, te))
            if te - ts < _MIN_SLICE:
                # Push the handle that DIDN'T move. If pushing past an
                # edge, pull back the handle that DID move so the slice
                # never collapses below _MIN_SLICE.
                if 'trim_start' in trim_form and 'trim_end' not in trim_form:
                    te = min(1.0, ts + _MIN_SLICE)
                    if te == 1.0:
                        ts = min(ts, 1.0 - _MIN_SLICE)
                elif 'trim_end' in trim_form and 'trim_start' not in trim_form:
                    ts = max(0.0, te - _MIN_SLICE)
                    if ts == 0.0:
                        te = max(te, _MIN_SLICE)
                else:
                    # Both posted simultaneously — pin start, push end
                    te = min(1.0, ts + _MIN_SLICE)
                    if te - ts < _MIN_SLICE:
                        ts = te - _MIN_SLICE
            src['trim_start'] = ts
            src['trim_end']   = te
            s['fx']['stage1_stale'] = True
        except (ValueError, TypeError):
            pass

    for k in ['atk', 'dcy', 'sus', 'rel', 'a_tn', 'r_tn']:
        fkey = f"src_{id}_{k}"
        if fkey in request.form:
            if k in ('atk', 'dcy', 'rel'):
                src['adsr'][k] = _finite(request.form[fkey], 0.0, 10.0, src['adsr'][k])
            elif k == 'sus':
                src['adsr'][k] = _finite(request.form[fkey], 0.0, 1.0, src['adsr'][k])
            else:
                src['adsr'][k] = _finite(request.form[fkey], -1.0, 1.0, src['adsr'][k])
            s['fx']['stage1_stale'] = True

    # Per-source gain slider. Clamp to [-60, +12] dB
    # at the boundary so junk input can't propagate (defence in depth —
    # the engine also clamps in _apply_source_gain). Engine treats
    # gain_db <= -60 as true mute. Marks stage1 stale so the next
    # render re-runs prep (the gain itself is applied at end of
    # _prep_stage2 in engine/morph.py, not stage1).
    gkey = f"src_{id}_gain_db"
    if gkey in request.form:
        try:
            g = max(-60.0, min(12.0, float(request.form[gkey])))
            if abs(src.get('gain_db', 0.0) - g) > 1e-6:
                src['gain_db'] = g
                s['fx']['stage1_stale'] = True
        except (ValueError, TypeError):
            pass

    if was_upload and request.headers.get('HX-Request') and (
            not request.headers.get('HX-Boosted')
            or request.headers.get('HX-Target')):
        # Return a minimal OOB fragment payload instead of redirecting
        # back through the full /morph render. The client (BROWSE form
        # or drag-drop in app_v2.js) uses hx-select-oob to pick the
        # source-card + sibling cards + action-rail + morph-output
        # IDs out of this payload and OOB-swap them in place.
        #
        # Gated on HX-Request: a non-HTMX
        # client (raw curl, future fallback path) would not be able
        # to render a multi-fragment OOB payload as a standalone
        # page, so we keep the safe redirect contract for them.
        #
        # ALSO gated on "can this client consume fragments?": the wizard's
        # plain boosted upload form targets the id-less <body> (no
        # HX-Target header) and swaps the whole page, so handing IT the
        # fragment payload rendered the bare stacked fragments as the
        # entire UI. Boosted requests only get fragments when they carry
        # an explicit element target (the BROWSE form's HX-Target:
        # source-card-X); target-less boosted navigation falls through to
        # _resp()'s redirect-to-referrer contract instead.
        return render_template('_upload_response.html', **build_context('morph'))
    if request.headers.get('HX-Request') and not request.headers.get('HX-Boosted'):
        # Direct HTMX source-action buttons such as
        # pitch/reverse need a concrete fragment response. A 204 no-op
        # leaves the server state changed but the visible source card
        # stale until the next full-page refresh.
        ctx = build_context('morph')
        source_ctx = next(
            (source for source in ctx['state']['sources']
             if source.get('id') == id),
            None,
        )
        if source_ctx is not None:
            # Owner QA 2026-07-27 — the card alone is not enough. The letter
            # badge is `toggle_enabled`, which is the one control that moves a
            # source in and out of the render set, and #source-tools gates MATCH
            # RMS / MATCH PEAK / ANALYZE on exactly that count. Shipping only
            # the card left the bar asserting a gate it had already stopped
            # failing (or, on disable, one it had started failing). The card
            # forms' hx-select-oob now names #source-tools, so it is appended
            # here for htmx to peel out; a form that does not ask for it simply
            # discards it.
            #
            # Owner report 2026-08-11 — and for toggle_enabled the SIBLING cards
            # are not enough either. Every card's letter badge renders against
            # "how full is the morph": with two sources in, an inactive card's
            # badge is inert and its title says so; free a slot and that badge
            # becomes the control that fills it. Toggling one card changes that
            # answer for the other three, and they were never in the payload —
            # so the card you just freed a slot for kept the markup of a full
            # morph until something else forced a full-page render. This is the
            # same class of bug as the #source-tools omission above, one level
            # out: correct server state, no fragment carrying it back.
            #
            # Only toggle_enabled widens the payload — pitch, REV, gain and trim
            # change nothing outside their own card. Safe for every form in
            # _source_card.html because they all carry
            # `hx-select="#source-card-<id>"`, so htmx takes the one card it
            # asked for by id and discards the rest; the letter form is the only
            # one whose hx-select-oob names the siblings.
            cards = (ctx['state']['sources'] if action == 'toggle_enabled'
                     else [source_ctx])
            return (
                ''.join(
                    render_template(
                        '_source_card.html',
                        source=card,
                        state=ctx['state'],
                    )
                    for card in cards
                )
                + render_template('_source_tools.html', state=ctx['state'])
            )
    return _resp('morph')


# ── Analyze Sources + Level Match (2026-06-19) ────────────────────────────────
# Two explicit, user-controlled Sources-panel utilities. Both are gated to 2-way
# with two active sources (same constraint as Conform — the rules are pairwise).
# Level Match measures the PREVIEW buffer (_apply_source_edits) and nudges the
# per-source gain sliders; Analyze Sources measures a canonical analysis buffer
# (trim + resample, no reverse/gain/LUFS) and recommends FFT/overlap/algorithm.
# Recommend-then-Apply; Apply is guarded by region_hash + a confidence floor and
# is one-step undoable. The brains live in engine/source_analysis.py (non-locked,
# pure, import-only on prematch); this layer is just state plumbing + responses.

def _analysis_pair_keys(s):
    """Ordered active source letters for the pairwise utilities: 2-way slot order
    (so it matches the morph direction) or all loaded corners in 4-way."""
    _recompute_active(s)
    if s.get('channels', 2) == 4:
        return [k for k in ['A', 'B', 'C', 'D']
                if s['sources'][k].get('is_active')]
    return [k for k in (s.get('source_slots') or [])
            if k and s['sources'][k].get('is_active')]


def _analysis_gate(s):
    """Return a warning string if Analyze isn't available, else None.
    Analyze recommends for a PAIR, so it keeps the Conform 2-way +
    two-active-sources requirement. Level Match is
    mode-agnostic and has its own gate below."""
    if s.get('channels', 2) != 2:
        return 'Analyze is 2-way only — switch to 2-way.'
    if len(_analysis_pair_keys(s)) < 2:
        return 'Load and enable two sources before analysing.'
    return None


def _level_match_gate(s):
    """Return a warning string if Level Match isn't available, else None.
    It balances every active source toward one target, so all it needs is
    two of them — the 2-way pair, or the loaded corners in 4-way."""
    if len(_analysis_pair_keys(s)) < 2:
        return 'Load and enable two sources before level-matching.'
    return None


# Pages this helper knows how to re-render in place, keyed by PATH because that
# is what HX-Current-URL carries. Anything not here — a page added later,
# /guide, a referrer we cannot parse — keeps the old hard-refresh contract. An
# unknown page must never be silently replaced with the studio.
#
# `/morph` is deliberately absent: transmutation.py maps the ENDPOINT `morph`
# to `'/'` and there is no `/morph` rule, so matching it would be dead code
# splitting the whitelist across two mechanisms.
_SOFT_REFRESH_PAGES = frozenset(('/', '/effects', '/wizard'))


def _current_page_path():
    """The path of the page the user is looking at, or None.

    HX-Current-URL is htmx's own answer to "what is in the address bar" and
    rides on every htmx request; request.referrer is the non-htmx fallback.

    ⚠ Both are CLIENT-SUPPLIED and only the PATH is trusted, to pick which of
    three known templates to re-render. Forging it selects which page comes
    back to the forger and nothing else: tab binding never reads this header,
    and the one value derived from the query string (fx.active) is only ever
    string-compared against a slot_id, never used to resolve a template or a
    path. Keep it that way — a future page that keys off this needs to
    re-examine the assumption."""
    cur = request.headers.get('HX-Current-URL') or request.referrer or ''
    try:
        return urlsplit(cur).path or None
    except ValueError:
        return None


def _render_current_page(path):
    """Re-render `path` exactly as a GET of it would. None if not re-renderable.

    Mirrors morph_view / effects_view rather than calling them, because those
    read request.args off the CURRENT request — which is a POST to
    /source/level_match or /undo, not a GET of the page. The query string has
    to come from HX-Current-URL or /effects silently loses its open pane."""
    if path == '/':
        return render_template('morph.html', **build_context('morph'))
    if path == '/wizard':
        # wizard_view() takes no request args and publishes the batch-progress
        # flag every wizard render depends on — call it, don't reimplement it.
        return wizard_view()
    if path == '/effects':
        cur = request.headers.get('HX-Current-URL') or request.referrer or ''
        try:
            qs = parse_qs(urlsplit(cur).query, keep_blank_values=True)
        except ValueError:
            qs = {}
        # keep_blank_values mirrors a real GET: `?active=` (blank) stores '',
        # and only an ABSENT param falls back to the compressor — parse_qs
        # drops blanks by default, which had this helper storing 'compressor'
        # where the real view stores ''.
        active = qs.get('active')
        get_state()['fx']['active'] = active[0] if active else 'compressor'
        return render_template('effects.html', **build_context('effects'))
    return None


def _refresh_response():
    """Repaint the whole page after a state change, in place where possible.

    WHY NOT HX-Refresh. That header makes htmx call window.location.reload() —
    a real browser navigation. `transmutation.py::_bind_tab_id` resolves
    per-tab state from the X-TM-Tab header, then ?tab=, then a __tm_tab__ form
    field, and falls back to __legacy_singleton__ with none of them. That
    header is attached by the htmx:configRequest listener in app_v2.js, which
    only fires for HTMX requests — so a navigation GET carries no tab identity,
    the server renders the legacy singleton (in practice an empty studio), the
    browser PAINTS it, and app_v2.js then notices the meta[name=tm-tab]
    mismatch and issues a second full-body GET for the real state. Two renders
    per press, a flash of a different app between them, and fitStage() running
    against each — including an unstyled first paint where a scrollbar can
    appear and change the computed scale. That is the "everything resizes
    slightly" the owner reported for MATCH RMS and UNDO.

    HX-Retarget + HX-Reswap keeps the same granularity — the whole page, which
    was never the wrong scope — in one round trip that carries the tab header.
    The controls this exists for (the algorithms panel in column 2) have no id
    in any OOB set, so a page-level repaint is still the right answer for them.
    """
    if request.headers.get('HX-Request'):
        path = _current_page_path()
        if path in _SOFT_REFRESH_PAGES:
            try:
                html = _render_current_page(path)
            except Exception:
                # ⚠ The state change ALREADY HAPPENED — this helper only
                # decides how to repaint it. A template or view that raises
                # must not turn a completed UNDO into a 500 saying the undo
                # failed. Fall through to the hard-refresh contract, which
                # re-GETs the page and surfaces the same failure honestly, in
                # the one place equipped to show it.
                traceback.print_exc()
                html = None
            if html is not None:
                return (html, 200, {'HX-Retarget': 'body',
                                    'HX-Reswap': 'outerHTML show:no-scroll'})
        # Unknown or unrenderable page: keep the old contract rather than
        # guess. A hard reload is ugly; swapping the wrong page's markup into
        # <body> is a bug.
        return ('', 204, {'HX-Refresh': 'true'})
    return redirect(request.referrer or url_for('morph'))


def _warn(s, msg):
    s['stage1']['_warnings'] = list(s['stage1'].get('_warnings', [])) + [msg]


def _render_refused(s, stage, kind, msg):
    """Record a REFUSED / ABORTED / FAILED render attempt on all three surfaces.

    (Success is filed straight onto the stage's `_outcome` at the point the
    render completes — it has no message to warn about and no log row of its
    own, `record_render_history` already writes that one.)


    `_warn` alone was never enough: it appends to
    `s['stage1']['_warnings']`, which `build_context` publishes and **no
    template rendered** — so `6b7009f` ("Stage-2 refusals must say why") wrote
    its reason into a channel with no screen at the other end and the owner's
    original defect, "RENDER FX does nothing, no reason given", stayed live.

    Three surfaces, one call:
      1. the warning list (unchanged — other readers count it);
      2. the stage's `_outcome`, which the card's fixed-height status line
         paints as `⚠ <headline>` in the slot that already says
         "● Done in 2.1 s" — no new pixels, so nothing on the card moves;
      3. a generation-log row, which carries the message IN FULL.

    Stage-2 messages still go to stage1's warning LIST (that is the existing
    contract — they carry the 'Stage 2 render' prefix so the next Stage-2
    attempt retires them), but the outcome is filed under the stage that
    produced it: the two stages fail independently, and a Stage-2 refusal must
    not overwrite a truthful "Stage 1 done in 2.1 s".
    """
    _warn(s, msg)
    s['stage1' if int(stage) == 1 else 'stage2']['_outcome'] = \
        _ui_state.render_outcome(kind, msg)
    try:
        _ui_state.record_render_failure(s, stage, msg, kind=kind)
    except Exception:
        # Bookkeeping must never turn a refusal into a 500 — the same rule
        # record_render_history is already wrapped by on the success path.
        traceback.print_exc()


def _push_undo(s, kind, label, payload):
    """Append one restorable action, retaining only the newest eight.

    A NEW action invalidates the redo branch. This is the
    standard contract and the only safe one here: a redo entry describes the
    state that existed at the far side of an undo, and once the user has
    changed something else that state is no longer reachable by replaying it.
    Keeping the branch would offer a redo that silently discards whatever was
    done in between.
    """
    stack = list(s.get('undo_stack') or [])
    stack.append({'kind': kind, 'label': label, 'payload': payload})
    s['undo_stack'] = stack[-_UNDO_LIMIT:]
    s['redo_stack'] = []
    s['undo_hint'] = ''


# ─── param-change undo (owner QA 2026-08-09) ─────────────────────────────────
# "Load a source, move ATK, undo → it removes the waveform instead of undoing
# the ATK change." Undo was never wrong: it recorded seven KINDS of action and
# a param edit was not one of them, so the top of the stack was still the
# source load. This makes /set/param an undoable action too.
#
# The unit is the POST, not the value. Sliders commit on drag-release and the
# levers post on change, so one POST is one gesture — a drag that sweeps
# through forty intermediate values is one entry, and a form that posts three
# fields at once is also one. That is the coalescing; there is no timer, so
# the behaviour is deterministic and testable.
#
# The payload is a BEFORE snapshot of every scope `_apply_param` can write,
# diffed after the fact rather than described per parameter. A per-name table
# of "which container does this one live in" would be a second copy of
# `_apply_param`'s dispatch, and duplicated dispatch is this project's
# recurring defect — the diff cannot drift because it does not restate
# anything.
_PARAM_UNDO_SCOPES = ('engine', 'preprocess', 'algorithms', 'output_wet')


def _param_undo_snapshot(s):
    snap = {k: copy.deepcopy(s.get(k)) for k in _PARAM_UNDO_SCOPES}
    # fx.tail_seconds is the one _apply_param target living under a key whose
    # siblings must NOT be snapshotted (the chain, the cached audio).
    snap['fx_tail_seconds'] = (s.get('fx') or {}).get('tail_seconds')
    return snap


def _restore_param_snapshot(s, snap):
    for k in _PARAM_UNDO_SCOPES:
        if k in snap:
            s[k] = copy.deepcopy(snap[k])
    if snap.get('fx_tail_seconds') is not None:
        s.setdefault('fx', {})['tail_seconds'] = snap['fx_tail_seconds']
    s['fx']['stage1_stale'] = True


def _param_undo_label(names):
    """What the UNDO button will say. Short on purpose: it sits in a
    fixed-width slot, and 'conform pitch sensitivity' would ellipsise to
    nothing useful. One name reads as itself; several read as a count."""
    names = [n for n in names if n]
    if not names:
        return 'param'
    if len(names) == 1:
        return names[0].replace('_', ' ')
    return '%d params' % len(names)


def _push_param_undo(s, before, names):
    """Record one param POST, if it changed anything.

    Consecutive edits of the SAME field MERGE — the existing entry already
    holds the state before the run began, so keeping it is what makes undo
    jump back past a nudge-nudge-nudge rather than spending the 8-slot stack
    on one slider. Merging is judged on the field names alone; a different
    action pushes a different kind and ends the run.
    """
    if _param_undo_snapshot(s) == before:
        return                      # nothing moved (clamped to the same value)
    label = _param_undo_label(names)
    stack = list(s.get('undo_stack') or [])
    if stack and stack[-1].get('kind') == 'param_change' \
            and stack[-1].get('payload', {}).get('names') == sorted(names):
        s['redo_stack'] = []
        s['undo_hint'] = ''
        return
    before = dict(before)
    before['names'] = sorted(names)
    _push_undo(s, 'param_change', label, before)


def _capture_undo_payload(s, entry):
    """Build the payload that would restore state BACK to where it is now.

    The mirror of _restore_undo_entry: for each kind, read the same state keys
    that function writes. Undo then becomes symmetric — restoring an entry
    yields a counterpart entry describing what was just overwritten, which is
    exactly a redo step (and redoing yields an undo step again).

    Deriving the shape from _restore_undo_entry rather than from the ~8
    _push_undo call sites is deliberate: restore is the single place that
    defines what a payload MUST contain, so the two cannot drift the way a
    hand-mirrored copy of each call site would. If a new kind is added to
    restore without one here, `_redo_supported` reports it and the undo still
    works — it just does not offer a redo, which is the safe failure.

    Returns None for a kind this cannot mirror.
    """
    kind = entry.get('kind')
    old = entry.get('payload') or {}
    fx = s['fx']
    stale = fx.get('stage1_stale', False)

    if kind == 'source_replace':
        source_id = old.get('source_id')
        if source_id not in s['sources']:
            return None
        return {
            'source_id': source_id,
            'source': copy.deepcopy(s['sources'][source_id]),
            'conform': {
                key: (item.get('conform_status', 'raw'),
                      item.get('conform_note', ''))
                for key, item in s['sources'].items()
            },
            'source_slots': copy.deepcopy(s.get('source_slots')),
            'stage1_ready': s['stage1'].get('ready', False),
            'stage1_warnings': copy.deepcopy(s['stage1'].get('_warnings', [])),
            'stage1_stale': stale,
            'source_analysis': copy.deepcopy(s.get('source_analysis')),
        }

    if kind == 'param_change':
        # The mirror carries the SAME names, so an undo-then-redo run keeps
        # merging under one label instead of splitting into two entries.
        mirror = _param_undo_snapshot(s)
        mirror['names'] = list((old or {}).get('names') or [])
        return mirror

    if kind == 'algorithm_pick':
        return {'algorithms': copy.deepcopy(s['algorithms']),
                'morph_algorithm': s.get('morph_algorithm'),
                'stage1_stale': stale}

    if kind == 'mseg_change':
        return {'mseg': copy.deepcopy(s['engine'].get('mseg')),
                'stage1_stale': stale}

    # 4-way pad path (2026-08-13). Carries `xy_automation` as well as the two
    # envelopes because applying a path TURNS IT ON: undoing back to a state
    # whose envelopes were empty while automation stayed true would leave the
    # 4-way render reading a two-point default nobody asked for.
    if kind == 'xy_change':
        return {'xy_envelopes': copy.deepcopy(
                    s['engine'].get('xy_envelopes') or {'x': [], 'y': []}),
                'xy_automation': s['engine'].get('xy_automation', False),
                'stage1_stale': stale}

    if kind == 'fx_recipe':
        wizard = s.get('wizard') or {}
        return {'chain': copy.deepcopy(fx['chain']),
                'enabled_count': fx.get('enabled_count'),
                'active': fx.get('active'),
                'stage1_stale': stale,
                'wizard_had_preset': 'fx_preset' in wizard,
                'wizard_fx_preset': wizard.get('fx_preset')}

    if kind == 'preset_load':
        return _preset_load_snapshot(s)

    if kind == 'level_match':
        # Mirror only the sources the original entry touched. Capturing every
        # source would make a redo write gains the user never asked this
        # action to change.
        keys = list((old.get('gain_db') or {}).keys())
        return {'gain_db': {k: s['sources'][k]['gain_db']
                            for k in keys if k in s['sources']},
                'stage1_stale': stale,
                'source_analysis': copy.deepcopy(s.get('source_analysis'))}

    if kind == 'analysis_apply':
        return {'fft': s['fft'], 'overlap': s['overlap'],
                'morph_algorithm': s.get('morph_algorithm'),
                'alg_mix': {a['code']: a['mix'] for a in s['algorithms']},
                'stage1_stale': stale,
                'source_analysis': copy.deepcopy(s.get('source_analysis'))}

    if kind == 'auto_trim':
        # Same shape as the forward payload and mirrored the same way as
        # level_match: only the sources the original entry named, so a redo
        # cannot write trims onto a card this action never touched.
        keys = list((old.get('trims') or {}).keys())
        return _auto_trim_payload(s, keys)

    return None


def _preset_load_snapshot(s):
    """Capture exactly the settings a preset load may mutate.

    This intentionally avoids stage audio and source audio bytes. Preset loads
    are settings-only, so the small snapshot is sufficient for an exact undo
    without multiplying potentially large session buffers eight times.
    """
    fx = s['fx']
    return {
        'top': {k: copy.deepcopy(s.get(k)) for k in _PRESET_TOP_LEVEL_KEYS},
        'preprocess': copy.deepcopy(s['preprocess']),
        'engine': copy.deepcopy(s['engine']),
        'algorithms': copy.deepcopy(s['algorithms']),
        'morph_algorithm': s.get('morph_algorithm'),
        'modmatrix': copy.deepcopy(s['modmatrix']),
        # The registry undoes with the routes that name it.
        'modulators': copy.deepcopy(s.get('modulators') or []),
        'source_slots': copy.deepcopy(s.get('source_slots')),
        'source_settings': {
            key: {field: copy.deepcopy(value)
                  for field, value in src.items() if not field.startswith('_')}
            for key, src in s['sources'].items()
        },
        'fx': {
            'chain': copy.deepcopy(fx['chain']),
            'modmatrix': copy.deepcopy(fx.get('modmatrix', {'routes': []})),
            'source_select': fx.get('source', {}).get('select', 'morph'),
            'enabled_count': fx.get('enabled_count'),
            'active': fx.get('active'),
            'summary': copy.deepcopy(fx.get('summary', {})),
            'slot_counter': copy.deepcopy(fx.get('_slot_counter')),
            'stage1_stale': fx.get('stage1_stale', False),
        },
        'active_preset': s.get('active_preset'),
        'preset_name': s.get('preset_name', ''),
        'stage1_warnings': copy.deepcopy(s['stage1'].get('_warnings', [])),
        'source_analysis': copy.deepcopy(s.get('source_analysis')),
    }


def _restore_undo_entry(s, entry):
    """Restore a validated in-memory undo entry."""
    kind = entry.get('kind')
    snap = entry.get('payload') or {}

    if kind == 'source_replace':
        source_id = snap['source_id']
        s['sources'][source_id] = copy.deepcopy(snap['source'])
        for key, values in (snap.get('conform') or {}).items():
            if key in s['sources']:
                s['sources'][key]['conform_status'] = values[0]
                s['sources'][key]['conform_note'] = values[1]
        s['source_slots'] = copy.deepcopy(snap['source_slots'])
        s['stage1']['ready'] = snap['stage1_ready']
        s['stage1']['_warnings'] = copy.deepcopy(snap['stage1_warnings'])
        s['fx']['stage1_stale'] = snap['stage1_stale']
        s['source_analysis'] = copy.deepcopy(snap['source_analysis'])
        _recompute_active(s)
        return

    if kind == 'param_change':
        _restore_param_snapshot(s, snap)
        return

    if kind == 'algorithm_pick':
        s['algorithms'] = copy.deepcopy(snap['algorithms'])
        s['morph_algorithm'] = snap['morph_algorithm']
        s['fx']['stage1_stale'] = snap['stage1_stale']
        return

    if kind == 'mseg_change':
        s['engine']['mseg'] = copy.deepcopy(snap['mseg'])
        s['fx']['stage1_stale'] = snap['stage1_stale']
        return

    if kind == 'xy_change':
        s['engine']['xy_envelopes'] = copy.deepcopy(snap['xy_envelopes'])
        s['engine']['xy_automation'] = snap['xy_automation']
        s['fx']['stage1_stale'] = snap['stage1_stale']
        return

    if kind == 'fx_recipe':
        fx = s['fx']
        for key in ('chain', 'enabled_count', 'active'):
            fx[key] = copy.deepcopy(snap[key])
        fx['stage1_stale'] = snap['stage1_stale']
        wizard = s.setdefault('wizard', {})
        if snap['wizard_had_preset']:
            wizard['fx_preset'] = snap['wizard_fx_preset']
        else:
            wizard.pop('fx_preset', None)
        return

    if kind == 'preset_load':
        for key, value in snap['top'].items():
            s[key] = copy.deepcopy(value)
        for key in ('preprocess', 'engine', 'algorithms',
                    'modmatrix'):
            s[key] = copy.deepcopy(snap[key])
        # .get(): an undo entry captured before the registry
        # existed restores to an empty one, which is what that state had.
        s['modulators'] = copy.deepcopy(snap.get('modulators') or [])
        s['morph_algorithm'] = snap['morph_algorithm']
        s['source_slots'] = copy.deepcopy(snap['source_slots'])
        for key, old_settings in snap['source_settings'].items():
            src = s['sources'][key]
            for field in [f for f in src if not f.startswith('_')]:
                src.pop(field, None)
            src.update(copy.deepcopy(old_settings))
        old_fx = snap['fx']
        fx = s['fx']
        fx['chain'] = copy.deepcopy(old_fx['chain'])
        fx['modmatrix'] = copy.deepcopy(old_fx['modmatrix'])
        fx.setdefault('source', {})['select'] = old_fx['source_select']
        fx['enabled_count'] = old_fx['enabled_count']
        fx['active'] = old_fx['active']
        fx['summary'] = copy.deepcopy(old_fx['summary'])
        if old_fx['slot_counter'] is None:
            fx.pop('_slot_counter', None)
        else:
            fx['_slot_counter'] = copy.deepcopy(old_fx['slot_counter'])
        fx['stage1_stale'] = old_fx['stage1_stale']
        s['active_preset'] = snap['active_preset']
        s['preset_name'] = snap['preset_name']
        s['stage1']['_warnings'] = copy.deepcopy(snap['stage1_warnings'])
        s['source_analysis'] = copy.deepcopy(snap['source_analysis'])
        return

    if kind == 'level_match':
        for key, gain in (snap.get('gain_db') or {}).items():
            if key in s['sources']:
                s['sources'][key]['gain_db'] = float(gain)
        s['fx']['stage1_stale'] = snap['stage1_stale']
        s['source_analysis'] = copy.deepcopy(snap['source_analysis'])
        return

    if kind == 'analysis_apply':
        s['fft'] = snap['fft']
        s['overlap'] = snap['overlap']
        s['morph_algorithm'] = snap['morph_algorithm']
        for code, mix in snap['alg_mix'].items():
            _set_alg_mix(s, code, mix)
        s['fx']['stage1_stale'] = snap['stage1_stale']
        s['source_analysis'] = copy.deepcopy(snap['source_analysis'])
        return

    if kind == 'auto_trim':
        for key, pair in (snap.get('trims') or {}).items():
            if key in s['sources']:
                s['sources'][key]['trim_start'] = float(pair[0])
                s['sources'][key]['trim_end'] = float(pair[1])
        # The length rode along with the trims (auto-trim runs before
        # _autoset_length, which now reads the trimmed duration), so undoing the
        # trims without the length would leave a render length derived from a
        # trim that no longer exists.
        #
        # DERIVED, not restored. The payload is captured before `_autoset_length`
        # has run, so its `length` is the value from before the load — 2.0 on a
        # first upload — and restoring it literally would answer "what was the
        # length a moment ago" when the question is "what is the length of this
        # source now that it is untrimmed again". Re-running the same function
        # the load path runs gives the second answer and cannot drift from it.
        # `length_user_set` is restored FIRST because it is what makes the
        # re-run a no-op for a user who typed a length.
        if snap.get('length_user_set') is not None:
            s['length_user_set'] = bool(snap['length_user_set'])
        if snap.get('length') is not None:
            s['length'] = float(snap['length'])
        _autoset_length(s)
        s['fx']['stage1_stale'] = snap['stage1_stale']
        return

    raise ValueError(f'unknown undo action: {kind}')


def _auto_trim_payload(s, keys):
    """BEFORE/AFTER snapshot for one auto-trim action over `keys`."""
    return {
        'trims': {k: (float(s['sources'][k].get('trim_start', 0.0) or 0.0),
                      float(s['sources'][k].get('trim_end', 1.0)
                            if s['sources'][k].get('trim_end') is not None
                            else 1.0))
                  for k in keys if k in s['sources']},
        'length': float(s.get('length', 0.0) or 0.0),
        'length_user_set': bool(s.get('length_user_set')),
        'stage1_stale': s['fx'].get('stage1_stale', False),
    }


def _apply_auto_trim(src, audio, sr) -> bool:
    """Write detected silence bounds onto one source card. Returns True if the
    trims actually moved.

    Gated on the persisted `auto_trim_silence` preference, read live rather than
    captured, so a toggle takes effect on the next load without a restart.

    Takes the DECODED audio as an argument instead of decoding `_audio_bytes`
    itself: the upload path already has the samples in hand, and decoding them a
    second time on every load would double the cost of the feature for nothing.
    The retro-apply path passes its own decode.
    """
    from engine.ui_state import _APP_SETTINGS
    if not _APP_SETTINGS.get('auto_trim_silence'):
        return False
    try:
        from engine import auto_trim as _at
        bounds = _at.detect_silence_bounds(audio, sr)
        if not _at.is_meaningful(bounds):
            return False
        src['trim_start'], src['trim_end'] = float(bounds[0]), float(bounds[1])
        return True
    except Exception:
        # An untrimmed source is a far smaller problem than a failed upload —
        # the same contract every other best-effort reader on this path keeps.
        return False


def _auto_trim_loaded_sources(s) -> list:
    """Retro-apply auto-trim to every already-loaded source. Returns the keys
    that moved.

    Owner decision 2026-08-14: turning the setting ON applies it to what is
    already on screen, not only to future loads. That is the fewest steps, and
    it is safe precisely because auto-trim writes trim handles rather than
    audio — one undo entry puts every card back.

    Skips sources the user has already trimmed by hand. Overwriting a
    deliberate trim with a detected one is not something an undo entry makes
    acceptable: the user would have to notice it happened first.
    """
    moved = []
    for key, src in sorted((s.get('sources') or {}).items()):
        if not src.get('_audio_bytes'):
            continue
        ts = float(src.get('trim_start', 0.0) or 0.0)
        te = float(src.get('trim_end', 1.0) if src.get('trim_end') is not None else 1.0)
        if ts > 0.001 or te < 0.999:
            continue
        try:
            d, sr = _decode_mono(src['_audio_bytes'])
        except Exception:
            continue
        if _apply_auto_trim(src, d, sr):
            moved.append(key)
    return moved


def _decode_mono(raw):
    d, sr = sf.read(_io.BytesIO(raw))
    if d.ndim > 1:
        # Same energy-preserving downmix as the render ingest — the
        # analysis buffers must hear the mono the render hears.
        d = downmix_mono(d)
    return d.astype(np.float64), int(sr)


def _resolve_analysis_buffers(s, keys):
    """Canonical analysis buffers: reverse-aware TRIM + resample to SR_TARGET.
    Deliberately NO reverse-flip (spectral content is direction-agnostic), NO
    gain, NO pitch/ADSR, NO LUFS — so the recommendation reflects raw content and
    Level Match's job (raw level mismatch) stays visible."""
    out = {}
    for k in keys:
        src = s['sources'][k]
        try:
            d, sr = _decode_mono(src['_audio_bytes'])
            d = _reverse_aware_trim(d, src)
            if sr != SR_TARGET and len(d) > 1:
                from scipy.signal import resample_poly
                g = math.gcd(int(sr), int(SR_TARGET))
                d = resample_poly(d, SR_TARGET // g, sr // g)
        except Exception:
            traceback.print_exc()
            d = np.zeros(1)
        out[k] = np.asarray(d, dtype=np.float64)
    return out


def _level_match_response():
    """Fragment payload for Level Match, or the page-level fallback.

    Level Match needs no whole-page repaint — every surface it touches has an
    id — so it answers like every other source-panel control.

    ⚠ THE GATE IS NOT `HX-Request` ALONE, and the reason is a live second
    caller: `_wizard_step_single_1.html` has its own MATCH LOUDNESS form
    posting to this route with no hx-post and no hx-target, so
    `<body hx-boost="true">` boosts it. A bare HX-Request gate matches it and
    htmx swaps 56 KB of stacked studio fragments into the WIZARD's body — no
    .viewport, no .stage, fitStage() bails, and the app renders unwrapped with
    only a nav or a reload to recover. This is the same gate `source_action()`
    already carries, for the same reason, in the same words: boosted-with-no-
    target is a page navigation and gets a page.

    A non-HTMX caller (curl, a future no-JS path) cannot render stacked
    fragments as a page either, and keeps the redirect contract."""
    if request.headers.get('HX-Request') and (
            not request.headers.get('HX-Boosted')
            or request.headers.get('HX-Target')):
        return render_template('_level_match_response.html',
                               **build_context('morph'))
    return _refresh_response()


def level_match_sources():
    """POST /source/level_match — match the active sources' RMS (or peak) by
    nudging the per-source gain sliders: the 2-way pair, or all loaded corners
    in 4-way. Snapshots gain in the bounded tab undo stack."""
    s = get_state()
    warn = _level_match_gate(s)
    if warn:
        _warn(s, warn)
        # Nothing changed, so repaint nothing. `_warn` appends to
        # stage1['_warnings'], which NO template renders — the dot that showed
        # it was retired deliberately (see the note in _morph_output_panel.html
        # about `stage1.outcome` vs `stage1.warnings`). Answering with a
        # six-panel repaint that alters not one pixel is pure waste, and the
        # old full page reload was worse. This path is defensive anyway: the
        # buttons carry `disabled` whenever the gate would fire, so reaching it
        # means a stale tab or a hand-made POST.
        #
        # ⚠ If warnings ever get a surface again, this must go back to
        # returning that surface — a silent refusal is only correct while the
        # refusal has nowhere to be seen.
        #
        # ⚠ HTMX ONLY. A first draft returned a bare 204 to everyone and broke
        # the four-caller contract: a plain form POST answered 204 leaves the
        # browser sitting on the page it posted from with no navigation, which
        # is not a no-op, it is a dead form. The no-JS path keeps its redirect.
        if request.headers.get('HX-Request'):
            return ('', 204, {})
        return redirect(request.referrer or url_for('morph'))
    mode = 'peak' if request.form.get('mode') == 'peak' else 'rms'
    keys = _analysis_pair_keys(s)
    # Measure the SOURCE level — trim (reverse-aware) applied, per-source gain
    # EXCLUDED — so every match recomputes from the base. Measuring the already-
    # gained preview buffer made alternating RMS↔PEAK presses compound off the
    # prior result instead of the source, ratcheting the gain (owner report
    # 2026-06-19). Reverse flip is a no-op for RMS/peak so it's skipped.
    base_levels, prior_gain = {}, {}
    for k in keys:
        src = s['sources'][k]
        try:
            d, _sr = _decode_mono(src['_audio_bytes'])
            d = _reverse_aware_trim(d, src)          # trim region only — no gain
        except Exception:
            traceback.print_exc()
            d = np.zeros(1)
        base_levels[k] = _sa.measure_level(d, mode)
        prior_gain[k] = float(src.get('gain_db', 0.0) or 0.0)
    # Zero "current" → the plan returns the ABSOLUTE gain that hits the target
    # from the source level, independent of whatever gain is set right now.
    plan, warns = _sa.level_match_plan(base_levels, {k: 0.0 for k in keys}, mode=mode)
    if plan:
        _push_undo(s, 'level_match', 'level match', {
            'gain_db': {k: prior_gain[k] for k in keys},
            'stage1_stale': s['fx'].get('stage1_stale', False),
            'source_analysis': copy.deepcopy(s.get('source_analysis')),
        })
        for k, p in plan.items():
            s['sources'][k]['gain_db'] = p['new_gain_db']
        s['fx']['stage1_stale'] = True
        s['source_analysis'] = None
    for w in warns:
        _warn(s, w)
    return _level_match_response()


def analyze_sources():
    """POST /source/analyze — recommend FFT/overlap/algorithm for the active
    pair. Stores the recommendation (with analysis_id + region_hash) in state and
    returns the collapsible analysis panel fragment."""
    s = get_state()
    warn = _analysis_gate(s)
    if warn:
        s['source_analysis'] = None
        return render_template('_source_analysis_panel.html',
                               analysis_error=warn, **build_context('morph'))
    keys = _analysis_pair_keys(s)[:2]
    bufs = _resolve_analysis_buffers(s, keys)
    ka, kb = keys
    rec = _sa.recommend(bufs[ka], bufs[kb], SR_TARGET, (ka.lower(), kb.lower()))
    rec['analysis_id'] = uuid4().hex
    rec['region_hash'] = _sa.region_hash(s)
    rec['pair'] = [ka, kb]
    rec['applied'] = False
    s['source_analysis'] = rec
    return render_template('_source_analysis_panel.html',
                           **build_context('morph'))


def apply_analysis_recommendation():
    """POST /source/analyze/apply — write the recommended FFT/overlap (quality →
    CUSTOM) and primary algorithm. Guarded by the confidence floor + region_hash;
    snapshots the prior render params in the bounded undo stack. Success → HX-Refresh so
    the utility bar + algorithms panel repaint."""
    s = get_state()
    rec = s.get('source_analysis')
    ok, reason = _sa.apply_allowed(rec)
    if not ok:
        return render_template('_source_analysis_panel.html',
                               analysis_error=reason, **build_context('morph'))
    # The id check was
    # skippable by simply omitting the field — fail closed instead. The
    # template always posts analysis_id, so only stale DOM / non-template
    # callers are refused.
    posted_id = (request.form.get('analysis_id') or '').strip()
    if not posted_id or (rec.get('analysis_id') and posted_id != rec['analysis_id']):
        return render_template('_source_analysis_panel.html',
                               analysis_error='Re-analyze first — selection changed.',
                               **build_context('morph'))
    if rec.get('region_hash') != _sa.region_hash(s):
        return render_template('_source_analysis_panel.html',
                               analysis_error='Re-analyze first — trim or source changed.',
                               **build_context('morph'))
    # Undo snapshot (render params + algorithm membership).
    _push_undo(s, 'analysis_apply', 'analysis apply', {
        'fft': s['fft'], 'overlap': s['overlap'],
        'morph_algorithm': s.get('morph_algorithm'),
        'alg_mix': {a['code']: a['mix'] for a in s['algorithms']},
        'stage1_stale': s['fx'].get('stage1_stale', False),
        'source_analysis': copy.deepcopy(s.get('source_analysis')),
    })
    # FFT/overlap through the same central clamps as set_globals.
    s['fft'] = _finite_int(rec.get('recommended_fft'),
                           _FFT_MIN, _FFT_MAX, s['fft'])
    s['overlap'] = _finite_int(rec.get('recommended_overlap'),
                               _OVERLAP_MIN, _OVERLAP_MAX, s['overlap'])
    # Primary algorithm via the same single-select logic as set_algorithm.
    key = (rec.get('recommended_algorithms', {}).get('primary') or '').lower()
    code = next((a['code'] for a in s['algorithms']
                 if (a.get('engine_key') or '').lower() == key), None)
    if code:
        for a in s['algorithms']:
            _set_alg_mix(s, a['code'], 1.0 if a['code'] == code else 0.0)
        s['morph_algorithm'] = code
    s['fx']['stage1_stale'] = True
    rec['applied'] = True
    return _refresh_response()


def _step_history(s, from_key, to_key, verb):
    """Pop one entry off `from_key`, restore it, push its counterpart onto
    `to_key`. Undo and redo are the same operation in opposite directions.

    The counterpart is captured BEFORE the restore, because after it the
    overwritten state is gone. If _capture_undo_payload cannot mirror the
    kind, the restore still happens and the opposite stack simply does not
    grow — a missing redo is a far better failure than a redo that restores
    a half-built payload.
    """
    stack = list(s.get(from_key) or [])
    if not stack:
        s['undo_hint'] = f'Nothing to {verb}.'
        return _refresh_response()
    entry = stack[-1]
    counterpart = _capture_undo_payload(s, entry)
    try:
        _restore_undo_entry(s, entry)
    except Exception as exc:
        traceback.print_exc()
        s['undo_hint'] = f'{verb.capitalize()} could not be completed.'
        _warn(s, f'{verb.capitalize()} failed: {exc}')
        return _refresh_response()
    # Stepping back or forward
    # over a preset load or a wizard treatment swaps the effect chain, so the
    # cached FX render no longer belongs to what is on screen. The forward
    # routes invalidate; undo and redo have to as well, or they hand back the
    # other chain's audio under this chain's name.
    if entry.get('kind') in ('preset_load', 'fx_recipe'):
        _invalidate_stage2(s)
    s[from_key] = stack[:-1]
    if counterpart is not None:
        other = list(s.get(to_key) or [])
        other.append({'kind': entry.get('kind'),
                      'label': entry.get('label', 'last action'),
                      'payload': counterpart})
        s[to_key] = other[-_UNDO_LIMIT:]
    label = entry.get('label', 'last action')
    s['undo_hint'] = ('Undid %s.' if verb == 'undo' else 'Redid %s.') % label
    return _refresh_response()


def undo_last_action():
    """POST /undo — restore the newest action in this tab, if any.

    This used to clear the overwritten state outright. It now
    banks it on the redo stack first. Note that _push_undo clears the redo
    stack, so redo is only ever offered on an unbroken chain of undos.
    """
    return _step_history(get_state(), 'undo_stack', 'redo_stack', 'undo')


def redo_last_action():
    """POST /redo — reapply the newest undone action in this tab, if any.

    Owner call 2026-08-02: "if undo exists then redo should also exist."
    Symmetric with undo by construction (see _step_history), so redoing pushes
    an undo entry back and the two can be alternated indefinitely.
    """
    return _step_history(get_state(), 'redo_stack', 'undo_stack', 'redo')


def undo_last_analysis():
    """Legacy route target retained for old/stale DOM; uses the shared stack."""
    return undo_last_action()


# The original guard was check-then-register:
# is_busy() at route entry, begin_render() after parameter prep, so two
# simultaneous requests could both observe "not busy" and both register,
# orphaning one token (the original defect, just narrowed). This mutex makes
# the check+register a single atomic step. It lives HERE (route layer)
# so render_cancel.py can keep its existing API —
# every render registration in the app goes through these two routes.
_render_claim_lock = _threading.Lock()


def _try_begin_render(tab_id=None):
    """Atomically claim the tab's render slot. Returns the fresh token, or
    None if a render is already registered for this tab (including one
    whose cancel was requested but hasn't completed)."""
    with _render_claim_lock:
        if _render_cancel.is_busy(tab_id):
            return None
        return _render_cancel.begin_render(tab_id)


# ── The morph cache ──────────────────────────────────────────────
# The ONE render route (render_one, below) has to run the FX chain without
# re-running the morph when only FX changed. That needs an answer to "is the
# cached Stage-1 audio still the audio the CURRENT settings would produce?"
#
# ⚠ The app already has a hand-maintained answer — `s['fx']['stage1_stale']`,
# set True at 36 separate sites. This deliberately does NOT use it. One
# forgotten setter there costs a warning badge; one forgotten setter feeding a
# CACHE serves the user audio that does not match the controls, silently. That
# is the one defect class this project exists not to have.
#
# So the key is DERIVED from the morph's actual arguments instead: the exact
# four values handed to SpectralMorpher(params).process(sources, source_params,
# mod_routes). Same inputs to a deterministic function give the same output, so
# a matching fingerprint is a proof rather than a promise, and a new morph input
# invented later is covered without anyone remembering to flag it.
#
# The morph's determinism is a maintained property of this repo, not an
# assumption — see the PCA `random_state` seeding (
# where an unseeded solver made two 20 s renders differ in 100% of samples) and
# the byte-identity tests over the engine roster.
def _morph_fingerprint(sources, params, source_params, mod_routes):
    """A hash of everything the morph consumes. Any change to any argument
    changes this; nothing else does."""
    h = _hashlib.blake2b(digest_size=16)

    def feed(tag, payload):
        h.update(tag.encode('utf-8'))
        h.update(b'\x00')
        h.update(payload)
        h.update(b'\x01')

    # Audio first: keys sorted so dict ordering cannot move the hash, and the
    # dtype/shape fed alongside the raw bytes so two different arrays can never
    # share a buffer-level spelling.
    for k in sorted(sources):
        d, sr = sources[k]
        arr = np.ascontiguousarray(d, dtype=np.float64)
        feed('src:' + k, f'{sr}|{arr.dtype.str}|{arr.shape}'.encode('utf-8'))
        feed('buf:' + k, arr.tobytes())

    # `default=repr` keeps this total: a value json cannot encode still lands in
    # the hash rather than raising, so an input added later degrades to
    # "conservatively different" instead of crashing the render. numpy scalars
    # and arrays reach it via .tolist() first so their repr is stable.
    def _plain(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        return repr(o)

    for tag, obj in (('params', params), ('source_params', source_params),
                     ('mod_routes', mod_routes)):
        feed(tag, json.dumps(obj, sort_keys=True, default=_plain,
                             separators=(',', ':')).encode('utf-8'))
    return h.hexdigest()


def _morph_cache_state(s):
    """(is_current, fingerprint) for the CURRENT settings.

    is_current is True only when Stage 1 holds finished audio AND that audio
    was produced by exactly these inputs. Returns the fingerprint either way so
    a caller that goes on to render can store it without recomputing.

    Returns (False, None) when there is nothing renderable — no active sources
    or no live algorithm. Those are render_stage_1's refusals to make and word;
    this only reports that the cache cannot be claimed to be current.
    """
    sources = _build_sources(s)
    if not sources or not _ui_state.live_algorithms(s):
        return False, None
    fp = _morph_fingerprint(
        sources, _build_morph_params(s), _build_source_params(s),
        _compile_mod_routes(s, 'morph', s['length'], []))
    stage1 = s['stage1']
    fresh = bool(stage1.get('ready') and stage1.get('_audio_bytes')
                 and stage1.get('_morph_fingerprint') == fp)
    return fresh, fp


def render_stage_1():
    s = get_state()
    # One render owner per tab. begin_render()
    # REPLACES the tab's cancel token, so a second overlapping render orphans
    # the first: ABORT then only reaches the newer request, and whichever
    # finishes last silently overwrites shared stage1/stage2 state (an older
    # render can clobber a newer result). Reject the overlap up front instead.
    # is_busy() stays True until the running (or aborting) render's finally
    # actually releases the token, so "cancel requested" correctly still
    # refuses until cancel COMPLETES. Guard sits before the warning-retire
    # below so a rejected request can't wipe the live render's warnings.
    if _render_cancel.is_busy():
        # The outcome IS overwritten here while another render runs, and that
        # is deliberate: the click the user just made was refused, and saying
        # so is the point. Nothing is lost — the running render sets its own
        # outcome when it finishes, and the refusal keeps a permanent log row.
        _render_refused(
            s, 1, 'refused',
            'A render is already running in this tab — wait for it '
            'to finish (or ABORT it) before starting another.')
        return redirect(request.referrer or url_for('morph'))
    # CLAIM THE SLOT BEFORE PREPARING.
    # The claim used to sit below source preparation (_build_sources decodes,
    # trims, resamples and pitch-shifts every source — seconds on long
    # files). ABORT pressed in that window found no registered token,
    # returned ok, and the render ran on to the end. Claiming first gives
    # ABORT something to set from the first moment; the claimed body checks
    # the token before the morph starts.
    #
    # Deliberately NOT a "pending abort" flag: a flag that outlives the
    # request would let an idle ABORT click kill the NEXT render. The token
    # belongs to this request and is released in the `finally` on every path
    # out, the early refusals included.
    #
    # Atomic claim: the entry-guard above is a fast-path
    # courtesy check; THIS is the authoritative, race-free registration.
    tok = _try_begin_render()
    if tok is None:
        _render_refused(
            s, 1, 'refused',
            'A render is already running in this tab — wait for it '
            'to finish (or ABORT it) before starting another.')
        return redirect(request.referrer or url_for('morph'))
    try:
        return _render_stage_1_claimed(s, tok)
    finally:
        _render_cancel.end_render(tok)


def _render_stage_1_claimed(s, tok):
    """render_stage_1's body, run while `tok` holds this tab's render slot.
    The caller releases the slot; nothing in here may."""
    # 2026-07-11 owner QA — warnings are gated by renders: starting a new
    # render retires everything the previous render (and the actions
    # between renders) surfaced, so the panel only ever describes the
    # CURRENT result. Without this, failure paths and action warnings
    # (slot refusals, conform, level match) accumulated until manually
    # dismissed, with no way to tell which render produced them.
    s['stage1']['_warnings'] = []
    stereo_notices = []
    sources = _build_sources(s, stereo_notices)
    if not sources:
        # The no-sources early
        # return previously left a prior successful Stage-1 state intact
        # (ready=True, _audio_bytes set), which Stage 2 would then
        # silently re-process. Apply the same clear+warning the failure
        # paths below use, so the "no sources to render" outcome is
        # treated as a Stage-1 failure for downstream-state purposes.
        s['stage1']['ready'] = False
        s['stage1']['_audio_bytes'] = None
        _render_refused(s, 1, 'refused', 'No active sources to render.')
        return redirect(request.referrer or url_for('morph'))

    # Owner decision 2026-07-28 — with every algorithm MIX at 0.00 there is
    # nothing to render, so refuse and say so. The state-layer fix had made
    # this case render the PICKED engine, which was more honest than the old
    # silent fall-through to a literal 'stft' but was still a substitution:
    # the user turned everything off and the app chose something anyway.
    # Same shape as the no-sources refusal directly above (clear Stage 1,
    # warn, redirect) so a refused render cannot leave a stale ready=True
    # buffer for Stage 2 to re-process. Studio only by construction —
    # batch_runner builds its own params with alg_mix={algo: 1.0}, so it
    # cannot reach this state.
    if not _ui_state.live_algorithms(s):
        s['stage1']['ready'] = False
        s['stage1']['_audio_bytes'] = None
        _render_refused(
            s, 1, 'refused',
            'No algorithms active — raise at least one algorithm MIX above '
            '0 to render.')
        return redirect(request.referrer or url_for('morph'))

    params = _build_morph_params(s)
    source_params = _build_source_params(s)
    # Compute the fingerprint from the SAME four locals the morph is about to
    # consume, three lines below, so it cannot describe a different render.
    # Stored only on success; every failure path clears it with the bytes.
    # Compile the store's addressable routes into the
    # embedded-spec shape the engine consumes, converting each LFO's rate_hz
    # into cycles over THIS render's length (the one place length is known;
    # synth_lfo stays length-blind by design). Ceiling clamps warn into
    # compile_warnings, which join the render warnings below.
    compile_warnings = []
    mod_routes = _compile_mod_routes(s, 'morph', s['length'], compile_warnings)

    t0 = time.time()
    try:
        # ABORT pressed while the sources were being prepared.
        # Raised here, inside the try, so it takes the same `aborted` path
        # as an abort mid-morph: Stage 1 cleared, the card says aborted, and
        # no morpher is ever constructed.
        if tok.is_set():
            raise RenderAborted()
        morpher = SpectralMorpher(params, cancel=tok)
        out, sr, warnings, source_envelopes = morpher.process(
            sources, source_params, mod_routes)
        warnings = (_downmix_warning_messages(stereo_notices)
                    + compile_warnings + list(warnings))

        # The limiter now runs INSIDE process():
        # re-limiting here shaped every peak above 0.95 through the tanh knee
        # a second time on every render. Read the engine's stats instead.
        limit_stats = getattr(morpher, 'limit_stats', None) or {
            'samples': 0, 'percent': 0.0, 'input_peak': 0.0, 'threshold': 0.95}
        if limit_stats['samples']:
            warnings.append(
                'Stage 1 soft limiter shaped {samples} sample(s) '
                '({percent:.3f}%; input peak {input_peak:.3f}) above 0.95.'.format(
                    **limit_stats))

        buf = _io.BytesIO()
        sf.write(buf, out.astype(np.float32), sr, format='WAV', subtype='FLOAT')
        audio_bytes = buf.getvalue()

        elapsed = time.time() - t0
        peak = float(np.max(np.abs(out)))
        rms = float(np.sqrt(np.mean(out ** 2) + 1e-14))
        dc  = float(np.mean(out)) if len(out) else 0.0
        clipped = int(np.sum(np.abs(out) >= 0.999))
        peak_db = 20 * np.log10(max(peak, 1e-12))
        rms_db = 20 * np.log10(max(rms, 1e-12))

        s['stage1'].update({
            'ready': True,
            'elapsed': round(elapsed, 2),
            'length': len(out) / sr,
            # 2026-07-11 owner QA — honest amplitude, no visual peak-
            # normalisation. Bars now agree with what a DAW shows.
            'output_waveform': waveform_bars(audio_bytes, normalize=False),
            'peak': round(peak_db, 1),
            'rms': round(rms_db, 1),
            'dc': round(dc, 4),
            'clipped': clipped,
            'limited': limit_stats['samples'],
            '_audio_bytes': audio_bytes,
            '_render_time': time.time(),
            '_warnings': warnings,
            '_morph_fingerprint': _morph_fingerprint(
                sources, params, source_params, mod_routes),
            '_source_envelopes': source_envelopes,
            '_mod_routes': list(mod_routes),
            # The card's status line reads this,
            # so a success has to clear whatever the last refusal left there.
            '_outcome': _ui_state.render_outcome('ok', ''),
        })
        # Generation log: settings + metrics only, never a second audio
        # payload.
        #
        # `warnings` (the LIST) replaces
        # `len(warnings)`. The count alone was all any surface could show, and
        # `N warn` in the log was the only place render warnings appeared at
        # all; the row now carries the text so the ±24 dB energy-match rescue
        # notice, the non-finite frame repairs and the engine STFT-fallback
        # notices reach a screen for the first time.
        try:
            _ui_state.record_render_history(
                s, duration=s['stage1']['length'], peak=s['stage1']['peak'],
                rms=s['stage1']['rms'], warnings=warnings)
        except Exception:
            # A bookkeeping failure must never invalidate completed audio.
            traceback.print_exc()
        s['fx']['stage1_stale'] = False
        s['sample_rate'] = sr
        # A new morph retires the FX
        # render of the OLD one. Nothing did this: the card prefers a ready
        # Stage 2 (`_has_fx`), so after a re-render Play, Save, Send and a
        # slot hold all kept using the previous morph's effected output while
        # the status line said "Done". Invalidated outright rather than
        # marked stale: `_invalidate_stage2` is what every FX route already
        # does, and every reader already handles "no Stage 2".
        #
        # NOT when Stage 2 was built from a source or a loaded clip — that
        # render does not depend on the morph, so a new morph leaves it true.
        # Restoring from the generation log is settings-only and does not
        # pass through here (tests/test_render_history.py pins that).
        if _stage2_came_from_the_morph(s):
            _invalidate_stage2(s)
        # Fold this real render's measured time into the
        # per-algorithm render-time EMA (persisted in settings.json) so the
        # under-RENDER estimate self-calibrates to this machine. Best-effort:
        # render_estimate.record swallows any failure internally, but guard
        # here too — a settings write must never sink a successful render.
        try:
            render_estimate.record(s, elapsed)
        except Exception:
            pass
        # Refresh the effects source card so a 'morph' selection
        # populates from this fresh Stage-1 output.
        _refresh_fx_source_display(s)
    except RenderAborted:
        # Clear ready + _audio_bytes on failure so Stage 2
        # cannot silently reuse stale bytes from a previous successful
        # render. Previous behaviour: ready stayed True from prior
        # success; _audio_bytes survived; render_stage_2 guard only
        # checked bytes-truthiness and would process the old audio.
        s['stage1']['ready'] = False
        s['stage1']['_audio_bytes'] = None
        _render_refused(s, 1, 'aborted', 'Render aborted by user.')
    except Exception as e:
        traceback.print_exc()
        # Surface failures in the UI so they cannot go unnoticed.
        # The user now sees the error
        # text in the Stage 1 warnings panel without checking stderr.
        # Also clear ready + bytes (see RenderAborted note above).
        s['stage1']['ready'] = False
        s['stage1']['_audio_bytes'] = None
        _render_refused(s, 1, 'failed',
                        f'Stage 1 render failed: {type(e).__name__}: {e}')

    return redirect(request.referrer or url_for('morph'))


def _resolve_fx_input(s):
    """Resolve the Stage-2 input bytes from the effects source
    card. Returns (bytes_or_None, label). An external drop (user_bytes)
    overrides the selector; otherwise `select` chooses morph output / a raw
    source A-D / the previous FX output (feedback)."""
    cfg = s['fx'].get('source', {})
    if s.get('_fx_source_bytes'):
        return s['_fx_source_bytes'], (cfg.get('filename') or 'loaded clip')
    sel = cfg.get('select', 'morph')
    if sel == 'source':
        # Prompt state. No bytes and a label the caller can show.
        return None, 'no source chosen'
    if sel in ('A', 'B', 'C', 'D'):
        # Feed the CONFIGURED source (reverse/gain/trim),
        # matching the preview, not the raw uploaded file.
        return _processed_source_bytes(s['sources'].get(sel, {})), f'Source {sel}'
    if sel == 'fx':
        # Feedback: process the previous FX output again.
        prior = s['stage2'].get('_audio_bytes')
        if prior:
            return prior, 'FX Output'
        # The fallback is still right (there is nothing
        # else to feed on the first pass), but it used to return the morph
        # bytes under the label 'FX Output'. The source card draws its
        # waveform from whatever this returns, so the card showed the MORPH
        # while the selector read "FX Output (feedback)" and nothing said the
        # feedback loop had not closed yet. Name what is actually being fed;
        # `_feedback_fell_back` lets the card and the render disclose it.
        return s['stage1'].get('_audio_bytes'), 'Morph Output (no FX yet)'
    # default: morph output
    return s['stage1'].get('_audio_bytes'), 'Morph Output'


def render_stage_2():
    s = get_state()
    # Same one-render-owner-per-tab guard as
    # render_stage_1 (the token registry is shared per tab, so this also
    # rejects Stage 2 while Stage 1 is still rendering, and vice versa).
    if _render_cancel.is_busy():
        _render_refused(
            s, 2, 'refused',
            'A render is already running in this tab — wait for it '
            'to finish (or ABORT it) before starting another.')
        return redirect(request.referrer or url_for('effects'))
    # A new Stage-2 render un-pins the output view. Someone who parked
    # the card on Stage 1 to compare, then rendered again, wants to see what
    # they just made; leaving the pin would make the render look like it did
    # nothing.
    s['output_view'] = 'auto'
    # 2026-07-11 owner QA — retire prior Stage-2 warnings on a new
    # Stage-2 attempt (they all carry the 'Stage 2 render' prefix), but
    # keep Stage-1 warnings: they still describe the morph output this
    # render is consuming.
    s['stage1']['_warnings'] = [
        w for w in (s['stage1'].get('_warnings') or [])
        if not str(w).startswith('Stage 2 render')]
    # The Stage-2 input is whatever the effects source card
    # points at (morph output by default). The stale-guard is
    # preserved for the default morph path (require ready + bytes); other
    # inputs just require their resolved bytes to exist.
    cfg = s['fx'].get('source', {})
    sel = cfg.get('select', 'morph')
    # The external-clip override lives at
    # s['_fx_source_bytes'], not cfg['user_bytes'] (a key that never existed, so
    # this guard always ran the morph-readiness check). With a loaded clip and
    # no morph yet, that wrongly redirected away instead of rendering the clip.
    # Check the real override key so a loaded clip skips the morph stale-guard.
    if not s.get('_fx_source_bytes') and sel == 'morph':
        if not s['stage1'].get('ready') or not s['stage1']['_audio_bytes']:
            # Owner QA 2026-08-09: "render fx just does nothing - no reason
            # given". This branch was a bare redirect. An earlier change added
            # reasons for the SOURCE-with-nothing-chosen and empty-slot
            # refusals in the block immediately BELOW it and missed the one
            # directly above — and this is the most reachable of the three,
            # because MORPH ▸ FX is the default and a fresh tab has no
            # Stage 1. Same 'Stage 2 render' prefix as the others so the
            # next attempt retires it with them.
            #
            # `_warn` here was NOT a fix: the
            # list it appends to had no display surface, so this reason never
            # reached a screen and the owner's "RENDER FX does nothing, no
            # reason given" survived its own repair. `_render_refused` is what
            # closes it. This is the most reachable of the three refusals
            # (MORPH ▸ FX is the default and a fresh tab has no Stage 1).
            _render_refused(
                s, 2, 'refused',
                'Stage 2 render needs a morph: MORPH ▸ FX is selected '
                'but Stage 1 has not been rendered yet. Render the '
                'morph first, or switch to SOURCE ▸ FX to run the '
                'chain on a source.')
            return redirect(request.referrer or url_for('effects'))
    # Say so BEFORE rendering, not after. Selecting
    # feedback on the first pass silently processed the morph output; the
    # result is legitimate, but the user asked for a feedback pass and did not
    # get one. 'Stage 2 render' prefix so the next Stage-2 attempt retires it
    # along with the other Stage-2 warnings.
    if _feedback_fell_back(s):
        _warn(s, 'Stage 2 render used the morph output: FEEDBACK was selected '
                 'but there is no previous FX render to feed back yet. Render '
                 'once, then FEEDBACK will process that result.')
    # Where this render's input comes from, decided
    # here because the answer for a feedback pass is "wherever the render it
    # feeds on came from", and that render is about to be overwritten.
    if s.get('_fx_source_bytes'):
        _root = 'clip'
    elif sel in ('A', 'B', 'C', 'D'):
        _root = 'source'
    elif sel == 'fx' and s['stage2'].get('_audio_bytes'):
        _root = s['stage2'].get('_root', 'morph')
    else:
        _root = 'morph'
    input_bytes, _input_label = _resolve_fx_input(s)
    if not input_bytes:
        # A refusal with no reason is the defect this replaces.
        # The SOURCE-with-nothing-chosen case is reachable in one click, and
        # an empty source slot is reachable in two, so both say which.
        if sel == 'source':
            _render_refused(
                s, 2, 'refused',
                'Stage 2 render needs a source: SOURCE ▸ FX is '
                'selected but no source is chosen yet.')
        elif sel in ('A', 'B', 'C', 'D'):
            _render_refused(
                s, 2, 'refused',
                f'Stage 2 render needs audio in Source {sel} — that '
                f'slot is empty.')
        else:
            # Every other `select` that resolves to no bytes. Previously this
            # fell through with NO warning at all, which is the same silent
            # refusal one branch up — and the fallthrough is reachable via the
            # feedback path when the prior FX render produced nothing.
            _render_refused(
                s, 2, 'refused',
                'Stage 2 render found no audio to process — check the '
                'render source above.')
        return redirect(request.referrer or url_for('effects'))

    # Register a cancel token for Stage-2 so the
    # ABORT button works during FX rendering AND the progress bar
    # reads percent-complete instead of jumping 0→100 on return.
    # Same begin/finally/end pattern as render_stage_1 above.
    # Atomic claim — see _try_begin_render.
    tok = _try_begin_render()
    if tok is None:
        _render_refused(
            s, 2, 'refused',
            'A render is already running in this tab — wait for it '
            'to finish (or ABORT it) before starting another.')
        return redirect(request.referrer or url_for('effects'))
    try:
        audio, sr = sf.read(_io.BytesIO(input_bytes))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # The effects source card's amplitude envelope (the
        # 'SRC' mod source). Computed from the resolved Stage-2 input, so it
        # follows the sound's natural shape, letting the FX matrix
        # self-modulate on the morph output (or whatever the card points at).
        # This survived the playback-ADSR cut untouched: it was
        # never the ADSR curve, it is the INPUT's own envelope and was always
        # computed before the ADSR was applied.
        _src_env = compute_envelope(audio, sr)

        fx_params = {}
        routing = []
        for item in s['fx']['chain']:
            if not item['bypassed'] and not item.get('hidden'):
                slot_id = item.get('slot_id') or item['id']
                effect_type = item.get('effect_type') or slot_id
                routing.append(slot_id)
                p = dict(item['params'])
                if effect_type == 'compressor':
                    p = {'threshold': p['thr'], 'ratio': p['ratio'], 'knee': p['knee'],
                         'attack': p['atk'], 'release': p['rel'], 'auto_gain': p['auto_gain']}
                elif effect_type == 'filter':
                    # `q` is stored in state (preset compatibility) but
                    # deliberately NOT translated to Stage-2 params — the
                    # Butterworth path has no resonance term. The pane disables
                    # the Q field and discloses this.
                    #
                    # ⚠ `slope: 12` IS THE DESIGN ORDER, NOT THE DELIVERED
                    # SLOPE, and it differs between the two filter paths.
                    # RELABEL, do not refit. `slope=12` -> order 2 in
                    # effects.py, and the static path applies it with
                    # `sosfiltfilt` (forward + backward), which doubles it.
                    # Measured at fc=1 kHz, impulse CENTRED (an impulse at
                    # index 0 is pathological for filtfilt edge padding and
                    # gives garbage):
                    #
                    #   static    (sosfiltfilt)  −6.0 dB @fc  −24.8 @2k  →  24 dB/oct
                    #   modulated (sosfilt)      −3.0 dB @fc  −12.4 @2k  →  12 dB/oct
                    #
                    # So the mode switch alone is +12.4 dB at 2 kHz and
                    # +24.6 dB at 4 kHz. Do NOT "fix" this by changing the 12
                    # here: raising it to 24 would make the static path
                    # 48 dB/oct and change every existing patch. The
                    # discrepancy is DISCLOSED in `fx_info` (_macros.html)
                    # rather than removed, because the owner ruled the two
                    # slopes acceptable and the silent mismatch was the defect.
                    p = {'mode': p['mode'], 'cutoff': p['cutoff'], 'slope': 12,
                         # abs(): negative amounts are legit downward sweeps
                         # now that the Hz range is honored (fix E).
                         'adsr_enabled': abs(p['adsr_amount']) > 0,
                         'adsr_attack': p['adsr']['atk'], 'adsr_decay': p['adsr']['dcy'],
                         'adsr_sustain': p['adsr']['sus'], 'adsr_release': p['adsr']['rel'],
                         'adsr_amount': p['adsr_amount']}
                elif effect_type == 'saturation':
                    p = {'mode': p['mode'], 'drive': p['drive'], 'wet': p['mix']}
                # Tag with effect_type so the dispatch
                # in effects.py can route correctly when slot_id != type
                # (e.g. duplicate-type slots like 'compressor-2').
                p['effect_type'] = effect_type
                fx_params[slot_id] = p

        # Stage 2 now consumes the EFFECTS
        # matrix (s['fx']['modmatrix']), read live at Stage-2 time. This
        # replaces the old behaviour of replaying a frozen snapshot of the
        # morph-page routes (s['stage1']['_mod_routes']), which both mixed
        # the two stages' concerns and produced stale modulation when a
        # route was edited and only Stage 2 re-rendered. FX-matrix sources
        # are synthetic (LFO / ENV) for now; the per-source envelopes from
        # Stage 1 are still passed so a future effects-source card can feed
        # an audio-derived envelope without another wiring change.
        source_envelopes = dict(s['stage1'].get('_source_envelopes') or {})
        # Expose the effects source card's envelope as 'src'
        # (the FX matrix's 'SRC' source; ModMatrix lowercases on lookup).
        source_envelopes['src'] = _src_env
        # Pad a bounded Stage-2 tail (seconds → samples, [0, 10 s])
        # AFTER the playback ADSR so reverb/delay ring past the boundary.
        tail_seconds = _finite(s['fx'].get('tail_seconds', 0.0), 0.0, 10.0, 0.0)
        tail_samples = int(round(tail_seconds * sr))
        # Compile the FX store's routes against STAGE 2's own
        # timeline: the LFO spans the effected render including its tail
        # (that is the t∈[0,1) the engine's normalised-position model maps
        # onto), and the ceiling is the effects block grid (sr/512/2), not
        # the morph frame grid. Clamp warnings go to the Stage-2 channel.
        stage2_len = (len(audio) + tail_samples) / float(sr)
        compile_warnings = []
        mod_routes = _compile_mod_routes(s, 'fx', stage2_len, compile_warnings)
        for w in compile_warnings:
            _warn(s, w)
        out, fx_stats = apply_effects_chain(
            audio, sr, fx_params, routing, mod_routes, source_envelopes,
            cancel=tok, tail_samples=tail_samples, return_stats=True)

        # Soft-clip limiter at 0.95 (no scaling). Preserves gain
        # below 0.95; soft-saturates only the peaks. (Was a global peak-normalize.)
        out, limit_stats = _soft_limit(out, 0.95, return_stats=True)
        if limit_stats['samples']:
            _warn(s, 'Stage 2 render soft limiter shaped {samples} sample(s) '
                     '({percent:.3f}%; input peak {input_peak:.3f}) above 0.95.'
                     .format(**limit_stats))

        buf = _io.BytesIO()
        sf.write(buf, out.astype(np.float32), sr, format='WAV', subtype='FLOAT')
        audio_bytes = buf.getvalue()

        peak = float(np.max(np.abs(out)))
        rms = float(np.sqrt(np.mean(out ** 2) + 1e-14))

        # Readout writeback. Identify by effect_type and populate ONLY the
        # FIRST slot of each type found in the active routing. Matches the
        # mod-route Option A behaviour (first-slot-wins).
        # Known limitation: readout only shows for the first active compressor/filter/saturation.

        # Compressor live readout
        comp = next((it for it in s['fx']['chain']
                     if (it.get('effect_type') or it['id']) == 'compressor'
                     and (it.get('slot_id') or it['id']) in routing), None)
        if comp is not None:
            # GR and make-up now come from the
            # compressor's OWN gain computer (engine/effects.py), not from a
            # chain-wide RMS difference. The old pair was
            #     gr_avg = max(0, in_db - out_db)
            #     makeup = max(0, out_db - in_db + gr_avg)
            # which is two halves of one number: whenever one was non-zero the
            # other was identically zero, and both measured a level change that
            # auto_gain (default ON) exists to cancel — across every other
            # effect in the chain too. A real 22.9 dB of reduction displayed as
            # GR 5.3 dB with make-up +0.0 dB.
            #
            # in/out stay CHAIN-wide and are labelled as such in the pane, the
            # same treatment the filter and saturation panes already got. They
            # are the honest thing to show there: this is the only place the
            # user sees what Stage 2 did to the level overall.
            in_rms  = float(np.sqrt(np.mean(audio ** 2) + 1e-14))
            in_db   = 20.0 * np.log10(in_rms + 1e-14)
            out_db  = 20.0 * np.log10(rms + 1e-14)
            st = fx_stats.get(comp.get('slot_id') or comp['id']) or {}
            comp['readout'] = {
                'gr_avg':      round(float(st.get('gr_avg', 0.0)), 1),
                'gr_peak':     round(float(st.get('gr_peak', 0.0)), 1),
                'makeup':      round(float(st.get('makeup', 0.0)), 1),
                'engaged_pct': round(float(st.get('engaged_pct', 0.0)), 1),
                'in_db':       round(in_db,  1),
                'out_db':      round(out_db, 1),
            }

        # Filter live readout
        filt = next((it for it in s['fx']['chain']
                     if (it.get('effect_type') or it['id']) == 'filter'
                     and (it.get('slot_id') or it['id']) in routing), None)
        if filt is not None:
            in_rms  = float(np.sqrt(np.mean(audio ** 2) + 1e-14))
            out_rms = rms
            in_db   = 20.0 * np.log10(in_rms  + 1e-14)
            out_db  = 20.0 * np.log10(out_rms + 1e-14)
            peak_db = 20.0 * np.log10(max(peak, 1e-12))
            filt['readout'] = {
                'in_db':    round(in_db,  1),
                'out_db':   round(out_db, 1),
                'peak_db':  round(peak_db, 1),
                'atten_db': round(max(0.0, in_db - out_db), 1),
            }

        # Saturation live readout
        sat = next((it for it in s['fx']['chain']
                    if (it.get('effect_type') or it['id']) == 'saturation'
                    and (it.get('slot_id') or it['id']) in routing), None)
        if sat is not None:
            in_rms  = float(np.sqrt(np.mean(audio ** 2) + 1e-14))
            out_rms = rms
            in_db   = 20.0 * np.log10(in_rms  + 1e-14)
            out_db  = 20.0 * np.log10(out_rms + 1e-14)
            peak_db = 20.0 * np.log10(max(peak, 1e-12))
            # Clamp crest to >= 0: inconsistent floors (rms uses
            # +1e-14 inside sqrt, peak floors at 1e-12) can make a
            # silent output produce a visibly impossible negative
            # crest value otherwise.
            sat['readout'] = {
                'in_db':    round(in_db,  1),
                'out_db':   round(out_db, 1),
                'peak_db':  round(peak_db, 1),
                'crest_db': round(max(0.0, peak_db - out_db), 1),
            }

        s['stage2'].update({
            'ready': True,
            # 2026-07-11 owner QA — honest amplitude (see stage1).
            'output_waveform': waveform_bars(audio_bytes, normalize=False),
            'length': len(out) / sr,
            'peak': round(20 * np.log10(max(peak, 1e-12)), 1),
            'rms': round(20 * np.log10(max(rms, 1e-12)), 1),
            'limited': limit_stats['samples'],
            '_audio_bytes': audio_bytes,
            # The DRY side of the audition crossfade, cached at
            # render time rather than re-resolved at export.
            # `_resolve_fx_input` reads the selector, and the selector can
            # move between rendering and saving; crossfading against whatever
            # it points at NOW would silently mix two unrelated signals. This
            # is the buffer this render actually processed.
            '_dry_bytes': input_bytes,
            # See _stage2_came_from_the_morph.
            '_root': _root,
            # Clear the last Stage-2 refusal off
            # the strip's status line (see stage1's equivalent).
            '_outcome': _ui_state.render_outcome('ok', ''),
        })
        # If the source card is set to 'fx' (feedback), refresh
        # its display so it shows the output that will feed the next render.
        if _fx_source(s).get('select') == 'fx':
            _refresh_fx_source_display(s)
    except RenderAborted:
        # User hit ABORT mid-FX render. Mirror the Stage-1
        # behaviour: surface in the warnings panel and leave the
        # previous stage2 output untouched so the user can retry.
        _render_refused(s, 2, 'aborted', 'Stage 2 render aborted by user.')
    except Exception as e:
        traceback.print_exc()
        _render_refused(s, 2, 'failed',
                        f'Stage 2 render failed: {type(e).__name__}: {e}')
    finally:
        _render_cancel.end_render(tok)

    return redirect(request.referrer or url_for('effects'))


def render_one():
    """POST /render — ONE render: morph (only if it is not already
    current) then the FX chain, so the studio's single RENDER button never
    re-runs the expensive half for an FX-only change.

    ⚠ UNWIRED BY DESIGN. Nothing in the UI posts here; the studio still drives
    render_stage_1 and render_stage_2 directly.
    A half-migrated
    render path must not sit in the tree. It is registered so it can be tested
    and driven by URL, not because anything calls it.

    ⚠ This DELEGATES rather than reimplements. Both phases are the existing
    route functions, called as plain Python — they mutate the same state and
    return the same redirects. That is deliberate: the two handlers carry ~400
    lines of refusal wording, warning retirement, cancel-token handling,
    history recording and readout writeback, and duplicating any of it here
    would create exactly the two-places-holding-one-truth defect this repo
    keeps paying for. The ONLY logic this route owns is "may the morph be
    skipped", which is _morph_cache_state.

    Skipping is not an optimisation applied on top of a correct render — it is
    the whole feature. So the condition is a proof (the morph's own arguments
    hash to what produced the cached bytes), never a flag someone has to
    remember to set. See _morph_fingerprint.
    """
    s = get_state()

    # The refusal cases return (False, None): no active sources, no live
    # algorithm. Fall through to render_stage_1 so IT refuses, in its own
    # words, on its own state. Duplicating those messages here is how they
    # drift apart.
    is_current, _fp = _morph_cache_state(s)

    if not is_current:
        resp = render_stage_1()
        # A refused, aborted or failed morph must not be followed by an FX
        # pass over whatever bytes happened to survive — render_stage_1 clears
        # ready and _audio_bytes on every such path precisely so downstream
        # cannot reuse them. Return its response, which already carries the
        # reason.
        if not s['stage1'].get('ready'):
            return resp

    return render_stage_2()


def render_progress():
    """Report current render progress as JSON. Polled by the JS
    front-end at ~4 Hz during a render so the action-rail bar reads
    real percent-complete instead of an indeterminate CSS sweep.

    Returns:
        {"busy": bool, "progress": float 0..1, "stage": str}

    When no render is active, returns busy=False with progress=0.
    The endpoint is read-only and lock-guarded via
    render_cancel.get_active_token() — does not block the render."""
    tok = _render_cancel.get_active_token()
    if tok is None:
        return jsonify({'busy': False, 'progress': 0.0, 'stage': ''})
    if tok.is_set():
        return jsonify({'busy': False, 'progress': 0.0, 'stage': ''})
    if not hasattr(tok, 'get_progress'):
        # Bare threading.Event from a code path that hasn't been
        # upgraded to _RenderToken — treat as busy with no progress.
        return jsonify({'busy': True, 'progress': 0.0, 'stage': ''})
    p, st = tok.get_progress()
    return jsonify({'busy': True, 'progress': p, 'stage': st})


def preview_stage_1():
    audio_bytes = get_state()['stage1']['_audio_bytes']
    if not audio_bytes:
        return ('Not rendered', 404)
    return send_file(_io.BytesIO(audio_bytes), mimetype='audio/wav',
                     download_name='transmutation_stage1.wav')


def restore_render_history(ordinal):
    """POST /render/history/<ordinal>/restore — settings only, never audio."""
    s = get_state()
    if not _ui_state.restore_render_history(s, int(ordinal)):
        return ('Render history entry not found', 404)
    return _refresh_response()


# ── Render comparison slots ──────────────────
# A history entry holds zero audio buffers, so
# restoring a row recovers what was SET and never what was HEARD. These routes
# are the missing half — two slots that hold the buffer itself, and one control
# that switches between them at a common playback position.
#
# ⚠ EVERY gain in this block is an AUDITION gain. Nothing here writes back into
# stage1/stage2, the sources, or anything an export reads: `save_stage_1` and
# `save_stage_2` are untouched above and below this comment. The one place a
# level is changed is `slot_audition_buffer`, on a buffer that exists only to
# be played, and the applied figure is printed in dB on the control.


def _current_render_for_slot(s):
    """The render the output card is currently showing, ready to be held.

    Follows _morph_output_panel.html's own answer to "what am I listening to":
    the Stage-2 audition mix when there is an FX render and the card is not
    pinned to the morph, otherwise the Stage-1 buffer. Holding something other
    than what is on screen would be a different control than the one the button
    is sitting next to.

    Returns None when there is nothing rendered.
    """
    view = s.get('output_view', 'auto')
    st2 = s.get('stage2') or {}
    st1 = s.get('stage1') or {}
    use_fx = bool(st2.get('ready')) and view != 'stage1'
    if use_fx:
        audio_bytes = _audition_bytes(s)
        stage, measured = 2, st2
    else:
        audio_bytes = st1.get('_audio_bytes')
        stage, measured = 1, st1
    if not audio_bytes:
        return None
    # The label reuses the generation log's fingerprint for the render that
    # produced this audio, so a slot and its log row read identically rather
    # than describing the same render in two vocabularies. A Stage-2 hold says
    # so, because the FX chain and the wet position are part of what you held.
    fingerprint = ''
    history_id = st1.get('_history_id')
    for item in (s.get('render_history') or []):
        if item.get('id') == history_id and item.get('outcome') == 'ok':
            fingerprint = str(item.get('fingerprint') or '')
            break
    if not fingerprint:
        fingerprint = '{} · FFT {} · {}×'.format(
            _ui_state.resolve_active_engine(s)[0],
            int(s.get('fft', DEFAULT_FFT)), int(s.get('overlap', DEFAULT_OVERLAP)))
    if stage == 2:
        fingerprint += ' ▸ effects at {}% wet'.format(
            int(round(_finite(s.get('output_wet', 1.0), 0.0, 1.0, 1.0) * 100)))
    return {
        'audio_bytes': audio_bytes,
        'stage': stage,
        'label': fingerprint,
        'settings': _ui_state._history_settings(s),
        'duration': float(measured.get('length', 0.0) or 0.0),
        'peak': float(measured.get('peak', 0.0) or 0.0),
        'rms': float(measured.get('rms', 0.0) or 0.0),
    }


def hold_render_slot(which):
    """POST /render/slots/<which>/hold — put the current render in a slot."""
    s = get_state()
    if _ui_state._slot_key(which) is None:
        return ('No such comparison slot', 404)
    current = _current_render_for_slot(s)
    if current is None:
        return ('Not rendered', 404)
    # The Stage-2 audition mix and the Stage-1 buffer both carry a rounded
    # display RMS on the stage dict, but a Stage-2 hold is the WET/DRY mix at
    # the current position, which is not the number stage2 measured. Measure
    # what is actually going into the slot.
    peak_db, rms_db = _measure_buffer_db(current['audio_bytes'])
    if rms_db is not None:
        current['peak'], current['rms'] = peak_db, rms_db
    _ui_state.hold_render_slot(
        s, which, current['audio_bytes'],
        settings=current['settings'], duration=current['duration'],
        peak=current['peak'], rms=current['rms'],
        label=current['label'], stage=current['stage'])
    return _refresh_response()


def clear_render_slot(which):
    """POST /render/slots/<which>/clear — the ONLY way a slot is emptied."""
    s = get_state()
    if _ui_state._slot_key(which) is None:
        return ('No such comparison slot', 404)
    _ui_state.clear_render_slot(s, which)
    return _refresh_response()


def set_slot_audition():
    """POST /render/slots/audition — switch the A/B control.

    Switching while a slot is playing resumes the OTHER slot at the position
    this one had reached, which is what makes the comparison a comparison
    rather than two separate auditions from the top.
    """
    s = get_state()
    if not _ui_state.set_slot_audition(s, request.form.get('slot', '')):
        return ('No such comparison slot', 404)
    if s.get('device', {}).get('playing') == 'slot':
        _play_slot_audition(s, resume=True)
    return _refresh_response()


def set_slot_blind():
    """POST /render/slots/blind — mode=on|off|reveal.

    The reveal is a STATE change (`slot_blind_revealed`), not a class toggle in
    the page: a client-only reveal could not be tested and could be read out of
    the DOM before it was earned.
    """
    s = get_state()
    mode = str(request.form.get('mode', '')).strip().lower()
    if mode == 'reveal':
        _ui_state.reveal_render_slots(s)
    elif mode in ('on', 'off'):
        _ui_state.set_slot_blind(s, mode == 'on')
    else:
        return ('Unknown blind mode', 400)
    return _refresh_response()


def _measure_buffer_db(audio_bytes):
    """(peak dB, RMS dB) of a WAV buffer, on the app's existing convention."""
    try:
        d, _sr = sf.read(_io.BytesIO(audio_bytes))
    except Exception:
        return (None, None)
    if d.ndim > 1:
        d = d.mean(axis=1)
    if not len(d):
        return (None, None)
    peak = float(np.max(np.abs(d)))
    rms = float(np.sqrt(np.mean(d ** 2) + 1e-14))
    return (20 * np.log10(max(peak, 1e-12)), 20 * np.log10(max(rms, 1e-12)))


def slot_audition_buffer(s, which, offset_seconds=0.0):
    """(samples, sr) for one slot, level-matched and ramped in.

    Three things happen here and nowhere else:
      · the buffer is cut at `offset_seconds`, which is how the switch keeps a
        COMMON playback position across the two slots;
      · the audition gain from `render_slot_audition_gains` is applied, so the
        louder slot is attenuated to the quieter one's RMS. Attenuation only —
        a comparison must not be won by being boosted;
      · a SLOT_RAMP_MS fade-in is applied at the splice, because starting a
        buffer mid-waveform is a step discontinuity and a click is not part of
        what is being judged.
    Returns (None, None) when the slot is empty.
    """
    slot = _ui_state.render_slot(s, which)
    if not slot or not slot.get('_audio_bytes'):
        return (None, None)
    try:
        d, sr = sf.read(_io.BytesIO(slot['_audio_bytes']))
    except Exception:
        return (None, None)
    if d.ndim > 1:
        d = d.mean(axis=1)
    d = np.asarray(d, dtype=np.float64)
    start = int(max(0.0, float(offset_seconds)) * int(sr))
    if start >= len(d):
        start = 0        # ran past the end of the shorter slot — start over
    d = d[start:]
    gain_db = _ui_state.render_slot_audition_gains(s).get(
        _ui_state._slot_key(which), 0.0)
    if gain_db:
        d = d * (10.0 ** (gain_db / 20.0))
    ramp_n = min(len(d), int(round(_ui_state.SLOT_RAMP_MS * 0.001 * int(sr))))
    if ramp_n > 1:
        d = d.copy()
        d[:ramp_n] *= np.linspace(0.0, 1.0, ramp_n)
    return (d.astype(np.float32), int(sr))


def _slot_play_offset(s):
    """How far the current audition has got, in seconds."""
    started = s.get('_slot_play_started')
    if not started:
        return 0.0
    return max(0.0, float(s.get('_slot_play_offset', 0.0) or 0.0)
               + (time.time() - float(started)))


def _play_slot_audition(s, resume=False):
    """Play the selected slot through Device Out. Returns True when playing."""
    which = s.get('slot_audition', 'a')
    offset = _slot_play_offset(s) if resume else 0.0
    data, sr = slot_audition_buffer(s, which, offset)
    if data is None:
        return False
    try:
        import sounddevice as sd
    except ImportError:
        return False
    try:
        sd.stop()
        _resync_output_devices(sd)
        sd.play(data, samplerate=int(sr),
                device=_device_id_for_name(s.get('device_out')), blocking=False)
    except Exception:
        traceback.print_exc()
        return False
    s['_slot_play_started'] = time.time()
    s['_slot_play_offset'] = offset
    return True


def preview_render_slot():
    """GET /render/slots/preview — the selected slot as the browser hears it.

    Level-matched and ramped exactly as the device playback is, from
    `slot_audition_buffer`, so the two audition paths cannot drift apart. This
    is an AUDITION resource: it is not offered as a download and the export
    routes are untouched.
    """
    s = get_state()
    which = request.args.get('slot') or s.get('slot_audition', 'a')
    data, sr = slot_audition_buffer(s, which, 0.0)
    if data is None:
        return ('Slot empty', 404)
    buf = _io.BytesIO()
    sf.write(buf, data, int(sr), format='WAV', subtype='FLOAT')
    return send_file(_io.BytesIO(buf.getvalue()), mimetype='audio/wav',
                     download_name='transmutation_slot_%s.wav' % which)


def _audition_bytes(s):
    """The Stage-2 buffer as the user is auditioning it: the
    cached dry input crossfaded with the cached wet output at `output_wet`.

    Returns the wet bytes unchanged at wet >= 1.0 (the default), so nothing
    about export or playback changes until the control is moved. Returns None
    when there is no Stage-2 render, matching the callers' existing 404.

    The two buffers can differ in length — Stage 2 pads a bounded tail onto
    the wet side so reverb and delay ring past the Stage-1 boundary. The dry
    side is zero-extended to match rather than the wet side being truncated:
    truncating would make the crossfade quietly delete the tail the tail
    control exists to produce.
    """
    st2 = s.get('stage2') or {}
    wet_bytes = st2.get('_audio_bytes')
    if not wet_bytes:
        return None
    wet_amount = _finite(s.get('output_wet', 1.0), 0.0, 1.0, 1.0)
    dry_bytes = st2.get('_dry_bytes')
    if wet_amount >= 1.0 or not dry_bytes:
        # No dry side cached (a render from before this shipped, or a preset
        # restore) means there is nothing to fade TO. Return the wet render
        # rather than silently auditioning something else.
        return wet_bytes
    try:
        wet, sr = sf.read(_io.BytesIO(wet_bytes))
        dry, dry_sr = sf.read(_io.BytesIO(dry_bytes))
    except Exception:
        return wet_bytes
    if wet.ndim > 1:
        wet = wet.mean(axis=1)
    if dry.ndim > 1:
        dry = dry.mean(axis=1)
    if int(dry_sr) != int(sr):
        # Different rates cannot be summed sample-wise. Every path that fills
        # `_dry_bytes` writes at the render rate, so this is a corrupt-state
        # guard, not an expected branch.
        return wet_bytes
    if len(dry) < len(wet):
        dry = np.concatenate([dry, np.zeros(len(wet) - len(dry), dtype=dry.dtype)])
    elif len(dry) > len(wet):
        dry = dry[:len(wet)]
    mixed = dry * (1.0 - wet_amount) + wet * wet_amount
    buf = _io.BytesIO()
    sf.write(buf, mixed.astype(np.float32), int(sr), format='WAV', subtype='FLOAT')
    return buf.getvalue()


def save_stage_1():
    audio_bytes = get_state()['stage1']['_audio_bytes']
    if not audio_bytes:
        return ('Not rendered', 404)
    return send_file(_io.BytesIO(audio_bytes), mimetype='audio/wav',
                     as_attachment=True, download_name='transmutation_stage1.wav')


def preview_stage_2():
    audio_bytes = _audition_bytes(get_state())
    if not audio_bytes:
        return ('Not rendered', 404)
    return send_file(_io.BytesIO(audio_bytes), mimetype='audio/wav',
                     download_name='transmutation_stage2.wav')


def save_stage_2():
    # "bakes on export" is this line. The saved file is what the
    # wet/dry slider is auditioning, not the raw wet render.
    audio_bytes = _audition_bytes(get_state())
    if not audio_bytes:
        return ('Not rendered', 404)
    return send_file(_io.BytesIO(audio_bytes), mimetype='audio/wav',
                     as_attachment=True, download_name='transmutation_stage2.wav')


def _resync_output_devices(sd):
    """Make PortAudio look at the audio devices again before playback.

    PortAudio reads the device list and the system default output once, when
    it starts, and never again. Headphones connected after the app opened were
    therefore invisible to it: "System Default" kept meaning the output that
    was the default at launch (the built-in speakers), which the volume keys
    no longer control. Restarting PortAudio is the only way to make it look
    again. It is only safe with no stream open, so call it after sd.stop().
    Failure leaves the previous device list in place, which is no worse than
    not looking."""
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        try:
            sd._initialize()
        except Exception:
            pass


def _device_id_for_name(name):
    """Resolve a device name string from the dropdown to a sounddevice id.
    Returns None for 'System Default' so sounddevice picks the OS default."""
    if not name or name == 'System Default':
        return None
    try:
        import sounddevice as sd
        for i, d in enumerate(sd.query_devices()):
            if d.get('name') == name and d.get('max_output_channels', 0) > 0:
                return i
    except Exception:
        pass
    return None


def source_play(id):
    """Play a single source's audio through the selected device.

    Applies trim + reverse before playback so the user can audition
    those edits. Pitch shift is NOT applied here — the morph engine
    handles pitch during render via its STFT path, and re-implementing
    a pitch-shifter just for preview would risk drift between preview
    and render. Treat this as "audition the file with edits", not
    "exact preview of what the morpher will see"."""
    s = get_state()
    src = s['sources'].get(id)
    if not src or not src.get('_audio_bytes'):
        return ('', 204) if request.headers.get('HX-Request') else redirect(url_for('morph'))
    try:
        import sounddevice as sd
    except ImportError:
        # Surface the failure instead of silent 204. Pro-tool
        # philosophy: never swallow gnarly errors. HX-Trigger fires the
        # transmutation:toast event for the browser-side handler.
        return _sd_unavailable_response()
    try:
        d, sr = sf.read(_io.BytesIO(src['_audio_bytes']))
        if d.ndim > 1:
            d = d.mean(axis=1)
        # Share the edit pipeline with the FX-source path so the two
        # can't diverge (and so REV+trim picks the right region). Reverse-aware
        # trim + reverse + gain; pitch/ADSR intentionally skipped (as before).
        #
        # sr + length are passed so PING-PONG auditions here (owner 2026-08-14:
        # "this should be previewable in the source card"). This is the one
        # caller that has a render length to give: the FX-source-card input
        # feeds an effects chain rather than a render, so it has no length and
        # correctly gets the unextended source.
        d = _apply_source_edits(d, src, sr=sr, length=s.get('length'))
        sd.stop()
        _resync_output_devices(sd)
        dev_id = _device_id_for_name(s.get('device_out'))
        sd.play(d.astype(np.float32), samplerate=int(sr),
                device=dev_id, blocking=False)
    except Exception:
        traceback.print_exc()
    if request.headers.get('HX-Request'):
        return ('', 204)
    return redirect(request.referrer or url_for('morph'))


def transport():
    """Play / stop morph or FX audio through the selected output device.

    Form fields:
      action = 'morph' | 'fx' | 'stop'
    Audio source is the cached stage1/stage2 audio bytes on _state.
    Idempotent — STOP always succeeds; PLAY no-ops if not rendered."""
    s = get_state()
    action = request.form.get('action', '')
    s['device']['playing'] = action

    is_htmx = bool(request.headers.get('HX-Request'))

    try:
        import sounddevice as sd
    except ImportError:
        # Match source_play: emit 501 + HX-Trigger toast for HTMX
        # callers so the user actually sees the failure. Non-HTMX callers
        # (rare; would be a direct browser POST) fall back to redirect.
        if is_htmx:
            return _sd_unavailable_response()
        return redirect(request.referrer or url_for('morph'))

    try:
        if action == 'stop':
            sd.stop()
            # A stop ends the comparison's common position too, so the
            # next PLAY starts the slot from its head rather than resuming a
            # position the user has stopped listening from.
            s['_slot_play_started'] = None
            s['_slot_play_offset'] = 0.0
        elif action == 'slot':
            # Play the selected comparison slot, level
            # matched and ramped (slot_audition_buffer). From the top: the
            # SWITCH is what resumes at the common position, not PLAY.
            _play_slot_audition(s, resume=False)
        elif action in ('morph', 'fx'):
            # FX playback auditions the crossfade. If it played
            # the raw wet render the slider would not be an audition control.
            audio_bytes = (s['stage1']['_audio_bytes'] if action == 'morph'
                           else _audition_bytes(s))
            if audio_bytes:
                d, sr = sf.read(_io.BytesIO(audio_bytes))
                if d.ndim > 1:
                    d = d.mean(axis=1)
                sd.stop()  # cancel any previous playback first
                _resync_output_devices(sd)
                dev_id = _device_id_for_name(s.get('device_out'))
                sd.play(d.astype(np.float32), samplerate=int(sr),
                        device=dev_id, blocking=False)
    except Exception:
        traceback.print_exc()

    if is_htmx:
        return ('', 204)
    return redirect(request.referrer or url_for('morph'))


def add_fx():
    """Re-add any chain items that have been hidden via remove_fx.

    The chain is fixed to compressor/filter/saturation
    slots; "+ ADD EFFECT" un-hides whichever slot is currently hidden so
    the user can recover from an accidental remove without restarting.
    """
    s = get_state()
    _invalidate_stage2(s)
    for item in s['fx']['chain']:
        if item.get('hidden'):
            item['hidden'] = False
            # Set as the active pane so the user sees what came back
            s['fx']['active'] = item['id']
            # Owner bug 2026-07-25: this used to hard-redirect to /effects
            # from anywhere, so "+ RESTORE EFFECT" clicked on the workspace
            # body-swapped the standalone deep-edit page in while the URL
            # stayed at "/" — the MORPH|BOTH|FX seg then had no workspace
            # grid to drive and the user was stranded. Every sibling chain
            # route already round-trips via _chain_redirect; this one was
            # missed when that helper landed.
            return _chain_redirect(item['id'])
    return _chain_redirect(s['fx'].get('active') or '')


def _chain_redirect(slot_id):
    """Shared-chain round-trip: the chain panel now
    renders on the workspace AND the deep-edit page. On /effects keep the
    ?active= pane-select redirect (that is how a new/changed slot opens
    its pane); from anywhere else return to the referrer so chain edits
    never eject the user from the workspace.

    Close-out chip 2026-08-11 — this is also where DERIVED chain state
    catches up. `_recompute_fx_derived` used to run only on preset load, so
    the action rail's Chain summary showed pre-edit values until the next
    preset load or Stage-2 render. Every chain mutation (add / restore /
    reorder / toggle / remove) round-trips through here, which makes it the
    one place the refresh cannot be forgotten; `set_fx_params` returns 204
    without redirecting and calls the recompute itself."""
    _recompute_fx_derived(get_state())
    ref = request.referrer or ''
    if not ref or '/effects' in ref:
        return redirect(url_for('effects') + '?active=' + str(slot_id))
    return redirect(ref)


def add_fx_typed(effect_type):
    """Allocate a new FX slot of the given type and append
    to the chain. Supports duplicates — e.g. two compressors in
    series. Slot_id pattern: <effect_type>-<N> where N is the
    next counter for that type, stored on s['fx']['_slot_counter'].

    Existing /fx/add (un-hide) route is preserved unchanged for
    back-compat with the "+ RESTORE EFFECT" UI button."""
    if effect_type not in ('compressor', 'filter', 'saturation',
                           'reverb', 'tapedelay', 'subharmonic'):
        return _resp('effects')
    s = get_state()
    _invalidate_stage2(s)
    # Bump counter, allocate slot_id
    s['fx'].setdefault('_slot_counter',
                       {'compressor': 1, 'filter': 1, 'saturation': 1})
    s['fx']['_slot_counter'][effect_type] = (
        s['fx']['_slot_counter'].get(effect_type, 1) + 1)
    n = s['fx']['_slot_counter'][effect_type]
    slot_id = f"{effect_type}-{n}"
    # Build a fresh slot from the default for this effect_type
    template_slot = next(
        (slot for slot in _default_fx_chain()
         if slot.get('effect_type') == effect_type), None)
    if template_slot is None:
        return _resp('effects')
    new_slot = copy.deepcopy(template_slot)
    new_slot['id']          = slot_id
    new_slot['slot_id']     = slot_id
    new_slot['effect_type'] = effect_type
    new_slot['bypassed']    = False
    new_slot['hidden']      = False
    new_slot['order']       = max(
        (it.get('order', 0) for it in s['fx']['chain']), default=-1) + 1
    s['fx']['chain'].append(new_slot)
    # Sort the underlying list by order so templates render correctly
    s['fx']['chain'].sort(key=lambda x: x.get('order', 0))
    s['fx']['active'] = slot_id
    s['fx']['stage1_stale'] = True
    return _chain_redirect(slot_id)


def reorder_fx(id):
    """Reorder this FX slot. Three modes:

    - Arrow-button path: form has `direction=up|down`, swaps with the
      adjacent visible neighbour.
    - DnD drag path (2026-08-09): form has `order=<csv of slot_ids>`, the
      full visible sequence as the user left it. See below.
    - DnD drop path: form has `target_id=<other_fx_id>`,
      swaps this slot's `order` directly with that target. Superseded by
      the `order` path for the UI but kept — it is a documented route
      contract and presets / older callers may still post it.

    ⚠ Why `order` replaced `target_id` for drag (owner QA 2026-08-09):
    the client's dragover does an INSERT and this route's target_id path
    does a SWAP. For adjacent rows those are the same permutation, which
    is why it looked correct for months; across two or more rows they
    diverge and the committed chain was not the one the user watched land.
    Posting the resulting sequence means the DOM and the state have ONE
    description of the outcome instead of two that must be proven
    equivalent — the duplicated-math trap, in routing form.
    """
    # DnD drag path — apply an explicit sequence.
    order_csv = request.form.get('order')
    if order_csv:
        s = get_state()
        _invalidate_stage2(s)
        chain = s['fx']['chain']
        wanted = [x for x in (order_csv.split(',')) if x]
        rank = {sid: i for i, sid in enumerate(wanted)}
        named = [i for i in chain
                 if (i.get('slot_id') or i['id']) in rank]
        # Permute the named slots among THEIR OWN order values. Hidden
        # slots are never rendered, so they are never named, so their
        # order values are not in this pool and cannot be disturbed —
        # a visible-list reorder stays a visible-list reorder.
        slots = sorted(i.get('order', 0) for i in named)
        named.sort(key=lambda i: rank[(i.get('slot_id') or i['id'])])
        for item, o in zip(named, slots):
            item['order'] = o
        chain.sort(key=lambda x: x.get('order', 0))
        return _chain_redirect(id)

    # DnD drop path
    target_id = request.form.get('target_id')
    if target_id:
        s = get_state()
        _invalidate_stage2(s)
        chain = s['fx']['chain']
        a = next((i for i in chain
                  if (i.get('slot_id') or i['id']) == id), None)
        b = next((i for i in chain
                  if (i.get('slot_id') or i['id']) == target_id), None)
        if a and b and a is not b:
            a['order'], b['order'] = b.get('order', 0), a.get('order', 0)
            chain.sort(key=lambda x: x.get('order', 0))
        return _chain_redirect(id)

    direction = request.form.get('direction', 'up')
    # Unknown direction is a no-op. The original logic
    # treated anything-not-up as down which would silently corrupt
    # order on a typo'd POST. Tightening to explicit values only.
    if direction not in ('up', 'down'):
        return _resp('effects')
    s = get_state()
    _invalidate_stage2(s)
    chain = s['fx']['chain']
    # Sort by current order; find target index
    visible = sorted([i for i in chain if not i.get('hidden')],
                     key=lambda x: x.get('order', 0))
    idx = next((i for i, it in enumerate(visible)
                if (it.get('slot_id') or it['id']) == id), -1)
    if idx < 0:
        # Reordering a slot that isn't visible is a no-op. It round-trips
        # like every other outcome of this route rather than returning a
        # silent 204 to HTMX callers — the route's declared contract is
        # "redirect for every caller" (tests/test_route_contracts.py), and
        # since the chain now opens empty this guard is reachable from the
        # default state. Unreachable from the UI either way: you can only
        # click reorder on a row that is rendered.
        return _chain_redirect(id)
    swap_idx = idx - 1 if direction == 'up' else idx + 1
    if 0 <= swap_idx < len(visible):
        a, b = visible[idx], visible[swap_idx]
        a['order'], b['order'] = b.get('order', 0), a.get('order', 0)
        # Sort the underlying list by order so templates render correctly
        chain.sort(key=lambda x: x.get('order', 0))
    return _chain_redirect(id)


def toggle_fx(id):
    s = get_state()
    _invalidate_stage2(s)
    for item in s['fx']['chain']:
        if item['id'] == id:
            item['bypassed'] = not item['bypassed']
    # enabled_count deliberately NOT recomputed here — this route's own count
    # loop duplicated half of _recompute_fx_derived (the half WITHOUT the
    # summary, which is why bypassing a slot left its numbers on the rail).
    # _chain_redirect now runs the one real implementation for every
    # chain-mutating route.
    return _chain_redirect(id)


def remove_fx(id):
    """Hide an FX from the chain. We don't actually delete it because the
    chain is fixed at 3 slots — instead we mark hidden=True and bypassed=True
    so it's invisible AND silent. + ADD EFFECT un-hides the first hidden slot."""
    s = get_state()
    _invalidate_stage2(s)
    for item in s['fx']['chain']:
        if item['id'] == id:
            item['hidden']   = True
            item['bypassed'] = True
    # Recount enabled
    s['fx']['enabled_count'] = sum(
        1 for i in s['fx']['chain']
        if not i['bypassed'] and not i.get('hidden'))
    # Pick a new active pane — the first visible FX
    visible = [i['id'] for i in s['fx']['chain'] if not i.get('hidden')]
    if visible:
        s['fx']['active'] = visible[0]
    return redirect(request.referrer or url_for('effects'))


# Per-effect numeric FX param ranges, used
# by the LIVE setter (set_fx_params) so a malformed/out-of-range live POST is
# clamped just like the preset-restore path. (key -> (lo, hi, is_int)).
# IMPORTANT: these MUST stay in sync with the per-effect _finite clamps in
# _apply_preset_to_state (the preset path keeps its own copy because it also
# handles string params / migrations inline). If you change a range in one
# place, change it in the other.
_FX_PARAM_RANGES = {
    'compressor': {'thr': (-60.0, 0.0, False), 'ratio': (1.0, 100.0, False),
                   'knee': (0.0, 24.0, False), 'atk': (0.0, 1.0, False),
                   'rel': (0.0, 5.0, False)},
    'filter':     {'cutoff': (20, 22050, True), 'q': (0.1, 20.0, False),
                   # adsr_amount is Hz of
                   # cutoff sweep (engine default 500), and the pane is
                   # labeled Hz — the old (0.0, 1.0) clamp silently reduced
                   # any real entry to an inaudible 1 Hz, killing the filter
                   # envelope through UI + presets. Range now matches the
                   # engine's TARGET_RANGES (negative = downward sweep).
                   'adsr_amount': (-10000.0, 10000.0, False)},
    'saturation': {'drive': (0.0, 4.0, False), 'mix': (0.0, 1.0, False)},
    'reverb':     {'room_size': (0.0, 1.0, False), 'damping': (0.0, 1.0, False),
                   'mix': (0.0, 1.0, False), 'pre_delay': (0.0, 500.0, False)},
    'tapedelay':  {'time_ms': (1.0, 5000.0, False), 'feedback': (0.0, 0.95, False),
                   'wow_flutter': (0.0, 1.0, False), 'tone': (0.0, 1.0, False),
                   'drive': (0.0, 1.0, False), 'mix': (0.0, 1.0, False)},
    'subharmonic': {'amount': (0.0, 1.0, False), 'tone': (0.0, 1.0, False),
                    'mix': (0.0, 1.0, False),
                    # Owner item (2026-06-03) — follower speed in ms.
                    'attack': (1.0, 200.0, False), 'release': (1.0, 500.0, False)},
}


_OUTPUT_VIEWS = ('auto', 'stage1', 'stage2')


def set_output_view():
    """POST /output/view — which output the single output card draws.

    The card showed Stage 2 the moment one existed,
    with no way back to the morph waveform; the owner reported that as the
    waveform "not reverting to dry". One card that can show either is the
    agreed shape, so the choice becomes state instead of a consequence.

    Junk resolves to 'auto' rather than erroring — this is a view preference,
    and a stale tab posting a retired value should land on the default rather
    than 500. Nothing re-renders: the card reads a different cached buffer.
    """
    s = get_state()
    view = str(request.form.get('view', 'auto')).lower()
    s['output_view'] = view if view in _OUTPUT_VIEWS else 'auto'
    return _resp('morph')


def set_fx_params(id):
    s = get_state()
    _invalidate_stage2(s)
    item = next((i for i in s['fx']['chain'] if i['id'] == id), None)
    if item:
        # Resolve the effect type ONCE so the nested
        # filter-ADSR and compressor IO-curve-recompute branches below
        # work for duplicate-type slots (e.g. 'filter-2', 'compressor-3').
        # Previously they gated on `id == 'filter'` / `id == 'compressor'`,
        # which is a slot-id exact-string match and silently SKIPPED
        # duplicate slots. Flat params still updated (the loop above
        # is id-agnostic), but nested filter-ADSR fields and the
        # compressor IO-curve visual recompute were lost for duplicates,
        # producing UI/state desync (the chip on the chain rail showed
        # the new filter cutoff but the ADSR shape stayed stale; the
        # compressor IO curve plot didn't redraw after a knob tweak).
        effect_type = item.get('effect_type') or item['id']

        for k in list(item['params']):
            if k in request.form:
                val = request.form[k]
                if isinstance(item['params'][k], bool):
                    item['params'][k] = val in ('1', 'true', 'on')
                elif isinstance(item['params'][k], float):
                    # Reject NaN/±inf so a malformed
                    # live FX POST can't poison a float param (the preset path
                    # already screens these via _finite). Per-key range clamps
                    # stay where they matter most (e.g. compressor ratio).
                    try:
                        fv = float(val)
                        if fv == fv and fv not in (float('inf'), float('-inf')):
                            item['params'][k] = fv
                    except (ValueError, TypeError):
                        pass
                elif isinstance(item['params'][k], int):
                    try:
                        item['params'][k] = int(val)
                    except ValueError:
                        pass
                else:
                    item['params'][k] = val

        # Clamp numeric params to the per-effect
        # ranges (parity with the preset-restore path), not just NaN-rejection.
        for k, (lo, hi, is_int) in _FX_PARAM_RANGES.get(effect_type, {}).items():
            if k in item['params']:
                cur = item['params'][k]
                item['params'][k] = (_finite_int(cur, lo, hi, cur) if is_int
                                     else _finite(cur, lo, hi, cur))

        if effect_type == 'filter':
            adsr = item['params'].get('adsr', {})
            for k in ['atk', 'dcy', 'sus', 'rel']:
                fkey = f"filter_{k}"
                if fkey in request.form:
                    # Nested filter ADSR was stored raw; clamp it too.
                    # Times (atk/dcy/rel) ∈ [0,10] s; sustain level ∈ [0,1].
                    hi = 1.0 if k == 'sus' else 10.0
                    adsr[k] = _finite(request.form[fkey], 0.0, hi, adsr.get(k, 0.0))

        if effect_type == 'compressor':
            p = item['params']
            # The generic setter
            # above stored a raw float, so ratio=0 was reachable live → the
            # engine's gain computer divided by zero (inf/NaN output). The
            # preset-restore path already clamps ratio to [1.0, 100.0]; mirror
            # the 1.0 floor here so the live UI state can't hold a bad ratio
            # (also protects the io-curve recompute on the next line).
            if 'ratio' in p:
                p['ratio'] = max(1.0, float(p['ratio']))
            item['io_curve_path'] = io_curve_path_compressor(p['thr'], p['ratio'], p['knee'])

    # Close-out chip 2026-08-11 — this route bypasses _chain_redirect (a 204
    # for htmx), so it refreshes the derived chain state itself. Without
    # this, a knob edit updated the pane but the action rail's Chain summary
    # held the pre-edit numbers until the next preset load.
    _recompute_fx_derived(s)

    is_htmx    = bool(request.headers.get('HX-Request'))
    is_boosted = bool(request.headers.get('HX-Boosted'))
    if is_htmx and not is_boosted:
        return ('', 204)
    return redirect(request.referrer or (url_for('effects') + f'?active={id}'))


# 'source' joins the list as a SENTINEL: SOURCE ▸ FX picked, but
# no source chosen yet. It resolves to no bytes on purpose, so the render
# refuses with a reason instead of quietly falling back to the morph output —
# which is the failure the toggle would otherwise introduce, since flipping it
# is one click and picking a source is a second.
_FX_SOURCE_SELECTS = ('morph', 'source', 'A', 'B', 'C', 'D', 'fx')


def _fx_source(s):
    return s['fx'].setdefault('source', {
        'select': 'morph', 'filename': '', 'waveform': [], 'populated': False})


def _feedback_fell_back(s):
    """True when the source card says FEEDBACK but there is no prior Stage-2
    render, so the morph output is standing in. One
    predicate, read by the card and by the render warning, so the note and
    the audio can never disagree."""
    return (_fx_source(s).get('select') == 'fx'
            and not s.get('_fx_source_bytes')
            and not s['stage2'].get('_audio_bytes'))


def _refresh_fx_source_display(s):
    """Recompute the effects source card's display waveform +
    populated flag from the currently-resolved Stage-2 input."""
    cfg = _fx_source(s)
    # The card drew the morph waveform while the selector
    # read "FX Output (feedback)". The flag travels with the card so the
    # template can say which it is showing.
    cfg['feedback_fallback'] = _feedback_fell_back(s)
    b, _label = _resolve_fx_input(s)
    if b:
        try:
            cfg['waveform'] = waveform_bars(b, normalize=True)
            cfg['populated'] = True
            return
        except Exception:
            pass
    cfg['waveform'] = []
    cfg['populated'] = False


def set_fx_source():
    """The effects source card. Handles the source selector
    (morph / A-D / fx-feedback) and clearing an override.

    The external-clip LOADER is cut (owner, 2026-08-02): a file
    can be loaded into a source card and selected here. The override STATE
    stays, because SEND → "FX src" still writes `_fx_source_bytes`; clearing
    it is the only way back to the selector, so `clear_override` remains."""
    s = get_state()
    _invalidate_stage2(s)
    cfg = _fx_source(s)

    if request.form.get('clear_override'):
        s['_fx_source_bytes'] = None
        cfg['filename'] = ''

    if 'select' in request.form:
        sel = request.form['select']
        if sel in _FX_SOURCE_SELECTS:
            cfg['select'] = sel

    _refresh_fx_source_display(s)
    return _resp('effects')


def _send_target_occupied(s, target):
    if target == 'fxsrc':
        return bool(s.get('_fx_source_bytes'))
    if target in ('A', 'B', 'C', 'D'):
        return bool(s['sources'].get(target, {}).get('_audio_bytes'))
    return False


def _do_send_output(s, target, out_bytes, label):
    """Load a render's bytes into a target source slot (A-D) or
    the effects source ('fxsrc'). Mirrors the upload path so the result is
    a first-class source you can morph / FX again."""
    if target == 'fxsrc':
        s['_fx_source_bytes'] = out_bytes
        _fx_source(s)['filename'] = label
        _refresh_fx_source_display(s)
        _invalidate_stage2(s)
        return
    src = s['sources'].get(target)
    if src is None:
        return
    d, sr = sf.read(_io.BytesIO(out_bytes))
    channels = 1 if d.ndim == 1 else int(d.shape[1])
    src.update({
        'filename': label,
        'is_active': True,
        'duration': len(d) / sr,
        'sample_rate': sr,
        'channels': channels,
        'sample_count': len(d),
        'waveform': waveform_bars(out_bytes, n=SOURCE_WAVEFORM_BARS, normalize=False),
        '_audio_bytes': out_bytes,
        'trim_start': 0.0,
        'trim_end': 1.0,
    })
    s['fx']['stage1_stale'] = True


def send_output(which):
    """Send a render output back into a source ('the iterative
    process chain'). `which`='morph' (Stage-1 output → A-D) or 'fx' (Stage-2
    output → A-D or the FX source). Overwriting an occupied target returns
    an inline confirm fragment that swaps in place (no distant modal)."""
    s = get_state()
    which = which if which in ('morph', 'fx') else 'morph'
    valid = {'A', 'B', 'C', 'D'} | ({'fxsrc'} if which == 'fx' else set())

    def _frag(confirm=None, note=None):
        return render_template('_send_output_control.html',
                               send_which=which, send_confirm=confirm,
                               send_note=note)

    if request.form.get('cancel'):
        return _frag()
    target = request.form.get('target') or ''
    if target not in valid:
        return _frag()

    out_bytes = (s['stage2'].get('_audio_bytes') if which == 'fx'
                 else s['stage1'].get('_audio_bytes'))
    if not out_bytes:
        return _frag(note='render first')

    label = 'FX output' if which == 'fx' else 'Morph output'
    if _send_target_occupied(s, target) and not request.form.get('confirm'):
        return _frag(confirm=target)
    _do_send_output(s, target, out_bytes, label)
    tlabel = 'FX src' if target == 'fxsrc' else target
    return _frag(note=f'✓ sent to {tlabel}')


# The morph page and the effects page each
# own an independent route store with the same route shape but different
# target sets. `scope` selects which: 'morph' → s['modmatrix'] (morph
# targets), 'fx' → s['fx']['modmatrix'] (FX targets). The handlers are
# scope-parameterised so the morph + effects matrices are one code path
# (the owner's "basically identical copy-paste" — DRY here rather than a
# literal duplicate). URLs: /modroute/... (morph, unchanged) and
# /fx/modroute/... (fx), both bound to these handlers via Flask defaults.
def _modmatrix_store(s, scope):
    if scope == 'fx':
        return s['fx'].setdefault('modmatrix', {'routes': []})
    return s['modmatrix']


def _modroute_resp(scope):
    # fx-scope edits live on the effects page; morph-scope on the morph page.
    return _resp('effects' if scope == 'fx' else 'morph')


def add_modroute(scope='morph'):
    """Append a route. `source` (form or query) may name an audio source or
    a registry modulator id — the grouped matrix's per-modulator "+ dest"
    button passes its own id, so a new destination lands under the modulator
    that grew it."""
    s = get_state()
    store = _modmatrix_store(s, scope)
    src = (request.values.get('source') or '').strip()
    if not (src in ('A', 'B', 'C', 'D', 'SRC')
            or _modulator_by_id(s, src) is not None):
        # FX default is SRC (the Stage-2 input's own envelope — always live
        # there); morph default is source A.
        src = 'SRC' if scope == 'fx' else 'A'
    target = 'filter_cutoff' if scope == 'fx' else 'morph_alpha'
    store['routes'].append({'source': src, 'target': target, 'amount': 0.5})
    s['fx']['stage1_stale'] = True
    return _modroute_resp(scope)


def add_modulator(kind):
    """Mint an addressable modulator and give it one destination
    row immediately: a modulator with no routes renders but modulates
    nothing, and an empty group invites the exact 'control that does
    nothing' class this app keeps deleting."""
    s = get_state()
    if kind not in _MOD_ID_PREFIX:
        return _resp('morph')
    mid = _mint_modulator_id(s, kind)
    spec = (dict(_DEFAULT_LFO_SPEC) if kind == 'lfo'
            else dict(_DEFAULT_ENV))
    _modulators(s).append({'id': mid, 'kind': kind, 'spec': spec})
    s['modmatrix']['routes'].append(
        {'source': mid, 'target': 'morph_alpha', 'amount': 0.5})
    s['fx']['stage1_stale'] = True
    return _resp('morph')


def set_modulator(mid):
    """Edit an addressable modulator's spec. One write reaches every route
    that names it, in both stores."""
    s = get_state()
    m = _modulator_by_id(s, mid)
    if m is None:
        return _resp('morph')
    spec = m.setdefault('spec', {})
    if m.get('kind') == 'lfo':
        if 'lfo_wave' in request.form:
            w = str(request.form['lfo_wave']).lower()
            if w in _LFO_WAVES:
                spec['wave'] = w
        if 'lfo_rate_hz' in request.form:
            try:
                spec['rate_hz'] = max(0.0, min(_LFO_RATE_HZ_MAX,
                                               float(request.form['lfo_rate_hz'])))
            except (ValueError, TypeError):
                pass
        if 'lfo_phase' in request.form:
            try:
                spec['phase'] = float(request.form['lfo_phase']) % 1.0
            except (ValueError, TypeError):
                pass
        if 'lfo_bipolar' in request.form:
            spec['bipolar'] = request.form['lfo_bipolar'] in ('1', 'true', 'on')
    else:
        for fld, lo, hi in (('env_attack', 0.0, 1.0), ('env_decay', 0.0, 1.0),
                            ('env_sustain', 0.0, 1.0), ('env_release', 0.0, 1.0),
                            ('env_attack_tension', -1.0, 1.0),
                            ('env_release_tension', -1.0, 1.0)):
            if fld in request.form:
                try:
                    spec[fld[len('env_'):]] = max(
                        lo, min(hi, float(request.form[fld])))
                except (ValueError, TypeError):
                    pass
    s['fx']['stage1_stale'] = True
    return _resp('morph')


def delete_modulator(mid):
    """Remove a modulator AND every route that names it, in both stores. A
    route whose source no longer exists is not a route — leaving it behind
    would render a row that silently modulates nothing."""
    s = get_state()
    mods = _modulators(s)
    if not any(m.get('id') == mid for m in mods):
        return _resp('morph')
    s['modulators'] = [m for m in mods if m.get('id') != mid]
    for scope in ('morph', 'fx'):
        store = _modmatrix_store(s, scope)
        store['routes'] = [r for r in store['routes']
                           if r.get('source') != mid]
    s['fx']['stage1_stale'] = True
    return _resp('morph')


# ADDRESSABLE MODULATORS, LFO IN Hz.
#
# The registry lives at s['modulators']: a list of {id, kind, spec} dicts,
# SHARED by both matrix stores because a route MOVES between them when
# retargeted across the Morph/Effects divide, and a per-store registry
# would strand its modulator behind. Route `source` is now 'A'..'D', 'SRC'
# (audio envelopes, unchanged) or a modulator id ('LFO 1', 'ENV 2', …).
#
# The LFO spec stores `rate_hz`, not cycles. The engine still eats
# cycles-over-render: _compile_mod_routes converts AT RENDER TIME, where
# length is known. That keeps `synth_lfo` and the two
# `ModMatrix(routes, envelopes)` calls (morph.py:353, effects.py:60)
# untouched — the entire reason the per-route embedded-spec design exists.
# rate_hz defaults to 1.0 (the old cycles=2
# default over the default 2 s render, expressed absolutely).
#
# The setter cap is the FX grid's Nyquist (sr/512/2 ≈ 43 Hz — effects
# sample the matrix per 512-sample block). The morph grid's ceiling is
# LOWER (sr/(fft/overlap)/2, ~5.4 Hz at defaults) and depends on live FFT
# settings, so it is enforced per-store at compile time with a render
# warning, and DISPLAYED live in the matrix because
# modulation above the ceiling aliases.
_DEFAULT_LFO_SPEC = {'wave': 'sine', 'rate_hz': 1.0, 'phase': 0.0,
                     'bipolar': True, 'seed': 42}
_LFO_WAVES = ('sine', 'triangle', 'saw', 'square', 'sh')
_LFO_RATE_HZ_MAX = round(SR_TARGET / 512.0 / 2.0, 2)
_MOD_ID_PREFIX = {'lfo': 'LFO', 'env': 'ENV'}


def _modulators(s):
    """The shared modulator registry (seeded for older tab states)."""
    return s.setdefault('modulators', [])


def _modulator_by_id(s, mid):
    return next((m for m in _modulators(s) if m.get('id') == mid), None)


def _mint_modulator_id(s, kind):
    """Lowest free 'LFO n' / 'ENV n'. Reusing a freed number is fine — ids
    are addresses, not history."""
    prefix = _MOD_ID_PREFIX[kind]
    used = {m.get('id') for m in _modulators(s)}
    n = 1
    while f'{prefix} {n}' in used:
        n += 1
    return f'{prefix} {n}'


def _sanitize_lfo_spec(raw):
    raw = raw if isinstance(raw, dict) else {}
    w = str(raw.get('wave', 'sine')).lower()
    return {'wave':    w if w in _LFO_WAVES else 'sine',
            'rate_hz': _finite(raw.get('rate_hz'), 0.0, _LFO_RATE_HZ_MAX, 1.0),
            'phase':   _finite(raw.get('phase'), 0.0, 1.0, 0.0),
            'bipolar': bool(raw.get('bipolar', True)),
            'seed':    _finite_int(raw.get('seed'), 0, 2**31 - 1, 42)}


def _sanitize_env_spec(raw):
    raw = raw if isinstance(raw, dict) else {}
    return {'attack':          _finite(raw.get('attack'), 0.0, 1.0, 0.1),
            'decay':           _finite(raw.get('decay'), 0.0, 1.0, 0.0),
            'sustain':         _finite(raw.get('sustain'), 0.0, 1.0, 1.0),
            'release':         _finite(raw.get('release'), 0.0, 1.0, 0.1),
            'attack_tension':  _finite(raw.get('attack_tension'), -1.0, 1.0, 0.0),
            'release_tension': _finite(raw.get('release_tension'), -1.0, 1.0, 0.0)}


def _compile_mod_routes(s, scope, length_s, warnings):
    """Resolve addressable modulators into the per-route embedded-spec shape
    ModMatrix has always consumed. THE Hz→cycles conversion point:
    render length is known here and nowhere deeper.

    Per-store ceiling: the modulation is sampled on the consumer's grid
    (morph: one value per analysis hop; effects: per 512-sample block), so a
    rate above that grid's Nyquist ALIASES. Clamped here with a render
    warning — the warning channel has a screen since 23c6a5f.
    """
    if scope == 'morph':
        hop = max(1, int(s['fft']) // max(1, int(s['overlap'])))
        ceiling = SR_TARGET / hop / 2.0
    else:
        ceiling = SR_TARGET / 512.0 / 2.0
    out = []
    for r in _modmatrix_store(s, scope)['routes']:
        r = copy.deepcopy(r)
        m = _modulator_by_id(s, r.get('source'))
        if m is not None:
            if m.get('kind') == 'lfo':
                spec = _sanitize_lfo_spec(m.get('spec'))
                hz = spec.pop('rate_hz')
                if hz > ceiling + 1e-9:
                    warnings.append(
                        f"{m['id']}: {hz:g} Hz exceeds this stage's "
                        f"modulation ceiling ({ceiling:.2f} Hz at the "
                        f"current grid) — clamped. Above it the modulation "
                        f"aliases; lower the rate or raise OVERLAP.")
                    hz = ceiling
                spec['cycles'] = hz * max(0.0, float(length_s))
                r['lfo'] = spec
                r['source'] = 'LFO'
            else:
                r['env'] = _sanitize_env_spec(m.get('spec'))
                r['source'] = 'ENV'
        out.append(r)
    return out

# #3 — default independent-envelope spec applied when a route's source is
# switched to 'ENV'. attack/decay/release are FRACTIONS of the render
# timeline (length-independent, like the LFO's cycles-per-render). The
# default is a gentle fade-in (10 %) / hold / fade-out (10 %) — the
# canonical "fade an effect in without the sample's own attack" shape.
_DEFAULT_ENV = {'attack': 0.1, 'decay': 0.0, 'sustain': 1.0,
                'release': 0.1, 'attack_tension': 0.0, 'release_tension': 0.0}

# Which targets belong to which store.
# (xy_x/xy_y are the 4-way morph targets; morph_alpha the 2-way. 'crossfade'
#  was a second 2-way target and went with the Bias slider on 2026-08-09 —
#  morph_alpha overrides the envelope, which crossfade only offset.)
_MORPH_MOD_TARGETS = {'morph_alpha', 'xy_x', 'xy_y', 'amp_amount',
                      # Continuous NMF depth (only bites when
                      # NMF is active in the mix). voc_imprint left with the
                      # vocoder's UI surface.
                      'nmf_timbre_alpha', 'nmf_rhythm_alpha',
                      # Per-frame modulation of
                      # algorithm parameters. Routed here so a stored route
                      # survives a preset round-trip; the mod-target SELECT
                      # does not offer them yet, because the matrix row is
                      # being redesigned (grouped by modulator) and the
                      # template is out with design. Accepted-but-unoffered is
                      # the safe order — the reverse (offered-but-unaccepted)
                      # is precisely the voc_imprint / alg_*_mix defect, and
                      # test_rendered_options_are_live is an ALLOWLIST for
                      # exactly this reason.
                      'trn_warp', 'stft_power', 'sms_peaks', 'sms_res_warp',
                      'fmt_order', 'erb_reg'}
# (`alg_<engine_key>_mix` destinations were injected here
#  until 2026-08-01. They died with the blend mixer — a relative weight is
#  meaningless with one engine rendering. A stored route naming one is now
#  an unknown target and is dropped on restore, which is the accept-and-
#  ignore contract for every retired target.)
_FX_MOD_TARGETS    = {'filter_cutoff', 'filter_adsr_amount', 'sat_drive',
                      'comp_threshold', 'comp_ratio',
                      # FX wet/dry + delay
                      # feedback throws (engine: effects._wetdry_mod +
                      # tape-delay per-block feedback).
                      'reverb_mix', 'delay_mix', 'delay_feedback',
                      'delay_time_ms',
                      # Delay tone, sub level, sat wet/dry.
                      'delay_tone', 'sub_amount', 'sat_mix'}


def _sanitize_modroute(r, mod_ids=(), legacy=None):
    """Validate + normalise one mod-route dict for preset restore.

    Returns a clean route dict, or None if the source/target are invalid.
    Target-vs-store routing is the caller's job.

    A valid source is an audio letter, 'SRC', or an
    id in `mod_ids` (the restored registry). The legacy shape — source
    'LFO'/'ENV' with the spec EMBEDDED on the route — is MIGRATED, not
    dropped: when `legacy` (a dict with 'state', 'length') is supplied, a
    modulator is minted from the embedded spec and the route repointed at
    it. cycles → rate_hz uses the preset's OWN length, so a preset saved at
    2 cycles over 4 s restores as the same 0.5 Hz it always rendered."""
    if not isinstance(r, dict):
        return None
    src, tgt = r.get('source'), r.get('target')
    if not isinstance(tgt, str) or not tgt:
        return None
    if src in ('LFO', 'ENV') and legacy is not None:
        s = legacy['state']
        length = max(0.001, float(legacy.get('length') or 2.0))
        if src == 'LFO':
            raw = r.get('lfo') if isinstance(r.get('lfo'), dict) else {}
            spec = _sanitize_lfo_spec({
                'wave': raw.get('wave'), 'phase': raw.get('phase'),
                'bipolar': raw.get('bipolar', True), 'seed': raw.get('seed'),
                'rate_hz': _finite(raw.get('cycles'), 0.0, 64.0, 2.0) / length,
            })
            mid = _mint_modulator_id(s, 'lfo')
            _modulators(s).append({'id': mid, 'kind': 'lfo', 'spec': spec})
        else:
            mid = _mint_modulator_id(s, 'env')
            _modulators(s).append({'id': mid, 'kind': 'env',
                                   'spec': _sanitize_env_spec(r.get('env'))})
        src = mid
    elif not (src in ('A', 'B', 'C', 'D', 'SRC') or src in mod_ids):
        return None
    return {'source': src, 'target': tgt,
            # Bipolar: amount ∈ [-1, 1] to match the engine
            # contract (negative = inverted modulation).
            'amount': _finite(r.get('amount'), -1.0, 1.0, 0.5)}


def set_modroute(i, scope='morph'):
    """Update source / target / amount on a mod route by index.

    The LFO/ENV specs left the route for the shared
    modulator registry; `set_modulator` owns them now, and this route's old
    per-row lfo_*/env_* form handling went with them. A posted source must
    be an enabled audio letter, SRC, or a REGISTRY id — an unknown source is
    ignored, not stored, for the same reason unknown targets are dropped
    below. `scope` selects the morph vs FX store."""
    s = get_state()
    routes = _modmatrix_store(s, scope)['routes']
    # Bound BEFORE the index guard: the move is applied after the whole form
    # is read, and an out-of-range index skips the block that sets it. The
    # route-contract suite posts to index 0 of an empty store precisely to
    # catch this shape, and it did.
    move_to = None
    try:
        idx = int(i)
    except (ValueError, TypeError):
        return _modroute_resp(scope)
    if 0 <= idx < len(routes):
        r = routes[idx]
        if 'source' in request.form:
            src = request.form['source']
            if (src in ('A', 'B', 'C', 'D', 'SRC')
                    or _modulator_by_id(s, src) is not None):
                r['source'] = src
        # The unified matrix (2026-08-02) offers BOTH target groups on every
        # row, so a target can name the other store. Validated and, when it
        # does, the route MOVES — the alternative is a select that offers
        # options it silently refuses, the exact defect
        # test_rendered_options_are_live exists to catch.
        #
        # Decided here rather than in the template because the template must
        # not know about stores: it renders one list, and this decides where a
        # row lives. The move happens at the END of the handler, so the route
        # carries its amount and its LFO/ENV spec across with it.
        move_to = None
        if 'target' in request.form:
            t = request.form['target']
            here = _MORPH_MOD_TARGETS if scope == 'morph' else _FX_MOD_TARGETS
            there = _FX_MOD_TARGETS if scope == 'morph' else _MORPH_MOD_TARGETS
            if t in here:
                r['target'] = t
            elif t in there:
                r['target'] = t
                move_to = 'fx' if scope == 'morph' else 'morph'
            # An unknown target is DROPPED, not stored. set_modroute never
            # validated before this, so a retired name could be picked,
            # modulate nothing, and vanish on the next preset round-trip.
        if 'amount' in request.form:
            try:
                # Bipolar modulation. The engine's
                # ModMatrix has always documented amount ∈ [-1, 1] (negative =
                # inverted: source rises → target falls), but the UI clamped to
                # [0, 1], so the entire inverted half was unreachable. Expose it.
                r['amount'] = max(-1.0, min(1.0, float(request.form['amount'])))
            except (ValueError, TypeError):
                pass

        # (The per-route lfo_*/env_* field blocks that lived here moved to
        #  set_modulator — the spec belongs to the registry
        #  entry, and editing it once reaches every route that names it.)

        s['fx']['stage1_stale'] = True
    if move_to is not None:
        # SRC is the Stage-2 input's own envelope and exists only in the FX
        # store. Carried into the morph store it would name a source stage 1
        # never builds — the same "offered but dead" shape one level down —
        # so it degrades to source A, the morph store's own add-default.
        # (Previously this degraded to 'LFO', which is no longer a source; it
        # is a registry KIND.)
        if move_to == 'morph' and str(r.get('source', '')).upper() == 'SRC':
            r['source'] = 'A'
        routes.pop(idx)
        _modmatrix_store(s, move_to)['routes'].append(r)

    return _modroute_resp(scope)


def delete_modroute(i, scope='morph'):
    s = get_state()
    routes = _modmatrix_store(s, scope)['routes']
    # Bound BEFORE the index guard: the move is applied after the whole form
    # is read, and an out-of-range index skips the block that sets it. The
    # route-contract suite posts to index 0 of an empty store precisely to
    # catch this shape, and it did.
    move_to = None
    try:
        idx = int(i)
    except (ValueError, TypeError):
        return _modroute_resp(scope)
    if 0 <= idx < len(routes):
        routes.pop(idx)
        s['fx']['stage1_stale'] = True
    return _modroute_resp(scope)


def _recompute_fx_derived(s):
    """Recompute FX-chain derived state from raw params. Called after
    a preset load mutates the chain so the action-rail summary and the
    compressor IO curve catch up without waiting for the next user edit.

    Summary entries now use FIRST-ACTIVE-WINS
    semantics for duplicate-type slots, matching the readout writeback
    in render_stage_2. Previously the loop overwrote on every slot of
    a type, so the LAST slot in the chain would silently dictate the
    chain summary — confusing UI feedback when duplicates exist."""
    chain = s['fx']['chain']
    count = 0
    summary = {}
    # Track which effect_types have already populated the summary so
    # later duplicates don't overwrite. io_curve_path is always
    # populated per-slot since each slot has its own pane.
    seen_types_in_summary = set()
    for item in chain:
        if not item.get('bypassed') and not item.get('hidden'):
            count += 1
        effect_type = item.get('effect_type') or item['id']
        # Skip hidden + bypassed slots for the summary so the rail
        # reflects what's actually audible. io_curve_path still gets
        # recomputed because the pane is still visible when bypassed.
        is_active = not item.get('bypassed') and not item.get('hidden')
        if effect_type == 'compressor':
            p = item['params']
            item['io_curve_path'] = io_curve_path_compressor(
                p.get('thr', -18.0), p.get('ratio', 4.0), p.get('knee', 6.0))
            if is_active and 'compressor' not in seen_types_in_summary:
                summary['cmp thr']   = f"{p.get('thr', -18.0):.0f} dB"
                summary['cmp ratio'] = f"{p.get('ratio', 4.0):.1f}:1"
                seen_types_in_summary.add('compressor')
        elif effect_type == 'filter':
            p = item['params']
            if is_active and 'filter' not in seen_types_in_summary:
                summary['fil mode'] = str(p.get('mode', 'lpf')).upper()
                summary['fil cut']  = f"{int(p.get('cutoff', 1000))} Hz"
                seen_types_in_summary.add('filter')
        elif effect_type == 'saturation':
            p = item['params']
            if is_active and 'saturation' not in seen_types_in_summary:
                summary['sat mode']  = str(p.get('mode', 'tape')).upper()
                summary['sat drive'] = f"{p.get('drive', 0.5):.2f}"
                seen_types_in_summary.add('saturation')
        elif effect_type == 'reverb':
            p = item['params']
            item['summary'] = (f"room {p.get('room_size', 0.5):.2f} · "
                               f"mix {p.get('mix', 0.3):.2f}")
            if is_active and 'reverb' not in seen_types_in_summary:
                summary['rev room'] = f"{p.get('room_size', 0.5):.2f}"
                summary['rev mix']  = f"{p.get('mix', 0.3):.2f}"
                seen_types_in_summary.add('reverb')
        elif effect_type == 'tapedelay':
            p = item['params']
            item['summary'] = (f"{int(p.get('time_ms', 350))} ms · "
                               f"fb {p.get('feedback', 0.4):.2f} · "
                               f"mix {p.get('mix', 0.35):.2f}")
            if is_active and 'tapedelay' not in seen_types_in_summary:
                summary['dly time'] = f"{int(p.get('time_ms', 350))} ms"
                summary['dly fb']   = f"{p.get('feedback', 0.4):.2f}"
                seen_types_in_summary.add('tapedelay')
        elif effect_type == 'subharmonic':
            p = item['params']
            item['summary'] = (f"{str(p.get('mode', 'both'))} · "
                               f"amt {p.get('amount', 0.5):.2f}")
            if is_active and 'subharmonic' not in seen_types_in_summary:
                summary['sub mode'] = str(p.get('mode', 'both'))
                summary['sub amt']  = f"{p.get('amount', 0.5):.2f}"
                seen_types_in_summary.add('subharmonic')
    s['fx']['enabled_count'] = count
    s['fx']['summary']       = summary


def _preset_export_file():
    """Bundle every preset on disk into a single JSON download.
    Wired both to GET /preset/export (anchor link, hx-boost="false")
    and to POST /preset/action with action=export (legacy form path)."""
    data = json.dumps(_presets.export_all(), indent=2).encode('utf-8')
    return send_file(_io.BytesIO(data),
                     mimetype='application/json',
                     as_attachment=True,
                     download_name='transmutation_presets.json')


def preset_export():
    return _preset_export_file()


def _refresh_preset_list(s):
    """Populate `state.presets` for the utility-bar dropdown."""
    raw = _presets.list_all()
    s['presets'] = [
        {'id': p['filename'],
         'name': p.get('name') or p['filename'],
         'saved': p.get('saved', '')}
        for p in raw
    ]


# `morph_algorithm` was absent here, so a preset
# carried `algorithms` / `alg_mix` but NOT the pick that names
# them. Loading one restored CQT at mix 1.0 into a state whose
# `morph_algorithm` was still the fresh-session 'TRN', and the picker and the
# engine disagreed from the first render of every new tab or restart. The undo
# snapshot had always carried it (see _push_undo); only presets dropped it.
#
# Additive, so PRESET_SCHEMA does not move: a v2 preset written before this
# simply has no key, and resolve_active_engine falls back to the restored
# mixes — which is the right answer for exactly those files.
# ('in_domain' left this tuple 2026-08-01 with the blend mixer. A preset
#  that still carries the key is loaded and the key ignored — the state
#  field is gone and no render reads it.)
_PRESET_TOP_LEVEL_KEYS = (
    'fft', 'overlap', 'length', 'channels',
    'morph_algorithm'
)
PRESET_SCHEMA = 2


class PresetSchemaError(ValueError):
    """Preset cannot be migrated safely by this application version."""


def _migrate_preset_v0_to_v1(data):
    """Today's unversioned shape is already v1-compatible: stamp only."""
    migrated = copy.deepcopy(data)
    migrated['schema'] = 1
    return migrated


def _migrate_preset_v1_to_v2(data):
    """v2 adds the Stage-2 tail. Older presets get the byte-identical
    default (0.0 s) so they restore to exactly the same output length. Pure."""
    migrated = copy.deepcopy(data)
    migrated.setdefault('fx_tail_seconds', 0.0)
    migrated['schema'] = 2
    return migrated


_PRESET_MIGRATIONS = {
    0: _migrate_preset_v0_to_v1,
    1: _migrate_preset_v1_to_v2,
}


def _migrate_preset(data):
    """Return a current-schema copy or raise a user-safe refusal.

    Missing ``schema`` means v0. Migration is deliberately pure: callers can
    compare/apply the original legacy object and the migrated copy without the
    loader mutating its input.
    """
    if not isinstance(data, dict):
        raise PresetSchemaError('preset root must be a JSON object')
    raw = data.get('schema', 0)
    if type(raw) is not int or raw < 0:  # bool is not a valid schema integer
        raise PresetSchemaError('preset schema must be a non-negative integer')
    if raw > PRESET_SCHEMA:
        raise PresetSchemaError(
            f'preset schema {raw} is newer than supported schema '
            f'{PRESET_SCHEMA}')
    migrated = copy.deepcopy(data)
    version = raw
    while version < PRESET_SCHEMA:
        step = _PRESET_MIGRATIONS.get(version)
        if step is None:
            raise PresetSchemaError(
                f'no migration path from preset schema {version}')
        migrated = step(migrated)
        next_version = migrated.get('schema')
        if type(next_version) is not int or next_version <= version:
            raise PresetSchemaError(
                f'preset migration from schema {version} did not advance')
        version = next_version
    if version != PRESET_SCHEMA:
        raise PresetSchemaError(
            f'preset migration produced unsupported schema {version}')
    return migrated


def _serialize_state_for_preset(s):
    """JSON-safe snapshot of state for a preset. Drops raw audio bytes and
    ephemeral render artifacts (stage1/stage2 outputs, _render_time)."""
    out = {'schema': PRESET_SCHEMA}
    out.update({k: copy.deepcopy(s[k])
                for k in _PRESET_TOP_LEVEL_KEYS if k in s})
    out['preprocess']    = copy.deepcopy(s['preprocess'])
    out['engine']        = copy.deepcopy(s['engine'])
    out['algorithms']    = copy.deepcopy(s['algorithms'])
    out['mod_routes']    = copy.deepcopy(s['modmatrix']['routes'])
    # The shared registry rides with the routes that name it.
    out['modulators']    = copy.deepcopy(s.get('modulators') or [])
    out['fx_mod_routes'] = copy.deepcopy(
        s.get('fx', {}).get('modmatrix', {}).get('routes', []))
    # The effects source selector (not the user-loaded override
    # bytes, which are session-only like source audio).
    out['fx_source_select'] = s.get('fx', {}).get('source', {}).get('select', 'morph')
    out['fx_tail_seconds'] = s.get('fx', {}).get('tail_seconds', 0.0)
    out['mode']          = s['engine'].get('mode')
    out['alg_mix']       = {a['code']: a['mix']
                            for a in s['algorithms'] if a['mix'] > 0}
    out['fx_chain'] = [
        {'id': i.get('id'),
         'slot_id': i.get('slot_id') or i.get('id'),
         'effect_type': i.get('effect_type') or i.get('id'),
         'order': i.get('order', 0),
         'bypassed': i.get('bypassed', False),
         'hidden': i.get('hidden', False),
         'params': copy.deepcopy(i['params'])}
        for i in s['fx']['chain']
    ]
    # Sources: settings only, NOT audio bytes (those stay session-scoped)
    out['sources'] = {
        sk: {fk: fv for fk, fv in src.items() if not fk.startswith('_')}
        for sk, src in s['sources'].items()
    }
    return out


def _apply_preset_to_state(s, data):
    """Restore preset dict into state. Additive update; preserves session-
    only fields (audio bytes, stage outputs) untouched."""
    data = _migrate_preset(data)
    # Top-level scalars
    for k in _PRESET_TOP_LEVEL_KEYS:
        if k in data:
            # Bounds shared with set_globals' live-UI clamp.
            if k == 'fft':
                s[k] = _finite_int(data[k], _FFT_MIN, _FFT_MAX, _FFT_DEFAULT)
            elif k == 'overlap':
                s[k] = _finite_int(data[k], _OVERLAP_MIN, _OVERLAP_MAX,
                                   _OVERLAP_DEFAULT)
            elif k == 'length':
                # Preset restore must use THE length
                # normalizer (clamp + 0.1 s snap), not just the clamp, or
                # a restored 0.35 re-opens the display≠engine divergence
                # the /set/globals snap closed.
                s[k] = _norm_length(data[k], _LENGTH_DEFAULT)
                # Owner QA 2026-07-26 — a length that came out of a preset is
                # a deliberate value, so it latches like a typed one. Without
                # this, loading a preset and then a source would silently
                # retune the preset's length to the source's duration.
                s['length_user_set'] = True
            elif k == 'channels':
                ch = _finite_int(data[k], _CHANNELS_MIN, _CHANNELS_MAX,
                                 _CHANNELS_MIN)
                s[k] = 4 if ch >= 4 else 2
            elif k == 'morph_algorithm':
                # Validated against the live bank, not trusted: a preset is a
                # file on disk and an unknown code would put the picker in a
                # state no click could reach. An unrecognised value is dropped
                # so resolve_active_engine falls back to the restored mixes.
                code = str(data[k] or '')
                if any(a['code'] == code for a in s['algorithms']):
                    s[k] = code

    # Preprocess
    if isinstance(data.get('preprocess'), dict):
        p = data['preprocess']
        if 'smooth' in p:
            s['preprocess']['smooth'] = _finite(p['smooth'], 0, 1000, 20)
        if 'agc_atk' in p:
            s['preprocess']['agc_atk'] = _finite(p['agc_atk'], 1, 2000, 50)
        if 'agc_rel' in p:
            s['preprocess']['agc_rel'] = _finite(p['agc_rel'], 1, 5000, 200)
        if 'agc' in p:
            s['preprocess']['agc'] = p['agc']
        if 'conform_mode' in p:
            mode = str(p['conform_mode'])
            s['preprocess']['conform_mode'] = mode if mode in _CONFORM_MODES else 'off'
        if 'conform_reference' in p:
            ref = str(p['conform_reference'])
            s['preprocess']['conform_reference'] = ref if ref in _CONFORM_REFS else 'middle'
        if 'conform_strength' in p:
            s['preprocess']['conform_strength'] = _finite(p['conform_strength'], 0.0, 1.0, 0.5)
        if 'conform_smooth' in p:
            s['preprocess']['conform_smooth'] = _finite(p['conform_smooth'], 0.0, 1.0, 0.35)
        if 'conform_pitch_sensitivity' in p:
            s['preprocess']['conform_pitch_sensitivity'] = _finite(p['conform_pitch_sensitivity'], 0.0, 10.0, 5.0)
        if 'conform_pitch_protect' in p:
            s['preprocess']['conform_pitch_protect'] = bool(p['conform_pitch_protect'])
        # Legacy preset migration: old ENV Follow becomes Conform loudness.
        if p.get('env_follow') and 'conform_mode' not in p:
            s['preprocess']['conform_mode'] = 'loudness'
            s['preprocess']['conform_reference'] = (
                'second' if p.get('env_dir') == 'A ▸ B' else 'first')
            s['preprocess']['conform_strength'] = 0.5
            s['preprocess']['conform_smooth'] = 0.35

    # Engine
    if isinstance(data.get('engine'), dict):
        e = data['engine']
        if 'amp' in e:
            s['engine']['amp'] = _finite(e['amp'], 0.0, 4.0, 1.0)
        # 'bias' and 'alpha_response' are deliberately NOT restored — both
        # controls were deleted 2026-08-09. A preset saved before then still
        # loads; the two keys are ignored rather than rejected, which is the
        # same treatment blend_phase got when it was retired.
        if 'transient_strength' in e:
            s['engine']['transient_strength'] = _finite(e['transient_strength'], 0.0, 1.0, 0.5)
        if 'transient_protect' in e:
            s['engine']['transient_protect'] = _finite(e['transient_protect'], 0.0, 200.0, 10.0)
        if 'pad_x' in e:
            s['engine']['pad_x'] = _finite(e['pad_x'], 0.0, 1.0, 0.5)
        if 'pad_y' in e:
            s['engine']['pad_y'] = _finite(e['pad_y'], 0.0, 1.0, 0.5)
        # (blend_phase dropped on restore since 2026-07-30 — old presets
        # carrying it load clean; the engine no longer reads it.)

        # Curve nodes: rebuild the list, skipping nodes with invalid x/y
        if isinstance(e.get('curve_nodes'), list):
            new_nodes = []
            for n in e['curve_nodes']:
                if not isinstance(n, dict):
                    continue
                x, y = n.get('x'), n.get('y')
                if x is None or y is None:
                    continue
                try:
                    fx, fy = float(x), float(y)
                except (TypeError, ValueError):
                    continue
                if fx != fx or fx < 0 or fx > 1 or fy != fy or fy < 0 or fy > 1:
                    continue
                new_nodes.append({
                    'x': fx, 'y': fy,
                    'tension': _finite(n.get('tension'), -1.0, 1.0, 0.0)
                })
            if len(new_nodes) < 2:
                s['engine']['curve_nodes'] = [
                    {'x': 0.0, 'y': 0.5, 'tension': 0.0},
                    {'x': 1.0, 'y': 0.5, 'tension': 0.0}
                ]
            else:
                s['engine']['curve_nodes'] = new_nodes

        # MSEG state from preset. Routes through the same
        # _sanitize_mseg_segments() helper that the live UI uses so
        # there's exactly one validation path. Older presets won't
        # have an 'mseg' block; preserve the default in that case.
        if isinstance(e.get('mseg'), dict):
            m = e['mseg']
            s['engine'].setdefault('mseg', {})
            if isinstance(m.get('segments'), list):
                s['engine']['mseg']['segments'] = _sanitize_mseg_segments(m['segments'])
            if 'loop_enabled' in m:
                s['engine']['mseg']['loop_enabled'] = bool(m.get('loop_enabled'))
            if 'loop_start' in m:
                try:
                    s['engine']['mseg']['loop_start'] = max(0, int(m['loop_start']))
                except (TypeError, ValueError):
                    pass

        # 'direction' removed 2026-06-02 — no longer restored (older presets may
        # still carry a vestigial "direction" key on disk; it's ignored).
        for k in ('transient_aware',):
            if k in e:
                s['engine'][k] = e[k]

        # Restore onset alignment settings:
        # the serializer writes the full engine block but this whitelist
        # silently dropped the onset-align family and alpha_response, so a
        # loaded preset rendered with alignment off / leader A / linear alpha
        # regardless of what was saved. xy_pairing was the same pre-existing
        # gap (saved, never restored). Same clamps as the live routes.
        if 'onset_align' in e:
            s['engine']['onset_align'] = bool(e['onset_align'])
        if 'onset_align_amount' in e:
            s['engine']['onset_align_amount'] = _finite(
                e['onset_align_amount'], 0.0, 1.0, 1.0)
        if 'onset_align_leader' in e:
            v = str(e['onset_align_leader']).lower()
            s['engine']['onset_align_leader'] = (
                v if v in ('a', 'b', 'c', 'd') else 'a')
        if 'xy_pairing' in e:
            s['engine']['xy_pairing'] = (
                'yx' if e['xy_pairing'] == 'yx' else 'xy')
        # 4-way render mode (2026-08-03) — same whitelist as set_engine. A
        # preset saved before this key existed restores as 'true4', which is
        # the shipped default; for STFT that is also what it always did.
        if 'xy_render_mode' in e:
            s['engine']['xy_render_mode'] = (
                'cascade' if str(e['xy_render_mode']).lower() == 'cascade'
                else 'true4')
        # Per-pass 4-way routing (2026-07-30) — same whitelist rule as
        # set_engine: the saved value must name an engine in the LIVE bank
        # (a preset can outlive an engine), else 'global'.
        _valid_route = ({'global'}
                        | {str(a.get('engine_key'))
                           for a in s.get('algorithms', [])})
        for _rk in ('xy_alg_pass1', 'xy_alg_pass2', 'xy_alg_final'):
            if _rk in e:
                _rv = str(e[_rk]).lower()
                s['engine'][_rk] = _rv if _rv in _valid_route else 'global'

        # XY pad recorded automation round-trip. The serializer
        # already includes the full engine block, so xy_automation +
        # xy_envelopes land in the preset; previously _apply_preset_to_state
        # didn't restore them and a loaded preset silently dropped the
        # recording (automation=False, envelopes={x:[], y:[]}).
        # Sanitize each axis through the same path /set/xy/envelopes uses
        # so the route and preset-load behavior stay in sync. Empty list
        # in the preset stays empty (no spurious 2-point fallback) — only
        # actual recordings hit the sanitiser.
        if 'xy_automation' in e:
            s['engine']['xy_automation'] = bool(e['xy_automation'])
        if isinstance(e.get('xy_envelopes'), dict):
            s['engine'].setdefault('xy_envelopes', {'x': [], 'y': []})
            for axis in ('x', 'y'):
                raw = e['xy_envelopes'].get(axis)
                if isinstance(raw, list):
                    s['engine']['xy_envelopes'][axis] = (
                        _sanitize_mseg_segments(raw) if raw else []
                    )

    # Restore engine.mode. The serializer writes mode in two
    # places: nested at engine.mode (canonical) AND at top-level
    # (legacy back-compat). _apply_preset_to_state previously ignored
    # both, so loading a preset silently kept the prior tab's mode
    # instead of the preset's. Prefer the nested location, fall back
    # to top-level for pre-engine-block presets. Clamp to the known
    # set so a corrupt preset can't poison Stage-2 dispatch. Defined
    # outside the engine-block guard so a preset missing the engine
    # dict but carrying a legacy top-level 'mode' still restores.
    #
    # Legacy 'curve' mode migrates to 'mseg' (the
    # new canonical 2-way envelope mode); the curve_nodes data is
    # ALSO copied into mseg.segments below if mseg.segments is empty,
    # so a legacy preset's hand-drawn envelope is preserved rather
    # than silently lost.
    _raw_mode = None
    if isinstance(data.get('engine'), dict):
        _raw_mode = data['engine'].get('mode')
    if _raw_mode is None:
        _raw_mode = data.get('mode')
    if _raw_mode is not None:
        if _raw_mode in _VALID_ENGINE_MODES:
            s['engine']['mode'] = _raw_mode
        elif _raw_mode == 'curve':
            # Legacy curve mode → migrate to mseg. The curve_nodes
            # data already restored above shares the {x, y, tension}
            # schema with mseg.segments, so we copy it across if the
            # mseg slot is empty. Preserves the user's envelope shape
            # through the curve mode retirement.
            s['engine']['mode'] = 'mseg'
            existing = s['engine'].get('mseg', {}).get('segments', [])
            legacy   = s['engine'].get('curve_nodes', [])
            if not existing and isinstance(legacy, list) and len(legacy) >= 2:
                s['engine'].setdefault('mseg', {})['segments'] = list(legacy)
        else:
            # Any other unknown mode value falls back to the safe
            # default. 'mseg' is sensible because the default state
            # ships at channels=2.
            s['engine']['mode'] = 'mseg'

    # `playback_adsr` is CUT. A pre-cut preset may still carry
    # the key; it is read and discarded rather than restored, because there
    # is no longer anything that would apply it. Nothing warns: the shipped
    # default was already unity, so for every preset saved after that change
    # fix the discarded value is a no-op.

    # Algorithms: merge by code so engine def shape changes don't break loads
    if isinstance(data.get('algorithms'), list):
        by_code = {a['code']: a for a in s['algorithms']}
        for src_a in data['algorithms']:
            if not isinstance(src_a, dict):
                continue
            tgt = by_code.get(src_a.get('code'))
            if not tgt:
                continue
            if 'mix' in src_a:
                tgt['mix'] = _finite(src_a['mix'], 0.0, 1.0, 0.0)
            src_params = {p.get('key'): p.get('value')
                          for p in src_a.get('params', []) if isinstance(p, dict)}
            for p in tgt['params']:
                if p['key'] in src_params:
                    val = src_params[p['key']]
                    if p.get('kind') == 'number':
                        # Clamp preset values to the
                        # param's declared [min, max] (falling back to
                        # the old wide guard if a param has no bounds).
                        # A preset saved before the bounds existed (or
                        # hand-edited) can't smuggle an out-of-range
                        # value past the schema. _finite first to reject
                        # NaN/inf, then bound to min/max + integer-snap.
                        lo = p.get('min', -1e6)
                        hi = p.get('max', 1e6)
                        coerced = _finite(val, lo, hi, p['value'])
                        if p.get('step') == 1:
                            coerced = float(int(round(coerced)))
                        p['value'] = coerced
                    elif p.get('kind') == 'select':
                        if isinstance(val, str):
                            p['value'] = val

    # `alg_slots` is gone; a preset
    # that carries it is loaded and the field ignored. A legacy preset can
    # also carry two or three engines at non-zero mix, which no live UI can
    # now produce and no render would honour (the engine dispatches on
    # `mode`). Collapse it to exactly what resolve_active_engine already
    # resolves, so the bank, the picker and the render agree — rather than
    # leaving phantom mixes that only the preset file remembers.
    # All-zero is left alone: it is the state render_stage_1 refuses on.
    _collapse_alg_mix(s)

    # Mod routes: prefer top-level (validator-cleaned); fall back to nested.
    # Routes now split across two stores by
    # target. Legacy presets stored every route (incl. FX targets) under
    # `mod_routes`; those FX-target routes are migrated into the FX store
    # on restore so old presets keep their effect modulation.
    routes = data.get('mod_routes')
    if routes is None and isinstance(data.get('modmatrix'), dict):
        routes = data['modmatrix'].get('routes')
    fx_routes_in = data.get('fx_mod_routes')

    # Restore the modulator registry FIRST, so route sources can
    # be validated against it. A malformed entry is dropped; ids are
    # whatever the preset says (they are addresses, and routes name them).
    s['modulators'] = []
    for m in (data.get('modulators') or []):
        if not (isinstance(m, dict) and isinstance(m.get('id'), str)
                and m.get('id').strip() and m.get('kind') in _MOD_ID_PREFIX
                and not any(x.get('id') == m['id'] for x in s['modulators'])):
            continue
        san = (_sanitize_lfo_spec if m['kind'] == 'lfo'
               else _sanitize_env_spec)(m.get('spec'))
        s['modulators'].append({'id': m['id'], 'kind': m['kind'], 'spec': san})

    if isinstance(routes, list) or isinstance(fx_routes_in, list):
        # Legacy presets embed LFO/ENV specs on the route; `legacy` lets the
        # sanitiser mint a modulator per embedded spec, converting
        # cycles → rate_hz with the PRESET's length so old presets render at
        # the frequency they always did.
        legacy = {'state': s,
                  'length': data.get('length') or s.get('length') or 2.0}
        mod_ids = {m['id'] for m in s['modulators']}
        morph_routes, fx_routes = [], []
        # Log only. A route this
        # restore cannot place is named in the log and nowhere on screen.
        # These three drops were silent; the validator in engine/presets.py
        # logs its own.
        _plog = _logging.getLogger('transmutation.presets')

        def _unrestored(r, why):
            src = r.get('source') if isinstance(r, dict) else None
            tgt = r.get('target') if isinstance(r, dict) else None
            _plog.warning('Preset: mod route %s→%s not restored (%s)',
                          src or '?', tgt or '?', why)

        # mod_routes: morph-target → morph store; FX-target → FX store (migrate)
        for r in (routes or []):
            sr = _sanitize_modroute(r, mod_ids=mod_ids, legacy=legacy)
            if sr is None:
                _unrestored(r, 'unknown source')
                continue
            if sr['target'] in _FX_MOD_TARGETS:
                fx_routes.append(sr)
            elif sr['target'] in _MORPH_MOD_TARGETS:
                morph_routes.append(sr)
            else:
                _unrestored(r, 'retired target')
        # fx_mod_routes: FX-target only
        for r in (fx_routes_in or []):
            sr = _sanitize_modroute(r, mod_ids=mod_ids, legacy=legacy)
            if sr is not None and sr['target'] in _FX_MOD_TARGETS:
                fx_routes.append(sr)
            else:
                _unrestored(r, 'unknown source or not an effects target')
        s['modmatrix']['routes'] = morph_routes
        s['fx'].setdefault('modmatrix', {'routes': []})['routes'] = fx_routes

    # Effects source selector.
    sel = data.get('fx_source_select')
    if sel in _FX_SOURCE_SELECTS:
        _fx_source(s)['select'] = sel

    # Stage-2 tail (added at schema v2; migrated presets carry 0.0).
    if 'fx_tail_seconds' in data:
        s['fx']['tail_seconds'] = _finite(
            data['fx_tail_seconds'], 0.0, 10.0,
            s['fx'].get('tail_seconds', 0.0))

    # FX chain — restore params and bypass state
    if isinstance(data.get('fx_chain'), list):
        # The chain becomes EXACTLY the
        # preset's. This block used to update and append only, so a slot the
        # user had added with "+ add effect" (compressor-2, ...) survived
        # loading any preset, factory ones included, still enabled.
        #   * slots that are not one of the six defaults are removed; the
        #     loop below re-creates any the preset itself carries;
        #   * the six defaults are reset to hidden + bypassed — the state
        #     remove_fx leaves a slot in — and NEVER deleted: templates, mod
        #     targets and the wizard recipes all address them by id.
        # A preset with no `fx_chain` never reaches here and leaves the chain
        # alone. Undo is unaffected: _preset_load_snapshot holds the whole
        # chain and the slot counter.
        _default_ids = {d.get('slot_id') or d['id']
                        for d in _default_fx_chain()}
        s['fx']['chain'] = [f for f in s['fx']['chain']
                            if (f.get('slot_id') or f['id']) in _default_ids]
        for f in s['fx']['chain']:
            f['hidden'] = True
            f['bypassed'] = True
        by_id = {f.get('slot_id') or f['id']: f for f in s['fx']['chain']}
        for fp in data['fx_chain']:
            if not isinstance(fp, dict):
                continue
            # Support both old (id-only) and new (slot_id +
            # effect_type) preset shapes. Old presets get effect_type
            # inferred from id.
            slot_id = fp.get('slot_id') or fp.get('id')
            effect_type = fp.get('effect_type') or fp.get('id')

            tgt = by_id.get(slot_id)
            if not tgt:
                # Duplicate or extra slot in preset. Append it.
                if effect_type in ('compressor', 'filter', 'saturation',
                                   'reverb', 'tapedelay', 'subharmonic'):
                    template_slot = next(
                        (slot for slot in _default_fx_chain()
                         if slot.get('effect_type') == effect_type), None)
                    if template_slot:
                        tgt = copy.deepcopy(template_slot)
                        tgt['id'] = slot_id
                        tgt['slot_id'] = slot_id
                        tgt['effect_type'] = effect_type
                        tgt['order'] = _finite_int(fp.get('order'), 0, 100, 0)
                        s['fx']['chain'].append(tgt)
                        by_id[slot_id] = tgt

            if not tgt:
                continue

            if 'bypassed' in fp:
                tgt['bypassed'] = bool(fp['bypassed'])
            if 'hidden' in fp:
                tgt['hidden'] = bool(fp['hidden'])
            if 'order' in fp:
                tgt['order'] = _finite_int(fp['order'], 0, 100, 0)

            if isinstance(fp.get('params'), dict):
                src_params = fp['params']
                for pk, pv in src_params.items():
                    if pk not in tgt['params']:
                        continue
                    if effect_type == 'compressor':
                        if pk == 'thr':
                            tgt['params'][pk] = _finite(pv, -60.0, 0.0, tgt['params'][pk])
                        elif pk == 'ratio':
                            tgt['params'][pk] = _finite(pv, 1.0, 100.0, tgt['params'][pk])
                        elif pk == 'knee':
                            tgt['params'][pk] = _finite(pv, 0.0, 24.0, tgt['params'][pk])
                        elif pk == 'atk':
                            tgt['params'][pk] = _finite(pv, 0.0, 1.0, tgt['params'][pk])
                        elif pk == 'rel':
                            tgt['params'][pk] = _finite(pv, 0.0, 5.0, tgt['params'][pk])
                        elif pk == 'auto_gain':
                            # Saved since the key
                            # existed, never restored: a preset saved with
                            # auto-gain off came back with it on. A real
                            # boolean only; anything else keeps the current
                            # value rather than being coerced by truthiness
                            # (the string "false" is truthy).
                            if isinstance(pv, bool):
                                tgt['params'][pk] = pv
                    elif effect_type == 'filter':
                        if pk == 'cutoff':
                            tgt['params'][pk] = _finite_int(pv, 20, 22050, tgt['params'][pk])
                        elif pk == 'q':
                            tgt['params'][pk] = _finite(pv, 0.1, 20.0, tgt['params'][pk])
                        elif pk == 'adsr_amount':
                            # Fix E — Hz range, kept in parity with
                            # _FX_PARAM_RANGES above.
                            tgt['params'][pk] = _finite(pv, -10000.0, 10000.0,
                                                        tgt['params'][pk])
                        elif pk == 'mode' and pv in ('lpf', 'hpf', 'bpf'):
                            tgt['params'][pk] = pv
                        elif pk == 'adsr' and isinstance(pv, dict):
                            # The filter's envelope
                            # was saved and never restored, so a preset
                            # brought back the envelope AMOUNT with the
                            # default (flat) shape. Same bounds as the live
                            # route, set_fx_params: times in [0, 10] s,
                            # sustain level in [0, 1].
                            adsr = tgt['params'].setdefault('adsr', {})
                            for ak in ('atk', 'dcy', 'sus', 'rel'):
                                if ak in pv:
                                    hi = 1.0 if ak == 'sus' else 10.0
                                    adsr[ak] = _finite(pv[ak], 0.0, hi,
                                                       adsr.get(ak, 0.0))
                    elif effect_type == 'saturation':
                        if pk == 'drive':
                            tgt['params'][pk] = _finite(pv, 0.0, 4.0, tgt['params'][pk])
                        elif pk == 'mix':
                            tgt['params'][pk] = _finite(pv, 0.0, 1.0, tgt['params'][pk])
                        elif pk == 'mode':
                            # Engine-valid modes are
                            # tape/tube/clipper. Legacy presets saved
                            # under the broken earlier UI list could have
                            # mode='clip' or mode='fold'; both rendered
                            # as the engine's clipper branch (see
                            # engine/effects.py L327 `else: clipper`),
                            # so migrate them to 'clipper' on restore
                            # to preserve the user's actual audible
                            # choice. Unknown values are silently
                            # rejected (default kept).
                            if pv in ('tape', 'tube', 'clipper'):
                                tgt['params'][pk] = pv
                            elif pv in ('clip', 'fold'):
                                tgt['params'][pk] = 'clipper'
                        # 'output' branch removed. Engine
                        # apply_saturation never accepted this field;
                        # default state no longer carries it; the
                        # `if pk not in tgt['params']: continue` guard
                        # at the top of this loop now safely skips any
                        # legacy preset's stray 'output' value.
                    elif effect_type == 'reverb':
                        # Clamps mirror the engine's
                        # np.clip ranges in apply_reverb.
                        if pk in ('room_size', 'damping', 'mix'):
                            tgt['params'][pk] = _finite(pv, 0.0, 1.0, tgt['params'][pk])
                        elif pk == 'pre_delay':
                            tgt['params'][pk] = _finite(pv, 0.0, 500.0, tgt['params'][pk])
                    elif effect_type == 'tapedelay':
                        if pk == 'time_ms':
                            tgt['params'][pk] = _finite(pv, 1.0, 5000.0, tgt['params'][pk])
                        elif pk == 'feedback':
                            tgt['params'][pk] = _finite(pv, 0.0, 0.95, tgt['params'][pk])
                        elif pk in ('wow_flutter', 'tone', 'drive', 'mix'):
                            tgt['params'][pk] = _finite(pv, 0.0, 1.0, tgt['params'][pk])
                    elif effect_type == 'subharmonic':
                        if pk == 'mode' and pv in ('reinforce', 'synth', 'both'):
                            tgt['params'][pk] = pv
                        elif pk in ('amount', 'tone', 'mix'):
                            tgt['params'][pk] = _finite(pv, 0.0, 1.0, tgt['params'][pk])
                        elif pk == 'attack':
                            tgt['params'][pk] = _finite(pv, 1.0, 200.0, tgt['params'].get(pk, 20.0))
                        elif pk == 'release':
                            tgt['params'][pk] = _finite(pv, 1.0, 500.0, tgt['params'].get(pk, 20.0))
        # Sort chain by order after restore
        s['fx']['chain'].sort(key=lambda x: x.get('order', 0))

        # Advance _slot_counter past any restored
        # slot numbers. A preset carrying e.g. "compressor-2" while the counter
        # was still at 1 would make the next add_fx_typed mint "compressor-2"
        # again — a duplicate slot_id (two slots sharing an id → edits/readouts
        # cross-wire). Bump each type's counter to the max restored suffix.
        counter = s['fx'].setdefault(
            '_slot_counter', {'compressor': 1, 'filter': 1, 'saturation': 1})
        for it in s['fx']['chain']:
            sid = str(it.get('slot_id') or it.get('id') or '')
            et  = it.get('effect_type') or it.get('id')
            if '-' in sid:
                suffix = sid.rsplit('-', 1)[-1]
                if suffix.isdigit():
                    counter[et] = max(counter.get(et, 1), int(suffix))

    # Sources: restore non-audio fields (ADSR, pitch, reverse, trim).
    if isinstance(data.get('sources'), dict):
        for sk, sv in data['sources'].items():
            if sk not in s['sources'] or not isinstance(sv, dict):
                continue
            tgt_src = s['sources'][sk]
            for fk, fv in sv.items():
                if fk.startswith('_'):
                    continue
                if fk == 'is_active' and not tgt_src.get('_audio_bytes'):
                    continue
                if fk == 'adsr' and isinstance(fv, dict):
                    for ak in ('atk', 'dcy', 'sus', 'rel'):
                        if ak in fv:
                            tgt_src['adsr'][ak] = _finite(fv[ak], 0.0, 10.0, tgt_src['adsr'][ak])
                    for ak in ('a_tn', 'r_tn'):
                        if ak in fv:
                            tgt_src['adsr'][ak] = _finite(fv[ak], -1.0, 1.0, 0.0)
                elif fk == 'trim_start':
                    tgt_src[fk] = _finite(fv, 0.0, 1.0, 0.0)
                elif fk == 'trim_end':
                    tgt_src[fk] = _finite(fv, 0.0, 1.0, 1.0)
                elif fk == 'pitch':
                    tgt_src[fk] = _finite_int(fv, -2400, 2400, 0)
                elif fk == 'gain_db':
                    # Per-source gain MUST
                    # be in the restore allowlist or saved presets reload
                    # with default 0 dB regardless of what the user
                    # saved. Same clamp range as the UI handler.
                    tgt_src[fk] = _finite(fv, -60.0, 12.0, 0.0)
                elif fk == 'loop_mode':
                    # THE allowlist. `_serialize_state_for_preset` writes every
                    # non-underscore source field automatically, so loop_mode
                    # was already being SAVED the moment the state key existed —
                    # without this branch it would have been dropped silently on
                    # restore, and a preset would have loaded with ping-pong off
                    # while its file said otherwise. That is the silent-discard
                    # trap this repo has hit three times; a saved key with no
                    # restore branch is exactly its shape.
                    tgt_src[fk] = 'pingpong' if fv == 'pingpong' else 'off'
                elif fk in ('reversed', 'is_active'):
                    tgt_src[fk] = fv
            # Enforce start < end with min slice
            ts = float(tgt_src.get('trim_start', 0.0) or 0.0)
            te = float(tgt_src.get('trim_end',   1.0) or 1.0)
            if te - ts < 0.01:
                tgt_src['trim_start'] = 0.0
                tgt_src['trim_end']   = 1.0

    # Final consistency pass. engine.mode is
    # channel-coupled by design after the curve-mode removal: 2-way
    # uses 'mseg' (envelope editor), 4-way uses 'pad' (XY surface).
    # If a preset's restored mode is inconsistent with its restored
    # channels (e.g. a preset saved with channels=4 + mode='mseg'
    # before the auto-coupling in set_globals landed), normalize the
    # mode to match channels. The UI gates editor visibility on
    # channels too, so without this pass the user would land in a
    # state where engine.mode says one thing but the displayed editor
    # is the other.
    if s.get('channels') == 4 and s['engine'].get('mode') != 'pad':
        s['engine']['mode'] = 'pad'
    elif s.get('channels') == 2 and s['engine'].get('mode') != 'mseg':
        s['engine']['mode'] = 'mseg'


def preset_action():
    """Handle the utility-bar preset actions: save · load · delete · export · import."""
    s = get_state()
    action = (request.form.get('action') or '').lower().strip()

    if action == 'save':
        name = (request.form.get('preset_name')
                or s.get('preset_name') or '').strip()
        if not name:
            return redirect(request.referrer or url_for('morph'))
        snapshot = _serialize_state_for_preset(s)
        result = _presets.save(name, snapshot)
        s['preset_name']   = name
        s['active_preset'] = result.get('filename')
        _refresh_preset_list(s)
        return redirect(request.referrer or url_for('morph'))

    if action == 'load':
        fname = (request.form.get('preset') or '').strip()
        if not fname:
            return redirect(request.referrer or url_for('morph'))
        data = _presets.load(fname)
        if isinstance(data, dict):
            try:
                # Validate/migrate before consuming an undo slot. The apply
                # helper migrates defensively too, but doing it here guarantees
                # future/invalid schemas leave both settings and history alone.
                migrated = _migrate_preset(data)
            except PresetSchemaError as exc:
                _warn(s, f'Preset load refused: {exc}.')
                _refresh_preset_list(s)
                return redirect(request.referrer or url_for('morph'))
            _push_undo(s, 'preset_load', 'preset load',
                       _preset_load_snapshot(s))
            _apply_preset_to_state(s, migrated)
            s['active_preset'] = fname
            s['preset_name']   = migrated.get('_name', '')
            # Surface validator warnings on the next render output panel
            warns = migrated.get('_warnings') or []
            if warns:
                s['stage1']['_warnings'] = (
                    list(s['stage1'].get('_warnings', [])) + warns)
            # Recompute derived FX state — chain summary, enabled count,
            # compressor io_curve path — so the action rail/FX panes
            # reflect the loaded preset immediately rather than showing
            # the stale pre-load chip text.
            _recompute_fx_derived(s)
            s['fx']['stage1_stale'] = True
            # A preset replaces the chain and the
            # morph settings, so the cached FX render describes neither.
            # Same rule as every FX route: any change invalidates.
            _invalidate_stage2(s)
        _refresh_preset_list(s)
        return redirect(request.referrer or url_for('morph'))

    if action == 'delete':
        fname = (request.form.get('preset') or '').strip()
        if fname:
            _presets.delete(fname)
            if s.get('active_preset') == fname:
                s['active_preset'] = None
        _refresh_preset_list(s)
        return redirect(request.referrer or url_for('morph'))

    if action == 'export':
        # Fall-through to the dedicated GET route below — but if a caller
        # still POSTs action=export (legacy form button), serve directly.
        return _preset_export_file()

    if action == 'import':
        f = request.files.get('preset_file')
        if f and f.filename:
            # Bound the import surface. Pre-fix this branch did
            # an unbounded json.loads on whatever was uploaded, then
            # _presets.save'd every dict in the payload. A 100 MB JSON
            # could land thousands of pathological presets on disk
            # before the per-preset `_apply_preset_to_state` clamps
            # ever got a chance to run (they only fire on LOAD, not
            # on SAVE). Cap the file bytes and the number of presets
            # unpacked. Anything bigger is either a misclick or fuzz.
            try:
                raw = f.read(_MAX_PRESET_FILE_BYTES + 1)
                if len(raw) > _MAX_PRESET_FILE_BYTES:
                    s['stage1']['_warnings'] = (
                        list(s['stage1'].get('_warnings', [])) + [
                            f'Preset import rejected: file exceeds '
                            f'{_MAX_PRESET_FILE_BYTES // 1024} KiB limit. '
                            'Presets are JSON config; this size implies a '
                            'misclick or corrupt file.'])
                    _refresh_preset_list(s)
                    return redirect(request.referrer or url_for('morph'))
                payload = json.loads(raw)
                if not isinstance(payload, list):
                    payload = [payload]
                if len(payload) > _MAX_PRESETS_PER_IMPORT:
                    s['stage1']['_warnings'] = (
                        list(s['stage1'].get('_warnings', [])) + [
                            f'Preset import truncated: file contained '
                            f'{len(payload)} entries · cap is '
                            f'{_MAX_PRESETS_PER_IMPORT}. First '
                            f'{_MAX_PRESETS_PER_IMPORT} imported.'])
                    payload = payload[:_MAX_PRESETS_PER_IMPORT]
                for p in payload:
                    if not isinstance(p, dict):
                        continue
                    try:
                        migrated = _migrate_preset(p)
                    except PresetSchemaError as exc:
                        _warn(s, f'Preset import refused: {exc}.')
                        continue
                    name = str(migrated.get('_name') or 'imported').strip()
                    _presets.save(name or 'imported', migrated)
            except Exception:
                traceback.print_exc()
        _refresh_preset_list(s)
        return redirect(request.referrer or url_for('morph'))

    return redirect(request.referrer or url_for('morph'))
