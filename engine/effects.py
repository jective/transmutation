# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
SPECTRAMORPHH — Effects Chain (Stage 2)
Vintage compressor · Multi-mode filter with ADSR modulation · Saturation
Mod-matrix routing: comp_threshold, comp_ratio, filter_cutoff, sat_drive
"""
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, lfilter, resample_poly
from engine.adsr import generate_adsr
from engine.modmatrix import ModMatrix, compute_envelope
from engine.algorithms.base import RenderAborted, check_cancel
from engine.subharmonic import synth_subharmonic


# ─────────────────────────────────────────────────────────────────────────────
# ROUTER
# ─────────────────────────────────────────────────────────────────────────────

def apply_effects_chain(audio, sr, effects_params, routing, mod_routes=None,
                        source_envelopes=None, cancel=None, tail_samples=0,
                        return_stats=False):
    """Process audio through effects in user-defined routing order.

    `tail_samples` (default 0) pads that many zeros ONCE before the
    chain so reverb/tape-delay ring into the padded region; 0 (and every
    legacy caller) is byte-identical to the original behaviour.

    `routing` is now a list of slot_ids (not type
    names) so duplicate-type slots are supported: e.g. a chain like
    ['compressor', 'filter', 'compressor-2'] applies two compressors
    in series with a filter between them.

    Each `effects_params[slot_id]` dict carries an `effect_type` key
    (one of 'compressor', 'filter', 'saturation') that controls
    which apply_* function is called. For backward-compat with
    older callers (and the legacy fixed-slot defaults where
    slot_id == type-name), the dispatch falls back to treating the
    slot_id AS the effect_type when `effect_type` is absent."""
    out = audio.astype(np.float64)
    # Pad `tail_samples` zeros once so
    # reverb/tape-delay ring into the padded region and every downstream effect
    # processes the tail. Default 0 → no-op → byte-identical output.
    tail_samples = max(0, int(tail_samples))
    if tail_samples:
        out = np.pad(out, (0, tail_samples))

    # Build mod matrix from pre-computed source envelopes
    mm = None
    if mod_routes:
        envs = {}
        if source_envelopes:
            envs = {k: np.array(v) for k, v in source_envelopes.items()}
        else:
            # Fallback if no source envelopes are provided
            env = compute_envelope(out, sr)
            envs = {'a': env, 'b': env, 'c': env, 'd': env}
        mm = ModMatrix(mod_routes, envs)

    # Stage-2 progress + cancel wiring.
    #
    # The cancel token is the per-tab _RenderToken (engine/render_cancel.py)
    # acquired by render_stage_2 via begin_render(). We poll between
    # each effect (per-effect granularity — the spec's minimum) and
    # report progress as (i+1)/n_active so the UI bar moves smoothly
    # across a multi-effect chain. Per-block granularity would need
    # invasive hooks inside each apply_* function (compressor's
    # sample-by-sample envelope loop, filter's sosfilt blocks, etc.);
    # deferred until post-beta feedback determines whether the per-
    # effect cadence is rough enough to warrant the extra surgery.
    #
    # The token is duck-typed: bare threading.Event still works (no
    # set_progress) so existing test callers don't break. set_progress
    # honours the partition set by the caller (render_stage_2 will
    # typically set partition before calling so the FX bar slice
    # doesn't trample any prep/post slices).
    _setp = getattr(cancel, 'set_progress', None) if cancel is not None else None

    # Count active slots upfront so per-effect fractions are accurate.
    n_active = sum(
        1 for sid in routing
        if effects_params.get(sid, {}).get('enabled', True)
    )
    n_active = max(1, n_active)
    done = 0
    stats = {}          # slot_id → per-effect telemetry (return_stats only)

    for slot_id in routing:
        p = effects_params.get(slot_id, {})
        if not p.get('enabled', True):
            continue
        # Cancel check at every effect boundary — minimum granularity
        # the user expects (no hung renders past the current effect).
        # Inside-effect cancel would need RenderAborted checks in the
        # sample loops, again post-beta if needed.
        check_cancel(cancel)
        # Dispatch by effect_type with slot_id fallback for
        # back-compat.
        # Modulation routing is shared across slots of the same type:
        # target keys are global per-type (comp_threshold, filter_cutoff,
        # sat_drive). Every slot of a given type receives the SAME
        # modulation signal. This is not a first-slot-wins policy.
        # Each slot still
        # applies the modulation to its own params, so e.g. two
        # compressors with different thresholds will both see their
        # threshold modulated by the same envelope distance.
        # True per-slot mod-route disambiguation (Option B) would
        # require modmatrix.py to key targets by slot_id, not type.
        et = p.get('effect_type') or slot_id
        if et == 'compressor':
            # Telemetry is collected PER SLOT, keyed by
            # slot_id, so a chain with two compressors reports two honest sets
            # rather than one chain-wide number attributed to whichever slot
            # the readout writer happened to find first.
            if return_stats:
                out, _st = apply_compressor(out, sr, p, mm, return_stats=True)
                stats[slot_id] = _st
            else:
                out = apply_compressor(out, sr, p, mm)
        elif et == 'filter':
            out = apply_filter(out, sr, p, mm)
        elif et == 'saturation':
            out = apply_saturation(out, sr, p, mm)
        elif et == 'reverb':
            out = apply_reverb(out, sr, p, mm)
        elif et == 'tapedelay':
            out = apply_tape_delay(out, sr, p, mm)
        elif et == 'subharmonic':
            out = apply_subharmonic(out, sr, p, mm)
        done += 1
        if _setp is not None:
            _setp(done / n_active, 'fx')

    # Final cancel check so an abort fired during the last effect's
    # body is still surfaced as RenderAborted rather than returning
    # partially-processed audio.
    check_cancel(cancel)
    return (out, stats) if return_stats else out


# ─────────────────────────────────────────────────────────────────────────────
# VINTAGE COMPRESSOR
# ─────────────────────────────────────────────────────────────────────────────

def _static_makeup_gain(pre, post):
    """ONE scalar make-up gain: the whole-signal RMS the compression cost.

    Previously, `auto_gain`
    used `_local_makeup_gain` below — a per-512-sample-block RMS restoration
    with ~35 ms smoothing. That is the INVERSE of the gain-reduction envelope
    at every timescale slower than the smoothing, so it handed back exactly
    what the compressor had just taken. Measured, tone with -24/-3 dBFS halves,
    threshold -20, 4:1, 10 ms / 100 ms:

        auto_gain ON    input macro range 21.0 dB -> output 21.0 dB
        auto_gain OFF   input macro range 21.0 dB -> output  9.4 dB

    with the GR meter truthfully reporting 11.7 dB of reduction in BOTH cases.
    The compressor compressed and the make-up put the dynamics straight back;
    the meter was honest about work the listener could not hear. "A control
    that lies" is the one defect class this project exists to not have.

    A make-up gain is a level trim: it restores the LOUDNESS lost to gain
    reduction, once, for the whole signal. It is not a second, inverted
    dynamics processor. One scalar cannot re-expand anything, which is
    precisely why it is the right answer here — the same reasoning that
    removed the moving local gain curve from the morph path in 2026-07-11
    (a fixed scalar is level management; a time-varying curve is dynamics
    processing, and invisible dynamics processing must not exist).

    The [0.125, 8.0] clamp is kept from the local version: it bounds a
    pathological ratio on near-silent input.
    """
    pre = np.asarray(pre, dtype=np.float64)
    post = np.asarray(post, dtype=np.float64)
    n = min(len(pre), len(post))
    if n == 0:
        return 1.0
    eps = 1e-10
    orig_rms = float(np.sqrt(np.mean(pre[:n] ** 2) + eps))
    comp_rms = float(np.sqrt(np.mean(post[:n] ** 2) + eps))
    if comp_rms <= eps or orig_rms <= eps:
        return 1.0
    return float(np.clip(orig_rms / comp_rms, 0.125, 8.0))


# Polyphase oversampling factor for the waveshaper only.
# 4x puts the first tanh/clipper images above the downsampling filter's
# stopband instead of folding them back in-band. Owner ruling was "2-4x"; the
# upper end was taken. Measured on a 5 kHz sine at full tape drive, alias
# level relative to the fundamental:
#
#     fold-back at   base rate      4x
#        19.1 kHz      -15.3 dB    -49.7 dB
#         9.1 kHz      -19.5 dB    -88.8 dB
#         0.9 kHz      -23.2 dB    -89.8 dB
#
# COST, measured, because the first version of this comment guessed "~1.4x"
# and was wrong by more than an order of magnitude: 0.5 ms -> 10.6 ms per 2 s
# of audio, i.e. ~21x the stage's own cost. It is taken anyway because the
# absolute figure is ~0.5% of realtime and the saturation stage was by far the
# cheapest thing in the chain; it is still cheaper than the filter. If a
# future profile shows it mattering, 2x recovers most of the benefit.
_SAT_OVERSAMPLE = 4


def _local_makeup_gain(pre, post, block_size=512):
    """Smoothed local RMS make-up curve. RETIRED from the render path 2026-08-10
    (see `_static_makeup_gain`); retained and unit-tested because it
    is the correct machinery for an explicit, user-facing "levelling" option
    should one ever be wanted, exactly as `_block_energy_gain` was retained on
    the morph side for the same reason."""
    pre = np.asarray(pre, dtype=np.float64)
    post = np.asarray(post, dtype=np.float64)
    n = min(len(pre), len(post))
    if n == 0:
        return np.array([], dtype=np.float64)
    block_size = max(128, int(block_size))
    n_blocks = max(1, (n + block_size - 1) // block_size)
    ratios = np.ones(n_blocks, dtype=np.float64)
    eps = 1e-10
    for bi in range(n_blocks):
        s = bi * block_size
        e = min(n, s + block_size)
        if e <= s:
            continue
        orig_rms = float(np.sqrt(np.mean(pre[s:e] ** 2) + eps))
        comp_rms = float(np.sqrt(np.mean(post[s:e] ** 2) + eps))
        if comp_rms > eps and orig_rms > eps:
            ratios[bi] = np.clip(orig_rms / comp_rms, 0.125, 8.0)
    if n_blocks >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        ratios = np.convolve(np.pad(ratios, (1, 1), mode='edge'),
                             kernel, mode='valid')
    if n_blocks == 1:
        return np.full(n, ratios[0], dtype=np.float64)
    centers = np.arange(n_blocks, dtype=np.float64) * block_size + block_size / 2.0
    return np.interp(np.arange(n, dtype=np.float64), centers, ratios)


def apply_compressor(audio, sr, params, mm=None, return_stats=False):
    """
    Feed-forward compressor with soft knee and optional auto make-up gain.
    Supports mod-matrix routing for comp_threshold and comp_ratio.

    `return_stats=True` additionally returns the per-effect telemetry dict
    described in `_compressor_stats` — the same opt-in shape `_soft_limit`
    uses, so every existing caller keeps its array-only contract
    and its byte-identical output.

    params keys
    -----------
    threshold  : dB  (default -18)
    ratio      : compression ratio  (default 4.0)
    knee       : knee width in dB   (default 6.0)
    attack     : seconds            (default 0.010)
    release    : seconds            (default 0.100)
    auto_gain  : bool               (default True)
    """
    thr  = float(params.get('threshold', -18.0))
    # Floor the ratio at 1.0 (the
    # documented comp_ratio domain is [1.0, 20.0], see modmatrix.py). A ratio of
    # 0 (reachable via the live FX setter pre-fix) made the gain computer divide
    # by zero → inf/NaN gain → blown-up output. 1.0 = 1:1 = no compression.
    rat  = max(1.0, float(params.get('ratio', 4.0)))
    knee = float(params.get('knee', 6.0))
    atk  = float(params.get('attack', 0.010))
    rel  = float(params.get('release', 0.100))
    auto = bool (params.get('auto_gain', True))

    x    = audio.astype(np.float64)
    eps  = 1e-10

  # ── Ballistic level detector (Linear domain to prevent ripple) ──────────
    a_c    = np.exp(-1.0 / max(atk * sr, 1))
    r_c    = np.exp(-1.0 / max(rel * sr, 1))
    
    lvl_lin = np.abs(x)
    env_lin = np.zeros_like(x)
    env_lin[0] = lvl_lin[0]
    
    for i in range(1, len(x)):
        c = a_c if lvl_lin[i] > env_lin[i - 1] else r_c
        env_lin[i] = c * env_lin[i - 1] + (1 - c) * lvl_lin[i]
        
    ldb = 20.0 * np.log10(np.maximum(env_lin, eps))

    # ── Gain computer — per-sample interpolated params when mod routing ────
    has_mod = mm is not None and (mm.has_target('comp_threshold') or
                                   mm.has_target('comp_ratio'))
    if has_mod:
        # Threshold/ratio were single scalars
        # per 512-sample block, so a moving route re-aimed the whole gain law
        # in a hard step at every block edge (≈86 Hz at 44.1 kHz; measured
        # 3–6× the interior sample-delta at the edges). Interpolate both to
        # per-sample arrays with the same _block_mod_to_sample de-zipper the
        # 2026-06-07 FX-mix destinations use, and evaluate the gain computer
        # vectorized over the sample-indexed arrays. A route pinned to a
        # constant yields constant arrays → identical to the static path.
        thr_arr = _block_mod_to_sample(
            lambda bi, nb: float(mm.get('comp_threshold', thr, bi, nb)),
            len(x))
        # The 1.0 ratio floor now clamps inside the anchor lambda (so
        # interpolation happens between already-legal block values, matching
        # the old per-block clamp semantics).
        rat_arr = _block_mod_to_sample(
            lambda bi, nb: max(1.0, float(mm.get('comp_ratio', rat, bi, nb))),
            len(x))
        hk      = knee / 2.0
        gdb     = np.zeros_like(ldb)
        above   = ldb >  (thr_arr + hk)
        in_knee = (ldb >= (thr_arr - hk)) & ~above
        gdb[above] = (thr_arr[above]
                      + (ldb[above] - thr_arr[above]) / rat_arr[above]
                      - ldb[above])
        if knee > 0.0:
            kin = ldb[in_knee] - thr_arr[in_knee] + hk
            gdb[in_knee] = ((1.0 / rat_arr[in_knee] - 1.0)
                            * (kin ** 2) / (2.0 * knee))
    else:
        hk      = knee / 2.0
        gdb     = np.zeros_like(ldb)
        above   = ldb >  (thr + hk)
        in_knee = (ldb >= (thr - hk)) & ~above
        gdb[above] = thr + (ldb[above] - thr) / rat - ldb[above]
        if knee > 0.0:
            kin = ldb[in_knee] - thr + hk
            gdb[in_knee] = (1.0 / rat - 1.0) * (kin ** 2) / (2.0 * knee)

    gain = 10.0 ** (gdb / 20.0)

    # ── Auto make-up gain ─────────────────────────────────────────────────
    # The curve is kept in a name so it can be REPORTED.
    # The arithmetic is untouched; `return_stats=False` is byte-identical.
    makeup_curve = None
    if auto:
        comp = x * gain
        # ONE scalar, not a per-block curve. See
        # `_static_makeup_gain`. `makeup_curve` stays the name the telemetry
        # reads; a scalar broadcasts through `_compressor_stats` unchanged.
        makeup_curve = _static_makeup_gain(x, comp)
        gain = gain * makeup_curve

    out = (x * gain).astype(np.float32)
    if not return_stats:
        return out
    return out, _compressor_stats(gdb, makeup_curve)


def _compressor_stats(gdb, makeup_curve):
    """Honest per-effect compressor telemetry.

    The panel used to derive GR and make-up from the
    WHOLE CHAIN's input and output RMS:

        gr_avg = max(0, in_db - out_db)
        makeup = max(0, out_db - in_db + gr_avg)

    which is two halves of one number — whenever one is non-zero the other is
    identically zero, so they could never both report. Worse, they measured a
    level change that `auto_gain` (default ON) exists specifically to cancel,
    across every other effect in the chain as well. Measured on a single
    compressor at defaults, a real 22.9 dB of reduction displayed as GR 5.3 dB
    with make-up +0.0 dB.

    `gdb` is the actual per-sample gain reduction the gain computer applied
    (negative dB) and it was being discarded. GR and make-up now come from
    that and from the make-up curve — two genuinely independent quantities,
    measured on THIS effect rather than on the chain.

    `engaged_pct` is reported because an average over the whole render is
    misleading on sparse material: 22 dB of reduction on 3% of samples and
    0.7 dB across all of them are very different compressors, and the average
    alone cannot tell them apart. GR avg is therefore the mean over the
    samples where the compressor was actually working.
    """
    gr = np.maximum(0.0, -np.asarray(gdb, dtype=np.float64))
    engaged = gr > 1e-6
    stats = {
        'gr_avg':      float(gr[engaged].mean()) if engaged.any() else 0.0,
        'gr_peak':     float(gr.max()) if gr.size else 0.0,
        'engaged_pct': float(100.0 * engaged.mean()) if gr.size else 0.0,
        'makeup':      0.0,
    }
    if makeup_curve is not None:
        mk = np.asarray(makeup_curve, dtype=np.float64)
        if mk.size:
            stats['makeup'] = float(
                np.mean(20.0 * np.log10(np.maximum(mk, 1e-12))))
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# MULTI-MODE FILTER
# ─────────────────────────────────────────────────────────────────────────────

def apply_filter(audio, sr, params, mm=None):
    """
    Butterworth filter: HPF / BPF / LPF with optional ADSR cutoff modulation.
    Supports mod-matrix routing for filter_cutoff and filter_adsr_amount.

    params keys
    -----------
    mode         : 'lpf' | 'hpf' | 'bpf'   (default 'lpf')
    cutoff       : Hz                        (default 1000)
    slope        : 6 | 12 | 24 | 48 dB/oct  (default 12) — the DESIGN order,
                   delivered as stated only on the time-varying path. The
                   static path applies the same order with `sosfiltfilt`
                   (forward + backward), which DOUBLES the delivered slope
                   and deepens the corner: measured at slope=12 / fc=1 kHz,
                   static −6.0 dB @fc → 24 dB/oct vs modulated −3.0 dB @fc
                   → 12 dB/oct.
                   RELABEL, NOT REFIT — do not "fix" this by halving the
                   static order (it changes every saved static-filter patch).
                   The user-facing disclosure lives in fx_info
                   (templates/_macros.html) and is test-pinned to these
                   numbers by tests/test_filter_slope_disclosure_2026_08_11.py.
    adsr_enabled : bool                      (default False)
    adsr_attack / decay / sustain / release  : seconds/level
    adsr_amount  : Hz, modulation depth      (default 500)
    q            : reserved; intentionally not applied in this beta
                   (the Butterworth static/modulated paths have no resonance term)
    """
    mode    = params.get('mode', 'lpf')
    cutoff  = float(params.get('cutoff', 1000.0))
    slope   = int  (params.get('slope', 12))
    adsr_en = bool (params.get('adsr_enabled', False))
    order   = {6: 1, 12: 2, 24: 4, 48: 8}.get(slope, 2)

    x   = audio.astype(np.float64)
    nyq = sr / 2.0
    has_cutoff_mod = mm is not None and mm.has_target('filter_cutoff')
    has_amt_mod    = mm is not None and mm.has_target('filter_adsr_amount')
    has_mod        = has_cutoff_mod or has_amt_mod

    if not adsr_en and not has_mod:
        # Fast path: zero-phase whole-array filter
        sos = _make_sos(mode, cutoff, min(order, 8), nyq)
        # sosfiltfilt needs the
        # input longer than its edge-padding length; a very short buffer raises
        # ValueError. Fall back to a single-pass sosfilt (no padding requirement,
        # works at any length) rather than crashing the whole render.
        try:
            return sosfiltfilt(sos, x).astype(np.float32)
        except ValueError:
            return sosfilt(sos, x).astype(np.float32)

    # ── Time-varying: process in 512-sample blocks ────────────────────────
    a_atk = float(params.get('adsr_attack',  0.10))
    a_dec = float(params.get('adsr_decay',   0.20))
    a_sus = float(params.get('adsr_sustain', 0.50))
    a_rel = float(params.get('adsr_release', 0.30))
    a_amt = float(params.get('adsr_amount',  500.0))

    env       = generate_adsr(len(x), sr, a_atk, a_dec, a_sus, a_rel) if adsr_en else None
    bs        = 512
    n_blocks  = max(1, (len(x) + bs - 1) // bs)
    out       = np.zeros_like(x)
    zi        = None
    prev_fc   = None
    # Align the time-varying cap with the fast path
    # (`min(order, 8)` at L232). The old `min(order, 2)` silently
    # downgraded 24 dB/oct (order=4) and 48 dB/oct (order=8) to
    # 12 dB/oct whenever ADSR or mod-matrix routing was enabled,
    # contradicting the slope parameter the user selected. State
    # safety for higher orders comes from the sub-block
    # interpolation below (continuous zi, no hard reset).
    cap_order = min(order, 8)

    # Sub-block fc interpolation. The old code computed one fc
    # per 512-sample block and, on big jumps (>=1 octave), zeroed zi
    # outright — which made an audible click because the filter
    # forgot all its state mid-signal. Replacement strategy: split
    # each 512-sample block into 4 sub-blocks of 128 samples,
    # linearly interpolate fc across the block from `prev_fc` to
    # `target_fc`, and let zi flow continuously. Effective per-step
    # cutoff jump is 4× smaller; with continuous zi the filter
    # never "forgets" its state, so the click source is removed at
    # its root. Order=8 + huge mod ramps stay click-free because
    # the per-sub-block jumps are bounded.
    SUBBLOCK_N = 128

    for bi, i in enumerate(range(0, len(x), bs)):
        chunk = x[i:i+bs]
        if not len(chunk):
            break
        target_fc = cutoff
        if adsr_en and env is not None:
            mid = min(i + bs // 2, len(env) - 1)
            amt_b = a_amt
            if has_amt_mod:
                amt_b = mm.get('filter_adsr_amount', a_amt, bi, n_blocks)
            target_fc += amt_b * env[mid]
        if has_cutoff_mod:
            target_fc = mm.get('filter_cutoff', target_fc, bi, n_blocks)
        target_fc = float(np.clip(target_fc, 20.0, nyq - 50))

        # Start ramp from prev_fc if we have one; otherwise this is
        # the first block and we hold target_fc steady for it.
        start_fc = prev_fc if prev_fc is not None else target_fc
        n_sub    = max(1, (len(chunk) + SUBBLOCK_N - 1) // SUBBLOCK_N)
        for sj in range(n_sub):
            sub_start = sj * SUBBLOCK_N
            sub_end   = min(sub_start + SUBBLOCK_N, len(chunk))
            sub_chunk = chunk[sub_start:sub_end]
            # Sub-block midpoint fraction in [0, 1] across this block.
            frac   = (sj + 0.5) / n_sub
            sub_fc = float(np.clip(
                start_fc + (target_fc - start_fc) * frac,
                20.0, nyq - 50))
            sos    = _make_sos(mode, sub_fc, cap_order, nyq)
            n_sos  = sos.shape[0]
            # zi re-init only when the SOS shape changes (different
            # cap_order). During a single render cap_order is fixed,
            # so this fires only on the very first sub-block.
            if zi is None or zi.shape[0] != n_sos:
                zi = np.zeros((n_sos, 2))
            filtered, zi = sosfilt(sos, sub_chunk, zi=zi)
            out[i + sub_start:i + sub_end] = filtered

        prev_fc = target_fc

    return out.astype(np.float32)


def _make_sos(mode, cutoff, order, nyq):
    wn = float(np.clip(cutoff / nyq, 0.001, 0.999))
    if mode == 'lpf':
        return butter(order, wn, btype='low',  output='sos')
    if mode == 'hpf':
        return butter(order, wn, btype='high', output='sos')
    # BPF
    lo = np.clip(wn * 0.707, 0.001, 0.998)
    hi = np.clip(wn * 1.414, lo + 0.001, 0.999)
    return butter(order, [lo, hi], btype='band', output='sos')


# ─────────────────────────────────────────────────────────────────────────────
# SATURATION
# ─────────────────────────────────────────────────────────────────────────────

def apply_saturation(audio, sr, params, mm=None):
    """
    Saturation modes: tape (symmetric tanh), tube (asymmetric), clipper (polynomial).
    Supports mod-matrix routing for sat_drive and sat_mix.

    params keys
    -----------
    mode  : 'tape' | 'tube' | 'clipper'   (default 'tape')
    drive : 0–1                            (default 0.5)
    wet   : 0–1                            (default 0.5)
    """
    mode  = params.get('mode',  'tape')
    drive = float(params.get('drive', 0.5))
    wet   = float(params.get('wet',   0.5))

    x   = audio.astype(np.float64)
    eps = 1e-10
    # sat_mix joins sat_drive as a block-modulation trigger
    # so a wet/dry route alone (no drive route) still takes the block path.
    has_mod = mm is not None and (mm.has_target('sat_drive') or
                                  mm.has_target('sat_mix'))

    def _sat_block(chunk, drv):
        # `drv` may now be a per-SAMPLE array
        # (interpolated modulated drive) as well as the historical scalar;
        # every op below is elementwise, with np.maximum in place of the
        # scalar max() so both shapes evaluate identically.
        gain   = 1.0 + drv * 9.0
        driven = chunk * gain
        if mode == 'tape':
            s = np.tanh(driven) / np.tanh(np.clip(gain, eps, 1e6))
        elif mode == 'tube':
            g_pos = np.tanh(driven * 1.3) / np.tanh(np.clip(gain * 1.3, eps, 1e6))
            g_neg = np.tanh(driven * 0.7) / np.tanh(np.clip(gain * 0.7, eps, 1e6))
            s = np.where(driven >= 0, g_pos, g_neg)
        else:  # clipper
            thr  = 1.0 / np.maximum(gain * 0.5, 1.0)
            over = np.abs(driven) - thr
            s    = np.where(
                np.abs(driven) <= thr,
                driven,
                np.sign(driven) * (thr + (1.0 - thr) * np.tanh(
                    over / np.maximum(1.0 - thr, eps))))
            # Removed block-level peak division
            # `s /= np.max(np.abs(s))`. With block_size = 512 samples at
            # SR_TARGET (~44.1 kHz), per-block re-normalisation produced
            # amplitude modulation at exactly 512/SR ≈ 86 Hz — audible
            # as a low buzz on any clipper render with mod-matrix drive
            # routing engaged. The clipper math already bounds output
            # ≤ 1 by construction (smooth-knee tanh past thr), and the
            # outer block loop's RMS match (lines below) restores
            # post-saturation level. The intra-block peak-divide was
            # redundant and the source of the buzz.
        return s

    def _sat_oversampled(chunk, drv):
        """The nonlinearity, evaluated at `_SAT_OVERSAMPLE` x the sample rate.

        Oversample the waveshaper.
        There was NO oversampling anywhere in this
        file. tanh at up to 10x drive and the polynomial clipper both generate
        harmonics far above Nyquist, and at the base rate those fold straight
        back into the audible band as inharmonic partials — the one artefact
        that cannot be EQ'd out afterwards because it is already in the signal
        at the wrong frequencies. `sat_drive` is a mod target, so the foldover
        moved with the route.

        Only the nonlinearity is oversampled — the polyphase up/down sit
        immediately around it, which is the cheapest correct placement. The
        RMS compensation, the DC blocker and the wet/dry mix all stay at the
        base rate, so nothing else in this function changes shape.

        ⚠ The DRIVE array is interpolated linearly rather than resampled with
        the polyphase filter. It is a control signal, not audio: `resample_poly`
        would ring and overshoot on it, and an overshoot on drive is an
        overshoot in the transfer curve — the opposite of the point.
        """
        n = len(chunk)
        if _SAT_OVERSAMPLE <= 1 or n < 8:
            return _sat_block(chunk, drv)
        up = resample_poly(chunk, _SAT_OVERSAMPLE, 1, padtype='line')
        if np.ndim(drv) == 0:
            drv_up = drv
        else:
            drv_up = np.interp(
                np.linspace(0.0, n - 1.0, len(up)),
                np.arange(n, dtype=float), np.asarray(drv, dtype=float))
        down = resample_poly(_sat_block(up, drv_up), 1, _SAT_OVERSAMPLE,
                             padtype='line')
        # resample_poly rounds the length up; pin it back so every caller's
        # array arithmetic downstream keeps its shape.
        if len(down) < n:
            down = np.pad(down, (0, n - len(down)), mode='edge')
        return down[:n]

    # Tube DC blocker. Asymmetric tube transfer curve
    # (gain 1.3 on positive half, 0.7 on negative) produces a
    # non-zero mean output → audible DC drift that wastes
    # headroom and pushes speaker cones off-center. First-order
    # 10 Hz HPF applied to the tube output cleanly removes it
    # without touching musical content (lowest piano fundamental
    # is 27.5 Hz). Other modes (tape, clipper) are symmetric and
    # don't need the DC blocker — skipped to save CPU.
    sos_dc = (butter(1, 10.0 / (sr / 2.0), btype='high', output='sos')
              if mode == 'tube' else None)

    if not has_mod:
        # Whole-array path (unchanged behaviour when no mod routing)
        sat      = _sat_oversampled(x, drive)
        if sos_dc is not None:
            sat = sosfilt(sos_dc, sat)
        orig_rms = np.sqrt(np.mean(x   ** 2) + eps)
        sat_rms  = np.sqrt(np.mean(sat ** 2) + eps)
        if sat_rms > eps:
            sat *= orig_rms / sat_rms
        return (wet * sat + (1.0 - wet) * x).astype(np.float32)

    # ── Per-sample modulated drive ───────────
    # sat_drive used to be one scalar per 512-sample block, so the whole
    # nonlinear transfer curve JUMPED at every block edge — the last stepped
    # FX destination family left after the 2026-06-07 de-zipper sweep
    # (measured 7.45× the interior sample-delta on an 80 Hz input). The
    # drive is now interpolated to per-sample (same _block_mod_to_sample
    # de-zipper as sat_mix) and the transfer curve is evaluated once over
    # the whole array with the sample-indexed gain.
    #
    # The per-block RMS loudness compensation with
    # its 64-sample boundary crossfade is superseded by per-sample linear
    # interpolation of the SAME block-anchor ratios — strictly smoother
    # (no uncompensated step remains anywhere in the block), and with a
    # constant drive the anchors are signal-dependent-identical to before,
    # so unmodulated behaviour is preserved within float epsilon. The tube
    # DC blocker runs as one stateful pass over the full array, which
    # is mathematically identical to the old per-block zi-chained calls.
    bs       = 512
    n_blocks = max(1, (len(x) + bs - 1) // bs)
    drv_arr = _block_mod_to_sample(
        lambda bi, nb: float(np.clip(mm.get('sat_drive', drive, bi, nb),
                                     0.0, 1.0)),
        len(x), bs)
    # Per-sample sat_mix so a moving warmth route
    # glides instead of stepping (2026-06-07 audio-quality fix). Unrouted ⇒
    # constant array ⇒ output unchanged.
    sat_mix_arr = _block_mod_to_sample(
        lambda bi, nb: float(np.clip(mm.get('sat_mix', wet, bi, nb),
                                     0.0, 1.0)),
        len(x), bs)
    sat = _sat_oversampled(x, drv_arr)
    if sos_dc is not None:
        sat = sosfilt(sos_dc, sat)
    # RMS compensation: block-anchor ratios, interpolated per-sample.
    ratios = np.empty(n_blocks)
    for bi in range(n_blocks):
        sl    = slice(bi * bs, min((bi + 1) * bs, len(x)))
        c_rms = np.sqrt(np.mean(x[sl]   ** 2) + eps)
        s_rms = np.sqrt(np.mean(sat[sl] ** 2) + eps)
        ratios[bi] = (c_rms / s_rms) if s_rms > eps else 1.0
    if n_blocks == 1:
        sat *= ratios[0]
    else:
        sat *= np.interp(np.arange(len(x)),
                         np.arange(n_blocks) * bs, ratios)
    return (sat_mix_arr * sat + (1.0 - sat_mix_arr) * x).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# REVERB — Schroeder/Moorer "Freeverb" topology
# ─────────────────────────────────────────────────────────────────────────────
#
# 8 parallel lowpass-feedback comb filters summed, then 4 series allpass
# diffusers. Mono (the workstation is mono through Stage 2). The classic
# Freeverb sample-by-sample loop over 12 filters would be ~24M Python
# iterations on a multi-second render — far too slow. Instead each comb and
# allpass is expressed as a closed-form IIR and run through scipy's C-level
# `lfilter`, so a reverb render costs ~12 lfilter calls regardless of length.
#
# Comb (lowpassed feedback), with delay D, feedback f, damping coeff d1
# (d2 = 1 - d1):
#     y[n]  = w[n-D]
#     w[n]  = x[n] + f·fs[n]
#     fs[n] = d2·y[n] + d1·fs[n-1]
#   →  B(z) = z^-D (1 - d1 z^-1)
#      A(z) = 1 - d1 z^-1 - f·d2 z^-D
#
# Allpass (Freeverb variant, fixed g = 0.5), delay D:
#     buf[n] = x[n] + g·buf[n-D];  y[n] = -x[n] + buf[n-D]
#   →  B(z) = -1 + (1+g) z^-D
#      A(z) = 1 - g z^-D
#
# Static effect for v1 — no mod-matrix targets (mm accepted for signature
# parity with the other apply_* functions but unused). Reverb mix/size as
# mod destinations would be a future change (would touch modmatrix TARGET_RANGES).

# Freeverb base tunings (samples @ 44.1 kHz); scaled to the actual SR below.
_REVERB_COMB_TUNING    = (1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617)
_REVERB_ALLPASS_TUNING = (556, 441, 341, 225)
_REVERB_ALLPASS_G      = 0.5
_REVERB_FIXED_GAIN     = 0.015   # input attenuation (Freeverb's "fixedgain")
# Freeverb's 0.015 input gain leaves a fully-wet tail ~10 dB below the dry
# signal, which makes the `mix` knob feel weak (mix=1.0 should read as a
# soaked, level-comparable wet). Measured wet/dry RMS ratio sits ~0.3 across
# the room-size range; a fixed 3.0× makeup brings mid settings to ≈unity so
# the mix control spans dry→wet linearly. The Stage-2 route's final peak
# limiter (0.92/peak) catches any overshoot downstream.
_REVERB_WET_MAKEUP     = 3.0


def _reverb_comb(x, delay, feedback, damp1):
    """One lowpass-feedback comb via lfilter. delay >= 1."""
    d2 = 1.0 - damp1
    b = np.zeros(delay + 2)
    b[delay]     = 1.0
    b[delay + 1] = -damp1
    a = np.zeros(delay + 1)
    a[0] = 1.0
    a[1] = -damp1
    a[delay] += -feedback * d2
    return lfilter(b, a, x)


def _reverb_allpass(x, delay, g=_REVERB_ALLPASS_G):
    """One Schroeder allpass diffuser via lfilter. delay >= 1."""
    b = np.zeros(delay + 1)
    b[0]     = -1.0
    b[delay] = 1.0 + g
    a = np.zeros(delay + 1)
    a[0]     = 1.0
    a[delay] = -g
    return lfilter(b, a, x)


def _block_mod_to_sample(get_block, n, bs=512):
    """Expand a per-block modulation value to a smooth per-SAMPLE array by
    linear interpolation across block-start anchors — the same de-zipper
    approach the delay_time_ms varispeed path already uses (see
    apply_tape_delay). `get_block(bi, n_blocks)` returns the scalar value for
    block bi (already clamped by the caller).

    Block-CONSTANT
    modulation arrays stepped the parameter every 512 samples, i.e. ≈86 Hz at
    44.1 kHz — the exact block-rate buzz already removed
    from the saturation path. Interpolating the value across each block
    removes the step. With a constant per-block value the result is that same
    constant, so unrouted / pinned-constant behaviour is preserved exactly."""
    n_blocks = max(1, (n + bs - 1) // bs)
    vals = np.fromiter((get_block(bi, n_blocks) for bi in range(n_blocks)),
                       dtype=np.float64, count=n_blocks)
    if n_blocks == 1:
        return np.full(n, vals[0])
    block_pos = np.arange(n_blocks) * bs
    return np.interp(np.arange(n), block_pos, vals)


def _wetdry_mod(x, wet, mix, mm, target, bs=512):
    """Blend a dry signal `x` with a pre-computed `wet` signal at `mix`,
    with optional per-block modulation of the mix from the mod matrix.

    Reverb/delay/sub wet-dry destinations.
    When no route targets `target` this is byte-identical to the old
    scalar blend `(1-mix)*x + mix*wet`. When a route is present the mix is
    re-read per 512-sample block, clamped to [0,1], and linearly interpolated
    to per-sample (via _block_mod_to_sample) so a moving crossfade glides
    instead of stepping at block boundaries (2026-06-07 audio-quality fix —
    a wet/dry crossfade still zippers audibly when the gain steps every block).
    """
    if mm is None or not mm.has_target(target):
        return (1.0 - mix) * x + mix * wet
    m = _block_mod_to_sample(
        lambda bi, nb: float(np.clip(mm.get(target, mix, bi, nb), 0.0, 1.0)),
        len(x), bs)
    return (1.0 - m) * x + m * wet


def apply_reverb(audio, sr, params, mm=None):
    """
    Freeverb-style algorithmic reverb.

    params keys
    -----------
    room_size : 0–1   tail length / feedback   (default 0.5)
    damping   : 0–1   HF absorption in the tail (default 0.5)
    pre_delay : ms    gap before the tail       (default 0.0)
    mix       : 0–1   wet/dry balance           (default 0.3)
    """
    room  = float(np.clip(params.get('room_size', 0.5), 0.0, 1.0))
    damp  = float(np.clip(params.get('damping',   0.5), 0.0, 1.0))
    pre   = float(max(0.0, params.get('pre_delay', 0.0)))
    mix   = float(np.clip(params.get('mix',        0.3), 0.0, 1.0))

    x = audio.astype(np.float64)
    if len(x) == 0:
        return audio.astype(np.float32)

    # Freeverb param mappings.
    feedback = room * 0.28 + 0.7      # 0.70 .. 0.98
    damp1    = damp * 0.4             # 0.0  .. 0.4

    sr_scale = sr / 44100.0
    combs    = [max(1, int(round(t * sr_scale))) for t in _REVERB_COMB_TUNING]
    allps    = [max(1, int(round(t * sr_scale))) for t in _REVERB_ALLPASS_TUNING]

    drive = x * _REVERB_FIXED_GAIN
    wet = np.zeros_like(drive)
    for d in combs:
        wet += _reverb_comb(drive, d, feedback, damp1)
    for d in allps:
        wet = _reverb_allpass(wet, d)
    wet *= _REVERB_WET_MAKEUP

    # Pre-delay: the dry signal plays immediately; the wet tail is held
    # back by `pre` ms so the source transient leads its own reverb. Delay
    # the WET path (prepend zeros, trim to length) — the dry stays put.
    pre_n = int(round((pre / 1000.0) * sr))
    if pre_n > 0:
        wet = np.concatenate([np.zeros(pre_n), wet])[:len(x)]

    # reverb_mix is mod-routable (envelope/LFO reverb
    # throws). Static mix stays byte-identical via _wetdry_mod's no-route
    # fast path.
    out = _wetdry_mod(x, wet, mix, mm, 'reverb_mix')
    return out.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# TAPE DELAY — full tape-echo model
# ─────────────────────────────────────────────────────────────────────────────
#
# Feedback delay line with the tape-machine character that distinguishes it
# from a clean digital delay:
#   · wow/flutter — the play head's delay time wanders, driven by a slow
#     "wow" LFO plus a faster "flutter" LFO, so repeats drift in pitch.
#   · feedback-path tone — each pass through the loop is low-passed (and
#     gently high-passed) so echoes get progressively duller, the way tape
#     loses HF on every generation.
#   · light saturation — the record amp soft-clips in the feedback path so
#     runaway feedback compresses into self-oscillation rather than blowing
#     up.
#
# Offline render: time is in milliseconds / seconds, no tempo sync (per the
# locked v0.91 design decision). Processed sample-by-sample because the
# modulated read position and in-loop nonlinearity make it a genuine
# time-varying recursive system — but only ONE accumulator loop (not the
# 12 a reverb would need), and fractional reads are linearly interpolated.
# Feedback + mix are mod-routable. feedback is
# evaluated per 512-sample block into a per-sample array BEFORE the hot
# loop (so the loop stays a cheap array index, not an mm.get call), and is
# hard-clamped to [0, 0.95] per block so a modulated route can't push the
# loop into runaway self-oscillation. mix rides the shared _wetdry_mod path.

def apply_tape_delay(audio, sr, params, mm=None):
    """
    params keys
    -----------
    time_ms     : delay time in ms                  (default 350)
    feedback    : 0–0.95 loop gain                  (default 0.40)
    wow_flutter : 0–1 modulation depth of the head  (default 0.25)
    tone        : 0–1 feedback-path brightness       (default 0.5)
                  (1 = bright/open, 0 = dark/dubby)
    drive       : 0–1 record-amp saturation          (default 0.3)
    mix         : 0–1 wet/dry balance                (default 0.35)
    """
    time_ms = float(max(1.0, params.get('time_ms', 350.0)))
    fb      = float(np.clip(params.get('feedback',    0.40), 0.0, 0.95))
    wf      = float(np.clip(params.get('wow_flutter', 0.25), 0.0, 1.0))
    tone    = float(np.clip(params.get('tone',        0.5),  0.0, 1.0))
    drive   = float(np.clip(params.get('drive',       0.3),  0.0, 1.0))
    mix     = float(np.clip(params.get('mix',         0.35), 0.0, 1.0))

    x = audio.astype(np.float64)
    n = len(x)
    if n == 0:
        return audio.astype(np.float32)

    # delay_time_ms modulation is intentionally varispeed: it moves the
    # existing fractional read head through the recorded buffer. That yields
    # tape-style pitch bends when time changes, rather than clean digital
    # crossfades between two delay taps. Per-block matrix values are linearly
    # expanded and then slewed to avoid zippering at block boundaries.
    if mm is not None and mm.has_target('delay_time_ms'):
        bs_time = 512
        nb_time = max(1, (n + bs_time - 1) // bs_time)
        time_blocks = np.empty(nb_time)
        for bi in range(nb_time):
            time_blocks[bi] = float(np.clip(
                mm.get('delay_time_ms', time_ms, bi, nb_time), 1.0, 5000.0))

        block_pos = np.arange(nb_time) * bs_time
        sample_pos = np.arange(n)
        if nb_time == 1:
            time_target = np.full(n, time_blocks[0], dtype=np.float64)
        else:
            time_target = np.interp(sample_pos, block_pos, time_blocks)

        time_ms_arr = np.empty(n, dtype=np.float64)
        prev = float(time_target[0])
        time_ms_arr[0] = prev
        slew_ms = 35.0
        slew_a = float(np.exp(-1.0 / max((slew_ms * 0.001) * sr, 1.0)))
        for i in range(1, n):
            prev = slew_a * prev + (1.0 - slew_a) * time_target[i]
            time_ms_arr[i] = prev
        base_delay = (time_ms_arr / 1000.0) * sr
    else:
        base_delay = (time_ms / 1000.0) * sr        # samples

    # Wow (≈0.6 Hz) + flutter (≈6 Hz). Max excursion ~6 ms scaled by depth —
    # enough to be audible as pitch drift without smearing into chorus.
    max_dev   = wf * 0.006 * sr
    wow_hz, flutter_hz = 0.6, 6.0
    t = np.arange(n) / sr
    mod = (0.7 * np.sin(2 * np.pi * wow_hz * t) +
           0.3 * np.sin(2 * np.pi * flutter_hz * t))
    delay_samps = base_delay + max_dev * mod
    # Keep the read index strictly inside the buffer (>= 1 sample).
    delay_samps = np.clip(delay_samps, 1.0, None)

    # Feedback-path one-pole low-pass (tone). tone=1 → ~12 kHz (open),
    # tone=0 → ~700 Hz (dark). One-pole coeff from the cutoff.
    fc = 700.0 + tone * (12000.0 - 700.0)
    fc = min(fc, sr * 0.45)
    lp_a = float(np.exp(-2.0 * np.pi * fc / sr))    # pole; y += (1-a)*(x-y)
    sat_gain = 1.0 + drive * 4.0
    # The record-head saturation F(u)=tanh(g·u)/tanh(g)
    # has small-signal gain F'(0)=g/tanh(g) > 1 INSIDE the feedback loop,
    # so the effective loop gain was fb·g/tanh(g) — self-oscillation from
    # fb ≈ 0.44 at default drive despite the 0.95 clamp. Compensate the
    # feedback CONTRIBUTION before the saturation (fed = F(x + fb·K·state),
    # K = tanh(g)/g) so the small-signal loop gain is ≈ fb while the
    # direct/first-echo path stays untouched (fb=0 sound identical). K=1 on
    # the linear drive==0 path, which bypasses tanh — identity preserved.
    fb_comp = float(np.tanh(sat_gain) / sat_gain) if sat_gain > 1.0 else 1.0

    # Per-sample feedback gain. With no route this is a
    # constant `fb` (byte-identical to the old scalar path); with a route
    # it is re-read per 512-sample block and clamped to [0, 0.95] so a
    # modulated feedback can't self-oscillate into a blow-up.
    if mm is not None and mm.has_target('delay_feedback'):
        # Per-sample interpolation (2026-06-07 audio-quality fix): stepping the
        # loop gain every block injects a transient into the recursive tail.
        # Glide it. Interp of values in [0,0.95] stays in [0,0.95], so the
        # runaway clamp still holds.
        fb_arr = _block_mod_to_sample(
            lambda bi, nb: float(np.clip(mm.get('delay_feedback', fb, bi, nb), 0.0, 0.95)),
            n)
    else:
        fb_arr = None

    # Per-sample feedback-path LPF pole. delay_tone is
    # re-read per 512-block and mapped through the same 700 Hz..12 kHz
    # cutoff curve as the static tone, so repeats can darken/open over
    # time (warmth throws) without recomputing the whole loop. No route →
    # constant `lp_a` (byte-identical).
    if mm is not None and mm.has_target('delay_tone'):
        # Per-sample interpolation (2026-06-07 audio-quality fix): step the
        # feedback-path LPF coefficient per block and a tone sweep stair-steps
        # audibly. Interpolate the tone value, then map to cutoff → pole
        # (vectorised). Constant route ⇒ constant coeff ⇒ unchanged.
        tone_samp = _block_mod_to_sample(
            lambda bi, nb: float(np.clip(mm.get('delay_tone', tone, bi, nb), 0.0, 1.0)),
            n)
        fc_samp  = np.minimum(700.0 + tone_samp * (12000.0 - 700.0), sr * 0.45)
        lp_a_arr = np.exp(-2.0 * np.pi * fc_samp / sr)
    else:
        lp_a_arr = None

    out_wet = np.zeros(n)
    buf     = np.zeros(n)                            # the "tape": written echoes
    lp_state = 0.0
    for i in range(n):
        read_pos = i - delay_samps[i]
        if read_pos < 0:
            echo = 0.0
        else:
            i0 = int(np.floor(read_pos))
            frac = read_pos - i0
            s0 = buf[i0]
            s1 = buf[i0 + 1] if i0 + 1 < n else 0.0
            echo = s0 + frac * (s1 - s0)
        out_wet[i] = echo
        # Feedback path: tone LPF → soft saturation → back onto the tape.
        fb_i   = fb   if fb_arr   is None else fb_arr[i]
        lp_a_i = lp_a if lp_a_arr is None else lp_a_arr[i]
        lp_state += (1.0 - lp_a_i) * (echo - lp_state)
        fed = np.tanh(sat_gain * (x[i] + fb_i * fb_comp * lp_state)) / np.tanh(sat_gain) \
            if sat_gain > 1.0 else (x[i] + fb_i * lp_state)
        buf[i] = fed

    # delay_mix mod-routable (rhythmic throws / phrase-end
    # blooms). Static mix stays byte-identical via the no-route fast path.
    out = _wetdry_mod(x, out_wet, mix, mm, 'delay_mix')
    return out.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# SUBHARMONIC — fundamental reinforcement / octave-below synth
# ─────────────────────────────────────────────────────────────────────────────
#
# Tracks the signal's fundamental (engine/subharmonic.py — autocorrelation f0
# with confidence gating, median smoothing, and an energy gate for silence)
# and adds low-frequency weight in one of three modes:
#   · reinforce — a tracking resonant band-pass on the existing fundamental,
#                 boosting the low end that's already there.
#   · synth     — a phase-continuous oscillator one octave below the tracked
#                 fundamental (the classic sub-bass synthesiser).
#   · both      — sum of the two.
# All the heavy lifting (pitch track + osc synthesis, and the asymmetric
# attack/release amplitude follower) lives in the non-locked
# engine/subharmonic.py helper. sub_amount is mod-routable
# (weight-on-impact / crescendo sub) via per-block scaling of the sub
# layer; attack/release remain static params.

def apply_subharmonic(audio, sr, params, mm=None):
    """
    params keys
    -----------
    mode    : 'reinforce' | 'synth' | 'both'   (default 'both')
    amount  : 0–1  level of the added sub layer (default 0.5)
    tone    : 0–1  sub-oscillator brightness    (default 0.3)
                   (low-passes the synth osc; 0 = pure sine-ish)
    mix     : 0–1  wet (dry+sub) / dry balance   (default 1.0)
    attack  : ms   follower rise speed           (default 20, range 1–200)
    release : ms   follower fall speed           (default 20, range 1–500)

    Owner request (2026-06-03): attack/release expose how quickly the
    sub layer's amplitude follower tracks the dry signal. Stored in ms in
    the UI/state (the app's time convention); converted to seconds here.
    """
    mode    = params.get('mode', 'both')
    amount  = float(np.clip(params.get('amount', 0.5), 0.0, 1.0))
    tone    = float(np.clip(params.get('tone',   0.3), 0.0, 1.0))
    mix     = float(np.clip(params.get('mix',    1.0), 0.0, 1.0))
    attack  = float(np.clip(params.get('attack',  20.0), 1.0, 200.0)) / 1000.0
    release = float(np.clip(params.get('release', 20.0), 1.0, 500.0)) / 1000.0

    x = audio.astype(np.float64)
    # When sub_amount is mod-routed the base amount may be
    # 0 yet the route can lift it, so don't early-out on amount<=0 in that
    # case (only the genuinely-empty/unrouted-silent path returns dry).
    has_amt_mod = mm is not None and mm.has_target('sub_amount')
    if len(x) == 0 or (amount <= 0.0 and not has_amt_mod):
        return audio.astype(np.float32)

    sub = synth_subharmonic(x, sr, mode=mode, tone=tone,
                            attack=attack, release=release)
    if has_amt_mod:
        # Per-sample interpolation (2026-06-07 audio-quality fix): a stepped
        # sub-layer level lands on non-zero LFO phase at each 512-sample block
        # edge → DC-like clicks. Glide it instead. Constant route ⇒ constant
        # array ⇒ identical to the old per-block hold.
        amt = _block_mod_to_sample(
            lambda bi, nb: float(np.clip(mm.get('sub_amount', amount, bi, nb), 0.0, 1.0)),
            len(x))
        wet = x + amt * sub
    else:
        wet = x + amount * sub
    out = (1.0 - mix) * x + mix * wet
    return out.astype(np.float32)
