# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Self-calibrating render-time estimate.

WHY THIS EXISTS
  The quality levers (CQT iters, NMF max_iter/tol/FFT; MAX preset)
  let a user request a multi-minute render. The risk to guard against:
  a beta tester maxes everything, hits a long render, assumes the app froze, and
  quits. So every heavy lever ships with honest guidance, and the loudest piece
  is a rounded render-time readout under the RENDER button.

THE MODEL (deliberately simple — the estimate is a rounded heads-up, not a promise)
  base   = length · SR · overlap · log2(fft) / _REF_FFT

  ⚠ Corrected 2026-08-06 from measurement. This block used to read
  `frames = length·SR·overlap/fft` then `base = frames · log2(fft)` — and the
  parenthetical claimed the 1/fft in `frames` and the N·log N per frame "net to
  ~log fft". They do net, but the code only ever applied HALF of that
  cancellation: it divided by fft in `frames` and never multiplied the per-frame
  cost back by fft. So `base` carried a live 1/fft, and the estimate claimed a
  12× cost spread across the FFT axis where STFT measures FLAT (1.07×).
  See `_grid_work` for the measurement table. The prose was right; the code
  was not, and the prose is why nobody looked.
  For each ACTIVE algorithm (mix > 0.01):
    work[algo] = base · ( ANALYSIS[algo]  +  mix · SYNTH[algo] · heavy_mult[algo] )
  i.e. every active algo pays its FULL analysis/decomposition (binary, mix-
  independent — mixed-render rule: Σ setup + Σ weight·synth); only
  synthesis scales with the mix weight.

  heavy_mult captures the within-algo nonlinear drivers:
    CQT : (iters/64) · (bins_per_octave·octaves)/(24·8)   — Griffin-Lim passes × bins
    NMF : (max_iter/500) · (internal_fft/2048)            — passes × the FFT gate
    else: 1

  est_seconds = Σ_algo  coeff[algo] · work[algo]

SELF-CALIBRATION (feed-forward / back-prop of real performance)
  coeff[algo] is seconds-per-work-unit, kept as a per-algorithm EMA and PERSISTED
  in settings.json (survives across runs, calibrates to THIS
  machine: the owner's M3 Air vs a 9950X desktop differ wildly, so hardcoded
  seconds would always be wrong). After every real render we measure total
  `elapsed` and distribute it across the active algos in proportion to their
  predicted share, updating each coeff toward the observed cost. The first-ever
  render shows a rough default; every render after is sharper and machine-adapted.
  The readout is therefore situational and self-learning — communicated to the
  user via the tooltip (must read as an adaptive heads-up, not a precise promise).
"""
import math
import os

from engine.config import SR_TARGET, DEFAULT_FFT, DEFAULT_OVERLAP
from engine import app_settings
# DERIVED, never a literal: which engines have a true 4-way path. See
# algorithms/__init__.py — the estimator must not be able to disagree with
# the dispatch about which path a render takes.
from engine.algorithms import TRUE_4WAY

# Cold-start seconds-per-work-unit, before any real render calibrates it. Picked
# so a 2 s BALANCED STFT render reads as a few seconds on a typical laptop; the
# EMA corrects the absolute scale per machine within a render or two.
DEFAULT_COEFF = 0.003

# EMA smoothing — how fast the estimate adapts to the latest real render.
_BETA = 0.25

# Relative analysis (mix-independent) and synthesis (mix-scaled) weights per
# engine_key. Order-1 dimensionless; the per-algo coeff absorbs absolute scale,
# so only the RATIOS between algos matter at cold start.
_ANALYSIS = {
    'stft': 0.4, 'sms': 0.7,
    # FORMANT re-priced 2026-08-19: the LSF-glide lane (082e5e0) added a
    # per-frame line-spectral analysis and per-frame envelope evaluation.
    # Measured on a 10 s 2048/4x render after the deflation + joint-bisection
    # optimisations: 2.43 s vs 0.77 s for the pre-LSF path (~3.2x, roughly
    # 40% analysis-side / 60% frame-loop). The old 0.5/1.0 pair was STFT's
    # class and understated FORMANT by that factor until the per-engine EMA
    # re-converged — and the EMA can only fix the ABSOLUTE scale, not the
    # cold-start ratio a fresh install sees.
    'formant': 2.0,
    'transport': 0.5, 'nmf': 4.0, 'granular': 0.5,
    'erb': 0.8,
    # PARTIAL — measured 2026-07-29, see `_algo_unit`. Chosen so a cold-start
    # 2 s render at the shipped grid reads ~4.5 s against a measured 4.37 s.
    'partial': 3.0,
}
_SYNTH = {
    'stft': 1.0, 'sms': 1.5, 'formant': 2.0,   # formant: see _ANALYSIS note
    'transport': 1.0, 'nmf': 1.5, 'granular': 1.5,
    'erb': 1.2,
    'partial': 2.0,
}
_DEFAULT_ANALYSIS = 0.5
_DEFAULT_SYNTH = 1.0

_ACTIVE_MIX = 0.01   # matches the engine's "active algorithm" threshold

# Measured envelope (2026-07-18, Apple M3 / 16 GiB): retained OLA frames
# make peak RSS track render length × overlap much more strongly than FFT. The
# conservative fit below upper-bounds the representative STFT/Transport grid
# closely (including 60 s / 32× peaks up to 2.95 GiB) without pretending to be
# a byte-exact allocator model. Multi-algorithm and 4-way configs retain extra
# outputs/passes, so their dynamic component gets an explicit safety factor.
# ── the peak-RSS ceiling ──────────────────────────────────────────────────────
# Owner decision 2026-08-08, option 1 of the three the 2026-08-06 memory
# measurement left open: the ceiling is a FRACTION OF INSTALLED RAM, not a flat
# 1536 MiB.
#
# Why it had to move. 1536 MiB is under 10% of a 16 GiB machine, so the banner
# fired on renders the machine would not have noticed — and since the envelope
# only WARNS (see resource_envelope's docstring; it does not refuse anything),
# the entire cost of a false positive is teaching the user to ignore it. A
# warning you learn to dismiss is worse than no warning. On a 4 GiB machine the
# same flat number is the opposite error: 1536 is 37% of RAM and by the time it
# fires the machine is already swapping.
#
# This also fits how the rest of the estimator already behaves: the per-engine
# EMA calibrates the TIME model to the machine it is running on. The memory
# model was the one half still quoting a constant from someone else's laptop.
#
# 25% is deliberately conservative. The process is not alone on the machine, the
# model itself runs 1.5-1.7x hot (measured, below), and the number is an
# advisory threshold rather than an allocator limit — so the aim is "this render
# is genuinely large for THIS computer", not "this render will fail".
#
# The floor and ceiling are what keep it honest at the extremes: never warn
# below 1 GiB (smaller than that and the warning fires on ordinary work no
# matter the machine), never stay silent past 8 GiB (a 64 GiB workstation should
# still hear about a 16 GiB render, because the estimate is a fit and not a
# promise). psutil is not a dependency here, so the size comes from os.sysconf,
# which is present on macOS and Linux; anything else falls back to the old flat
# 1536 rather than guessing.
def _installed_ram_mib():
    """Physical RAM in MiB, or None if the platform will not say."""
    try:
        pages = os.sysconf('SC_PHYS_PAGES')
        page = os.sysconf('SC_PAGE_SIZE')
    except (AttributeError, ValueError, OSError):
        return None
    if not pages or not page or pages < 0 or page < 0:
        return None
    return (pages * page) / (1024.0 * 1024.0)


_RAM_FRACTION = 0.25
_PEAK_FLOOR_MIB = 1024.0
_PEAK_CEIL_MIB = 8192.0
_FALLBACK_PEAK_MIB = 1536.0        # the pre-2026-08-08 flat value


def _safe_peak_mib():
    ram = _installed_ram_mib()
    if ram is None:
        return _FALLBACK_PEAK_MIB
    return float(min(_PEAK_CEIL_MIB,
                     max(_PEAK_FLOOR_MIB, ram * _RAM_FRACTION)))


SAFE_PEAK_MIB = _safe_peak_mib()
SAFE_SECONDS = 90.0

# ⚠ THE COEFFICIENTS BELOW ARE DELIBERATELY NOT RE-FITTED. Measured 2026-08-06,
# peak RSS of a 30 s STFT render at FFT 4096 in an isolated process:
#
#   overlap    2     4     8    16    32
#   peak MiB 416   478   606   859  1367     dead linear, 31.7 MiB per overlap
#
# Peak RSS still depends on overlap. The synthesis limit does not
# bound the memory used for analysis.
# `_stft_frames` still materialises the full per-source frame list and that
# scales with overlap. Only the MAGNITUDE runs hot — 1.5-1.7x, fitted at
# per-overlap-length 1.065 vs the 1.35 shipped and per-length 4.1 vs 8.0.
#
# Not applied, because the harness is not the app: no Flask, no four loaded
# sources, no undo stack, no stage-2 buffer, no history. Fitting on those
# numbers would trade a false warning for a false SILENCE, which is the worse
# direction. Wants an in-app measurement through /render/stage1 first. Option 1
# above reduces the false-positive rate without touching the fit, which is why
# it went first.
_PEAK_FIXED_MIB = 350.0
_PEAK_PER_LENGTH_MIB = 8.0
_PEAK_PER_OVERLAP_LENGTH_MIB = 1.35




def _params_dict(alg: dict) -> dict:
    return {p['key']: p['value'] for p in alg.get('params', [])}


# ── Which engines actually read the global FFT / OVERLAP controls ────────────
# Measured on 2026-07-28 with a 0.4 s A→B morph
# rendered at FFT 2048 / 4x against 65536 / 16x, then again at a fixed FFT
# 16384 with 4x against 16x.
#
#   engine  | FFT            | OVERLAP
#   --------+----------------+---------------
#   GRN     | bit-identical  | bit-identical
#   NMF     | responds       | bit-identical
#   STFT    | responds       | responds
#   TRN     | responds       | responds
#
# NOTE — NMF's FFT is not inert. The quality
# gate caps NMF's internal n_fft in tiers (2048 / 4096 / 8192 by global FFT),
# so the global control does change its output. Only its OVERLAP is ignored,
# because the internal hop is hard-wired to n_fft // 4.
#
# Bit-identical output means the same code path over the same sizes, so for
# these engines the render COST is FFT-independent as well — which is why
# `_algo_unit` stops scaling them by the global grid below.
IGNORES_FFT = frozenset({'granular'})
IGNORES_OVERLAP = frozenset({'granular', 'nmf'})

# The CALIBRATION REFERENCE grid. Frozen on purpose, and deliberately NOT
# engine.config.DEFAULT_FFT/DEFAULT_OVERLAP even though it used to equal them:
# every constant in _ANALYSIS/_SYNTH was fitted with these numbers in the
# denominator, so tying them to a user-facing default would silently re-scale
# every estimate the day the default moved. (It moved on 2026-08-06.)
_REF_FFT = 16384
_REF_OVERLAP = 4


def _grid_work(length: float, fft: int, overlap: int) -> float:
    """Work units for `length` seconds on an STFT grid of (fft, overlap).

    ⚠ Re-derived 2026-08-06 from measurement. This was
    `frames * log2(fft)`, i.e. `L*SR*overlap/fft * log2(fft)` — it carried a
    spurious 1/fft. Real per-frame cost is O(fft log fft), and frames go as
    1/fft, so the fft CANCELS and the true shape is

        L * SR * overlap * log2(fft)

    Measured (bellbirds x strangzz, 8 s, warm-up discarded, best-of-2), as a
    ratio against the reference grid:

        STFT     fft 2048 / 4096 / 8192 / 16384 / 32768 at overlap 4
        measured      1.05   1.07   1.06     1.00     1.01   (FLAT)
        old model     6.29   3.43   1.86     1.00     0.54   (12x spread)
        new model     0.79   0.86   0.93     1.00     1.07

        STFT     overlap 8 / 16 at fft 4096
        measured      1.90  3.60
        old model     6.86 13.71
        new model     1.71  3.43

    The old model claimed a 12x spread across an axis the engine is flat on,
    and 4x too much sensitivity to the one axis it does respond to. Worst-case
    error is now ~1.35x on STFT and ~2.4x on Transport at the small-FFT end
    (Transport genuinely does get cheaper with a bigger FFT — measured 2.5x
    across the range — where this model is flat-to-rising; the old model had
    the direction right but overshot at 11.6x).

    Normalised by _REF_FFT so the value is IDENTICAL to the old formula at the
    reference grid, for every length. That is what lets the fitted _ANALYSIS /
    _SYNTH constants and the stored per-engine EMA coefficients carry over
    untouched — this change alters the SHAPE of the response, not its anchor.
    """
    return (length * SR_TARGET) * max(overlap, 1) \
        * math.log2(max(fft, 2)) / _REF_FFT


def _fft_independent_base(length: float, overlap: int = _REF_OVERLAP) -> float:
    """Cost for an engine whose internal rates ignore the user's FFT.

    `overlap` defaults to the reference for engines in IGNORES_OVERLAP (GRN,
    NMF), which genuinely do not read it. PARTIAL is in NEITHER set and passes
    the ACTUAL overlap — see the measurement in `_algo_unit`.
    """
    return _grid_work(length, _REF_FFT, overlap)


def _nmf_internal_fft(fft: int) -> int:
    """The NMF internal-FFT quality gate.

    ⚠ This is a SECOND COPY of the ladder in `engine/algorithms/nmf.py`
    (`nmf_fft_cap`, ~line 271). The single-source fix is for nmf.py to export
    it and this module to import it. Until then,
    `tests/test_effective_fft.py::TheNmfLadderHasExactlyOneShape` pins the two
    together by reading nmf.py's own literals, so a change to either side
    fails rather than drifts. Do not add a THIRD copy: the capped
    badge reads `effective_fft()` below, not the numbers.
    """
    if fft >= 65536:
        return 8192
    if fft >= 32768:
        return 4096
    return 2048


def effective_fft(engine_key: str, fft: int):
    """The FFT the given engine will ACTUALLY analyse at, or None when it uses
    the global value unchanged.

    This drives the `⇥ 8192` capped badge, whose whole job is to
    stop a 65536 pick reading as a 65536 render on an engine that caps itself.

    Returns None (not the global value) for the no-cap case so the caller can
    say "nothing to disclose" without comparing numbers, and None for engines
    that ignore the FFT entirely: those get the stronger inert `—` marker,
    which ranks above capped precisely because an ignored lever has no
    effective value worth printing.
    """
    if engine_key in IGNORES_FFT:
        return None
    if engine_key == 'nmf':
        capped = _nmf_internal_fft(fft)
        return capped if capped < fft else None
    return None


def _algo_unit(engine_key: str, p: dict, fft: int, length: float,
               base_g: float, overlap: int = _REF_OVERLAP) -> float:
    """The per-algorithm cost UNIT (before the analysis/synth split). Most
    algorithms ride the global STFT base; NMF has its own physics:

      • NMF — the decomposition is bins×frames×max_iter, and because the FFT
        gate raises bins (∝ n_fft) while shrinking frames (hop = n_fft/4), that
        product is ~constant across the gate. So NMF cost is ~independent of the
        global FFT and driven by length × max_iter (a mild log(n_fft) term keeps
        the STFT/iSTFT honest). The gate is a freq-vs-time-res trade, NOT a
        render-time lever — modelling it as compute-neutral is the correct call.

    (CQT's branch — fixed hop 256, Griffin-Lim iters × bins — left with its
    engine file when CQT was unregistered on 2026-08-01; regrow
    it from cqt.py's own constants if the log-grid rebuild ever ships.)
    """
    if engine_key == 'nmf':
        n_fft = _nmf_internal_fft(fft)
        mi = max(50.0, min(5000.0, float(p.get('max_iter', 500))))
        return (length * SR_TARGET / 1000.0) * (mi / 500.0) * math.log2(max(n_fft, 2))
    if engine_key == 'partial':
        # Measured 2026-07-29 (bellbirds + strangzz, 2 s, overlap 4, one warm
        # process, `.morph()` only):
        #
        #     fft     STFT      PARTIAL    ratio
        #     1024    0.42 s    4.68 s      11x
        #     4096    0.02 s    4.56 s     200x
        #     16384   0.02 s    4.37 s     196x
        #
        # PARTIAL's cost is FLAT in the global FFT — the tracking window comes
        # from the window probe (candidates 1024/2048), the control rate is
        # _CTRL_HOP and the noise frame is _RES_N_MAX, so all three of its real
        # rates are decoupled from the user's grid. `base_g` meanwhile FALLS
        # ~16x across that range, so riding it modelled the response BACKWARDS:
        # the estimate dropped as the render got relatively more expensive.
        #
        # Priced on the reference grid for the same reason WAV/GRN/CQT are —
        # but deliberately NOT added to IGNORES_FFT, which is a stronger and
        # separate claim. That set means "output is bit-identical across the
        # range" (test_state_layer_levers renders both ends and compares), and
        # it drives the UI's "—" inert marker. PARTIAL clamps its probe result
        # with `min(a_fft, n_fft)`, so a small global FFT does change what it
        # produces. Cost-independence is not output-independence.
        #
        # Length is SUBLINEAR (1.79 / 4.37 / 6.93 / 10.24 s at 1 / 2 / 4 / 8 s)
        # because the probe is a fixed cost — four syntheses over 2 s excerpts
        # regardless of render length. The linear model below therefore
        # OVER-estimates long renders (~1.8x at 8 s). Left conservative on
        # purpose: this figure only drives a warning, and the per-engine EMA
        # re-tightens it after one real render.
        # ⚠ 2026-08-06 — this passed no overlap, i.e. it priced PARTIAL as flat
        # in BOTH axes. Only the FFT half is true. Measured (2 s, fft 4096,
        # warm-up discarded):
        #
        #     overlap    4       8       16
        #     wall     4.44 s  7.49 s  13.56 s      -> 1.39 + 0.76*overlap
        #
        # Clean linear in overlap with a large fixed offset (the probe). Held
        # flat, PARTIAL priced BELOW a plain STFT pass at any grid finer than
        # the reference — inverting the SAFE_SECONDS guard that exists to stop
        # a PARTIAL pass being waved through as if it were its cheap
        # neighbours. tests/test_four_way_routing caught exactly that the day
        # the shipped default moved to 4096/8x.
        # The model's 2.0x per doubling is slightly steeper than the measured
        # 1.69x. Over-estimating is the safer direction for an ADVISORY: the
        # failure mode of running hot is a warning the user did not need, and
        # of running cold a warning they did need and never saw. Nothing is
        # refused either way — see resource_envelope's docstring below.
        return _fft_independent_base(length, overlap)
    if engine_key in IGNORES_FFT:
        # WAV and GRN (CQT returned above with its own physics). Measured
        # bit-identical across the whole FFT/overlap range, so riding `base_g`
        # billed them for a grid they never touch: at FFT 65536 / 16x the
        # estimate read ~16x the FFT 2048 / 4x figure for identical work.
        # ⚠ CORRECTED 2026-08-08. This comment used to read
        # "SAFE_SECONDS refuses renders on this number". IT DOES NOT. Nothing
        # in the render route gates on it; `resource_envelope` returns
        # outside/reasons/warning, its docstring 130 lines below says "This does
        # not alter or refuse a render", and the banner it feeds says "render
        # behaviour is unchanged". The false word was propagated out of here
        # into two more comments, a CHANGELOG entry and two PROGRESS entries by
        # a session that reasoned from this line instead of from the consumer.
        # Not cosmetic all the same: SAFE_SECONDS decides whether the user is
        # WARNED, and a warning that fires on a grid the engine never touches
        # is one they learn to dismiss.
        return _fft_independent_base(length)
    return base_g


def predict_work(state: dict) -> dict:
    """Per-algorithm work units for the current render config. Keyed by
    engine_key. If no algorithm is active the engine still renders a plain STFT
    pass, so we model that (mix=1) under 'stft'."""
    fft = max(1, int(state.get('fft', DEFAULT_FFT)))
    overlap = max(1, int(state.get('overlap', DEFAULT_OVERLAP)))
    length = max(0.0, float(state.get('length', 2.0)))

    # Global STFT workload proxy — used by the STFT-family algorithms.
    # See _grid_work: this was `frames * log2(fft)`, which carried a spurious
    # 1/fft and claimed a 12x cost spread across an axis STFT measures flat on.
    base_g = _grid_work(length, fft, overlap)

    active = [a for a in state.get('algorithms', []) if a.get('mix', 0.0) > _ACTIVE_MIX]

    def _row_work(a, mix):
        """Work units for one algorithm row at the given mix weight."""
        ek = a.get('engine_key', 'stft')
        p = _params_dict(a)
        unit = _algo_unit(ek, p, fft, length, base_g, overlap)
        analysis = _ANALYSIS.get(ek, _DEFAULT_ANALYSIS)
        synth = _SYNTH.get(ek, _DEFAULT_SYNTH)
        return ek, unit * (analysis + mix * synth)

    work = {}
    if not active:
        # No active algo → the engine falls back to a single STFT render.
        work['stft'] = base_g * (_ANALYSIS['stft'] + 1.0 * _SYNTH['stft'])
    else:
        for a in active:
            ek, w = _row_work(a, float(a.get('mix', 0.0)))
            work[ek] = work.get(ek, 0.0) + w

    # The model priced ONE pass —
    # a 4-way render runs THREE pair morphs, so it was under-estimated 3×,
    # and with per-pass routing a PARTIAL pass (~12× STFT, re-measured
    # 2026-08-11) would have walked straight past SAFE_SECONDS priced as
    # its cheap neighbours.
    # Each pass costs its routed engine at mix 1.0, or the global dispatch
    # work when the pass is on 'global'. 2-way is untouched. The per-engine
    # EMA re-tightens the coefficients after the first calibrated render.
    if int(state.get('channels', 2) or 2) >= 4:
        eng = state.get('engine') or {}
        routes = [str(eng.get(k, 'global') or 'global').lower()
                  for k in ('xy_alg_pass1', 'xy_alg_pass2', 'xy_alg_final')]
        # Single-pass TRUE 4-WAY: the engine does NOT run the cascade — one
        # analysis per corner (2× the 2-way analysis load) and ONE synthesis.
        # Pricing it as three passes would over-warn by ~2×.
        #
        # This block MIRRORS SpectralMorpher._morph_4way_algorithmic's
        # `simplex_ok`, and must keep mirroring it: mode 'true4' + the global
        # engine has a morph4 + onset-align off. Two things changed 2026-08-03
        # and both were live mispricings until they did:
        #   * the engine set is no longer {'stft'} — it is derived from
        #     algorithms.TRUE_4WAY, so TRN/FMT/ERB/SMS price their real path;
        #   * per-pass ROUTES no longer force the cascade (they are a
        #     cascade-only control, greyed under TRUE 4-WAY), so they must not
        #     appear in this predicate. Onset-align still does force it.
        try:
            _oa_amt = float(eng.get('onset_align_amount', 1.0))
        except (TypeError, ValueError):
            _oa_amt = 1.0
        onset_align_off = (not eng.get('onset_align', False)
                           or max(0.0, min(1.0, _oa_amt)) <= 0.0)
        xy_render = str(eng.get('xy_render_mode', 'true4') or 'true4').lower()
        if xy_render not in ('true4', 'cascade'):
            xy_render = 'true4'
        _single = next(iter(work)) if len(work) == 1 else None
        if (xy_render == 'true4'
                and _single is not None and _single in TRUE_4WAY
                and onset_align_off):
            # Price through _algo_unit, not base_g: an engine's unit is its
            # own (FMT's LPC order and SMS's peak count both move it), and
            # only engines sharing a _algo_unit branch are comparable. The
            # STFT case is unchanged because _algo_unit('stft', ...) IS
            # base_g. Analysis is doubled (four corners vs the 2-way pair);
            # synthesis stays at one.
            _row = next((a for a in active
                         if a.get('engine_key') == _single), None)
            _unit = (_algo_unit(_single, _params_dict(_row), fft, length,
                                base_g, overlap)
                     if _row is not None else base_g)
            return {_single: _unit * (2.0 * _ANALYSIS.get(_single,
                                                          _DEFAULT_ANALYSIS)
                                      + 1.0 * _SYNTH.get(_single,
                                                         _DEFAULT_SYNTH))}
        rows = {str(a.get('engine_key')): a
                for a in state.get('algorithms', [])}
        total = {}
        for route in routes:
            if route != 'global' and route in rows:
                ek, w = _row_work(rows[route], 1.0)
                total[ek] = total.get(ek, 0.0) + w
            else:
                for ek, w in work.items():
                    total[ek] = total.get(ek, 0.0) + w
        return total

    return work


def _tier(seconds: float) -> str:
    """⚡ fast · ⚠ noticeable · 🐌 slow — NO 'quality' wording."""
    if seconds < 20.0:
        return '⚡'
    if seconds < 90.0:
        return '⚠'
    return '🐌'


def _format_label(seconds: float) -> str:
    """Deliberately rounded — never fake precision."""
    if seconds < 8.0:
        return '~5s'
    if seconds < 45.0:
        return f'~{int(round(seconds / 5.0)) * 5}s'
    if seconds < 90.0:
        return '~1 min'
    return f'~{int(round(seconds / 60.0))} min'


def resource_envelope(state: dict, estimated_seconds: float = 0.0) -> dict:
    """Conservative pre-render beta-envelope assessment.

    This does not alter or refuse a render. It gives the route/template layer a
    stable threshold contract and an estimated cost to disclose before launch.
    Peak RSS is an empirical upper-envelope fit; time comes from the existing
    machine-calibrating cost model.
    """
    length = max(0.0, float(state.get('length', 2.0)))
    overlap = max(1, int(state.get('overlap', DEFAULT_OVERLAP)))
    channels = 4 if int(state.get('channels', 2)) >= 4 else 2
    active = sum(1 for a in state.get('algorithms', [])
                 if float(a.get('mix', 0.0)) > _ACTIVE_MIX)
    active = max(1, active)

    dynamic = length * (_PEAK_PER_LENGTH_MIB
                        + _PEAK_PER_OVERLAP_LENGTH_MIB * overlap)
    topology_factor = (1.35 if channels == 4 else 1.0)
    topology_factor *= 1.0 + 0.20 * (active - 1)
    peak_mib = _PEAK_FIXED_MIB + dynamic * topology_factor
    seconds = max(0.0, float(estimated_seconds or 0.0))

    reasons = []
    if peak_mib > SAFE_PEAK_MIB:
        reasons.append('memory')
    if seconds > SAFE_SECONDS:
        reasons.append('time')
    outside = bool(reasons)
    warning = ''
    if outside:
        warning = (
            f'Pre-render resource warning: estimated peak ≈{peak_mib / 1024.0:.1f} GiB '
            f'and estimated render time {_format_label(seconds)}. This is outside '
            f'the beta envelope (≤{SAFE_PEAK_MIB / 1024.0:.1f} GiB estimated peak '
            f'and ≤{SAFE_SECONDS:.0f} s adaptive time). Lower Overlap, Len, or expensive '
            'algorithm detail if needed; render behaviour is unchanged.'
        )
    return {
        'outside': outside,
        'reasons': reasons,
        'estimated_peak_mib': peak_mib,
        'peak_limit_mib': SAFE_PEAK_MIB,
        'estimated_seconds': seconds,
        'seconds_limit': SAFE_SECONDS,
        'warning': warning,
    }


def _coeffs_from(settings: dict) -> tuple:
    """Return (coeffs_dict, n_renders) from a settings document, tolerant of a
    missing/odd render_estimate sub-dict."""
    re_blk = settings.get('render_estimate')
    if not isinstance(re_blk, dict):
        return {}, 0
    coeffs = re_blk.get('coeffs')
    if not isinstance(coeffs, dict):
        coeffs = {}
    n = re_blk.get('n_renders', 0)
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 0
    return coeffs, n


def estimate(state: dict, settings: dict = None) -> dict:
    """Compute the render-time readout for the current config.

    Returns {'seconds', 'tier', 'label', 'cold'} where `cold` is True until at
    least one real render has calibrated the coefficients (the readout is then a
    humble default rather than a learned figure)."""
    if settings is None:
        settings = app_settings.load_settings()
    coeffs, n = _coeffs_from(settings)

    work = predict_work(state)
    seconds = sum(float(coeffs.get(ek, DEFAULT_COEFF)) * w for ek, w in work.items())
    seconds = max(0.0, seconds)
    envelope = resource_envelope(state, seconds)
    return {
        'seconds': seconds,
        'tier': _tier(seconds),
        'label': _format_label(seconds),
        'cold': n <= 0,
        'envelope': envelope,
        'envelope_warning': envelope['warning'],
    }


def record(state: dict, elapsed: float) -> bool:
    """After a real render, fold its measured `elapsed` into the per-algorithm
    EMA and persist. Best-effort: any failure is swallowed (a render must never
    fail because the estimate couldn't be saved). Returns True if persisted."""
    try:
        if elapsed is None or elapsed <= 0:
            return False
        work = predict_work(state)
        if not work:
            return False

        settings = app_settings.load_settings()
        coeffs, n = _coeffs_from(settings)

        predicted = sum(float(coeffs.get(ek, DEFAULT_COEFF)) * w
                        for ek, w in work.items())
        if predicted <= 0:
            return False

        # Distribute the measured time across active algos in proportion to
        # their predicted share, then nudge each coeff toward the observed cost.
        new_coeffs = dict(coeffs)
        for ek, w in work.items():
            if w <= 0:
                continue
            cur = float(coeffs.get(ek, DEFAULT_COEFF))
            share = (cur * w) / predicted          # fraction of predicted time
            measured = elapsed * share
            observed = measured / w                 # seconds per work-unit
            new_coeffs[ek] = (1.0 - _BETA) * cur + _BETA * observed

        settings['render_estimate'] = {'coeffs': new_coeffs, 'n_renders': n + 1}
        return app_settings.save_settings(settings)
    except Exception:
        return False
