# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
TRANSMUTATION — Shared Algorithm Infrastructure  v0.7

Single source of truth for:
  • AlgConfig  — typed parameter bundle shared by all algorithm instances
  • MorphAlgorithm — abstract base class every algorithm inherits from
  • _POOL       — single reusable ThreadPoolExecutor (no per-render overhead)
  • ola()       — parallel overlap-add reconstruction
  • stft_analyze / stft_analyze_if — STFT + IF helpers
  • energy helpers, phase helpers, LPC, onset-warp — zero duplication

Previously all these were copy-pasted into every _xxx_morph() call.
"""

# engine.config MUST be the very first import to set BLAS env vars before numpy.
from engine.config import SR_TARGET, MAX_WORKERS, NORM_FLOOR_FACTOR

import numpy as np
from numpy.fft import rfft, irfft
from scipy.signal import get_window
from scipy.ndimage import uniform_filter1d
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import threading
import traceback

# ── Single shared thread pool ─────────────────────────────────────────────────
# Created once at module-import time.  All OLA frames and LPC envelope
# computations share this pool — eliminates the 32-thread create/join cycle
# that previously happened on every _ola() call.
_POOL: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
# The OLA layer submits at most this
# many synthesis frames to _POOL at a time so the retained frame/future working
# set is bounded to O(window * N) instead of O(n_frames * N). 2x the worker
# count keeps the pool saturated while capping peak memory.
OLA_SUBMIT_WINDOW = max(1, MAX_WORKERS * 2)


# ── Per-render cancellation ──────────────────────────────────────────────────

class RenderAborted(Exception):
    """Raised mid-render when the active cancellation token is set.

    Propagates up to /api/morph, which returns HTTP 499 to the client.
    Algorithms catch nothing — they let it bubble.
    """
    pass


def check_cancel(cancel) -> None:
    """Raise RenderAborted if cancel token is set. No-op if cancel is None.

    Cheap enough to call every N inner-loop iterations in the slow algorithms
    (granular per-grain, resonator per-mode). For OLA loops the check is
    folded into ola() itself.
    """
    if cancel is not None and cancel.is_set():
        raise RenderAborted()


# ── Algorithm configuration ───────────────────────────────────────────────────

@dataclass
class AlgConfig:
    """
    Immutable parameter bundle created by SpectralMorpher and passed to every
    algorithm instance.  Adding a new config field here makes it available to
    all algorithms automatically.
    """
    fft_size:   int   = 4096
    overlap:    int   = 4
    length:     float = 2.0
    alg_params: dict  = field(default_factory=dict)
    params:     dict  = field(default_factory=dict)   # full UI params dict
    warnings:   list  = field(default_factory=list)
    cancel:     object = None   # threading.Event or None — set by /api/abort
    # The per-render ModMatrix, attached by
    # SpectralMorpher.process() AFTER cfg construction (mm doesn't exist yet
    # at __init__). Lets algorithms make their continuous depth params
    # (nmf_timbre_alpha / nmf_rhythm_alpha / voc_imprint) time-varying.
    # None when no modulation is in play → algorithms take their static path.
    mm:         object = None

    @property
    def hop(self) -> int:
        return self.fft_size // max(self.overlap, 1)

    @property
    def out_n(self) -> int:
        return int(self.length * SR_TARGET)


def param_track(mm, target, base, to_int=False):
    """Per-frame resolver for ONE scalar algorithm parameter.

    Returns `f(i, nf) -> value`. All engines share this
    implementation because duplicated math is a recurring source of bugs
    (including the mask-grid mismatch). Otherwise
    five engines would each need the same four lines.

    Why a closure and not just calling `mm.get` inline:

    * **Unrouted renders must be byte-identical, not merely equal.** With no
      route on this target the returned closure never touches ModMatrix at all
      and hands back the caller's own float. `mm.get` would return `base_value`
      unchanged too, but only after a dict lookup and a float() round-trip, and
      "equal" is not the contract the engines are held to.
    * The `has_target` probe happens ONCE per render instead of once per frame.

    The whole reason this is cheap is a fact about where engines read their
    params: `stft_power`, `trn_warp`, `sms_peaks` and `sms_res_warp` are
    already closure constants consumed INSIDE the frame function, so making
    them time-varying is a substitution, not a restructure. Parameters read
    BEFORE the frame loop (NMF's rank, ERB's band count, GRN's grain schedule,
    every one of PARTIAL's) cannot use this — they decide the shape of the
    analysis, and modulating them would mean re-running it. That is the whole
    tier-1/tier-3 split in the decision record.

    `to_int` rounds and casts for the integer-valued targets (`sms_peaks`,
    `fmt_order`). ⚠ Those targets STEP, and nothing here rate-limits them: the
    derived Hz ceiling and slew belong outside this function. They are
    deliberately not smuggled in here — a limiter buried in a value resolver is
    exactly the kind of hidden coupling this project keeps paying for.
    """
    if mm is None or not mm.has_target(target):
        if to_int:
            # round(), not int() — matching the routed branch.
            # Both current callers pass an already-int base, so
            # truncation and rounding agree and the unrouted path is unchanged
            # either way. The asymmetry only bit a FUTURE caller with a float
            # base, which would have seen the value jump on adding a route even
            # at zero depth. Cheaper to make the two branches agree now.
            iv = int(round(base))
            return lambda i, nf: iv
        return lambda i, nf: base
    if to_int:
        return lambda i, nf: int(round(mm.get(target, base, i, nf)))
    return lambda i, nf: mm.get(target, base, i, nf)


# ── Base class ────────────────────────────────────────────────────────────────

class MorphAlgorithm:
    """
    Abstract base for every morph algorithm.

    Subclasses MUST implement:
        morph(a, b, env, warp_fn=None) -> np.ndarray[float32]

    STFT-domain algorithms MAY also implement:
        get_frame_fn(a, b, env, warp_fn=None) -> callable (i) -> (mag, ph)

    get_frame_fn() existed for SpectralMorpher._mix_algorithms(), which
    blended several algorithms in the spectral domain. That blend was
    removed 2026-08-01 — summing independent full
    renders of one source pair cancels each engine's perturbations back
    toward their shared magnitude-lerp baseline. NO PRODUCTION PATH CALLS
    get_frame_fn ANY MORE. It is kept deliberately: it is a per-frame view
    of an engine that the tests use as a measurement probe (endpoint
    identity, frame-level truthful-failure), and the natural surface for
    a future frame-level feature. Do not delete it on "unused" grounds
    without a decision recorded; do not build on it expecting a blend.
    """

    def __init__(self, cfg: AlgConfig) -> None:
        self._roll      = None      # head pre-roll, opened per morph() call
        self.cfg        = cfg
        self.N          = cfg.fft_size
        self.hop        = cfg.hop
        self.length     = cfg.length
        self.out_n      = cfg.out_n
        self.alg_params = cfg.alg_params
        self.p          = cfg.params
        self.win        = get_window('hann', self.N, fftbins=True)

    # ── Abstract interface ────────────────────────────────────────────────────

    def morph(self, a: np.ndarray, b: np.ndarray, env: np.ndarray,
              warp_fn=None) -> np.ndarray:
        raise NotImplementedError(f'{type(self).__name__}.morph() not implemented')

    def get_frame_fn(self, a, b, env, warp_fn=None):
        """Return  (i) -> (mag, ph)  or None for audio-domain algorithms."""
        return None

    # ── Shared utility ────────────────────────────────────────────────────────

    def _ib(self, i: int, nf: int, nfb: int, warp_fn) -> int:
        """Onset-aligned integer B frame index for output frame i.
        Retained for callers that need a strict integer index; prefer
        _idx_f / _frame_interp for STFT-domain frame lookups to avoid
        the duplicate-or-skip artefact at any overlap >= 2."""
        if warp_fn is not None:
            return min(int(round(warp_fn(i / max(nf - 1, 1)) * nfb)), nfb - 1)
        return min(i * nfb // max(nf, 1), nfb - 1)

    # Method wrappers (thin) around the module-level frame-interp helpers
    # defined below. Kept so existing algorithm code calls self._frame_interp
    # etc. unchanged; the 4-way crossfade closure (engine/morph.py) imports
    # the module-level versions directly.
    def _idx_f(self, i: int, nf: int, nfb: int, warp_fn=None) -> float:
        return idx_f(i, nf, nfb, warp_fn)

    def _frame_interp(self, frames, i: int, nf: int, warp_fn=None):
        return frame_interp(frames, i, nf, warp_fn)

    def _arr_interp(self, arr, i: int, nf: int, warp_fn=None):
        return arr_interp(arr, i, nf, warp_fn)

    def _coerce_xy_envs(self, env_x, env_y):
        """Every morph4 opened with `nf = len(env_x)`
        then indexed BOTH envelopes by that count — a scalar XY position
        raised TypeError (reproduced verbatim on STFT) and mismatched
        envelope lengths raised IndexError at the first frame past the
        shorter one. One coercion, five morph4 readers (STFT / TRN / FMT /
        ERB / SMS), because five private copies of this guard is the
        duplicated-math defect this project keeps re-fixing.

        Scalars broadcast to the render's own frame grid; a mismatched
        env_y is resampled onto env_x's grid (same linear pull the frame
        loop applies to source frames). Matched array inputs — the only
        shape the app itself produces — pass through untouched."""
        ex = np.atleast_1d(np.asarray(env_x, dtype=np.float64)).ravel()
        ey = np.atleast_1d(np.asarray(env_y, dtype=np.float64)).ravel()
        if ex.size == 1 and ey.size == 1:
            nf = max(1, int(round(self.out_n / max(self.hop, 1))))
            return np.full(nf, ex[0]), np.full(nf, ey[0])
        if ey.size != ex.size:
            if ex.size == 0 or ey.size == 0:
                ey = np.full(ex.size, float(ey[0]) if ey.size else 0.5)
            elif ey.size == 1:
                ey = np.full(ex.size, ey[0])
            elif ex.size == 1:
                ex = np.full(ey.size, ex[0])
            else:
                ey = np.interp(np.linspace(0.0, 1.0, ex.size),
                               np.linspace(0.0, 1.0, ey.size), ey)
        return ex, ey

    def _to_ola_frame(self, spectral_fn):
        """Wrap a spectral (mag, ph) frame fn into a time-domain OLA chunk."""
        N, win = self.N, self.win
        def frame(i):
            mag, ph = spectral_fn(i)
            return irfft(mag * np.exp(1j * ph), n=N)[:N] * win
        return frame

    # ── WOLA head pre-roll (2026-09-07) ──────────────────────────────────────

    def _head_roll(self, nf: int) -> 'HeadRoll':
        """Open a centred-STFT head pre-roll for a render of `nf` frames.

        Stores it on the instance so `self._mm` (and therefore every
        param_track destination built inside get_frame_fn) reads the
        timeline-shifted ModMatrix. See HeadRoll for the mechanism.

        The stored roll lives until the next morph() on the same instance.
        Production builds one algorithm per render, so that is the whole
        lifetime; a test that calls get_frame_fn directly AFTER a morph on
        the same instance AND has a ModMatrix attached would read the
        shifted view — call get_frame_fn on a fresh instance instead.
        """
        roll = HeadRoll(self.N, self.hop, nf, getattr(self.cfg, 'mm', None))
        self._roll = roll
        return roll

    @property
    def _mm(self):
        """The render's ModMatrix, timeline-shifted when a pre-roll is open.

        Engines must read modulation through THIS, never `self.cfg.mm`: with
        a head pre-roll the frame loop runs over nf + (overlap-1) frames and
        a raw `mm.get(target, base, i, nf)` would slide every modulation
        curve earlier by the pre-roll's share of the render.
        """
        roll = getattr(self, '_roll', None)
        if roll is not None:
            return roll.mm
        return getattr(self.cfg, 'mm', None)


# ─────────────────────────────────────────────────────────────────────────────
# MODULE-LEVEL HELPERS  (zero instance state — importable directly)
# ─────────────────────────────────────────────────────────────────────────────

# ── Truthful failure handling ───────────
# ola's safe() converted ANY frame exception or non-finite
# frame into silence with no user warning — a render could be riddled with
# zeroed frames and still "succeed". Failure-class split (2%):
#   programming exception     → the ALGORITHM fails (FrameRenderError) →
#                               SpectralMorpher's dispatch falls back to STFT
#                               with a warning naming algorithm + frame + cause;
#   isolated non-finite frame → interpolated from its neighbour frames (the
#                               WOLA overlap makes single-frame interpolation
#                               clean) + a warning naming the frames;
#   widespread non-finite     → more than BAD_FRAME_LIMIT of the render's
#                               frames → declared failure (NonFiniteRenderError)
#                               instead of audibly papering over a broken render.

BAD_FRAME_LIMIT = 0.02   # fail above 2%


class AlgorithmRenderError(Exception):
    """Declared algorithm failure — replaces silent zero-frame patching."""


class FrameRenderError(AlgorithmRenderError):
    """A frame function raised: the algorithm fails loudly, naming the frame."""

    def __init__(self, alg_name: str, frame: int, cause: BaseException):
        super().__init__(
            "%s frame %d raised %s: %s"
            % (alg_name or "algorithm", frame, type(cause).__name__, cause))
        self.frame = frame


class NonFiniteRenderError(AlgorithmRenderError):
    """Too many non-finite frames to repair honestly (> BAD_FRAME_LIMIT)."""

    def __init__(self, alg_name: str, n_bad: int, n_frames: int):
        super().__init__(
            "%s: %d of %d frames non-finite (limit %.0f%%) — declared "
            "failure instead of interpolating over a broken render"
            % (alg_name or "algorithm", n_bad, n_frames,
               BAD_FRAME_LIMIT * 100))
        self.n_bad = n_bad


def _repair_frames(frames: list, bad: list, N: int) -> None:
    """Replace each bad frame (None) with a linear blend of its nearest
    finite neighbours, in place. Pre-roll entries are zero arrays and act
    as silent anchors for a bad frame at the very start; a bad frame at
    the very end holds the last finite frame."""
    bad_set = set(bad)
    total = len(frames)
    for k in bad:
        p = next((j for j in range(k - 1, -1, -1) if j not in bad_set), None)
        n = next((j for j in range(k + 1, total) if j not in bad_set), None)
        if p is not None and n is not None:
            t = (k - p) / (n - p)
            frames[k] = (1.0 - t) * frames[p] + t * frames[n]
        elif p is not None:
            frames[k] = frames[p].copy()
        elif n is not None:
            frames[k] = frames[n].copy()
        else:
            frames[k] = np.zeros(N, dtype=np.float64)


def _warn_repaired(warnings, alg_name: str, bad_real: list,
                   action: str = "interpolated from neighbouring frames") -> None:
    if warnings is None:
        return
    shown = ", ".join(str(i) for i in bad_real[:8])
    if len(bad_real) > 8:
        shown += ", …"
    warnings.append(
        "%s: %d non-finite frame(s) (at frame %s) %s."
        % (alg_name or "Render", len(bad_real), shown, action))


# ── WOLA head pre-roll (2026-09-07) ──────────────────────────────────────────
#
# THE DEFECT this fixes, measured 2026-09-07 on real material (raw morph
# output, no limiter, static alpha=0.5, FFT 4096 / overlap 8): every render
# opened with a one-hop full-scale burst — head-12 ms peak vs steady peak
# STFT +30.8 dB, TRANSPORT +44.5/+48.8 dB (endpoint/interval), SMS +43.5 dB,
# FORMANT +12.4 dB, ERB +27.0 dB — which the limiter turned into a pop, and
# whose energy dominated the programme enough to drag energy_match with it.
#
# CAUSE. The change to ola (see its docstring) removed the
# old silent pre-roll and divided the head by its TRUE partial window
# support. buf/norm is an exact inverse ONLY for frames that are actually
# window-shaped, i.e. A == B where the synthesis frame is win * x. Both
# head gates in tests/test_morph_audit_bucket1.py render `tone` against
# `tone.copy()`, so they only ever exercised that case. A MODIFIED spectrum
# (any alpha strictly inside (0,1), or any engine that reshapes magnitudes)
# produces a frame that is not window-shaped, and at output sample 0 the only
# support is win[0]^2 ~ 0 — dividing by it amplifies the single covering
# frame by up to 1/win^2 ~ 20x across the first hop.
#
# THE FIX (this class). The centred-STFT convention: pad the ANALYSIS input
# with N-hop zeros at the head, synthesise the extra (overlap-1) frames as
# REAL frames — they contain the windowed head of the signal, so A == B still
# reconstructs exactly — and place frame i at output sample i*hop - (N-hop),
# i.e. crop the first (N-hop) samples off the finished buffer. Output sample
# 0 then has full window support from real signal frames, so the head sits
# 3-12 dB BELOW the steady peak on every engine and A=B first-block
# transparency goes 0.942 -> 1.000.
#
# THIS IS NOT THE PRE-ROLL 2026-08-18 REMOVED. That one added win^2 to the
# NORMALISER without synthesising any signal (hence the 50-180 ms fade-in),
# and the IF loops compensated with a `(pre_hops + 1) * if_val` seed advance
# that was a dispersive all-pass on the opening transient. Here the pre-roll
# frames carry real signal, and IF accumulation still seeds from the FIRST
# SYNTHESISED FRAME's own measured phase with no fake hops — do not
# reintroduce a seed offset.
#
# PRE-ECHO. Frames are synthesised at negative OUTPUT positions, but their
# CONTENT is the windowed head of the padded input, which is zero for the
# first N-hop samples. No output sample can precede its source event; the
# Burst-placement tests pin this and still pass.


class _RolledMM:
    """ModMatrix view shifted by a head pre-roll's frame count.

    `param_track` closures are called `f(i, nf)` with the frame loop's own
    index and count. Under a pre-roll both grow by pre_f, so an unshifted
    matrix would place every modulation curve pre_f frames early (0.9% of a
    10 s render at 4096/8 — small, but it is a silent timeline change and
    modulation depth pins would move for no stated reason). Map back to the
    caller's grid instead: padded frame i is original frame i - pre_f, and
    the pre-roll frames all read original frame 0.
    """
    __slots__ = ('_mm', '_pre')

    def __init__(self, mm, pre: int):
        self._mm = mm
        self._pre = pre

    def has_target(self, target):
        return self._mm.has_target(target)

    def get(self, target, base, i, nf):
        return self._mm.get(target, base, max(0, i - self._pre),
                            max(1, nf - self._pre))

    def __getattr__(self, name):        # anything else passes straight through
        return getattr(self._mm, name)


class HeadRoll:
    """One render's head pre-roll: pad the inputs, extend the timelines, crop.

    Every WOLA engine opens one at the top of its morph and applies it to
    the four things that define the analysis/synthesis grid:

        a_p   = roll.pad(a)             audio, N-hop zeros prepended
        env_p = roll.env(env)           env[0] repeated for pre_f frames
        w_p   = roll.warp(warp_fn)      warp re-normalised onto the padded grid
        nf    = roll.nf                 nf0 + pre_f frames to synthesise

    and closes it with either `ola(..., pre_frames=roll.pre_f)` or, for the
    sequential IF loops that own their accumulator, `roll.crop(buf / norm,
    out_n)`. energy_match is then called with the ORIGINAL a, b, env — the
    pre-roll is internal, so `out_n`, `trajectory.frame_count` and
    `render_estimate` all keep the contracts their callers already have.

    pre_f is ceil((N - hop) / hop) == (N - 1) // hop, which is overlap-1
    whenever the overlap divides the FFT size and rounds UP otherwise, so
    output sample 0 always has full window support.
    """
    __slots__ = ('pre_f', 'pre_n', 'nf0', 'nf', 'mm')

    def __init__(self, N: int, hop: int, nf: int, mm=None):
        self.pre_f = max(0, (N - 1) // hop) if hop > 0 else 0
        if int(nf) <= 0:
            # An empty envelope renders nothing; there is no head to protect
            # and no env[0] to hold the pre-roll frames at. Without this the
            # pre-roll would be the ONLY frames in the render and every
            # engine's `env[i]` would raise (see
            # tests/test_bound_guards_2026_08_18.FormantEmptyEnv).
            self.pre_f = 0
        self.pre_n = self.pre_f * max(hop, 0)
        self.nf0 = int(nf)
        self.nf = self.nf0 + self.pre_f
        self.mm = mm if (mm is None or self.pre_f == 0) \
            else _RolledMM(mm, self.pre_f)

    def pad(self, x):
        """Audio in, audio with pre_n leading zeros out."""
        if self.pre_n == 0:
            return x
        x = np.asarray(x, dtype=np.float64)
        return np.concatenate([np.zeros(self.pre_n, dtype=np.float64), x])

    def env(self, e):
        """Per-frame envelope in, envelope held at e[0] for pre_f frames out.

        Held, not ramped: the pre-roll frames sit at negative output time, so
        the morph position there is the position at t=0 by definition. A ramp
        render (env[0] == 0) therefore still takes its exact-corner path over
        the whole pre-roll, exactly as it does at output sample 0.
        """
        if self.pre_f == 0:
            return e
        e = np.asarray(e)
        if e.size == 0:
            return e
        return np.concatenate([np.full(self.pre_f, e[0], dtype=e.dtype), e])

    def _shift_one(self, fn):
        pre_f, nf0, nf = self.pre_f, self.nf0, self.nf
        den_pad = max(nf - 1, 1)
        den_src = max(nf0 - 1, 1)

        def shifted(u: float) -> float:
            # padded output frame -> original output frame -> warped original
            # source frame -> padded source frame, all back in [0, 1].
            i = float(u) * den_pad
            t = min(max((i - pre_f) / den_src, 0.0), 1.0)
            return (pre_f + float(fn(t)) * den_src) / den_pad
        return shifted

    def warp(self, warp_fn):
        """Re-normalise an onset-align warp onto the padded frame grid.

        `idx_f` consumes warp output as a fraction of the SOURCE frame grid
        and feeds it the padded output fraction; both grids gained the same
        pre_f frames at the head, so the fraction is not the same number.
        Without this the whole warp curve is stretched by nf/(nf+pre_f).
        """
        if warp_fn is None or self.pre_f == 0:
            return warp_fn
        if isinstance(warp_fn, PairWarp):
            return PairWarp(
                a=self._shift_one(warp_fn.a) if warp_fn.a is not None else None,
                b=self._shift_one(warp_fn.b) if warp_fn.b is not None else None)
        return self._shift_one(warp_fn)

    def crop(self, full: np.ndarray, out_n: int) -> np.ndarray:
        """Drop the pre-roll from a finished buffer and fit it to out_n."""
        out = np.asarray(full)[self.pre_n:self.pre_n + out_n]
        if len(out) < out_n:
            out = np.pad(out, (0, out_n - len(out)))
        return out


def ola(frame_fn, n_frames: int, N: int, hop: int, window,
        out_n: int, cancel=None, *, warnings=None,
        alg_name: str = '', pre_frames: int = 0) -> np.ndarray:
    """
    Parallel overlap-add using the shared _POOL.

    Frame computation is distributed across MAX_WORKERS threads; futures are
    submitted in bounded ordered windows (OLA_SUBMIT_WINDOW) and collected in
    order, so the retained frame/future working set stays bounded regardless of
    render length.  NumPy releases the GIL for most array operations so
    STFT-domain algorithms achieve genuine parallelism.

    Head/tail normalisation. `pre_frames` is the caller's HeadRoll.pre_f: the
    first `pre_frames` frames are the head pre-roll and are dropped from the
    output, so frame `pre_frames` lands at output sample 0 with FULL window
    support. Callers that pass 0 get the un-rolled behaviour.

    Why the pre-roll is back, and why it is not the one 2026-08-18 removed:
    the WOLA quotient buf/norm inverts the windowing exactly only for frames
    that are genuinely window-shaped (A == B). For any modified spectrum the
    head's partial support is a divisor the frame content never had, and at
    output sample 0 it is win[0]² ≈ 0 — measured +12 to +49 dB of full-scale
    burst over the steady peak across the five WOLA engines (2026-09-07).
    These pre-roll frames carry REAL signal (the windowed head of the
    zero-padded input), unlike the 2026-08-18 one which added win² to the
    normaliser and nothing to buf and cost every render a 50-180 ms fade-in.
    No pre-echo: the padded input is zero for its first N-hop samples, so no
    output sample precedes its source event (the burst tests pin this).

    Cancellation: if `cancel` (threading.Event) is provided, it is polled
    between future completions.  Once set, RenderAborted is raised after at
    most one frame's wall-time.  In-flight frames already running on workers
    cannot be killed (Python threads), but no further futures are awaited.

    Failure handling (see module comment above): frame exceptions
    raise FrameRenderError; non-finite frames are neighbour-interpolated up
    to BAD_FRAME_LIMIT (warned via `warnings`), beyond it the render fails
    with NonFiniteRenderError. `warnings` is the engine's warning list
    (cfg.warnings); `alg_name` names the algorithm in messages.
    """
    win_sq     = window ** 2
    norm_floor = np.sum(win_sq) / max(hop, 1) * NORM_FLOOR_FACTOR
    total      = n_frames

    def safe(idx):
        i = idx
        try:
            fr = frame_fn(i)
        except RenderAborted:
            raise               # user cancel is not an algorithm failure
        except Exception as e:
            traceback.print_exc()
            raise FrameRenderError(alg_name, i, e) from e
        if fr is None or not np.isfinite(fr).all():
            return None         # non-finite marker — repaired or fatal below
        return fr.astype(np.float64)

    # Submit at most
    # OLA_SUBMIT_WINDOW frames to _POOL at a time and overlap-add each finite
    # frame straight into buf/norm as it arrives, instead of holding every
    # completed float64 frame in a list until accumulation. This bounds the
    # retained working set to O(OLA_SUBMIT_WINDOW * N) rather than
    # O(n_frames * N). Scheduling and peak memory change; frame math,
    # accumulation ORDER, and the truthful non-finite repair do NOT — for a
    # finite render the output is bit-identical to the old up-front path, and
    # a repaired frame is accumulated in its own index position with the exact
    # same nearest-neighbour blend as _repair_frames (see flush_pending).
    buf  = np.zeros(total * hop + N)
    norm = np.zeros_like(buf)
    bad             = []
    pending_bad     = []
    prev_finite_idx = None
    prev_finite     = None

    # Cache the progress-setter once. Older callers pass a bare
    # threading.Event without set_progress; new callers pass
    # _RenderToken from engine.render_cancel. Duck-type so we work
    # with both.
    _setp = getattr(cancel, 'set_progress', None) if cancel is not None else None

    def accumulate(idx, fr):
        s = idx * hop
        e = min(s + N, len(buf))
        buf[s:e]  += fr[:e-s]
        norm[s:e] += win_sq[:e-s]

    def flush_pending(next_idx=None, next_finite=None):
        # Overlap-add the deferred consecutive bad run with the SAME
        # nearest-finite-neighbour interpolation as _repair_frames: a run
        # bracketed by prev_finite (below) and next_finite (above) blends
        # linearly; a leading/trailing run holds the one finite side; an
        # all-bad render lays down silence (then fails the limit check).
        nonlocal pending_bad
        if not pending_bad:
            return
        if prev_finite is not None and next_finite is not None:
            span = next_idx - prev_finite_idx
            for idx in pending_bad:
                t = (idx - prev_finite_idx) / span
                accumulate(idx, (1.0 - t) * prev_finite + t * next_finite)
        elif prev_finite is not None:
            for idx in pending_bad:
                accumulate(idx, prev_finite.copy())
        elif next_finite is not None:
            for idx in pending_bad:
                accumulate(idx, next_finite.copy())
        else:
            zero = np.zeros(N, dtype=np.float64)
            for idx in pending_bad:
                accumulate(idx, zero)
        pending_bad = []

    for start in range(0, total, OLA_SUBMIT_WINDOW):
        stop      = min(start + OLA_SUBMIT_WINDOW, total)
        futures   = [_POOL.submit(safe, idx) for idx in range(start, stop)]
        collected = 0
        try:
            for local_idx, fut in enumerate(futures):
                idx = start + local_idx
                # Cheap cancel check between completed futures (every frame).
                if cancel is not None and cancel.is_set():
                    raise RenderAborted()
                fr = fut.result()
                collected += 1
                if fr is None:
                    bad.append(idx)
                    pending_bad.append(idx)
                else:
                    flush_pending(idx, fr)
                    accumulate(idx, fr)
                    prev_finite_idx = idx
                    prev_finite     = fr
                # Progress hook: emit on every 8th frame so we don't
                # pay lock-acquire overhead per frame. Last frame fires
                # too so the bar reads 100% on completion.
                if _setp is not None and (idx & 7 == 0 or idx == total - 1):
                    _setp(idx / max(total, 1))
        finally:
            # On cancel/exception, stop waiting on this window's remaining
            # futures. Only one window is ever outstanding, so nothing beyond
            # it was submitted. They finish on workers but we no longer block.
            for fut in futures[collected:]:
                fut.cancel()  # best-effort; only succeeds if not yet started

    # Trailing bad run (no finite frame after it) holds the last finite frame.
    flush_pending()

    # Non-finite frames were marked None by safe(); the isolated
    # ones were repaired inline above, the render fails past the limit.
    if bad:
        if len(bad) > max(1, int(BAD_FRAME_LIMIT * n_frames)):
            raise NonFiniteRenderError(alg_name, len(bad), n_frames)
        _warn_repaired(warnings, alg_name, bad)
    norm      = np.where(norm > norm_floor, norm, norm_floor)
    off       = max(0, int(pre_frames)) * hop      # head pre-roll (HeadRoll)
    out       = (buf / norm)[off:off + out_n]
    if len(out) < out_n:
        out = np.pad(out, (0, out_n - len(out)))
    # This final blanket used to zero
    # non-finite samples SILENTLY, hiding any overflow/NaN created during
    # overlap-add accumulation or normalisation (the one failure path that
    # bypasses the frame-level accounting above). The zeroing stays
    # (the WAV must be finite) but is now declared with the affected span,
    # same truthful-failure policy as the frame repairs. The check runs on
    # the float32-CAST result: a float64 value near 1e308 is "finite" until
    # the cast overflows it to inf, so checking pre-cast (as the old
    # blanket did) missed that sibling failure entirely.
    with np.errstate(over='ignore', invalid='ignore'):
        out32 = out.astype(np.float32)
    nonfinite = ~np.isfinite(out32)
    if np.any(nonfinite):
        n_bad = int(np.count_nonzero(nonfinite))
        idx = np.flatnonzero(nonfinite)
        if warnings is not None:      # same None-tolerance as _warn_repaired
            warnings.append(
                f'{alg_name}: {n_bad} non-finite sample'
                f'{"s" if n_bad != 1 else ""} zeroed AFTER overlap-add '
                f'(samples {int(idx[0])}–{int(idx[-1])}) — accumulator '
                'overflow suspected; inspect this render.')
        out32 = np.where(nonfinite, np.float32(0.0), out32)
    return out32


def _stft_frames(audio: np.ndarray, N: int, hop: int, window,
                 n_frames=None) -> list:
    """
    Inner: produce a list of (mag, phase) STFT frames from `audio`.

    If n_frames is None, the legacy behaviour applies — frames are produced
    while pos + N <= n + hop, which yields (n - N) // hop + 1 frames for
    audio of length n. That count is short of the synthesis frame count
    `nf = int(length * SR / hop)` by approximately (overlap - 1) frames,
    causing the OLA layer to time-stretch source content across the longer
    output grid.

    If n_frames is provided, exactly n_frames windows are computed at
    positions [0, hop, 2*hop, ...]; any window extending past the audio
    end is zero-padded. With n_frames=nf, the analysis grid matches the
    synthesis grid exactly and integer source-frame indexing becomes
    identity (i.e. ia == i for output frame i). This is what eliminates
    the swing-like timing drift on transient material.

    Zero-padded trailing frames at A=B identity contribute terminal-only
    WOLA reconstruction at samples near out_n, which the WOLA normaliser
    handles correctly (slight overlap reduction is within norm_floor
    tolerance).
    """
    frames = []
    n = len(audio)

    if n_frames is None:
        pos = 0
        while pos + N <= n + hop:
            s = pos; e = min(pos + N, n)
            fr = np.zeros(N); fr[:e - s] = audio[s:e]; fr *= window
            sp = rfft(fr)
            frames.append((np.abs(sp), np.angle(sp)))
            pos += hop
    else:
        for i in range(n_frames):
            s = i * hop
            e = min(s + N, n)
            fr = np.zeros(N)
            if s < n:
                fr[:e - s] = audio[s:e]
            fr *= window
            sp = rfft(fr)
            frames.append((np.abs(sp), np.angle(sp)))

    if not frames:
        frames.append((np.zeros(N // 2 + 1), np.zeros(N // 2 + 1)))
    return frames


def stft_analyze(audio: np.ndarray, N: int, hop: int, window,
                 n_frames=None) -> list:
    """
    Analysis STFT → list of (magnitude, phase) tuples per hop.

    Callers should pass n_frames=len(env) to match the synthesis grid
    exactly. See _stft_frames docstring for why this matters.
    """
    return _stft_frames(audio, N, hop, window, n_frames=n_frames)


def stft_analyze_if(audio: np.ndarray, N: int, hop: int, window,
                    n_frames=None) -> tuple:
    """
    Analysis STFT with instantaneous-frequency (IF) estimation.

    Returns (mags, phases, if_advances) where if_advances[i][k] is the
    estimated phase advance per hop (radians/hop) for bin k at frame i.

    Frame 0 uses the expected constant-frequency advance.
    Subsequent frames measure deviation via phase differencing + principal-
    value wrapping.  Interpolating IF values (not raw phases) between
    sources eliminates inter-bin phase incoherence and the 'underwater'
    artifact.

    See stft_analyze re. the n_frames parameter — passing it matches the
    synthesis grid exactly.
    """
    frames    = _stft_frames(audio, N, hop, window, n_frames=n_frames)
    mags      = [m for m, _ in frames]
    phases    = [p for _, p in frames]
    omega_exp = 2.0 * np.pi * np.arange(N // 2 + 1) * hop / N

    if_frames = [omega_exp.copy()]      # frame 0: assume expected IF
    prev = phases[0]
    for i in range(1, len(frames)):
        dphi  = phases[i] - prev - omega_exp
        dphi -= 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))  # wrap to [-π,π]
        if_frames.append(omega_exp + dphi)
        prev = phases[i]

    return mags, phases, if_frames


def weighted_rms(a, b, env) -> float:
    """Morph-envelope-weighted average RMS of two sources."""
    alpha_mean = float(np.mean(env))
    rms_a = float(np.sqrt(np.mean(a ** 2) + 1e-14))
    rms_b = float(np.sqrt(np.mean(b ** 2) + 1e-14))
    return (1.0 - alpha_mean) * rms_a + alpha_mean * rms_b


def mean_input_rms(*sources) -> float:
    """Mean RMS of the source waveforms that actually enter the morph."""
    rms_values = []
    for source in sources:
        x = np.asarray(source, dtype=np.float64)
        if x.size:
            rms_values.append(float(np.sqrt(np.mean(x ** 2) + 1e-14)))
    if not rms_values:
        return 0.0
    return float(np.mean(rms_values))


def _pad_to(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)))


def _env_to_samples(env, n: int) -> np.ndarray:
    env = np.asarray(env, dtype=np.float64)
    if n <= 0:
        return np.array([], dtype=np.float64)
    if env.size == 0:
        return np.full(n, 0.5, dtype=np.float64)
    if env.size == 1:
        return np.full(n, float(np.clip(env[0], 0.0, 1.0)), dtype=np.float64)
    return np.clip(np.interp(
        np.linspace(0.0, env.size - 1, n),
        np.arange(env.size),
        env,
    ), 0.0, 1.0)


def _block_energy_gain(out, a, b, env, block_size=1024) -> np.ndarray:
    """Conservative local gain that follows envelopes, not waveform beating."""
    n = len(out)
    if n == 0:
        return np.array([], dtype=np.float64)
    a = _pad_to(a, n)
    b = _pad_to(b, n)
    env_s = _env_to_samples(env, n)
    eps = 1e-14
    analysis_win = max(64, min(n, int(round(0.120 * SR_TARGET))))
    smooth_win = max(64, min(n, int(round(0.150 * SR_TARGET))))
    max_local_db = 2.0

    def rms_curve(x):
        return np.sqrt(uniform_filter1d(
            np.asarray(x, dtype=np.float64) ** 2,
            size=analysis_win, mode='reflect') + eps)

    target = (1.0 - env_s) * rms_curve(a) + env_s * rms_curve(b)
    actual = rms_curve(out)
    gain_db = 20.0 * np.log10(np.maximum(target, 1e-10) /
                              np.maximum(actual, 1e-10))
    gain_db = np.clip(gain_db, -max_local_db, max_local_db)
    gain_db = uniform_filter1d(gain_db, size=smooth_win, mode='reflect')
    return 10.0 ** (gain_db / 20.0)


# At this trim the ±6 clip has BOUND (and beyond it the rescue branch has
# fired). Both disclosure guards compare with >=, not >, because
# _clip_rescue_trim_db returns exactly this value for every desired trim from
# 6 to 12 dB — see the note at energy_match's guard.
_RESCUE_TRIM_DB = 6.0


def _fixed_global_energy_gain(out, a, b, env=None, return_db=False,
                              return_desired=False):
    """Whole-render trim: static gain only, wide enough for hot algorithms.

    `return_db=True` additionally returns the applied trim in dB so callers
    can DISCLOSE it (this can reach ±24 dB — a ±6 clip
    plus a rescue of up to ±18 — and said nothing). Default returns the bare
    float, so every existing caller and test is unaffected.

    The target follows the
    morph position again. The unweighted mean_input_rms detached the render
    loudness from the slider — with B muted and the envelope at pure A, a
    perfect pure-A output was trimmed −6 dB toward the silent source. Weight
    the target by the envelope (weighted_rms) when one is provided; fall
    back to the unweighted mean only when no envelope reaches us.
    """
    n = len(out)
    if n == 0:
        return (1.0, 0.0, 0.0) if return_desired else 1.0
    if env is not None and len(env) > 0:
        target = weighted_rms(_pad_to(a, n), _pad_to(b, n), env)
    else:
        target = mean_input_rms(_pad_to(a, n), _pad_to(b, n))
    actual = float(np.sqrt(np.mean(np.asarray(out, dtype=np.float64) ** 2) + 1e-14))
    if actual <= 1e-10 or target <= 1e-10:
        return (1.0, 0.0, 0.0) if return_desired else 1.0

    trim_db, desired_db = _clip_rescue_trim_db(target, actual, return_desired=True)
    gain = float(10.0 ** (trim_db / 20.0))
    if return_desired:
        # (gain, applied trim, REQUESTED trim) — the disclosure below needs the
        # gap between the last two (2026-09-14, owner consent).
        return gain, float(trim_db), float(desired_db)
    return (gain, float(trim_db)) if return_db else gain


def _clip_rescue_trim_db(target: float, actual: float,
                         return_desired: bool = False):
    """The ±6 dB clip + ±18 dB rescue trim, dB in → dB out.

    `return_desired=True` also returns the UNCAPPED requested trim, so a
    caller can disclose applied vs requested (2026-09-14). Default return
    is the bare float every existing caller and test expects.

    Extracted 2026-07-30 so the N-source
    energy_match_n below shares the EXACT operations with
    _fixed_global_energy_gain — duplicated math is this project's recurring
    defect, and a second implementation of the trim policy is how the 4-way
    fallback's level drifts from the 2-way paths next time."""
    desired_db = 20.0 * np.log10(target / actual)
    trim_db = float(np.clip(desired_db, -6.0, 6.0))

    # If +/-6 dB still leaves the output outside a +/-6 dB window around the
    # input mean RMS, add a fixed rescue trim. This remains a single scalar, so
    # it cannot reintroduce the fast local gain riding this path replaced.
    residual_db = desired_db - trim_db
    if abs(residual_db) > 6.0:
        extra_db = np.sign(residual_db) * min(abs(residual_db) - 6.0, 18.0)
        trim_db += float(extra_db)
    if return_desired:
        return trim_db, float(desired_db)
    return trim_db


# Residual below this is a rounding story, not a level story: the render IS
# level-matched for any purpose the warning serves.
_MATCH_RESIDUAL_DB = 0.1


def _trim_disclosure(alg_name: str, trim_db: float, desired_db: float) -> str:
    """The energy_match warning text, one implementation for both paths.

    2026-09-10 baseline (owner-approved corpus, 28 static ENDPOINT WARP 1
    renders): the requested trim was +7.0..+11.3 dB, the cap applied +6.0,
    and the finished renders sat 1.0-5.3 dB BELOW target — while this
    warning said "the render is level-matched". It was not. Say the three
    numbers (requested, applied, residual) and say NOT matched when the
    residual is real. Signs follow the old text: positive = the output was
    quiet and was raised. Owner consent 2026-09-14.
    """
    residual = desired_db - trim_db
    head = ("%s: output level was %+.1f dB from the morph-weighted source "
            "level" % (alg_name or "Render", -desired_db))
    if abs(residual) >= _MATCH_RESIDUAL_DB:
        return (head + "; %+.1f dB applied (the cap is ±6 dB, with a rescue "
                "past 12), %+.1f dB remains — the render is NOT level-matched. "
                "This algorithm's raw output was far off; check it against the "
                "sources." % (trim_db, -residual))
    return (head + " and has been trimmed to match. A correction beyond ±6 dB "
            "means this algorithm's raw output was far off — the render is "
            "level-matched, but check it against the sources.")


def energy_match(out, a, b, env, *, warnings=None, alg_name='') -> np.ndarray:
    """
    Scale algorithm output to preserve morph-weighted input RMS energy.

    OLA reconstruction with non-STFT algorithms can over- or under-shoot
    the expected output energy. A fixed whole-file scalar based on the RMS
    of the source waveforms actually handed to the morph corrects that.

    The moving local
    gain curve (_block_energy_gain) is REMOVED from the render path — a
    fixed scalar is level management, a time-varying curve is dynamics
    processing, and invisible dynamics processing must not exist in studio
    mode; the VISIBLE AGC (with attack/release) owns that job.
    _block_energy_gain itself is retained above (and stays unit-tested) in
    case an explicit, user-facing Ride option is ever wanted.
    """
    out    = np.asarray(out, dtype=np.float64)
    if out.size == 0:
        return out.astype(np.float32)
    # The final isfinite patch here was the
    # last silent non-finite sink on the render path. Count and mute bad
    # samples BEFORE the gain math — a handful of NaNs would otherwise
    # poison the RMS and nuke the whole render to silence. The gain itself
    # is floored/clipped, so finite input yields finite output.
    # ola/coherent_ola output is provably finite; live inputs here are the
    # non-OLA algorithms (cqt/granular/resonator/nmf/hpss/partial…).
    finite = np.isfinite(out)
    if not finite.all():
        if warnings is not None:
            warnings.append(
                "%s: %d non-finite output sample(s) muted at the final "
                "level-match stage." % (alg_name or "Render",
                                        int((~finite).sum())))
        out = np.where(finite, out, 0.0)
    gain, trim_db, desired_db = _fixed_global_energy_gain(
        out, a, b, env, return_desired=True)
    # This trim can reach ±24 dB (a ±6 dB clip plus a
    # rescue branch worth up to ±18 more) and disclosed nothing. Level
    # management is legitimate and stays; being moved 12 dB without being
    # told is what was not. Corrections strictly INSIDE the ±6 dB window stay
    # silent: that is the normal operating range and a notice on every render
    # would be noise the user learns nothing from. (This used to cite
    # _substantive_warning_count, which was retired 2026-08-09 with the
    # star widget it scored; the reasoning it stood for is unchanged.)
    #
    # ⚠ `>=`, not `>` — `_clip_rescue_trim_db`
    # returns EXACTLY ±6.00 for every desired trim from 6 to 12 dB: the clip
    # binds at 6, and the rescue branch only adds once the residual passes 6
    # more. So `> 6.0` was unreachable across that whole six-decibel span and
    # a full 6 dB of correction — the maximum this stage can apply without
    # rescuing — was applied with no disclosure at all. Measured across
    # desired −30…+30 dB: the two forms disagree over (6, 12] dB, symmetric
    # on the negative side, and agree everywhere else.
    #
    # desired == 6.0 EXACTLY is the boundary and is not a real case: the
    # target and actual RMS are computed from arrays with a 1e-14 floor, so
    # the round trip lands just under and the clip does not bind. Do not
    # write a test that pins it — it pins floating-point rounding, not policy.
    if warnings is not None and abs(trim_db) >= _RESCUE_TRIM_DB:
        warnings.append(_trim_disclosure(alg_name, trim_db, desired_db))
    out = out * gain
    return out.astype(np.float32)


def energy_match_n(out, sources, weights, *, warnings=None,
                   alg_name='') -> np.ndarray:
    """N-source generalisation of energy_match.

    energy_match's signature is two-source; the 4-way bilinear crossfade
    fallback blends up to three loaded corners and returned `_ola(...)`
    RAW — the unmatched fallback measured 2.87 dB quiet at a
    2-corner load, jumping +2.87 dB the moment the 4th corner loads and the
    algorithmic (per-pair energy-matched) path takes over. Target here is
    the weight-averaged source RMS — the same quantity weighted_rms
    computes for two sources — with `weights` the TIME-AVERAGED corner
    weights the caller's own frame loop produced (post missing-corner
    redistribution), so the target follows the XY position exactly like
    the 2-way target follows the envelope. Gain policy is shared with
    _fixed_global_energy_gain via _clip_rescue_trim_db — one trim
    implementation, not two.
    """
    out = np.asarray(out, dtype=np.float64)
    if out.size == 0:
        return out.astype(np.float32)
    finite = np.isfinite(out)
    if not finite.all():
        if warnings is not None:
            warnings.append(
                "%s: %d non-finite output sample(s) muted at the final "
                "level-match stage." % (alg_name or "Render",
                                        int((~finite).sum())))
        out = np.where(finite, out, 0.0)

    n = len(out)
    target = 0.0
    for src, w in zip(sources, weights):
        x = np.asarray(_pad_to(src, n), dtype=np.float64)
        target += float(w) * float(np.sqrt(np.mean(x ** 2) + 1e-14))
    actual = float(np.sqrt(np.mean(out ** 2) + 1e-14))
    if actual <= 1e-10 or target <= 1e-10:
        return out.astype(np.float32)

    trim_db, desired_db = _clip_rescue_trim_db(target, actual, return_desired=True)
    gain = float(10.0 ** (trim_db / 20.0))
    if warnings is not None and abs(trim_db) >= _RESCUE_TRIM_DB:
        warnings.append(_trim_disclosure(alg_name, trim_db, desired_db))
    out = out * gain
    return out.astype(np.float32)


def circ_lerp(ph_a, ph_b, alpha) -> np.ndarray:
    """Circular interpolation of phase arrays (avoids 2π wrapping artefacts)."""
    return np.arctan2(
        (1 - alpha) * np.sin(ph_a) + alpha * np.sin(ph_b),
        (1 - alpha) * np.cos(ph_a) + alpha * np.cos(ph_b),
    )


@dataclass(frozen=True)
class PairWarp:
    """Side-aware onset-align warp for one A→B pair.

    Exactly one side is non-None. `b` set = source B's read position is
    warped to follow A's onsets (A is the timing leader — the legacy
    behavior). `a` set = the reverse: A follows B's onsets (B leads).
    Algorithms unpack via split_warp() and hand each side's function to
    its own idx_f / frame_interp / arr_interp reads — leader select must
    NOT be implemented by swapping operands, which would break the
    asymmetric algorithms (vocoder carrier/modulator, granular corpus,
    resonator exciter/body).
    """
    a: object = None
    b: object = None

    def __post_init__(self):
        # Exactly one side may be set — a both-sides warp has no defined
        # leader and split_warp would silently warp both timelines.
        if self.a is not None and self.b is not None:
            raise ValueError("PairWarp: set exactly one of a/b, not both")


def split_warp(warp_fn):
    """(warp_a, warp_b) from any warp argument an algorithm may receive.

    A bare callable is the legacy shape and always means "warp the B
    side" — every legacy call site (and any external caller) keeps its
    exact meaning. None means no warp on either side.
    """
    if warp_fn is None:
        return None, None
    if isinstance(warp_fn, PairWarp):
        return warp_fn.a, warp_fn.b
    return None, warp_fn


def idx_f(i: int, nf: int, nfb: int, warp_fn=None) -> float:
    """
    Floating-point source-frame index for output frame i.

    Why this exists: stft_analyze produces nfb = (out_n - N)//hop + 1
    frames, but _build_env's nf = int(length*SR/hop). At any overlap
    >= 2, those two counts differ by roughly (overlap-1) frames even
    when source and output have the same duration. The previous
    integer mapping `i * nfb // nf` then duplicated some source frames
    and skipped others, producing a comb-filter artefact at hop
    interval — perceptually a swing-like timing drift on transient
    material (every ~nf/(nf-nfb) output frames). This returns the
    unrounded fractional position; callers use it for linear magnitude
    / circular phase interpolation.

    Module-level so the 4-way crossfade closure in engine/morph.py can
    use the same math without needing a MorphAlgorithm instance.
    """
    if warp_fn is not None:
        idx = warp_fn(i / max(nf - 1, 1)) * (nfb - 1)
    else:
        idx = i * (nfb - 1) / max(nf - 1, 1)
    return max(0.0, min(idx, nfb - 1))


def frame_interp(frames, i: int, nf: int, warp_fn=None):
    """
    Phase-coherent sub-frame interpolation. Returns (mag, ph) at the
    fractional source position from idx_f. Linear interpolation of
    magnitudes, circular interpolation of phases between adjacent
    analysis frames.

    Identity case (nfa == nf): returns frames[i] exactly.
    Asymmetric case (the common path at overlap >= 2): smooth
    fractional pull instead of stepwise duplicate-or-skip.
    """
    nfb = len(frames)
    idx_f_val = idx_f(i, nf, nfb, warp_fn)
    i0 = int(idx_f_val)
    i1 = min(i0 + 1, nfb - 1)
    frac = idx_f_val - i0
    if i0 == i1 or frac < 1e-9:
        return frames[i0]
    mag0, ph0 = frames[i0]
    mag1, ph1 = frames[i1]
    mag = (1.0 - frac) * mag0 + frac * mag1
    ph = circ_lerp(ph0, ph1, frac)
    return mag, ph


def arr_interp(arr, i: int, nf: int, warp_fn=None):
    """
    Linear interpolation of a per-frame numpy array (e.g. LPC envelopes,
    PCA latents, IF advances, per-frame envelope values) at the same
    fractional source position that frame_interp uses.

    For real-valued, non-circular data only — phases must use
    frame_interp's circular-lerp path.
    """
    nfb = len(arr)
    idx_f_val = idx_f(i, nf, nfb, warp_fn)
    i0 = int(idx_f_val)
    i1 = min(i0 + 1, nfb - 1)
    frac = idx_f_val - i0
    if i0 == i1 or frac < 1e-9:
        return arr[i0]
    return (1.0 - frac) * arr[i0] + frac * arr[i1]


# Sharpening exponent for the peak-bin phase blend below. Measured robust
# across p in [1, 32] (ripple flat at the source floor); 6 keeps the blend
# close to the old winner-take-all rule for genuinely dominant peaks while
# removing the knife-edge on near-equal ones.
PEAK_PHASE_SHARPNESS = 6.0


def _weighted_circ_phase(w_a, ph_a, w_b, ph_b) -> np.ndarray:
    """Circular phase blend with arbitrary non-negative weights."""
    return np.arctan2(w_a * np.sin(ph_a) + w_b * np.sin(ph_b),
                      w_a * np.cos(ph_a) + w_b * np.cos(ph_b))


def peak_locked_phase(mag_a, ph_a, mag_b, ph_b, alpha) -> np.ndarray:
    """
    Spectral-peak-locked phase: sharpened magnitude-weighted circular blend
    at every spectral peak, magnitude-weighted circular blend elsewhere.
    Reduces inter-bin phase incoherence on pitched content without full IF
    tracking overhead.

    2026-08-18 rework, both halves measured:

    * The peak rule was a HARD pick — `(1-a)mag_a >= a*mag_b` chose one
      source's phase outright. On similar sources the comparison sits on a
      knife edge and FLIPS frame to frame (measured: 73 flips in 170 frames,
      1.571 rad each, on a pair whose peak magnitudes differ by 0.001%),
      re-randomising the partial every hop — 13% amplitude ripple on a pair
      differing only by a constant phase offset. The sharpened soft blend
      (weights ((1-a)·mag_a)^p vs (a·mag_b)^p, p above) measured 0.1338 ->
      0.0005 ripple — the source's own floor — and is neutral where the hard
      rule was unambiguous.

    * The non-peak branch was `circ_lerp(ph_a, ph_b, alpha)` — weighted by
      alpha ALONE. A bin where A holds a strong partial and B holds noise
      still got B's meaningless phase at weight alpha: the exact defect
      stft._blend_if fixed for IF blending in July, never applied here.
      Magnitude-weighting measured 4-5x less partial AM and +3-4 dB
      harmonic-to-noise on a harmonic-vs-broadband pair.

    Endpoints stay exact IN AUDIO: at alpha=0 every bin with nonzero
    (1-a)·mag_a returns ph_a identically, and bins where the weight is zero
    also have zero blended magnitude, so their phase never reaches the
    output. NOT byte-identical to the pre-2026-08-18 rule mid-morph — owner
    accepted the byte break.
    """
    wa  = (1.0 - alpha) * mag_a
    wb  = alpha * mag_b
    mag = wa + wb
    is_peak = np.zeros(len(mag), bool)

    # Base local maxima
    peaks = (mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:])

    # Filter out noise: Peak must be at least -60dB relative to max bin
    threshold = np.max(mag) * 0.001
    valid_peaks = peaks & (mag[1:-1] > threshold)

    is_peak[1:-1] = valid_peaks

    ph = _weighted_circ_phase(wa, ph_a, wb, ph_b)
    if is_peak.any():
        # Normalise by the per-bin max before sharpening so the exponent
        # cannot overflow and the blend is scale-invariant.
        m  = np.maximum(np.maximum(wa[is_peak], wb[is_peak]), 1e-300)
        pa = (wa[is_peak] / m) ** PEAK_PHASE_SHARPNESS
        pb = (wb[is_peak] / m) ** PEAK_PHASE_SHARPNESS
        ph[is_peak] = _weighted_circ_phase(pa, ph_a[is_peak],
                                           pb, ph_b[is_peak])
    return ph


def corner_weights_xy(x, y) -> dict:
    """Bilinear 4-corner weights for pad position (x, y).

    Corners: a=(0,0) b=(1,0) c=(0,1) d=(1,1) — the same convention
    `_leader_passes` and stft.morph4 already use. Factored out so the true
    4-way engines cannot drift from each other's corner mapping.
    """
    x = float(x); y = float(y)
    return {'a': (1.0 - x) * (1.0 - y), 'b': x * (1.0 - y),
            'c': (1.0 - x) * y,         'd': x * y}


def corner_weight_track(env_x, env_y, keys=('a', 'b', 'c', 'd')):
    """Per-frame corner weights as an (nf, K) array plus the time-average.

    Computed BEFORE synthesis, deliberately. `ola` distributes frames across
    the shared thread pool, so accumulating `w_sum[k] += w[k]` inside a frame
    closure would be both a data race and a source of run-to-run
    nondeterminism in the energy_match_n target. stft.morph4 can accumulate
    inline only because its OLA loop is sequential.
    """
    nf = len(env_x)
    W = np.empty((nf, len(keys)), dtype=float)
    for i in range(nf):
        w = corner_weights_xy(env_x[i], env_y[i])
        for j, k in enumerate(keys):
            W[i, j] = w[k]
    return W, W.mean(axis=0) if nf else np.zeros(len(keys))


def peak_locked_phase_n(mags, phs, weights) -> np.ndarray:
    """N-source generalisation of `peak_locked_phase` (true 4-way, 2026-08-03;
    reworked with it 2026-08-18 — same two measured defects, same fix).

    Reduces EXACTLY to the two-source function with weights (1-alpha, alpha):
    the blended magnitude is the same weighted sum, the non-peak phase is the
    same morph-weighted-magnitude circular blend, and the peak phase is the
    same per-bin-max-normalised sharpened blend. That equivalence is asserted
    by tests/test_true_4way.py; it is the reason the two-source call sites
    are left untouched.
    """
    W = np.asarray(weights, dtype=float)
    M = np.asarray(mags, dtype=float)          # (K, nbins)
    P = np.asarray(phs, dtype=float)           # (K, nbins)
    wm = W[:, None] * M                        # morph-weighted magnitudes

    # Non-peak: magnitude-weighted circular blend (2026-08-18 — was weighted
    # by the morph weights alone, handing a silent corner's noise phase the
    # same say as a sounding partial's; see peak_locked_phase).
    ph = np.arctan2((wm * np.sin(P)).sum(axis=0),
                    (wm * np.cos(P)).sum(axis=0))

    mag = wm.sum(axis=0)
    nb = len(mag)
    is_peak = np.zeros(nb, bool)
    if nb > 2:
        peaks = (mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:])
        threshold = float(np.max(mag)) * 0.001
        is_peak[1:-1] = peaks & (mag[1:-1] > threshold)
    if is_peak.any():
        cols = np.where(is_peak)[0]
        w  = wm[:, cols]
        m  = np.maximum(w.max(axis=0), 1e-300)
        sw = (w / m) ** PEAK_PHASE_SHARPNESS
        ph[cols] = np.arctan2((sw * np.sin(P[:, cols])).sum(axis=0),
                              (sw * np.cos(P[:, cols])).sum(axis=0))
    return ph


def lpc_envelope(mag, order: int, N: int) -> np.ndarray:
    """LPC all-pole spectral envelope from magnitude spectrum (autocorrelation method).

    `order` is clamped to a safe range
    [1, max(1, N // 4)] at the entry point. Previously an unbounded order:
      * `order >= N` made the autocorrelation slice `pad[...][:order + 1]`
        silently truncate to length N, then the Levinson recursion would
        attempt `r[i + 1]` for i up to (order - 1) = (N - 1), raising
        IndexError when i reaches len(r) - 1 = N - 1 (off-by-one on the
        boundary, but in practice the failure happened deeper because
        the polynomial coefficients diverge).
      * order > N / 2 makes the autocorrelation lag estimate
        underdetermined and the resulting filter unstable.
      * order <= 0 short-circuits to a zero-coefficient filter via the
        `r[0] < 1e-14` guard in _levinson, returning a flat envelope.
    The N // 4 ceiling is conservative (common LPC literature uses
    N // 2 - 1 as the hard limit, but N // 4 leaves headroom for the
    Levinson stability guard and matches
    the practical safe range). Reflection-coefficient clamping inside
    _levinson catches numerical edge cases for the clamped order
    range. Default fmt_order=32 with typical N=2048 is well within
    bounds (N // 4 = 512). Silent clamp; the warning surfaces at the
    call site if needed (engine/algorithms/formant.py)."""
    coeffs = lpc_coeffs(mag, order, N)
    freqs  = np.arange(N // 2 + 1) / N
    A      = 1.0 + sum(c * np.exp(-2j * np.pi * k * freqs)
                       for k, c in enumerate(coeffs, 1))
    return 1.0 / np.maximum(np.abs(A), 1e-6)


def lpc_coeffs(mag, order: int, N: int) -> np.ndarray:
    """LPC coefficients [a1..ap] for A(z) = 1 + SUM a_k z^-k, from a
    magnitude spectrum. Split out of lpc_envelope (2026-08-19) for the
    FORMANT LSF-interpolation lane, which needs the COEFFICIENTS rather
    than the evaluated envelope — one implementation of the
    autocorrelation + Levinson path, per this repo's duplicated-math rule.

    The guards here
    were ABSOLUTE (`r[0] = max(r[0], 1e-10)` against a raw autocorrelation
    whose scale is the frame's energy), which made the fitted envelope
    GAIN-DEPENDENT for quiet frames — the same material at a different
    input level got a different formant fit. `r` is now normalised by
    `r[0]` before the recursion, so every guard is relative and the fit is
    scale-invariant; the envelope's own scale never mattered downstream
    (formant.py divides and re-multiplies by it, and Levinson is
    scale-invariant in exact arithmetic)."""
    order = max(1, min(int(order), max(1, N // 4)))
    power = mag ** 2
    nbins = len(power)
    pad   = np.zeros(N)
    pad[:nbins]         = power
    pad[-(nbins - 1):]  = power[-1:0:-1]
    r      = np.real(np.fft.ifft(pad))[:order + 1]
    if r[0] > 1e-300:
        r = r / r[0]
    r[0]   = max(r[0], 1e-10)
    coeffs, _ = _levinson(r, order)
    return coeffs


def _levinson(r, order):
    """Levinson-Durbin recursion for LPC coefficient estimation."""
    if abs(r[0]) < 1e-14:
        return np.zeros(order), 1.0
    a = np.zeros(order); e = float(r[0])
    for i in range(order):
        lam = -np.dot(a[:i], r[1:i + 1][::-1]) - r[i + 1]
        k   = np.clip(lam / e, -0.9999, 0.9999) if abs(e) > 1e-14 else 0.0
        a_n = a.copy(); a_n[i] = k
        if i > 0:
            a_n[:i] += k * a[:i][::-1]
        a = a_n; e *= (1.0 - k * k)
    return a, e


def trim_pad(arr, n: int) -> np.ndarray:
    """Trim or zero-pad a 1-D array to length n."""
    arr = np.asarray(arr).ravel()
    if len(arr) >= n:
        return arr[:n]
    return np.pad(arr, (0, n - len(arr)))


def _dtw_align_onsets(ta_pts: np.ndarray, tb_pts: np.ndarray):
    """DTW (dynamic time warping) alignment of two sorted onset
    time sequences.

    Returns a list of (i, j) pairs forming a monotonic warp path
    from ta_pts to tb_pts. The path minimizes the total |ta-tb|
    distance subject to monotonicity in both axes, guaranteeing
    that consecutive A onsets never map to a B onset earlier than
    the previous A's match.

    Replaces the previous greedy `argmin(|tb - t_a|)` matcher,
    which could pick the same b for multiple consecutive a's on
    dense passages and required post-hoc monotonicity-by-max
    correction that compressed downstream timeline into a
    near-degenerate segment.
    """
    n, m = len(ta_pts), len(tb_pts)
    if n == 0 or m == 0:
        return []
    # Local cost = absolute time-position distance in [0, 1] space.
    D = np.abs(ta_pts[:, None] - tb_pts[None, :])
    # Accumulated cost matrix with virtual (0,0) base.
    C = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    C[0, 0] = 0.0
    # Predecessor pointer: 0=diagonal, 1=up (i-1), 2=left (j-1)
    P = np.zeros((n, m), dtype=np.int8)
    for i in range(n):
        for j in range(m):
            opts = (C[i, j], C[i, j + 1], C[i + 1, j])
            best = int(np.argmin(opts))
            P[i, j] = best
            C[i + 1, j + 1] = D[i, j] + opts[best]
    # Backtrace from (n-1, m-1) to origin.
    path = []
    i, j = n - 1, m - 1
    while i >= 0 and j >= 0:
        path.append((i, j))
        step = P[i, j]
        if step == 0:
            i -= 1; j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return path


def build_onset_warp(a, b, sr: int, hop: int, out_n: int = None):
    """
    Build a normalized-time warp function  warp(t_a) → t_b  [0, 1]
    that aligns B's onset events to A's via DTW (previously
    this used greedy nearest-onset matching that could produce
    non-monotonic warps on dense onsets).

    Anchors are
    normalized by the RENDER window (out_n), not by each source's own
    length. idx_f consumes warp output on the render frame grid, and
    since grid-matching sources play 1:1 — so an onset at
    sample s sits at render fraction s/out_n. The old per-source
    normalization re-introduced the proportional time-stretch through
    this side door whenever a source was shorter/longer than the
    render (a 4 s loop's onset at 3 s was anchored at 75% of a 10 s
    render — inside its own zero-padded silence). Onsets beyond the
    render window are dropped. Callers that pass no out_n keep the
    legacy per-source normalization (only correct when len == out_n).

    Returns None when insufficient onsets are detected so callers can fall
    back to the original linear frame mapping.
    """
    try:
        from engine.transients import detect_onsets
        onsets_a = detect_onsets(a, sr)
        onsets_b = detect_onsets(b, sr)
    except Exception:
        return None

    if out_n is not None and out_n > 0:
        norm_a = norm_b = float(out_n)
        onsets_a = np.asarray(onsets_a)[np.asarray(onsets_a) < out_n]
        onsets_b = np.asarray(onsets_b)[np.asarray(onsets_b) < out_n]
    else:
        norm_a = float(max(len(a), 1))
        norm_b = float(max(len(b), 1))

    if len(onsets_a) == 0 or len(onsets_b) == 0:
        return None

    ta_pts = np.sort(np.asarray(onsets_a) / norm_a)
    tb_pts = np.sort(np.asarray(onsets_b) / norm_b)

    # DTW alignment — produces monotonic (i, j) pairs.
    path = _dtw_align_onsets(ta_pts, tb_pts)
    if not path:
        return None

    # For each unique ta index, keep the pairing with minimum local
    # cost. The DTW path may visit one A onset multiple times (when
    # several B onsets fall between two A onsets — vertical run);
    # picking the closest-in-time pairing gives the most musically
    # meaningful anchor for the warp curve.
    best_for_i = {}
    for (i, j) in path:
        cost = abs(ta_pts[i] - tb_pts[j])
        if i not in best_for_i or cost < best_for_i[i][1]:
            best_for_i[i] = (j, cost)

    # ── Anchor acceptance ────────────
    # The old code accepted EVERY DTW pair, then a 1e-6 monotonicity
    # ratchet turned over-subscribed B anchors into near-zero-slope
    # staircases — measured on real pairs: 50-99% of the render with the
    # follower's read head below 0.25x speed (frozen), max displacement
    # up to 6 s. Two filters, both required before an anchor is kept:
    #   * COST: a pair further apart than MAX_DEV seconds is not the same
    #     musical event — matching it warps the whole neighbourhood.
    #   * SLOPE: the segment from the last kept anchor, and the remaining
    #     segment to (1,1), must both stay inside SLOPE_RANGE, so the
    #     follower's read speed is bounded everywhere by construction.
    # Fewer than MIN_ANCHORS survivors → None (linear mapping), because a
    # warp built on one or two coincidences is worse than no warp.
    MAX_DEV_S   = 0.35
    SLOPE_RANGE = (0.5, 2.0)
    MIN_ANCHORS = 3
    max_dev = MAX_DEV_S * sr / norm_a
    slope_lo, slope_hi = SLOPE_RANGE

    ata = [0.0]
    atb = [0.0]
    for i in sorted(best_for_i.keys()):
        j, cost = best_for_i[i]
        if cost > max_dev:
            continue
        ta, tb = float(ta_pts[i]), float(tb_pts[j])
        da, db = ta - ata[-1], tb - atb[-1]
        if da <= 0.0 or db <= 0.0:
            continue
        if not (slope_lo <= db / da <= slope_hi):
            continue
        ra, rb = 1.0 - ta, 1.0 - tb
        if ra <= 0.0 or rb <= 0.0:
            continue
        if not (slope_lo <= rb / ra <= slope_hi):
            continue
        ata.append(ta)
        atb.append(tb)
    if len(ata) - 1 < MIN_ANCHORS:
        return None
    ata.append(1.0)
    atb.append(1.0)

    ata = np.array(ata)
    atb = np.array(atb)

    def warp_fn(t: float) -> float:
        return float(np.interp(t, ata, atb))
    return warp_fn


def coherent_ola(frame_fn, nf: int, N: int, hop: int, win, out_n: int,
                 *, cancel=None, warnings=None, alg_name: str = '',
                 pre_frames: int = 0) -> np.ndarray:
    """
    Sequential phase-vocoder synthesis from per-frame (magnitude, phase-target).

        m_acc, target = frame_fn(j)

    ⚠ TRUTH-TELLING: this loop is an
    ALGEBRAIC IDENTITY with per-frame reconstruction of the same target. The
    update `phi += omega + wrap(target - prev_tgt - omega)` telescopes —
    every step adds exactly `target_j - target_{j-1}` plus a multiple of 2π,
    and the seed is `target_0`, so `phi ≡ target_j (mod 2π)` at every frame
    (this holds through the zeroed-bad-frame path too, because prev_tgt
    tracks the zeroed target). Since only exp(i·phi) is consumed, the output
    equals irfft(m_acc·exp(i·target)) frame by frame: identical to running
    the same frames through the parallel ola(), up to float roundoff on the
    growing accumulator (measured 4e-8 normalised diff RMS on real renders).
    It does NOT restore frame-to-frame phase continuity — a real coherent
    path would have to accumulate its own IF trajectory and deviate from the
    per-frame target, which is a design decision with audible consequences,
    not a synthesis-loop swap. Both former production callers (Transport
    'fusion', the MIX blend_phase='coherent' path) were removed 2026-07-30
    after being measured bit-equivalent to their parallel counterparts.
    Retained because its truthful-failure mechanics stay unit-tested
    and it is the natural scaffold if a real coherent path is ever built.
    Sequential (running phase state) so it cannot use the parallel ola();
    mirrors ola()'s head normalisation — including the `pre_frames` head
    pre-roll (2026-09-07, see HeadRoll and ola) — cancel polling, and
    progress hook. The phase seed still lands on the FIRST SYNTHESISED
    frame with no fake hops; the pre-roll frames are real frames, so this
    is the honest absolute timeline, not the 2026-08-18 seed offset.

    Failure handling: frame exceptions raise FrameRenderError;
    non-finite bins are zeroed in place (a sequential phase accumulator
    can't retro-interpolate a frame once phase has advanced past it) but
    the affected frames are COUNTED — warned via `warnings` under
    BAD_FRAME_LIMIT, NonFiniteRenderError beyond it. Same truthfulness
    contract as ola(), different repair mechanics.
    """
    win_sq     = win ** 2
    norm_floor = np.sum(win_sq) / max(hop, 1) * NORM_FLOOR_FACTOR
    total      = nf     # includes the caller's head pre-roll (see HeadRoll)
    nbins      = N // 2 + 1

    omega = 2.0 * np.pi * np.arange(nbins) * hop / N

    buf  = np.zeros(total * hop + N, dtype=np.float64)
    norm = np.zeros_like(buf)

    bad_real = []   # real-frame indices with non-finite content
    phi      = None
    prev_tgt = None
    # Progress-hook parity with ola(): set_progress is duck-typed (a bare
    # threading.Event has none, _RenderToken does). Emit every 8th frame so a
    # long sequential Transport-fusion render doesn't look stalled.
    _setp = getattr(cancel, 'set_progress', None) if cancel is not None else None

    for idx in range(total):
        if cancel is not None and cancel.is_set():
            raise RenderAborted()
        j = idx

        try:
            m_acc, target = frame_fn(j)
        except RenderAborted:
            raise               # user cancel is not an algorithm failure
        except Exception as e:
            traceback.print_exc()
            raise FrameRenderError(alg_name, j, e) from e

        # Zero non-finite bins in place (sequential phase state
        # can't retro-interpolate) but COUNT the frame as damaged; the
        # truthfulness accounting happens after the loop. A None component
        # counts as a fully non-finite frame (np.isfinite(None) would
        # TypeError outside the frame_fn wrapper).
        if m_acc is None or target is None:
            bad_real.append(j)
            m_acc  = np.zeros(nbins, dtype=np.float64)
            target = np.zeros(nbins, dtype=np.float64)
        elif not np.isfinite(m_acc).all() or not np.isfinite(target).all():
            bad_real.append(j)
            m_acc  = np.where(np.isfinite(m_acc), m_acc, 0.0)
            target = np.where(np.isfinite(target), target, 0.0)

        if phi is None:
            # Seed at the first REAL frame from its measured phase target.
            # The pre-fix loop seeded during the pre-roll and advanced omega
            # per pre-roll frame, leaving every synthesized frame carrying a
            # pre*omega (= pi*k) offset — a measured N/2-sample DELAY of all
            # content: attacks landed ~46 ms late, the final N/2 samples of
            # every fusion render were truncated, and the coherent spectral
            # sub-mix sat N/2 late against audio-domain algorithms in the
            # same mix. target(0) places frame content on the honest
            # absolute timeline (burst-placement test locks this).
            phi = target.copy()
        else:
            dev = target - prev_tgt - omega
            dev = np.mod(dev + np.pi, 2.0 * np.pi) - np.pi
            phi = phi + omega + dev

        prev_tgt = target

        frame = irfft(m_acc * np.exp(1j * phi), n=N)[:N] * win
        if not np.isfinite(frame).all():
            if j not in bad_real[-1:]:
                bad_real.append(j)
            frame = np.zeros(N, dtype=np.float64)
        s = idx * hop
        e = min(s + N, len(buf))
        buf[s:e]  += frame[:e - s].astype(np.float64)
        norm[s:e] += win_sq[:e - s]
        if _setp is not None and (idx & 7 == 0 or idx == total - 1):
            _setp(idx / max(total, 1))

    # Truthfulness accounting for the zeroed non-finite content.
    if bad_real:
        if len(bad_real) > max(1, int(BAD_FRAME_LIMIT * nf)):
            raise NonFiniteRenderError(alg_name, len(bad_real), nf)
        _warn_repaired(warnings, alg_name, bad_real,
                       action="had their non-finite bins muted (coherent "
                              "phase path cannot interpolate frames)")

    norm = np.where(norm > norm_floor, norm, norm_floor)
    off = max(0, int(pre_frames)) * hop      # head pre-roll (HeadRoll)
    out = (buf / norm)[off:off + out_n]
    if len(out) < out_n:
        out = np.pad(out, (0, out_n - len(out)))
    return out
