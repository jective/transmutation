# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Formant (LPC Spectral Envelope) Morph Algorithm  v0.7

Computes an LPC all-pole spectral envelope for each source frame.
The envelope captures vocal-tract / instrument-body resonances (formants).
Fine structure (harmonics, pitch) is normalised out, interpolated separately,
then re-multiplied by the interpolated envelope.

ORDER controls spectral resolution: 8=coarse, 40=balanced (default —
matches the shipped UI value), 64=fine.
LPC via Levinson-Durbin is always numerically stable.
"""
import time
from math import gcd

import numpy as np
from numpy.fft import irfft
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import get_window, resample_poly

from engine.downmix import downmix_mono

from .base import (MorphAlgorithm, AlgConfig, ola, stft_analyze,
                   energy_match, energy_match_n, peak_locked_phase,
                   peak_locked_phase_n, corner_weight_track,
                   lpc_coeffs, idx_f, _POOL, split_warp,
                   param_track)
from engine.config import MAX_WORKERS, SR_TARGET


# ── LSF (line spectral frequency) machinery ──
#
# The frame math used to BLEND the two evaluated envelopes:
# (1-a)*env_a + a*env_b. A blend of two magnitude envelopes DISSOLVES
# formants — at alpha 0.5 both sources' resonances coexist at half level
# (four humps from two two-formant sources) and a formant never occupies any
# intermediate frequency. Interpolating in the LSF domain instead makes each
# resonance GLIDE: LSFs are the unit-circle root angles of the sum/difference
# polynomials P/Q of the LPC filter, elementwise-interpolable between any two
# stable filters (sorted vectors stay sorted under convex combination, so the
# interpolated filter is stable by the interleaving theorem), and a pair of
# close LSF lines IS a formant — moving the pair moves the resonance.

# No minimum-gap "sanitising" of line vectors, deliberately: a convex
# combination of sorted vectors is sorted, exact line coincidence only makes
# |A| small (guarded at 1e-6 in _env_from_lsf, and the frame's spike
# ceiling bounds the output bins regardless), and nudging lines apart would
# break the endpoint-exactness argument in get_frame_fn — at alpha 0 the
# interpolated vector must BE the analysis vector, untouched.


def _cheb_series(poly):
    """Palindromic coefficients c[0..2m] -> d[0..m] such that
    P(e^{-jw}) = e^{-jmw} * (d0 + SUM_{k>=1} d_k cos(kw)). Real on the unit
    circle up to the phase factor, so root-finding becomes a 1-D real
    sign-change search — the Kabal/Ramachandran codec method. np.roots on
    the raw polynomial was tried first and is ill-conditioned in coefficient
    space: reconstruction error grew past 1e-2 by order ~24 and past 0.1 by
    order ~48 on random stable filters (measured 2026-08-19)."""
    c = np.asarray(poly, dtype=float)
    m = (len(c) - 1) // 2
    d = np.empty(m + 1)
    d[0] = c[m]
    d[1:] = 2.0 * c[m - 1::-1]
    return d


# Grid cosine bases for _cos_zeros, cached per (grid_n, m) — the matrix
# cos(outer(w, 0..m)) depends only on the grid and the series length, never
# on the polynomial, yet it was rebuilt per frame per source and dominated
# the analysis (~2.2 ms/frame in _lpc_to_lsf, a 5-7x
# FORMANT render-cost multiplier nobody had priced). Entries are one per
# distinct order in use (typically one); the 32768 escalation level is only
# cached if some frame actually needs it. Benign under _POOL's threads —
# a race recomputes the same value.
_COS_BASIS = {}


def _cos_basis(grid_n, m):
    key = (grid_n, m)
    got = _COS_BASIS.get(key)
    if got is None:
        w = np.linspace(0.0, np.pi, grid_n + 1)
        got = (w, np.cos(np.outer(w, np.arange(m + 1))))
        _COS_BASIS[key] = got
    return got


def _cos_scan(d, n_expected):
    """Dense-grid sign scan for f(w) = d0 + SUM d_k cos(kw) on (0, pi),
    refined x4 twice if lines sit closer than the grid. Returns the
    (lo, hi, f_lo) brackets, or None if the expected count never appears."""
    m = len(d) - 1
    for grid_n in (2048, 8192, 32768):
        w, C = _cos_basis(grid_n, m)
        f = C @ d
        s = np.sign(f)
        idx = np.where(s[:-1] * s[1:] < 0)[0]
        if len(idx) == n_expected:
            return w[idx], w[idx + 1], f[idx]
    return None


def _bisect_pair(bp, dp, bq, dq):
    """Refine P's and Q's brackets in ONE joint vectorised bisection.

    50 separate rounds per polynomial were pure numpy-dispatch overhead on
    ~20-element arrays (profiled 2026-08-19: the loop, not the flops, was
    the analysis hotspot after the polydiv fix). Both root sets share each
    iteration's dispatch; 30 rounds take the initial pi/2048 bracket to
    ~1.4e-12 rad, far below what the 0.25 dB envelope acceptance or the
    1e-6 roundtrip pin can see. Returns (wp, wq)."""
    n_roots_p = len(bp[0])
    lo = np.concatenate((bp[0], bq[0]))
    hi = np.concatenate((bp[1], bq[1]))
    flo = np.concatenate((bp[2], bq[2]))
    mmax = max(len(dp), len(dq))
    D = np.zeros((len(lo), mmax))
    D[:n_roots_p, :len(dp)] = dp
    D[n_roots_p:, :len(dq)] = dq
    ks = np.arange(mmax)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        fm = (np.cos(mid[:, None] * ks) * D).sum(axis=1)
        keep_lo = np.sign(fm) == np.sign(flo)
        lo = np.where(keep_lo, mid, lo)
        flo = np.where(keep_lo, fm, flo)
        hi = np.where(keep_lo, hi, mid)
    root = 0.5 * (lo + hi)
    return root[:n_roots_p], root[n_roots_p:]


def _div_1_plus_z(c):
    """Synthetic division by (1 + z^-1), remainder dropped (exact by
    construction here: P always has the z=-1 root being removed).
    q[k] = c[k] - q[k-1], i.e. an alternating-sign cumsum. np.polydiv did
    this same recurrence through a general routine with an `allclose` per
    step — profiled 2026-08-19 at 65% of the whole conversion."""
    L = len(c) - 1
    s = np.ones(L)
    s[1::2] = -1.0
    return s * np.cumsum(s * c[:L])


def _div_1_minus_z(c):
    """Synthetic division by (1 - z^-1): q[k] = c[k] + q[k-1]."""
    return np.cumsum(c[:len(c) - 1])


def _div_1_minus_z2(c):
    """Synthetic division by (1 - z^-2): q[k] = c[k] + q[k-2] — two
    interleaved cumsums."""
    L = len(c) - 2
    q = np.empty(L)
    q[0::2] = np.cumsum(c[0:L:2])
    q[1::2] = np.cumsum(c[1:L:2])
    return q


def _lpc_to_lsf(a):
    """LSFs of A(z) = 1 + SUM a_k z^-k, or None when the line count does
    not come back exact. The caller falls back to the envelope-domain blend
    for that frame — an honest fallback, not a silent wrong answer."""
    a = np.asarray(a, dtype=float)
    p = len(a)
    A = np.concatenate(([1.0], a))
    ext = np.concatenate((A, [0.0]))
    rev = np.concatenate(([0.0], A[::-1]))
    P = ext + rev
    Q = ext - rev
    # Deflate the trivial roots analytically (z=-1 from P / z=+1 from Q at
    # even order; z=±1 both from Q at odd order) rather than filtering roots
    # near ±1 numerically — genuine lines can sit close to 0 or pi.
    if p % 2 == 0:
        P = _div_1_plus_z(P)
        Q = _div_1_minus_z(Q)
        n_p = n_q = p // 2
    else:
        Q = _div_1_minus_z2(Q)
        n_p = (p + 1) // 2
        n_q = (p - 1) // 2
    dp = _cheb_series(P)
    dq = _cheb_series(Q)
    bp = _cos_scan(dp, n_p)
    if bp is None:
        return None
    if n_q:
        bq = _cos_scan(dq, n_q)
        if bq is None:
            return None
        wp, wq = _bisect_pair(bp, dp, bq, dq)
    else:
        e = np.empty(0)
        wp, wq = _bisect_pair(bp, dp, (e, e, e), dq)
    lsf = np.empty(p)
    # Interleaving theorem: sorted, the lines alternate P,Q,P,Q… starting
    # with P's lowest. Positional assignment (even indices P, odd Q) is what
    # makes elementwise interpolation between two frames' vectors meaningful.
    lsf[0::2] = wp
    lsf[1::2] = wq
    if np.any(np.diff(lsf) < 0.0):
        return None
    return lsf


def _lsf_to_lpc(lsf):
    """Inverse of _lpc_to_lsf: rebuild [a1..ap] from the line angles."""
    lsf = np.asarray(lsf, dtype=float)
    p = len(lsf)

    def _poly(angs):
        out = np.array([1.0])
        for w in angs:
            out = np.convolve(out, [1.0, -2.0 * np.cos(w), 1.0])
        return out

    P = _poly(lsf[0::2])
    Q = _poly(lsf[1::2])
    if p % 2 == 0:
        P = np.convolve(P, [1.0, 1.0])
        Q = np.convolve(Q, [1.0, -1.0])
    else:
        Q = np.convolve(Q, [1.0, 0.0, -1.0])
    return (0.5 * (P + Q))[1:p + 1]


def _env_from_lsf(lsf, N):
    """Evaluate 1/|A| on the render's bin grid from a line vector. The rfft
    of [1, a1..ap] zero-padded to N is exactly lpc_envelope's evaluation
    sum, so an un-interpolated vector reproduces the direct envelope."""
    a = _lsf_to_lpc(lsf)
    A = np.fft.rfft(np.concatenate(([1.0], a)), N)
    return 1.0 / np.maximum(np.abs(A), 1e-6)


def _lsf_frame(mag, order, N, accept_db):
    """ONE frame's LPC -> LSF conversion plus the envelope-level acceptance
    gate. Returns (lsf_or_None, envelope).

    Split out of `FormantMorph._lsf_analysis` 2026-09-07 so the render and
    the pre-render coverage preview (`lsf_coverage`) share ONE conversion
    and ONE gate — a preview that disagreed with the render would be worse
    than no preview. Enforced by
    `tests/test_formant_coverage_2026_09_07.py::SingleImplementation`,
    which patches this symbol and asserts BOTH paths change.
    """
    a = lpc_coeffs(mag, order, N)
    A = np.fft.rfft(np.concatenate(([1.0], a)), N)
    env_direct = 1.0 / np.maximum(np.abs(A), 1e-6)
    lsf = _lpc_to_lsf(a)
    if lsf is None:
        return None, env_direct
    env_rt = _env_from_lsf(lsf, N)
    dev = float(np.max(np.abs(20.0 * np.log10(env_rt / env_direct))))
    if not np.isfinite(dev) or dev > accept_db:
        return None, env_direct
    return lsf, env_rt


# ── Demonstrated-safe ORDER range ─────────────
#
# NOT a universal claim about LPC order — a MEASURED range, over the material
# and the two analysis grids named in LSF_COVERAGE_MEASURED below, using the
# engine's own conversion and its own 0.25 dB envelope gate. `lsf_coverage`
# reports the number for the user's ACTUAL source; this constant is only the
# range that held on everything that was measured.
#
# Coverage (fraction of frames whose conversion verified) is exactly 1.000 on
# all six measured configurations for every order from 4 through 32, so the
# upper bound is 32 — where the LAST configuration is still whole, not where
# the first one starts to fall. The shipped default 40 is NOT inside it: it is
# 1.000 on both real recordings at both FFT sizes but 0.818 on a pure 440 Hz
# sine at FFT 2048 (still above the engine's own 0.75 fallback threshold, so
# 40 remains a defensible default — it is simply not demonstrated-clean).
LSF_SAFE_ORDER_RANGE = (4, 32)

# The measured table behind LSF_SAFE_ORDER_RANGE, as
# {(source, fft_size, hop): {order: accepted_fraction}}, so the number quoted
# in prose and the number quoted in the UI cannot drift away from the number
# that was actually measured. Sources: a 10 s 0.2-amplitude 440 Hz sine (the
# intrinsically ill-conditioned pole-cluster case), and the first 10 s, mono,
# 44.1 kHz of `samples/balloon.wav` (broadband transient) and
# `samples/didge-sweep.wav` (sustained harmonic sweep).
# Measured range: ORDER 4..128, FFT 2048 and
# 4096, hop 512, over the full 861-frame grid (no subsampling).
#
# Nothing here is a claim about orders, FFT sizes, hops or material outside
# that range, and coverage is NOT a claim about perceptual glide quality —
# it only says the frame reached the LSF path at all.
LSF_COVERAGE_MEASURED = {
    ('tone440', 2048, 512): {4: 1.0, 8: 1.0, 16: 1.0, 24: 1.0, 32: 1.0,
                             40: 0.81765, 48: 0.00813, 56: 0.0, 64: 0.0,
                             96: 0.0, 128: 0.0},
    ('tone440', 4096, 512): {4: 1.0, 8: 1.0, 16: 1.0, 24: 1.0, 32: 1.0,
                             40: 0.99884, 48: 0.43786, 56: 0.0, 64: 0.0,
                             96: 0.0, 128: 0.0},
    ('balloon', 2048, 512): {4: 1.0, 8: 1.0, 16: 1.0, 24: 1.0, 32: 1.0,
                             40: 1.0, 48: 0.93496, 56: 0.00581, 64: 0.0,
                             96: 0.0, 128: 0.0},
    ('balloon', 4096, 512): {4: 1.0, 8: 1.0, 16: 1.0, 24: 1.0, 32: 1.0,
                             40: 1.0, 48: 0.96283, 56: 0.00348, 64: 0.0,
                             96: 0.0, 128: 0.0},
    ('didge-sweep', 2048, 512): {4: 1.0, 8: 1.0, 16: 1.0, 24: 1.0, 32: 1.0,
                                 40: 1.0, 48: 0.06969, 56: 0.0, 64: 0.0,
                                 96: 0.0, 128: 0.0},
    ('didge-sweep', 4096, 512): {4: 1.0, 8: 1.0, 16: 1.0, 24: 1.0, 32: 1.0,
                                 40: 1.0, 48: 0.08362, 56: 0.0, 64: 0.0,
                                 96: 0.0, 128: 0.0},
}

# ── Which half of the conversion is the limiter (measured 2026-09-07) ──────
#
# _LSF_ACCEPT_DB is a sampled-bin acceptance filter, not a
# guarantee, which invites the question of whether the GATE is throwing away
# frames that would have been fine. Measured on all six configurations above,
# at orders 40/48/56/64/96/128, over 173 sampled frames each:
#
#   * `_lpc_to_lsf` NEVER failed to find the lines — zero count-failures at
#     every order up to 128, with the found angles satisfying P and Q to
#     ~1e-10. The FORWARD direction is not the problem.
#   * Every single rejection is the dB gate, and what it is rejecting is the
#     INVERSE, `_lsf_to_lpc`. Its round-trip coefficient error on one 440 Hz
#     frame at FFT 4096: 1.2e-11 (order 24), 8.2e-08 (40), 2.7e-05 (48),
#     9.0e-04 (56), 0.199 (64), 8.0e+06 (96), 1.2e+15 (128) — against
#     coefficients whose own magnitude is ~1.9. `_lsf_to_lpc` convolves p/2
#     quadratic factors whose intermediate coefficients grow ~2^(p/2) while
#     the result stays O(1), so it is a cancellation cascade, and doubles run
#     out at exactly the order where the table above collapses.
#   * And the cascade is a property of the ORDER, not of the material or of
#     line clustering: fed EVENLY SPACED lines (the best-conditioned input
#     there is), `_lsf_to_lpc` returns max|a| 6.2e-01 at order 24 and
#     5.3e+14 at order 128, where the true filter's coefficients are O(1).
#     The first draft of the falsification test asserted the opposite — that
#     a well-separated vector would round-trip at 128 — and failed. Keep it
#     that way round; the symmetric round-trip error alone cannot tell the
#     two directions apart.
#   * So the gate is not the limiter and 0.25 dB is not the wrong number.
#     The one place widening it would buy anything is ORDER 48 on the
#     balloon, where the 12/173 rejected frames miss by a median 0.43 dB and
#     at most 1.33 dB — a 1 dB gate recovers 10 of those 12. Everywhere else
#     the rejected frames miss by 6 to 400 dB. Buying 7 % of coverage at one
#     order by hiding the onset of a 1e15 reconstruction error is a bad
#     trade, so the gate is UNCHANGED; `_lsf_to_lpc`'s conditioning is the
#     thing to fix if high orders are ever wanted (not in this lane).


class FormantMorph(MorphAlgorithm):

    # (`_precompute_lpc` / `_lpc_envelopes` — the pre-LSF analysis entry
    # points — were removed 2026-08-19 once nothing called them;
    # `_lsf_analysis` below is the single analysis pass now, same
    # one-pass-per-source-per-frame cost model, no ladder. Their history —
    # the 12-rung ladder, the 21x measurement, the 2026-08-03 morph4
    # split — lives in test_true_4way's spy docstrings and PROGRESS.)

    # Envelope-level acceptance for a frame's LSF conversion. Coefficient
    # error is not the claim — the ENVELOPE is what the frame math consumes,
    # so a conversion is accepted iff its round-trip envelope matches the
    # directly-evaluated one within this many dB at every bin. Measured
    # 2026-08-19: broadband material at the shipped order 40 round-trips at
    # ~1e-8; a near-pure sine under order 64 (near-coincident lines, the
    # intrinsically ill-conditioned case for ANY line finder) misses by
    # whole dB and falls back to the envelope-domain blend for that frame.
    #
    # ⚠ Corrected 2026-09-07: the parenthetical above
    # attributes the order-64 failure to the LINE FINDER and to near-
    # coincident lines. Measured, it is neither. The line finder never fails
    # anywhere in 4..128, and order 64 is all-fallback on BROADBAND material
    # too (balloon and didge-sweep, both FFT sizes) — see the limiter block
    # above the class. The observation that a sine fails EARLIER than
    # broadband material stands (order 40 at FFT 2048: 0.818 covered on the
    # tone, 1.000 on both recordings); the explanation did not.
    _LSF_ACCEPT_DB = 0.25

    def _lsf_analysis(self, frames, orders):
        """Per-frame (lsf, envelope) for ONE source. `lsf` is None where the
        conversion did not verify — those frames blend in the envelope
        domain, exactly the pre-LSF behaviour. The envelope returned beside
        an accepted lsf is the ROUND-TRIP one (evaluated from the lines),
        so divisor and interpolant are the same object family and alpha=0
        restores the source bit-exactly through the frame math."""
        N = self.N
        if not hasattr(orders, '__len__'):
            orders = [orders] * len(frames)
        if len(orders) == 0:   # Guard against an empty envelope, as above
            orders = [int(self.alg_params.get('fmt_order', 40))] * len(frames)

        accept_db = self._LSF_ACCEPT_DB

        def one(pair):
            mag, order = pair
            # Module-level so `lsf_coverage` can call the SAME code; see
            # _lsf_frame's docstring. Read through the module global
            # deliberately — that is what makes the patch-once test able to
            # prove there is only one implementation.
            return _lsf_frame(mag, order, N, accept_db)

        return list(_POOL.map(one, [
            (m, int(orders[min(k, len(orders) - 1)]))
            for k, (m, _) in enumerate(frames)]))

    # Above this fallback share, say so. Everywhere else in this codebase a
    # degraded path DECLARES itself (NMF's pairing fallback, the sklearn
    # fallback, ignored warp); the LSF fallback reverting single frames
    # is expected on pole-cluster material and not worth noise, but when a
    # QUARTER of the render is blending in the envelope domain the user is
    # hearing the dissolve they asked this engine to stop doing.
    _LSF_WARN_FRAC = 0.25

    @classmethod
    def lsf_fallback_declared(cls, rejected, total):
        """THE fallback rule — is this render's conversion coverage bad
        enough that the engine calls it a fallback? One implementation,
        read by `_warn_lsf_fallback` (post-render warning) and by
        `lsf_coverage` (pre-render preview), so the preview's `fallback`
        flag cannot say something different from the warning the user gets
        at the end of the render."""
        return bool(total) and rejected / total > cls._LSF_WARN_FRAC

    def _warn_lsf_fallback(self, lsf_lists):
        total = sum(len(ls) for ls in lsf_lists)
        fell = sum(1 for ls in lsf_lists for l in ls if l is None)
        if self.lsf_fallback_declared(fell, total):
            self.cfg.warnings.append(
                "FORMANT: %d%% of analysis frames fell back to the plain "
                "envelope blend (their LSF conversion did not verify — "
                "typical on near-pure tones at high ORDER). The formant "
                "glide is partial on this material; a lower ORDER usually "
                "converts more frames." % round(100.0 * fell / total))

    @staticmethod
    def _lsf_at(lsfs, i, nf, warp_fn):
        """LSF vector at the same fractional source position arr_interp
        uses, or None where the chosen frame is an envelope-fallback frame.
        Vectors interpolate elementwise (valid between any two stable
        filters — sorted stays sorted under convex combination); where
        either contributing frame has no accepted lsf, or a modulated order
        changed the vector length between neighbours, the NEAREST frame is
        used whole. Fast modulation already changes the order in discrete steps,
        so this adds no new discontinuity class."""
        nfb = len(lsfs)
        x = idx_f(i, nf, nfb, warp_fn)
        i0 = int(x)
        i1 = min(i0 + 1, nfb - 1)
        frac = x - i0
        if i0 == i1 or frac < 1e-9:
            return lsfs[i0]
        l0 = lsfs[i0]
        l1 = lsfs[i1]
        if l0 is None or l1 is None or len(l0) != len(l1):
            return l0 if frac < 0.5 else l1
        return (1.0 - frac) * l0 + frac * l1

    def get_frame_fn(self, a, b, env, warp_fn=None):
        """Core (i) -> (mag, ph) frame logic."""
        N, hop, win = self.N, self.hop, self.win
        nf    = len(env)
        # Analysis grid matched to synthesis grid — see base._stft_frames docstring
        fa    = stft_analyze(a, N, hop, win, n_frames=nf)
        fb    = stft_analyze(b, N, hop, win, n_frames=nf)
        order = int(self.alg_params.get('fmt_order', 40))

        # ── ORDER as a per-frame mod destination ────────
        # Tier 2, because unlike stft_power or trn_warp this is NOT a closure
        # constant used inside frame(): it parameterises the LPC analysis that
        # runs before the loop. A naive per-frame read would silently do
        # nothing, because the envelopes are already built by then.
        #
        # The fix is to build them at the right order in the first place. Each
        # output frame uses exactly ONE order, and stft_analyze is called with
        # n_frames=nf so len(fa) == len(fb) == nf — the mapping is 1:1. So the
        # order track is handed straight to _lsf_analysis and every frame is
        # analysed once, at its own order. Cost is IDENTICAL to an unmodulated
        # render; there is no ladder, no quantisation and no cap.
        #
        # (This replaces a 12-rung ladder that computed one full pass per
        # distinct order. That measured 21x render
        # time and ~1 GB of retained envelopes on a 30 s render, and the
        # comment claiming its cost was independent of render length was
        # simply wrong — each rung was O(nf).)
        #
        # ⚠ Under onset-align warp, _arr_interp reads env_a at a WARPED
        # position, so output frame i may blend envelopes computed for
        # neighbouring source frames. The order is therefore a property of the
        # SOURCE frame rather than the output frame in that case. That is a
        # smoothness nuance, not a correctness one — adjacent LPC orders are
        # not audibly distinct, which is why the ladder's quantisation was
        # defensible in the first place.
        order_at = param_track(self._mm,
                               'fmt_order', order, to_int=True)
        orders = [order_at(i, nf) for i in range(nf)]
        # LSF lane: per-frame line vectors +
        # round-trip envelopes. Frames whose conversion did not verify carry
        # lsf None and blend in the envelope domain, as before.
        pairs_a = self._lsf_analysis(fa, orders)
        pairs_b = self._lsf_analysis(fb, orders)
        lsfs_a = [l for l, _ in pairs_a]; env_a = [e for _, e in pairs_a]
        lsfs_b = [l for l, _ in pairs_b]; env_b = [e for _, e in pairs_b]
        self._warn_lsf_fallback([lsfs_a, lsfs_b])
        nfa = len(fa); nfb = len(fb)
        # Side-aware onset-align warp (leader select)
        wa, wb = split_warp(warp_fn)

        def frame(i: int):
            alpha = float(env[i])
            # Float-frame interpolation for (mag, ph) and parallel LPC envelopes
            mag_a, ph_a = self._frame_interp(fa, i, nf, wa)
            mag_b, ph_b = self._frame_interp(fb, i, nf, wb)
            la = self._lsf_at(lsfs_a, i, nf, wa)
            lb = self._lsf_at(lsfs_b, i, nf, wb)
            # Each side's own envelope: evaluated from its interpolated line
            # vector when the lines are live, so the divisor below and the
            # alpha-endpoint of the LSF blend are the SAME function of the
            # SAME vector — that identity is what keeps endpoints exact.
            ea = (_env_from_lsf(la, N) if la is not None
                  else self._arr_interp(env_a, i, nf, wa))
            eb = (_env_from_lsf(lb, N) if lb is not None
                  else self._arr_interp(env_b, i, nf, wb))
            # The hot-peak
            # rework had rewritten this as (1-a)(flat_a*ea) + a(flat_b*eb),
            # which cancels algebraically to a plain STFT crossfade — the
            # formant cross-synthesis (A's excitation under B's envelope and
            # vice versa) and the ORDER knob were dead. Restore the
            # cross-term formula and tame the hot peaks the way vocoder.py
            # does instead: floor each envelope at 1% of its own peak before
            # the division, and clip the resulting excitation, so sub-noise-
            # floor bins can't be amplified into spikes when the other
            # source's envelope is re-imprinted on them.
            # The flattened excitation is no
            # longer hard-clipped, and the reconstruction multiplies the
            # SAME floored envelopes used as divisors. A narrow harmonic
            # sits far above the LPC envelope, so clip(mag/env, 0, 10)
            # attenuated genuine peaks even at alpha 0/1. With matched
            # divisor/multiplier the endpoints are algebraically exact
            # (env_floor * mag / env_floor == mag) at ANY LPC order; spike
            # protection moves to the relative per-bin ceiling below, which
            # cannot touch an identity endpoint (mag <= 10*mag trivially).
            ea_floor = np.maximum(ea, 0.01 * np.max(ea) + 1e-12)
            eb_floor = np.maximum(eb, 0.01 * np.max(eb) + 1e-12)
            flat_a = mag_a / ea_floor
            flat_b = mag_b / eb_floor
            # LSF glide: when both sides' lines are live
            # and commensurate, the blended envelope is EVALUATED FROM THE
            # INTERPOLATED LINE VECTOR — each resonance travels to its
            # counterpart's frequency instead of both coexisting at half
            # level. At alpha 0 the mix is exactly `la` ((1-0)*la + 0*lb),
            # so env_bl == ea and the frame reduces to the pre-LSF identity
            # (env_floor * mag / env_floor == mag). Where lines are not
            # live, the pre-LSF envelope-domain blend — a dissolve, but an
            # honest one — is used unchanged.
            if la is not None and lb is not None and len(la) == len(lb):
                env_mix = _env_from_lsf((1.0 - alpha) * la + alpha * lb, N)
                env_bl = np.maximum(env_mix, 0.01 * np.max(env_mix) + 1e-12)
            else:
                env_bl = (1 - alpha) * ea_floor + alpha * eb_floor
            mag    = ((1 - alpha) * flat_a + alpha * flat_b) * env_bl
            # Cross-synthesis supplies the SHAPE; pin the frame LEVEL to the
            # crossfade reference (same renorm pattern as erb.py, boost
            # capped +12 dB, attenuation unbounded). The raw cross-term
            # product runs >12 dB hot on real material — the old unbounded
            # local energy riding used to absorb that; the bounded
            # energy_match deliberately won't, so the level
            # discipline has to live here in the frame.
            mag_ref = (1.0 - alpha) * mag_a + alpha * mag_b
            # Relative spike ceiling (see vocoder.py): bins loud in
            # neither the blended envelope nor either source stay bounded;
            # genuine source peaks always pass, so endpoints stay exact
            # and the frame renorm below sees ratio 1 there.
            np.minimum(mag, 10.0 * np.maximum(env_bl, mag_ref), out=mag)
            ref_e = float(np.sum(mag_ref ** 2))
            out_e = float(np.sum(mag ** 2))
            if ref_e > 1e-18 and out_e > 1e-18:
                mag *= min(float(np.sqrt(ref_e / out_e)), 4.0)
            ph     = peak_locked_phase(mag_a, ph_a, mag_b, ph_b, alpha)
            return mag, ph
        return frame

    def morph(self, a, b, env, warp_fn=None) -> np.ndarray:
        # Head pre-roll (2026-09-07) — see base.HeadRoll.
        roll = self._head_roll(len(env))
        out = ola(self._to_ola_frame(self.get_frame_fn(
                      roll.pad(a), roll.pad(b), roll.env(env),
                      roll.warp(warp_fn))),
                  roll.nf, self.N, self.hop, self.win, self.out_n,
                  cancel=self.cfg.cancel,
                  warnings=self.cfg.warnings, alg_name='FORMANT',
                  pre_frames=roll.pre_f)
        return energy_match(out, a, b, env,
                            warnings=self.cfg.warnings, alg_name='FORMANT')

    def morph4(self, sources: dict, env_x, env_y) -> np.ndarray:
        """True simultaneous 4-way formant morph (2026-08-03; LSF glide
        2026-08-19).

        The blended envelope is evaluated from the WEIGHT-AVERAGED LSF
        vector when every corner's lines are live — a convex combination of
        four sorted line vectors is sorted, so the interpolated filter is
        stable and each resonance GLIDES between the corners' frequencies.
        Where any corner's conversion did not verify, the pre-LSF
        envelope-average (a dissolve) is used unchanged. Cross-synthesis is
        preserved in the N-way shape — (SUM_k w_k flat_k) * env_blend keeps
        the cross terms restored in the two-source path, rather than
        collapsing to a crossfade.

        Corner-exact either way: at weight (1,0,0,0) the LSF mix is exactly
        that corner's own vector (1*l + 0+0+0), so the blended envelope IS
        the divisor and env_floor * (mag/env_floor) == mag.
        """
        N, hop, win = self.N, self.hop, self.win
        env_x, env_y = self._coerce_xy_envs(env_x, env_y)
        # Head pre-roll (2026-09-07) — see base.HeadRoll. Opened AFTER the
        # coercion, which is where a scalar XY position gets its frame count;
        # sources0 keeps the un-padded corners for energy_match_n's target.
        sources0 = sources
        roll = self._head_roll(len(env_x))
        sources = {k: roll.pad(v) for k, v in sources.items()}
        env_x, env_y = roll.env(env_x), roll.env(env_y)
        nf = roll.nf
        keys = ('a', 'b', 'c', 'd')
        frames = {k: stft_analyze(sources[k], N, hop, win, n_frames=nf)
                  for k in keys}

        order = int(self.alg_params.get('fmt_order', 40))
        order_at = param_track(self._mm,
                               'fmt_order', order, to_int=True)
        orders = [order_at(i, nf) for i in range(nf)]
        # One LSF analysis pass per corner, each frame analysed once at its
        # own order — the same cost model as the two-source path (no ladder).
        analysed = {k: self._lsf_analysis(frames[k], orders) for k in keys}
        lsfs = {k: [l for l, _ in analysed[k]] for k in keys}
        envs = {k: [e for _, e in analysed[k]] for k in keys}
        self._warn_lsf_fallback([lsfs[k] for k in keys])

        W, _ = corner_weight_track(env_x, env_y, keys)
        # Time-average over the CALLER's frames only: the pre-roll
        # frames all hold the t=0 XY position and would bias the
        # energy_match_n target toward the corner the render opens on.
        w_mean = (W[roll.pre_f:].mean(axis=0) if nf > roll.pre_f
                  else W.mean(axis=0))

        def frame(i):
            w = W[i]
            mags = []; phs = []; flats = []; efloors = []; lvecs = []
            for k in keys:
                mag_k, ph_k = self._frame_interp(frames[k], i, nf, None)
                l_k = self._lsf_at(lsfs[k], i, nf, None)
                e_k = (_env_from_lsf(l_k, N) if l_k is not None
                       else self._arr_interp(envs[k], i, nf, None))
                e_fl = np.maximum(e_k, 0.01 * np.max(e_k) + 1e-12)
                mags.append(mag_k); phs.append(ph_k)
                efloors.append(e_fl)
                flats.append(mag_k / e_fl)
                lvecs.append(l_k)

            n = len(keys)
            # LSF glide across the WEIGHTED corners when each of their line
            # vectors is live and commensurate; the pre-LSF envelope average
            # otherwise. Previously this gated on all() over ALL FOUR
            # corners, zero-weight ones included, so one unconvertible
            # corner disabled the glide for the whole frame — at the
            # OPPOSITE corner too. That is the same shape as the SMS gating bug
            # ("one quiet corner silenced three loud ones"), whose fix was
            # also per-corner gating. Zero-weight corners contribute exact
            # zeros to the mix, so summing over the active set only is the
            # same arithmetic whenever the old gate passed — and at a pure
            # corner the mix IS that corner's vector, so env_bl equals its
            # floored divisor and the corner stays exact, as before.
            act = [j for j in range(n) if w[j] > 0.0]
            if act and all(lvecs[j] is not None for j in act) and \
                    len({len(lvecs[j]) for j in act}) == 1:
                mix = sum(w[j] * lvecs[j] for j in act)
                e_mix = _env_from_lsf(mix, N)
                env_bl = np.maximum(e_mix, 0.01 * np.max(e_mix) + 1e-12)
            else:
                env_bl = sum(w[j] * efloors[j] for j in range(n))
            mag = sum(w[j] * flats[j] for j in range(n)) * env_bl
            mag_ref = sum(w[j] * mags[j] for j in range(n))
            # Relative spike ceiling — bins loud in neither the blended
            # envelope nor any corner stay bounded; genuine peaks pass, so a
            # pad corner is untouched (mag <= 10*mag trivially).
            np.minimum(mag, 10.0 * np.maximum(env_bl, mag_ref), out=mag)
            ref_e = float(np.sum(mag_ref ** 2))
            out_e = float(np.sum(mag ** 2))
            if ref_e > 1e-18 and out_e > 1e-18:
                mag = mag * min(float(np.sqrt(ref_e / out_e)), 4.0)
            return mag, peak_locked_phase_n(mags, phs, w)

        out = ola(self._to_ola_frame(frame), nf, N, hop, win, self.out_n,
                  cancel=self.cfg.cancel, warnings=self.cfg.warnings,
                  alg_name='FORMANT-4WAY', pre_frames=roll.pre_f)
        return energy_match_n(out, [sources0[k] for k in keys], list(w_mean),
                              warnings=self.cfg.warnings,
                              alg_name='FORMANT-4WAY')


# ── Pre-render conversion coverage ────────────
#
# Show conversion coverage before committing to a costly render.
# Failed conversion gives no extra detail. The
# post-render warning (`_warn_lsf_fallback`) tells the truth, but it tells it
# after the user has already paid for the render — at ORDER 64+ on the
# measured material EVERY frame reverts to the envelope-domain blend, so the
# engine the user chose is not the engine that ran.
#
# This is a pure read-only analysis of ONE source. It is deliberately NOT a
# method on FormantMorph: a route can call it with nothing but an uploaded
# buffer, no AlgConfig, no envelope, no render.

# Frames `lsf_coverage` converts before it starts striding. The full 861-frame
# 10 s grid costs up to 2.67 s at high ORDER (measured across all 66 cells of
# LSF_COVERAGE_MEASURED, with independent timings of
# 2.0-2.5 s), which is far too slow to sit behind a control the user is
# dragging. At 192 the stride comes out at 5 for a 10 s source (173 frames
# analysed) and the worst cell measured 0.54 s.
#
# Accuracy of the stride, measured on the same 66 cells: the largest
# disagreement between the strided accepted_fraction and the full-grid one is
# 0.0435 (didge-sweep, FFT 4096, ORDER 48 — a cell that is 8 % covered either
# way); on the balloon file specifically the worst is 0.032 (FFT 4096,
# ORDER 48: 0.931 strided vs 0.963 full). The `fallback` verdict agreed with
# the full-grid verdict in all 66. Both are pinned in
# tests/test_formant_coverage_2026_09_07.py.
LSF_COVERAGE_MAX_FRAMES = 192


def lsf_coverage(audio, sr, order, fft_size, hop, max_frames=None):
    """What fraction of this source's frames will actually convert to LSFs
    at this ORDER — measured, before the render, on the SAME conversion and
    the SAME acceptance gate the render uses (`_lsf_frame`).

    `audio` may be mono or multichannel and at any sample rate; it is
    downmixed and resampled to the engine's own rate first, so the frame
    grid matches what the render will see.

    Returns a dict:
        frames              int   frames actually analysed
        rejected            int   of those, how many did not verify
        accepted_fraction   float 0..1
        seconds             float wall time of this analysis
        order               int   the order analysed (post-clamp; the LPC
                                  layer clamps to [1, fft_size // 4])
        fallback            bool  the ENGINE's own fallback verdict for this
                                  coverage — FormantMorph.lsf_fallback_declared
        subsample           int   frame stride (1 = every frame analysed)
        total_frames        int   frames the render's grid would hold
    """
    x = downmix_mono(np.asarray(audio))
    x = np.asarray(x, dtype=np.float64).ravel()
    sr = int(sr)
    if sr != SR_TARGET and len(x):
        g = gcd(sr, SR_TARGET)
        x = resample_poly(x, SR_TARGET // g, sr // g)
    N = int(fft_size)
    hop = max(1, int(hop))
    # Same grid the render analyses on: nf = int(length * SR / hop), and the
    # source's own length in samples IS length * SR here.
    total = max(1, int(len(x) // hop))
    if max_frames is None:
        max_frames = LSF_COVERAGE_MAX_FRAMES
    stride = max(1, -(-total // int(max_frames)))   # ceil division
    win = get_window('hann', N, fftbins=True)
    frames = stft_analyze(x, N, hop, win, n_frames=total)
    sel = frames[::stride]
    # The clamp lives in lpc_coeffs; report what will actually be fitted so
    # the preview cannot promise an order the analysis will not use.
    order_eff = max(1, min(int(order), max(1, N // 4)))
    accept_db = FormantMorph._LSF_ACCEPT_DB
    t0 = time.perf_counter()
    got = list(_POOL.map(lambda mp: _lsf_frame(mp[0], order_eff, N,
                                               accept_db), sel))
    seconds = time.perf_counter() - t0
    n = len(got)
    rejected = sum(1 for l, _ in got if l is None)
    return {
        'frames': n,
        'rejected': rejected,
        'accepted_fraction': (n - rejected) / n if n else 0.0,
        'seconds': seconds,
        'order': order_eff,
        'fallback': FormantMorph.lsf_fallback_declared(rejected, n),
        'subsample': stride,
        'total_frames': total,
    }
