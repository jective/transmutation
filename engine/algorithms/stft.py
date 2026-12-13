# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
STFT / Phase-Vocoder Morph Algorithm  v0.7

Primary path: _if_morph — instantaneous-frequency tracking + onset alignment
  + transient phase-lock.  Sequential synthesis (can't parallelise phase
  accumulation) but analysis + OLA use the shared pool.

Fallback:     _legacy_morph — peak-locked phase interpolation via shared _POOL.
"""
from engine.config import SR_TARGET, NORM_FLOOR_FACTOR
import numpy as np
from numpy.fft import irfft
import traceback

from .base import (MorphAlgorithm, AlgConfig, ola,
                   stft_analyze, stft_analyze_if,
                   energy_match, energy_match_n, peak_locked_phase,
                   RenderAborted, split_warp,
                   BAD_FRAME_LIMIT, NonFiniteRenderError, _warn_repaired,
                   param_track)


def _blend_if(mag_a, if_a, mag_b, if_b, alpha):
    """Magnitude-weighted IF blend.

    The old rule `if_val = (1-α)·if_a + α·if_b` blended instantaneous
    frequency by morph weight ALONE: a bin where A holds a strong partial
    and B holds near-silence still got B's meaningless IF pulled in at
    weight α, so partials drifted to frequencies belonging to no source —
    the mid-alpha "burble". Magnitude-weighted PHASE was already in place,
    but IF — the per-hop derivative of phase —
    was missed. Weight each side's IF by its morph-weighted magnitude:

        w_a = (1-α)·mag_a ;  w_b = α·mag_b
        if_val = (w_a·if_a + w_b·if_b + ε·if_lin) / (w_a + w_b + ε)

    ε (relative to the frame's weight scale) regularises toward the OLD
    linear rule where both sides are silent, so the blend degrades
    continuously instead of branching per-bin (a hard branch can flicker
    frame to frame at bins hovering near a threshold). The α∈{0,1}
    early-outs are HARD so endpoint renders stay byte-identical — the ε
    form is mathematically exact there but not bitwise. The 4-way cascade
    inherits this at all three passes (every pass runs this primitive).
    """
    if alpha <= 0.0:
        return if_a
    if alpha >= 1.0:
        return if_b
    w_a = (1.0 - alpha) * mag_a
    w_b = alpha * mag_b
    if_lin = (1.0 - alpha) * if_a + alpha * if_b
    denom = w_a + w_b
    eps = 1e-8 * float(np.max(denom)) + 1e-30
    return (w_a * if_a + w_b * if_b + eps * if_lin) / (denom + eps)


def _blend_if_n(mags, ifs, weights):
    """N-source _blend_if for the single-pass 4-way (same ε rule).

    weights are the frame's bilinear corner weights (sum to 1). The
    single-nonzero-weight early-out mirrors _blend_if's α∈{0,1} outs:
    a corner returns that source's IF EXACTLY, not the ε-regularised
    near-identity."""
    nz = [i for i, w in enumerate(weights) if w > 0.0]
    if len(nz) == 1:
        return ifs[nz[0]]
    if_lin = None
    num = None
    den = None
    for i in nz:
        w = weights[i]
        if_lin = (w * ifs[i]) if if_lin is None else if_lin + w * ifs[i]
        wm = w * mags[i]
        num = (wm * ifs[i]) if num is None else num + wm * ifs[i]
        den = wm if den is None else den + wm
    eps = 1e-8 * float(np.max(den)) + 1e-30
    return (num + eps * if_lin) / (den + eps)


def _power_shape(mag, power):
    """SIN's spectral power-sharpening, folded into STFT.
    SIN had no mechanism of its own beyond this.

    Normalise by frame max, raise to `power`, rescale: peaks keep their
    level while the floor drops (2.0 = peak emphasis, 4.0 = glassy).
    power == 1.0 must be skipped by the CALLER — the normalise round-trip
    is not bit-transparent, and the neutral default is a byte-identity
    contract."""
    scale = float(np.max(mag))
    if scale > 1e-10:
        return (mag / scale) ** power * scale
    return mag


_CORNERS = ('a', 'b', 'c', 'd')


def _dominant_corner(w):
    """The corner owning morph4's onset anchor this frame.

    On an exact tie — only reachable at an edge midpoint, w = 0.5/0.5 —
    prefer the LATER corner, so the edge snaps like _if_morph's midpoint
    rule (alpha >= 0.5 snaps to B). Bare max() preferred the FIRST key.
    """
    return max(_CORNERS, key=lambda k: (w[k], _CORNERS.index(k)))


class STFTMorph(MorphAlgorithm):
    """
    Phase-vocoder morph.

    Interpolates STFT magnitudes and, instead of interpolating phases directly
    (which destroys inter-bin coherence between dissimilar sources), tracks the
    instantaneous frequency (IF) of each source and interpolates *rates of
    phase change*.  Synthesis accumulates those rates forward, keeping harmonic
    relationships intact across the entire morph.

    Transient phase-lock: within 40 ms of a detected onset in the dominant
    source, the synthesis phase is snapped to the source's actual analysis
    phase, preserving real attack character rather than a blended approximation.
    """

    # ── Public interface ──────────────────────────────────────────────────────

    def morph(self, a: np.ndarray, b: np.ndarray, env: np.ndarray,
              warp_fn=None) -> np.ndarray:
        try:
            return self._if_morph(a, b, env, warp_fn)
        except RenderAborted:
            raise
        except Exception as e:
            traceback.print_exc()
            self.cfg.warnings.append(f"STFT: IF synthesis failed ({str(e)}); rendered with peak-locked legacy path.")
            return self._legacy_morph(a, b, env, warp_fn)

    def get_frame_fn(self, a, b, env, warp_fn=None):
        """
        Returns (i) -> (mag, ph). Peak-locked phase (fast, parallelisable).

        Written for the spectral blend, which was removed 2026-08-01; no
        production path reaches this now — the STFT engine renders through
        _if_morph. Retained as a per-frame probe (see base.MorphAlgorithm).
        NOTE the blend used to route STFT THROUGH here, so a blend silently
        downgraded STFT from IF synthesis to peak-locked phase.
        """
        N, hop, win = self.N, self.hop, self.win
        nf  = len(env)
        # Analysis grid matched to synthesis grid — see base._stft_frames docstring
        fa  = stft_analyze(a, N, hop, win, n_frames=nf)
        fb  = stft_analyze(b, N, hop, win, n_frames=nf)
        nfa = len(fa); nfb = len(fb)
        power = float(self.alg_params.get('stft_power', 1.0))
        # POWER is time-varying when a mod route targets it.
        # Byte-identical when unrouted: param_track hands back this very float
        # without entering ModMatrix at all. See base.param_track.
        power_at = param_track(self._mm,
                               'stft_power', power)
        # Side-aware onset-align warp (leader select)
        wa, wb = split_warp(warp_fn)

        def frame(i: int):
            alpha = float(env[i])
            # Float-frame interpolation (see base._frame_interp docstring)
            mag_a, ph_a = self._frame_interp(fa, i, nf, wa)
            mag_b, ph_b = self._frame_interp(fb, i, nf, wb)
            mag = (1 - alpha) * mag_a + alpha * mag_b
            p_i = power_at(i, nf)
            if p_i != 1.0:
                mag = _power_shape(mag, p_i)
            ph  = peak_locked_phase(mag_a, ph_a, mag_b, ph_b, alpha)
            return mag, ph
        return frame

    # ── IF synthesis (primary) ────────────────────────────────────────────────

    def _if_morph(self, a, b, env, warp_fn):
        N, hop, win = self.N, self.hop, self.win
        win_sq      = win ** 2
        out_n       = self.out_n
        # Head pre-roll (2026-09-07) — see base.HeadRoll. a0/b0/env0 are kept
        # for energy_match: the level target is the render the caller asked
        # for, not the render plus its internal pre-roll.
        a0, b0, env0 = a, b, env
        roll        = self._head_roll(len(env))
        a, b        = roll.pad(a), roll.pad(b)
        env         = roll.env(env)
        warp_fn     = roll.warp(warp_fn)
        nf          = roll.nf
        nbins       = N // 2 + 1
        norm_floor  = np.sum(win_sq) / max(hop, 1) * NORM_FLOOR_FACTOR
        power       = float(self.alg_params.get('stft_power', 1.0))
        # POWER is time-varying when a mod route targets it.
        # Byte-identical when unrouted: param_track hands back this very float
        # without entering ModMatrix at all. See base.param_track.
        power_at = param_track(self._mm,
                               'stft_power', power)

        # Analysis grid matched to synthesis grid — see base._stft_frames docstring
        mags_a, phs_a, ifs_a = stft_analyze_if(a, N, hop, win, n_frames=nf)
        mags_b, phs_b, ifs_b = stft_analyze_if(b, N, hop, win, n_frames=nf)
        nfa, nfb = len(mags_a), len(mags_b)
        # Side-aware onset-align warp (leader select)
        wa, wb = split_warp(warp_fn)

        # ── Onset point masks for transient phase-lock ────────────────────────
        # Point mask (exact onset frame only) — not a region mask.
        # A region mask stretches the phase discontinuity across protect_hops
        # frames, causing a burst of clicks.  A point mask limits the snap to
        # a single frame; IF accumulation resumes coherently immediately after.

        def _onset_point_mask(src, n_frames):
            m = np.zeros(n_frames, bool)
            try:
                from engine.transients import detect_onsets
                for s in detect_onsets(src, SR_TARGET):
                    fi = min(int(s / hop), n_frames - 1)
                    m[fi] = True          # exact onset frame only
            except Exception:
                pass
            return m

        near_a = _onset_point_mask(a, nfa)
        near_b = _onset_point_mask(b, nfb)

        # ── Sequential IF synthesis ───────────────────────────────────────────
        # The loop runs over roll.nf frames — the caller's nf plus the head
        # pre-roll — and roll.crop drops the pre-roll from the finished
        # buffer. The pre-roll frames are REAL frames of the zero-padded
        # input, so the j == 0 seed below is still the first synthesised
        # frame's own blended phase with no fake hops (see base.HeadRoll and
        # the seed comment further down).
        phi  = np.zeros(nbins)
        buf  = np.zeros(nf * hop + N, dtype=np.float64)
        norm = np.zeros_like(buf)
        bad_real = []   # this inline sequential loop
        #                 needs the same non-finite accounting as
        #                 ola()/coherent_ola(); pre-fix a single NaN analysis
        #                 frame propagated through phi into an all-NaN buffer
        #                 that energy_match then muted wholesale.

        for j in range(nf):
            alpha = float(env[j])
            # Float-frame interpolation for both magnitude and IF advance.
            # Linear-interp IF (radians/hop) between adjacent frames gives
            # a smoother phase advance trajectory than stepwise pulls and
            # eliminates the comb-filter timing artefact from integer
            # source-frame indexing at any overlap >= 2. Onset masks and
            # phase-snap targets use the floor index (boolean / exact-frame
            # operations don't interpolate meaningfully).
            mag_a_f = self._arr_interp(mags_a, j, nf, wa)
            if_a_f  = self._arr_interp(ifs_a,  j, nf, wa)
            mag_b_f = self._arr_interp(mags_b, j, nf, wb)
            if_b_f  = self._arr_interp(ifs_b,  j, nf, wb)
            ia0     = int(self._idx_f(j, nf, nfa, wa))
            ib0     = int(self._idx_f(j, nf, nfb, wb))

            mag    = (1.0 - alpha) * mag_a_f + alpha * mag_b_f
            p_i = power_at(j, nf)
            if p_i != 1.0:
                mag = _power_shape(mag, p_i)
            # Magnitude-weighted IF — see
            # _blend_if. Only the IF rule changed; the mag blend above and
            # the onset snap / seed logic below consume if_val as before.
            if_val = _blend_if(mag_a_f, if_a_f, mag_b_f, if_b_f, alpha)

            # Zero non-finite content in place (the sequential
            # phase accumulator can't retro-interpolate; a NaN in if_val
            # would poison phi for the REST of the render) and count the
            # frame; accounting after the loop.
            if not (np.isfinite(mag).all() and np.isfinite(if_val).all()):
                bad_real.append(j)
                mag    = np.where(np.isfinite(mag), mag, 0.0)
                if_val = np.where(np.isfinite(if_val), if_val, 0.0)

            # Phase-lock at exact onset frame of dominant source (floor index).
            #
            # Drop the `phi += if_val` on snap
            # frames. The snap SETS phi to the source's measured phase
            # at the onset frame; adding one hop's IF advance on top of
            # that immediately shifts the onset's phase precision by
            # exactly one hop, smearing the transient by ~hop/SR ms in
            # phase-domain terms. The next iteration's normal-branch
            # accumulation will correctly advance from the snapped
            # phase, so the snap remains the anchor and the following
            # frames trail by the proper IF trajectory. Audible on sharp
            # transients (kicks, claps); imperceptible on sustained
            # material.
            if near_a[ia0] and alpha < 0.5:
                phi  = phs_a[ia0].copy()
            elif near_b[ib0] and alpha >= 0.5:
                phi  = phs_b[ib0].copy()
            elif j == 0:
                # Seed with frame 0's own blended phase. The pre-2026-08-18
                # loop added `(pre_hops + 1) * if_val` on top — a deliberate
                # bug-for-bug trajectory kept for byte-identity with the
                # silent-pre-roll era. That is a per-bin, frequency-dependent
                # phase offset applied to the whole render — a fixed
                # dispersive all-pass on the opening transient — and the
                # pre-roll it mimicked no longer exists. Retired with it.
                phi = peak_locked_phase(mags_a[0], phs_a[0],
                                        mags_b[0], phs_b[0], alpha)
            else:
                phi += if_val           # normal IF accumulation

            frame = irfft(mag * np.exp(1j * phi), n=N)[:N] * win
            if not np.isfinite(frame).all():
                # Catches phi poisoning (e.g. a NaN phase snap) that the
                # mag/if_val guard above can't see.
                if j not in bad_real[-1:]:
                    bad_real.append(j)
                frame = np.zeros(N, dtype=np.float64)
            s = j * hop; e = min(s + N, len(buf))
            buf[s:e]  += frame[:e-s].astype(np.float64)
            norm[s:e] += win_sq[:e-s]

        # Same truthfulness accounting as ola()/coherent_ola().
        if bad_real:
            if len(bad_real) > max(1, int(BAD_FRAME_LIMIT * nf)):
                raise NonFiniteRenderError('STFT', len(bad_real), nf)
            _warn_repaired(self.cfg.warnings, 'STFT', bad_real,
                           action="had their non-finite content muted (IF "
                                  "phase path cannot interpolate frames)")

        norm      = np.where(norm > norm_floor, norm, norm_floor)
        out       = roll.crop(buf / norm, out_n)

        return energy_match(out, a0, b0, env0,
                            warnings=self.cfg.warnings, alg_name='STFT')

    # ── Single-pass 4-way simplex (owner-approved, 2026-07-30) ────────────────

    def morph4(self, sources: dict, env_x, env_y) -> np.ndarray:
        """One simultaneous pass over all four corners.

        The 3-pass cascade re-vocodes intermediates and its
        output at any interior pad position depends on the pairing order.
        For the STFT primitive none of that is necessary: one
        analysis per corner, per-frame bilinear weights, the magnitude-
        weighted IF blend (_blend_if_n), and ONE synthesis. Pairing cannot
        matter here by construction — env_x/env_y enter only through the
        weights.

        Onset phase re-anchoring is LOAD-BEARING for corner transparency
        (measured corner dist-to-A 7.66 dB without it vs 0.67 dB
        with): when the strictly-dominant corner (weight ≥ 0.5, the 4-way
        analogue of _if_morph's α<0.5 rule) has a detected onset at the
        current floor frame, phi snaps to that source's measured phase —
        the same point-mask snap _if_morph uses, for the same reason.

        No pair warp: there is no pairwise correspondence in a simultaneous
        blend, and align_onsets' leader warp is
        a pair concept. Frame-0 seeds from the magnitude-weighted
        circular phase mean. Ends in energy_match_n with the time-averaged
        corner weights — the same close-out the bilinear fallback uses.
        """
        N, hop, win = self.N, self.hop, self.win
        win_sq      = win ** 2
        out_n       = self.out_n
        env_x, env_y = self._coerce_xy_envs(env_x, env_y)
        # Head pre-roll (2026-09-07) — see base.HeadRoll. The roll is opened
        # AFTER the coercion because a scalar XY position derives its frame
        # count there. sources0 keeps the un-padded corners for energy_match_n.
        sources0    = sources
        roll        = self._head_roll(len(env_x))
        sources     = {k: roll.pad(v) for k, v in sources.items()}
        env_x, env_y = roll.env(env_x), roll.env(env_y)
        nf          = roll.nf
        nbins       = N // 2 + 1
        norm_floor  = np.sum(win_sq) / max(hop, 1) * NORM_FLOOR_FACTOR
        power       = float(self.alg_params.get('stft_power', 1.0))
        # POWER is time-varying when a mod route targets it.
        # Byte-identical when unrouted: param_track hands back this very float
        # without entering ModMatrix at all. See base.param_track.
        power_at = param_track(self._mm,
                               'stft_power', power)
        keys        = ('a', 'b', 'c', 'd')

        mags = {}; phs = {}; ifs = {}; nfk = {}
        for k in keys:
            mags[k], phs[k], ifs[k] = stft_analyze_if(
                sources[k], N, hop, win, n_frames=nf)
            nfk[k] = len(mags[k])

        def _onset_point_mask(src, n_frames):
            m = np.zeros(n_frames, bool)
            try:
                from engine.transients import detect_onsets
                for s in detect_onsets(src, SR_TARGET):
                    fi = min(int(s / hop), n_frames - 1)
                    m[fi] = True          # exact onset frame only
            except Exception:
                pass
            return m

        near = {k: _onset_point_mask(sources[k], nfk[k]) for k in keys}

        phi  = np.zeros(nbins)
        buf  = np.zeros(nf * hop + N, dtype=np.float64)
        norm = np.zeros_like(buf)
        bad_real = []
        w_sum = {k: 0.0 for k in keys}   # time-averaged for energy_match_n
        cancel = self.cfg.cancel

        for j in range(nf):
            if cancel is not None and (j & 7) == 0 and cancel.is_set():
                raise RenderAborted()

            x = float(env_x[j]); y = float(env_y[j])
            w = {'a': (1 - x) * (1 - y), 'b': x * (1 - y),
                 'c': (1 - x) * y,       'd': x * y}
            if j >= roll.pre_f:
                # The pre-roll frames all hold the t=0 XY position; counting
                # them would bias energy_match_n's target toward whichever
                # corner the render happens to open on.
                for k in keys:
                    w_sum[k] += w[k]

            mag_f = {}; if_f = {}; i0 = {}
            for k in keys:
                mag_f[k] = self._arr_interp(mags[k], j, nf, None)
                if_f[k]  = self._arr_interp(ifs[k],  j, nf, None)
                i0[k]    = int(self._idx_f(j, nf, nfk[k], None))

            mag = sum(w[k] * mag_f[k] for k in keys)
            p_i = power_at(j, nf)
            if p_i != 1.0:
                mag = _power_shape(mag, p_i)
            if_val = _blend_if_n([mag_f[k] for k in keys],
                                 [if_f[k] for k in keys],
                                 [w[k] for k in keys])

            if not (np.isfinite(mag).all() and np.isfinite(if_val).all()):
                bad_real.append(j)
                mag    = np.where(np.isfinite(mag), mag, 0.0)
                if_val = np.where(np.isfinite(if_val), if_val, 0.0)

            dom = _dominant_corner(w)
            if w[dom] >= 0.5 and near[dom][i0[dom]]:
                # Transient anchor: the dominant corner owns the attack.
                phi = phs[dom][i0[dom]].copy()
            elif j == 0:
                # Magnitude-weighted circular mean of the frame-0
                # phases. The `(pre_hops + 1) * if_val` advance retired
                # 2026-08-18 with the silent pre-roll it mimicked (see
                # _if_morph's seed).
                cx = np.zeros(nbins); cy = np.zeros(nbins)
                for k in keys:
                    wm = w[k] * mags[k][0]
                    cx += wm * np.cos(phs[k][0]); cy += wm * np.sin(phs[k][0])
                phi = np.arctan2(cy, cx)
            else:
                phi = phi + if_val

            frame = irfft(mag * np.exp(1j * phi), n=N)[:N] * win
            if not np.isfinite(frame).all():
                if j not in bad_real[-1:]:
                    bad_real.append(j)
                frame = np.zeros(N, dtype=np.float64)
            s = j * hop; e = min(s + N, len(buf))
            buf[s:e]  += frame[:e - s].astype(np.float64)
            norm[s:e] += win_sq[:e - s]

        if bad_real:
            if len(bad_real) > max(1, int(BAD_FRAME_LIMIT * nf)):
                raise NonFiniteRenderError('STFT-4WAY', len(bad_real), nf)
            _warn_repaired(self.cfg.warnings, 'STFT-4WAY', bad_real,
                           action="had their non-finite content muted (IF "
                                  "phase path cannot interpolate frames)")

        norm      = np.where(norm > norm_floor, norm, norm_floor)
        out       = roll.crop(buf / norm, out_n)

        denom = max(nf - roll.pre_f, 1)
        return energy_match_n(out, [sources0[k] for k in keys],
                              [w_sum[k] / denom for k in keys],
                              warnings=self.cfg.warnings,
                              alg_name='STFT-4WAY')

    # ── Legacy OLA (fallback) ─────────────────────────────────────────────────

    def _legacy_morph(self, a, b, env, warp_fn=None):
        N, hop, win = self.N, self.hop, self.win
        # Head pre-roll (2026-09-07) — see base.HeadRoll.
        a0, b0, env0 = a, b, env
        roll    = self._head_roll(len(env))
        a, b    = roll.pad(a), roll.pad(b)
        env     = roll.env(env)
        warp_fn = roll.warp(warp_fn)
        nf      = roll.nf
        # Analysis grid matched to synthesis grid — see base._stft_frames docstring
        fa  = stft_analyze(a, N, hop, win, n_frames=nf)
        fb  = stft_analyze(b, N, hop, win, n_frames=nf)
        nfa = len(fa); nfb = len(fb)
        power = float(self.alg_params.get('stft_power', 1.0))
        # POWER is time-varying when a mod route targets it.
        # Byte-identical when unrouted: param_track hands back this very float
        # without entering ModMatrix at all. See base.param_track.
        power_at = param_track(self._mm,
                               'stft_power', power)
        # Side-aware onset-align warp (leader select)
        wa, wb = split_warp(warp_fn)

        def frame(i: int):
            alpha = float(env[i])
            # Float-frame interpolation (see base._frame_interp docstring).
            # Propagate warp_fn to the B interp so
            # the legacy fallback honours the CDF time-warp like _if_morph does.
            # No-op (byte-identical) when warp_fn is None.
            mag_a, ph_a = self._frame_interp(fa, i, nf, wa)
            mag_b, ph_b = self._frame_interp(fb, i, nf, wb)
            mag = (1 - alpha) * mag_a + alpha * mag_b
            p_i = power_at(i, nf)
            if p_i != 1.0:
                mag = _power_shape(mag, p_i)
            ph  = peak_locked_phase(mag_a, ph_a, mag_b, ph_b, alpha)
            return irfft(mag * np.exp(1j * ph), n=N)[:N] * win

        # Energy-match to the morph-weighted input RMS, mirroring _if_morph
        # (2026-06-17). Pre-fix the legacy fallback returned the raw OLA with no
        # normalisation, so when IF synthesis failed and fell back here the
        # render came out quieter than the primary path — and in a multi-
        # algorithm mix the un-normalised legacy output was dominated by the
        # properly energy-matched algorithms. energy_match is already imported.
        out = ola(frame, nf, N, hop, win, self.out_n, cancel=self.cfg.cancel,
                  warnings=self.cfg.warnings, alg_name='STFT',
                  pre_frames=roll.pre_f)
        return energy_match(out, a0, b0, env0,
                            warnings=self.cfg.warnings, alg_name='STFT')
