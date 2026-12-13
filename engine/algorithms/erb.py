# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
ERB Envelope Morph

Psychoacoustic spectral-envelope transfer. The magnitude spectrum is mapped
onto an Equivalent-Rectangular-Bandwidth (ERB) filterbank — bands spaced like
the critical bands of the cochlea. ERB gives a broader, more timbre-faithful
representation than the voice-centric Mel scale.

Envelope TRANSFER (excitation-preserving — buzz fix 2026-06-01):
  This is an envelope morph, so the coarse ERB envelope shapes each source's
  own FINE STRUCTURE (excitation) rather than replacing it. Per frame:
    smooth_env = Fᵀ(FFᵀ+λI)⁻¹ · (F · mag)   (ERB envelope → linear freq)
    excitation = mag / smooth_env            (the fine harmonic/noise detail)
    morph the ERB envelopes (log domain), reconstruct the morphed smooth env,
    morph the excitation, then mag_out = morphed_env · morphed_excitation.
  At α=0/1 this is transparent (env·(mag/env)=mag). The earlier version rebuilt
  the full magnitude from the coarse envelope ALONE, discarding excitation; the
  lossy filterbank then spread tones into ERB-band-spaced sidebands that beat
  as ~86–97 Hz amplitude-modulation buzz (audible even at identity). The
  excitation-preserving form cut identity AM ~130×.

Numerical robustness:
  • ERB envelopes are interpolated in the LOG-magnitude domain (perceptual
    scaling; avoids spectral collapse on the way through the crossfade).
  • The filterbank pseudo-inverse uses TIKHONOV regularisation
    M_pinv = Fᵀ(FFᵀ+λI)⁻¹; λ stabilises the inversion against low-energy bins.
  • The excitation divisor (smooth_env) is floored relative to its own peak so
    the pinv's small/negative values can't amplify low-energy bins into spikes.
  • Reconstructed magnitudes are clamped to ≥ 0.

Implemented in the STFT_DOMAIN style (get_frame_fn → (i)->(mag, ph)), exactly
like vocoder.py, so it participates in IN-DOMAIN spectral blending when mixed
with other STFT-family algorithms. Implementing only a bare
morph() would fall into the audio-domain mixer branch. Implementing
get_frame_fn allows spectral blending.

Exposed parameters (UI code ERB → engine keys erb_*):
  erb_bands (20–80): number of ERB bands (lower = broader envelope, higher =
      finer timbral detail).
  erb_reg   (1e-5–1e-3): Tikhonov regularisation factor.
"""
import numpy as np

from .base import (MorphAlgorithm, ola, stft_analyze,
                   energy_match, energy_match_n, peak_locked_phase,
                   peak_locked_phase_n, corner_weight_track,
                   split_warp, param_track)
from engine.config import SR_TARGET


# Distinct regularisation values a modulated REG route may
# force. Each rung costs one n_bands x n_bands inverse, taken once per render
# rather than once per frame.
_REG_LADDER_MAX = 12

# ── Support-aware envelope blend ──────────────
#
# THE DEFECT. The ERB envelopes were blended in the log domain unconditionally:
#
#     erb_out = exp(SUM_j w_j * log(max(erb_j, 1e-8)))
#
# which is a GEOMETRIC MEAN, and a geometric mean is annihilated by any single
# near-zero factor. Measured per band at alpha 0.5, against the linear
# crossfade that is the correct answer when one side simply is not there:
#
#     A=1  B=1        geometric 1.000       linear 1.000      0.0 dB
#     A=1  B=0.1      geometric 0.316       linear 0.550     -4.8 dB
#     A=1  B=1e-4     geometric 0.010       linear 0.500    -34.0 dB
#     A=1  B=0        geometric 1e-4        linear 0.500    -74.0 dB
#
# So a band present in only ONE source is destroyed rather than carried. The
# +12 dB rescue cap cannot
# recover a 74 dB hole, and raising it would re-open the 1e4 floor-junk
# amplification that fix exists to prevent.
#
# THE FIX (owner ruling 2026-08-10, "support-aware blend approved"). Blend in
# the log domain where both sides genuinely carry the band, and fall toward the
# linear crossfade where one side does not.
#
# ⚠ THE TRANSITION MUST BE SMOOTH, and that is the whole design. A hard
# `where(supported, geometric, linear)` switch would step by up to 34 dB in one
# band on the frame a source crosses the threshold — a zipper, and a worse
# artefact than the collapse. `w` ramps over two decades instead, so a band
# drifting across the boundary glides.
#
# ⚠ ENDPOINT TRANSPARENCY IS PRESERVED FOR FREE, at any `w`: at alpha 0 the
# geometric and linear forms are BOTH exactly erb_a, so their blend is too.
# That is why the support weight can be chosen on perceptual grounds without
# risking the alpha=0/1 identity the whole engine is built on.
#
# Support is measured RELATIVE TO EACH SOURCE'S OWN PEAK BAND, so the rule is
# gain-invariant — the same principle transport.py's `_live_cdfs` uses, and for
# the same reason (an absolute floor makes quiet frames behave differently from
# loud ones).
_ERB_SUPPORT_LO = 1e-5      # weaker side at -100 dB of its own peak: pure linear
_ERB_SUPPORT_HI = 1e-3      # weaker side at  -60 dB of its own peak: pure log
_ERB_LOG_FLOOR = 1e-8


def _support_weight(erbs):
    """Per-band weight in [0, 1]: 1 where EVERY source carries the band.

    Driven by the weakest source's level relative to its own peak, ramped
    smoothly in the log domain between _ERB_SUPPORT_LO and _ERB_SUPPORT_HI.
    A source that is entirely silent has peak 0, contributes relative level 0
    everywhere, and therefore drives the weight to 0 in every band — which is
    exactly right: there is nothing to take a geometric mean with.
    """
    tiny = np.finfo(float).tiny
    rel = None
    for erb in erbs:
        peak = max(float(np.max(erb)), tiny)
        r = np.maximum(erb, 0.0) / peak
        rel = r if rel is None else np.minimum(rel, r)
    lo, hi = np.log(_ERB_SUPPORT_LO), np.log(_ERB_SUPPORT_HI)
    return np.clip((np.log(np.maximum(rel, tiny)) - lo) / (hi - lo), 0.0, 1.0)


def blend_erb_envelopes(erbs, weights):
    """Support-aware N-source ERB envelope blend.

    ONE implementation for the 2-way and 4-way paths. They previously carried
    the same expression written out twice, and duplicated math that must agree
    is this repo's recurring defect — the 2-way and 4-way silence policies in
    SMS drifted apart for exactly that reason.
    """
    geometric = np.exp(sum(
        w * np.log(np.maximum(e, _ERB_LOG_FLOOR))
        for e, w in zip(erbs, weights)))
    linear = sum(w * np.maximum(e, 0.0) for e, w in zip(erbs, weights))
    sup = _support_weight(erbs)
    # A band where every source is present must come out EXACTLY as it did
    # before this change — that is what makes "only one-sided bands moved" a
    # checkable claim rather than a hope. It holds here without a special
    # case: `sup` saturates at exactly 1.0 and 0.0, and for finite inputs
    # IEEE754 gives `1.0*g + 0.0*l == g` and `0.0*g + 1.0*l == l` exactly
    # (verified over 4e5 random magnitude pairs spanning 1e-30..1e30).
    #
    # ⚠ An explicit `np.where(sup >= 1.0, geometric, ...)` guard stood here
    # briefly. Falsification could not make its removal fail any test, which
    # was correct: it was a no-op dressed in a comment claiming it was
    # load-bearing, and a wrong comment is worse than the absent branch.
    return sup * geometric + (1.0 - sup) * linear


class ERBEnvelopeMorph(MorphAlgorithm):
    """Psychoacoustic ERB-band envelope transfer with regularised reconstruction."""

    def _build_filterbank(self, n_bands: int, nbins: int, sr: int):
        """Triangular ERB filterbank (n_bands × nbins). Bands are evenly
        spaced on the ERB-rate scale, converted back to Hz, then to FFT bins.
        """
        N = self.N

        # ERB rate: E = 21.4 * log10(0.00437 * f + 1)
        erb_min = 21.4 * np.log10(0.00437 * 0.0 + 1.0)
        erb_max = 21.4 * np.log10(0.00437 * (sr / 2.0) + 1.0)
        erb_edges = np.linspace(erb_min, erb_max, n_bands + 2)

        # Inverse: f = (10^(E/21.4) - 1) / 0.00437
        hz_pts = (10.0 ** (erb_edges / 21.4) - 1.0) / 0.00437
        bin_pts = np.floor((N + 1) * hz_pts / sr).astype(int)
        bin_pts = np.clip(bin_pts, 0, nbins - 1)

        fbank = np.zeros((n_bands, nbins))
        for m in range(1, n_bands + 1):
            start, mid, end = bin_pts[m - 1], bin_pts[m], bin_pts[m + 1]
            if start == mid or mid == end:
                continue
            fbank[m - 1, start:mid] = (np.arange(start, mid) - start) / (mid - start)
            fbank[m - 1, mid:end] = (end - np.arange(mid, end)) / (end - mid)
        return fbank

    def _bank(self, nbins, sr, nf):
        """Filterbank + regularised-pseudo-inverse ladder + per-frame reg track.

        Extracted from get_frame_fn 2026-08-03 so morph4 reads the SAME
        construction rather than a copy — duplicated math is this project's
        recurring defect. The body is unchanged, so the two-source path is
        byte-identical.
        """
        # ── Parameters ────────────────────────────────────────────────
        # bands clamped to a numerically safe range: at least 2 bands, and
        # never more than nbins-2 (a band per bin is meaningless and risks
        # an ill-conditioned filterbank). UI declares [20, 80]; the wider
        # internal clamp catches junk presets that slip past the UI.
        n_bands = max(2, min(int(self.alg_params.get('erb_bands', 40)), nbins - 2))
        # reg must be positive to keep (F Fᵀ + λI) invertible; clamp to a
        # sane window around the UI range.
        reg = float(self.alg_params.get('erb_reg', 1e-4))
        reg = min(max(reg, 1e-8), 1.0)

        # Filterbank — built once per render. BANDS is deliberately NOT a mod
        # destination (tier 3): it sets the matrix's SHAPE, so modulating it
        # would rebuild the filterbank itself every frame.
        fbank = self._build_filterbank(n_bands, nbins, sr)

        # ── REG as a per-frame mod destination ──────────
        # Tier 2 for the same reason as FORMANT's ORDER: reg does not appear
        # inside frame(), it appears inside a matrix inverse taken before the
        # loop. Per-frame it would mean an n_bands x n_bands inversion every
        # frame — cheap-ish at 40 bands, but it scales as bands^3 against a UI
        # range reaching 80, and it would be paid on every frame of every
        # render whether or not the value moved.
        #
        # Same ladder as FORMANT: resolve the deterministic track, invert once
        # per DISTINCT reg value, index per frame. Unrouted renders produce a
        # one-entry ladder and are byte-identical — the identical np.dot chain
        # on the identical scalar.
        #
        # The ladder is quantised in LOG space, not linear: reg is routed with
        # TARGET_MOD_KIND 'octave' precisely because it spans two decades, so
        # evenly-spaced linear rungs would bunch almost every level into the
        # top decade and leave the rest of the sweep unresolved.
        reg_at = param_track(self._mm, 'erb_reg', reg)
        reg_track = [reg_at(i, nf) for i in range(nf)]
        levels = sorted(set(reg_track))
        if len(levels) > _REG_LADDER_MAX:
            lo, hi = float(levels[0]), float(levels[-1])
            lg = np.linspace(np.log10(max(lo, 1e-12)), np.log10(max(hi, 1e-12)),
                             _REG_LADDER_MAX)
            levels = sorted(set(float(10.0 ** v) for v in lg))
            self.cfg.warnings.append(
                f'ERB: REG is modulated continuously; the regularised inverse '
                f'was computed at {len(levels)} log-spaced values between '
                f'{lo:.2e} and {hi:.2e} and the nearest is used per frame. '
                f'Regularisation is a smoothing term, so intermediate values '
                f'are not audibly distinct.')

            def _near(r):
                lr = np.log10(max(r, 1e-12))
                return min(levels, key=lambda L: abs(np.log10(max(L, 1e-12)) - lr))
            reg_track = [_near(r) for r in reg_track]
        _ffT = np.dot(fbank, fbank.T)
        _eye = np.eye(n_bands)
        pinv_ladder = {L: np.dot(fbank.T, np.linalg.inv(_ffT + L * _eye))
                       for L in levels}
        return fbank, pinv_ladder, reg_track

    def get_frame_fn(self, a, b, env, warp_fn=None):
        N, hop, win = self.N, self.hop, self.win
        nf = len(env)
        nbins = N // 2 + 1
        sr = SR_TARGET
        fbank, pinv_ladder, reg_track = self._bank(nbins, sr, nf)

        # Analyse both sources on the synthesis grid (n_frames=nf).
        fa = stft_analyze(a, N, hop, win, n_frames=nf)
        fb = stft_analyze(b, N, hop, win, n_frames=nf)
        # Side-aware onset-align warp (leader select)
        wa, wb = split_warp(warp_fn)

        def frame(i):
            alpha = float(env[i])
            # This frame's ladder rung. Exactly one entry when unrouted.
            fbank_pinv = pinv_ladder[reg_track[i]]
            mag_a, ph_a = self._frame_interp(fa, i, nf, wa)
            mag_b, ph_b = self._frame_interp(fb, i, nf, wb)

            # Linear magnitude → ERB-band envelopes.
            erb_a = np.dot(fbank, mag_a)
            erb_b = np.dot(fbank, mag_b)

            # ── Excitation-preserving reconstruction (buzz fix 2026-06-01) ──
            # An ERB envelope morph is an envelope TRANSFER: the coarse ERB
            # envelope shapes the source's own fine structure (excitation).
            # The previous code rebuilt the full magnitude from the coarse
            # envelope alone (`fbank_pinv · erb`), discarding the excitation;
            # the lossy filterbank then spread each tone into ERB-band-spaced
            # sidebands that BEAT as ~86–97 Hz amplitude modulation (audible
            # buzz, present even at identity). Preserving excitation reduced
            # AM by 130× at identity.
            #
            # Fix: reconstruct each source's SMOOTH linear envelope from its
            # ERB bands, extract excitation = mag / smooth_env, morph the ERB
            # envelopes (log domain, as before), and apply the morphed envelope
            # to the morphed excitation. At α=0/1 this is transparent
            # (env · (mag/env) = mag).
            #
            # Numerical guard: the Tikhonov pseudo-inverse can
            # produce very small OR negative envelope values around sparse
            # tones — floor the DIVISOR (not the quotient, which would break
            # endpoint transparency) at a small positive relative-to-peak
            # value so low-energy bins aren't amplified into screaming spikes.
            lin_env_a = np.dot(fbank_pinv, erb_a)
            lin_env_b = np.dot(fbank_pinv, erb_b)
            floor_a = max(1e-8, 1e-4 * float(np.max(lin_env_a)))
            floor_b = max(1e-8, 1e-4 * float(np.max(lin_env_b)))
            exc_a = mag_a / np.maximum(lin_env_a, floor_a)
            exc_b = mag_b / np.maximum(lin_env_b, floor_b)

            # Morph the ERB envelopes. The log domain prevents spectral
            # collapse WHERE BOTH SIDES CARRY THE BAND, and annihilates the
            # band where only one does — see `blend_erb_envelopes`, which is
            # shared with morph4 so the two paths cannot drift.
            erb_out = blend_erb_envelopes((erb_a, erb_b),
                                          (1.0 - alpha, alpha))
            env_out = np.maximum(np.dot(fbank_pinv, erb_out), 0.0)

            # Morph excitation, apply morphed envelope. At identity this
            # returns mag exactly.
            exc_out = (1.0 - alpha) * exc_a + alpha * exc_b
            mag_out = env_out * exc_out
            np.maximum(mag_out, 0.0, out=mag_out)   # magnitudes are non-negative
            mag_ref = (1.0 - alpha) * mag_a + alpha * mag_b
            ref_e = float(np.sum(mag_ref ** 2))
            out_e = float(np.sum(mag_out ** 2))
            if ref_e > 1e-18 and out_e > 1e-18:
                # Cap the
                # boost at +12 dB. When A and B occupy disjoint bands the
                # log-domain envelope collapses mid-morph, out_e → ~0, and an
                # unbounded sqrt(ref/out) (measured up to ~1e4) amplifies
                # near-floor excitation junk to full crossfade energy.
                # Attenuation stays unbounded — pulling an over-energetic
                # frame down is always safe.
                mag_out *= min(float(np.sqrt(ref_e / out_e)), 4.0)

            # Peak-locked phase (same convention as STFT / VOC / FMT).
            ph = peak_locked_phase(mag_a, ph_a, mag_b, ph_b, alpha)
            return mag_out, ph

        return frame

    def morph(self, a: np.ndarray, b: np.ndarray, env: np.ndarray,
              warp_fn=None) -> np.ndarray:
        # Head pre-roll (2026-09-07) — see base.HeadRoll.
        roll = self._head_roll(len(env))
        out = ola(self._to_ola_frame(self.get_frame_fn(
                      roll.pad(a), roll.pad(b), roll.env(env),
                      roll.warp(warp_fn))),
                  roll.nf, self.N, self.hop, self.win, self.out_n,
                  cancel=self.cfg.cancel,
                  warnings=self.cfg.warnings, alg_name='ERB',
                  pre_frames=roll.pre_f)
        return energy_match(out, a, b, env,
                            warnings=self.cfg.warnings, alg_name='ERB')

    def morph4(self, sources: dict, env_x, env_y) -> np.ndarray:
        """True simultaneous 4-way ERB envelope morph (2026-08-03).

        Every blend in the two-source frame is a weighted average, so the
        N-way form is the same expression with SUM_k w_k in place of the
        two-term lerp: the ERB envelopes average in the LOG domain (as
        before, to prevent spectral collapse), the excitations average
        linearly, and the phase comes from peak_locked_phase_n.

        Corner-exact: at weight (1,0,0,0) erb_out is that corner's own
        envelope and exc_out its own excitation, so env*(mag/env) returns
        its magnitude — the same transparency the two-source path has at
        alpha 0/1.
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
        nbins = N // 2 + 1
        sr = SR_TARGET
        keys = ('a', 'b', 'c', 'd')
        fbank, pinv_ladder, reg_track = self._bank(nbins, sr, nf)
        frames = {k: stft_analyze(sources[k], N, hop, win, n_frames=nf)
                  for k in keys}
        W, _ = corner_weight_track(env_x, env_y, keys)
        # Time-average over the CALLER's frames only: the pre-roll
        # frames all hold the t=0 XY position and would bias the
        # energy_match_n target toward the corner the render opens on.
        w_mean = (W[roll.pre_f:].mean(axis=0) if nf > roll.pre_f
                  else W.mean(axis=0))

        def frame(i):
            fbank_pinv = pinv_ladder[reg_track[i]]
            w = W[i]
            mags = []; phs = []; erbs = []; excs = []
            for k in keys:
                mag_k, ph_k = self._frame_interp(frames[k], i, nf, None)
                erb_k = np.dot(fbank, mag_k)
                lin_env_k = np.dot(fbank_pinv, erb_k)
                floor_k = max(1e-8, 1e-4 * float(np.max(lin_env_k)))
                mags.append(mag_k)
                phs.append(ph_k)
                erbs.append(erb_k)
                excs.append(mag_k / np.maximum(lin_env_k, floor_k))

            # Same support-aware blend as the 2-way path, same function.
            # A disjoint or silent CORNER used to annihilate every band the
            # other corners carried, weighted by nothing more than its own
            # presence in the bank.
            erb_out = blend_erb_envelopes(erbs, [w[j] for j in range(len(keys))])
            env_out = np.maximum(np.dot(fbank_pinv, erb_out), 0.0)
            exc_out = sum(w[j] * excs[j] for j in range(len(keys)))
            mag_out = env_out * exc_out
            np.maximum(mag_out, 0.0, out=mag_out)

            mag_ref = sum(w[j] * mags[j] for j in range(len(keys)))
            ref_e = float(np.sum(mag_ref ** 2))
            out_e = float(np.sum(mag_out ** 2))
            if ref_e > 1e-18 and out_e > 1e-18:
                # Same +12 dB boost cap as the two-source path: disjoint
                # corners collapse the log-domain envelope and an unbounded
                # sqrt(ref/out) would amplify near-floor junk.
                mag_out = mag_out * min(float(np.sqrt(ref_e / out_e)), 4.0)
            return mag_out, peak_locked_phase_n(mags, phs, w)

        out = ola(self._to_ola_frame(frame), nf, N, hop, win, self.out_n,
                  cancel=self.cfg.cancel, warnings=self.cfg.warnings,
                  alg_name='ERB-4WAY', pre_frames=roll.pre_f)
        return energy_match_n(out, [sources0[k] for k in keys], list(w_mean),
                              warnings=self.cfg.warnings, alg_name='ERB-4WAY')
