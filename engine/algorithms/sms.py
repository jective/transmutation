# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
SMS (Sinusoidal + Residual) Morph Algorithm  v0.7

Sinusoidal layer: top-N_PEAKS spectral peaks are shifted in frequency toward
the nearest peak in the other source, interpolated by alpha.  This moves
tonal/harmonic content across frequency during the morph.

Residual layer: non-peak bins (noise floor, breath, texture) are crossfaded
linearly without frequency shifting.

N_PEAKS controls peak count (more = finer detail, more CPU).
"""
import numpy as np
from numpy.fft import irfft

from .base import (MorphAlgorithm, ola, stft_analyze,
                   energy_match, energy_match_n, peak_locked_phase,
                   peak_locked_phase_n, corner_weight_track,
                   split_warp, param_track)
from .transport import (barycentre_dst, barycentre_interval, _coupling_of,
                        _exact_cdf, _interval_maps, _live_cdfs)


# Half-width of the region a peak OWNS. A Hann
# mainlobe spans ±2 bins; the old code treated the single argmax bin as "the
# sinusoid", which left 47.9% of a partial's energy (measured, N=2048) in the
# residual to be transported as noise while a full-strength copy was
# re-deposited at the migrated frequency — every partial rendered TWICE
# (the 526/574 Hz doublet on the 440x660 fixture).
_LOBE = 2


def _parabolic_offsets(mag, ks):
    """Sub-bin peak positions via 3-point parabolic interpolation, clamped to
    ±0.5 bin, for an ARRAY of integer bins at once. Integer-bin
    destinations quantised every migrated partial to the grid — up to
    ±10.8 Hz at N=2048. morph4 refines every peak of every corner per frame,
    so this is vectorised; `_parabolic_offset` below is the scalar view of
    the SAME math (one implementation, per this repo's duplicated-math rule)."""
    ks = np.asarray(ks, dtype=int)
    out = np.zeros(len(ks))
    ok = (ks > 0) & (ks < len(mag) - 1)
    if ok.any():
        k = ks[ok]
        y0 = np.asarray(mag, dtype=float)[k - 1]
        y1 = np.asarray(mag, dtype=float)[k]
        y2 = np.asarray(mag, dtype=float)[k + 1]
        den = y0 - 2.0 * y1 + y2
        good = np.abs(den) > 1e-12
        val = np.zeros(len(k))
        val[good] = np.clip(0.5 * (y0 - y2)[good] / den[good], -0.5, 0.5)
        out[ok] = val
    return out


def _parabolic_offset(mag, k):
    """Scalar wrapper over `_parabolic_offsets` — see there."""
    return float(_parabolic_offsets(mag, np.array([k]))[0])


def _nearest_peak(pool, queries):
    """For every value in `queries`, the nearest value in `pool`.

    Replaces `pool[np.argmin(np.abs(pool - q))]` evaluated once per query. That
    is O(len(pool)) per query and morph4 ran it for every peak of every corner
    against every OTHER corner — 4 x 4 x n_pk searches over n_pk elements per
    frame, i.e. O(n_pk**2) per corner pair, in Python. It is why SMS was the one
    engine whose true-4-way path cost MORE than its own cascade.
    A binary search makes it O(n log n + m log n).

    ⚠ TIE SEMANTICS ARE PRESERVED EXACTLY, and that is the whole reason this is
    not a two-line change. `np.argmin` returns the FIRST minimal index, so when
    a query sits exactly midway between two peaks the old code returned
    whichever came earlier in `pool`'s OWN order — and that order is not sorted:
    morph4 truncates the peak list by DESCENDING MAGNITUDE (`np.argsort(mag)
    [::-1][:n_pk]`), so "earlier" means "louder". Sorting for the search would
    have silently handed those ties to the lower-frequency peak instead. `order`
    carries each sorted element's original position so the tie resolves the way
    it always did.

    `pool` holds bin indices from `np.where`, so it can never contain
    duplicates, and therefore at most two elements can tie for nearest — the
    pair that brackets the query. Nothing outside that pair needs examining.
    """
    order = np.argsort(pool, kind='stable')
    sv = pool[order]
    last = len(sv) - 1
    pos = np.searchsorted(sv, queries)
    lo = np.clip(pos - 1, 0, last)
    hi = np.clip(pos, 0, last)
    d_lo = np.abs(sv[lo] - queries)
    d_hi = np.abs(sv[hi] - queries)
    pick_hi = d_hi < d_lo
    tie = d_hi == d_lo
    if tie.any():
        # Also covers the clamped ends, where lo == hi and the tie is with
        # itself: order[hi] < order[lo] is then False, so lo wins. Correct.
        pick_hi = pick_hi | (tie & (order[hi] < order[lo]))
    return np.where(pick_hi, sv[hi], sv[lo])


class SMSMorph(MorphAlgorithm):

    def get_frame_fn(self, a, b, env, warp_fn=None):
        """Core (i) -> (mag, ph) frame logic."""
        N, hop, win = self.N, self.hop, self.win
        nf      = len(env)
        # Analysis grid matched to synthesis grid — see base._stft_frames docstring
        fa      = stft_analyze(a, N, hop, win, n_frames=nf)
        fb      = stft_analyze(b, N, hop, win, n_frames=nf)
        nfa = len(fa); nfb = len(fb)
        nbins   = N // 2 + 1
        bins    = np.arange(nbins, dtype=float)
        N_PEAKS = int(self.alg_params.get('sms_peaks', 256))
        # PEAKS is time-varying when routed: the
        # sinusoid/residual split travels over the render. Integer-valued, so
        # param_track rounds, so the count STEPS under a fast modulator.
        # Slew limiting belongs outside the parameter resolver.
        peaks_at = param_track(self._mm,
                               'sms_peaks', N_PEAKS, to_int=True)
        # Residual transport strength. 1.0 = fuse the two noise
        # floors via the symmetric McCann warp (the Transport fix applied to the
        # residual); 0.0 = byte-identical legacy SMS (plain residual crossfade).
        ws      = float(np.clip(self.alg_params.get('sms_res_warp', 1.0), 0.0, 1.0))
        # Residual transport strength, likewise. 1.0 fuses
        # the two noise floors on the shared McCann quantile grid, 0.0 is the
        # byte-identical legacy crossfade, so a route sweeps between a fused
        # and a dyadic noise bed over the render.
        res_at = param_track(self._mm, 'sms_res_warp', ws)
        # The residual barycentre's
        # COUPLING. `sms_res_warp` says HOW MUCH of the shared-grid map to
        # apply; this says WHICH map. 'endpoint' (default, and what every
        # existing state, preset and render was made with) is the np.interp-on-
        # cumulative-sums construction below, which maps the END of each bin's
        # mass interval and therefore does not land the fused residual's first
        # moment where displacement interpolation requires. 'interval' is
        # transport.py's exact mass-interval coupling — IMPORTED, not restated;
        # SMS's residual has ridden transport's primitives and the
        # duplicated-math rule applies to the fix as much as to the defect.
        #
        # SMS reads its OWN key. It does not read `trn_coupling`: nothing else
        # in this engine reads another engine's alg_params (`sms_peaks`,
        # `sms_res_warp` are the pattern), and sharing one key would make TRN's
        # select silently retune SMS's noise bed. The PARSE is shared —
        # `transport._coupling_of` with the key passed in — so the two selects
        # cannot drift on what 'INTERVAL' spells.
        coupling = _coupling_of(self.alg_params, 'sms_coupling')
        # Side-aware onset-align warp (leader select)
        wa, wb = split_warp(warp_fn)

        def frame(i: int):
            alpha = float(env[i])
            n_pk  = peaks_at(i, nf)
            ws_i  = res_at(i, nf)
            # Float-frame interpolation (see base._frame_interp docstring)
            mag_a, ph_a = self._frame_interp(fa, i, nf, wa)
            mag_b, ph_b = self._frame_interp(fb, i, nf, wb)

            # Find top-N_PEAKS spectral peaks in each source (the sinusoidal layer).
            pk_a = np.zeros(nbins, bool); pk_b = np.zeros(nbins, bool)
            pk_a[1:-1] = (mag_a[1:-1] > mag_a[:-2]) & (mag_a[1:-1] > mag_a[2:])
            pk_b[1:-1] = (mag_b[1:-1] > mag_b[:-2]) & (mag_b[1:-1] > mag_b[2:])
            a_bins = np.where(pk_a)[0]; b_bins = np.where(pk_b)[0]
            if len(a_bins) > n_pk:
                a_bins = a_bins[np.argsort(mag_a[a_bins])[::-1][:n_pk]]
            if len(b_bins) > n_pk:
                b_bins = b_bins[np.argsort(mag_b[b_bins])[::-1][:n_pk]]
            af = a_bins.astype(float); bf = b_bins.astype(float)
            do_peaks = len(af) > 0 and len(bf) > 0

            # Residual layer. Previously the non-peak noise floor
            # was a plain bin-locked crossfade (1-a)*mag_a + a*mag_b, so BOTH source
            # noise floors survived at alpha=0.5 (a dyadic texture). Now each
            # residual is carried onto the shared McCann quantile grid - the SAME
            # symmetric transport as the Transport - so the textures FUSE.
            # The sinusoidal peaks are excluded here (they migrate separately,
            # below) only when they will actually migrate (do_peaks); otherwise the
            # full spectrum is transported. Endpoints stay byte-identical (a=0 ->
            # res_a, a=1 -> res_b) and ws=0 reduces to the exact legacy SMS frame
            # at every alpha (verified: res=mag off-peak, add-only peak deposit).
            # Exclude each peak's MAINLOBE
            # (±_LOBE bins), not just its argmax bin — see _LOBE. Offsets
            # that fall off the spectrum are skipped (not clamped) so the
            # exclusion and the migration below cover the same bins and
            # endpoints stay exact at the edges.
            res_a = mag_a.copy(); res_b = mag_b.copy()
            if do_peaks:
                for off in range(-_LOBE, _LOBE + 1):
                    ia = a_bins + off
                    res_a[ia[(ia >= 0) & (ia < nbins)]] = 0.0
                    ib = b_bins + off
                    res_b[ib[(ib >= 0) & (ib < nbins)]] = 0.0
            # ⚠ SILENCE GUARD. Without it this
            # frame path warps a LIVE source toward an EMPTY distribution.
            #
            # A digitally-silent residual makes `cumsum(res + 1e-10)` a
            # straight ramp — a UNIFORM distribution — so the surviving side's
            # quantile map drags its content toward flat. It is not a small
            # error: with silent A and harmonic B at alpha 0.5 and the shipped
            # sms_res_warp of 1.0, B's argmax bin moves 100 → 321. A silent
            # frame is a SUPPORTED workflow (a zero-padded short source, a
            # gap, lead-in silence — morph.py warns about it and
            # renders it anyway), so this fires in ordinary use.
            #
            # `barycentre_dst`'s docstring already states the contract in the
            # same breath — "NEVER WARP TOWARD AN EMPTY DISTRIBUTION" — and
            # this engine's OWN morph4 honours it via `_live_cdfs` (see the
            # gating note there, measured at centroid 3560 → 1242 Hz). The
            # 2-way frame path was the last unguarded transport in SMS.
            #
            # The remedy is the identity destination, exactly as transport.py's
            # two-source branch does it: the live side passes through unwarped
            # and the silent side contributes nothing. The BLEND law is
            # untouched, so a silent A still leaves `alpha * res_b` and the
            # frame still gets quieter — the guard is about the MAP, not the
            # mix.
            #
            # ⚠ The CDFs come from `_live_cdfs` too, not just the mask (owner
            # ruling 2026-08-10). This path used to build them with an
            # ABSOLUTE `1e-10` regulariser while `_live_cdfs` and transport's
            # own 2-way branch scale theirs with each source's peak. The
            # absolute form is unsuitable here because
            # it makes the CDF eps-dominated — hence GAIN-VARIANT, so the same
            # material renders differently at a different input level — for
            # frames whose peak is small. SMS's own morph4 has used the scaled
            # rule since 2026-08-03, so the two halves of one engine disagreed
            # about it. They no longer do, and there is one implementation of
            # the rule rather than two.
            cdfs, live, _ = _live_cdfs([res_a, res_b], bins)
            if live[0] and live[1]:
                if coupling == 'interval':
                    # `_interval_maps` returns the SAME thing this branch's
                    # `warped_map_a` / `warped_map_b` are — a destination
                    # coordinate per source bin, with `ws_i` and alpha already
                    # folded in — so the gather below is untouched. The mass it
                    # couples is the residual MAGNITUDE, matching this path's
                    # linear-magnitude blend law and the CDFs the endpoint
                    # branch builds (both from `res_*`, not `res_**2`).
                    #
                    # ⚠ `gather=True` IS LOAD-BEARING HERE, not a flag copied
                    # from the caller next door. The mainlobe exclusion above
                    # sets ~760 of 2049 bins to EXACTLY 0.0, so this path
                    # always hands the coupling a mass array full of holes;
                    # the raw map fills those holes with the identity, which
                    # makes it non-monotone, and `np.interp` below silently
                    # returns nonsense for a non-monotone `xp`. Measured on
                    # two band-limited noise beds at alpha 0.5 / warp 1: 18
                    # and 20 decreasing steps, and the fused residual's total
                    # magnitude collapsing to 17.0 against the endpoint
                    # path's 1431.6 — a 38.5 dB hole. See `_gather_fill`.
                    warped_map_a, warped_map_b = _interval_maps(
                        res_a, res_b, alpha, ws_i, bins, nbins, gather=True)
                else:
                    cdf_a, cdf_b = cdfs
                    warp_b       = np.interp(cdf_a, cdf_b, bins)
                    warped_map_a = (1 - ws_i) * bins + ws_i * ((1 - alpha) * bins + alpha * warp_b)
                    warp_a       = np.interp(cdf_b, cdf_a, bins)
                    warped_map_b = (1 - ws_i) * bins + ws_i * ((1 - alpha) * warp_a + alpha * bins)
                res_aw = np.interp(bins, warped_map_a, res_a)
                res_bw = np.interp(bins, warped_map_b, res_b)
            else:
                res_aw, res_bw = res_a, res_b
            mag_out = (1 - alpha) * res_aw + alpha * res_bw

            # Sinusoidal layer (reworked 2026-08-18): migrate
            # each peak's whole MAINLOBE toward its nearest counterpart and
            # deposit the alpha-weighted lobe there — the residual excludes
            # the same bins, so nothing renders twice. The travel distance
            # uses parabolically-refined sub-bin positions (kills the ±half-
            # bin detune of every migrated partial) but is anchored on the
            # INTEGER home bin — dst = ka + alpha*(nb_r - ka_r) — so alpha=0
            # lands every lobe bin back on itself exactly (frac 0) and the
            # endpoint restores mag_a bit-for-bit where the old single-bin
            # deposit did.
            def _migrate(bins_src, mag_src, refined_src, pool_f, pool_mag,
                         w_e, toward):
                for k in bins_src:
                    near = pool_f[np.argmin(np.abs(pool_f - k))]
                    near_r = near + _parabolic_offset(pool_mag, int(near))
                    k_r = k + refined_src.get(k, 0.0)
                    dst_c = k + toward * (near_r - k_r)
                    for off in range(-_LOBE, _LOBE + 1):
                        src = k + off
                        if src < 0 or src >= nbins:
                            continue
                        e = mag_src[src] * w_e
                        if e <= 0.0:
                            continue
                        dst = dst_c + off
                        bl = int(np.floor(dst)); frac = dst - bl
                        if 0 <= bl < nbins:
                            mag_out[bl] += e * (1.0 - frac)
                        if 0 <= bl + 1 < nbins:
                            mag_out[bl + 1] += e * frac

            if do_peaks:
                ref_a = {int(k): _parabolic_offset(mag_a, int(k))
                         for k in a_bins}
                ref_b = {int(k): _parabolic_offset(mag_b, int(k))
                         for k in b_bins}
                _migrate(a_bins, mag_a, ref_a, bf, mag_b,
                         (1.0 - alpha), alpha)
                _migrate(b_bins, mag_b, ref_b, af, mag_a,
                         alpha, (1.0 - alpha))

            # Phase on the WARPED spectra: the output
            # magnitude has moved, so phase from the RAW spectra handed a
            # migrated partial the phase of whatever noise sat at its
            # destination (verified: the output peak bin sat 49 dB below
            # both sources' own peaks). Gather each side's phase through
            # its own transport map — nearest-bin, never interpolated
            # (wrapped phase must not be averaged across bins) — and let
            # peak_locked_phase weigh the GATHERED magnitudes. At alpha=0
            # the A-side map is the identity and the B weight is zero, so
            # endpoints stay exact in audio; at ws=0 the maps are the
            # identity and this reduces to the raw-spectra rule.
            if live[0] and live[1]:
                pos_a = np.interp(bins, warped_map_a, bins)
                pos_b = np.interp(bins, warped_map_b, bins)
                ga = np.clip(np.rint(pos_a).astype(int), 0, nbins - 1)
                gb = np.clip(np.rint(pos_b).astype(int), 0, nbins - 1)
                ph = peak_locked_phase(
                    np.interp(bins, warped_map_a, mag_a), ph_a[ga],
                    np.interp(bins, warped_map_b, mag_b), ph_b[gb], alpha)
            else:
                ph = peak_locked_phase(mag_a, ph_a, mag_b, ph_b, alpha)
            return np.maximum(mag_out, 0), ph
        return frame

    def morph(self, a, b, env, warp_fn=None) -> np.ndarray:
        # Head pre-roll (2026-09-07) — see base.HeadRoll. energy_match keeps
        # the ORIGINAL a/b/env: the pre-roll is internal to the synthesis.
        roll = self._head_roll(len(env))
        out = ola(self._to_ola_frame(self.get_frame_fn(
                      roll.pad(a), roll.pad(b), roll.env(env),
                      roll.warp(warp_fn))),
                  roll.nf, self.N, self.hop, self.win, self.out_n,
                  cancel=self.cfg.cancel,
                  warnings=self.cfg.warnings, alg_name='SMS',
                  pre_frames=roll.pre_f)
        return energy_match(out, a, b, env,
                            warnings=self.cfg.warnings, alg_name='SMS')

    def morph4(self, sources: dict, env_x, env_y) -> np.ndarray:
        """True simultaneous 4-way SMS morph (2026-08-03).

        Both layers generalise without inventing anything:

        * RESIDUAL — the peak-excluded noise floors ride the same 1-D
          Wasserstein barycentre TRANSPORT uses (`barycentre_dst`, or
          `barycentre_interval` under `sms_coupling='interval'`), so all
          four floors FUSE onto one shared quantile grid instead of stacking.
          This half is literally shared code with transport.py.

        * SINUSOIDAL — a peak at bin p in corner k travels by
          SUM_{j != k} w_j * (nearest_peak_of_j(p)_refined - p_refined) and
          its whole MAINLOBE (±_LOBE bins, w_k-weighted) deposits at the
          destination; the residual excludes the same bins.
          The single-bin split rendered every
          partial twice, exactly as in the 2-way path before `db3876e`.
          At N=2 the travel sum is one term and this is exactly the
          two-source `_migrate` rule, so it remains a generalisation rather
          than a new correspondence policy — no assignment solver, and none
          of the hub/ghost failure modes fusion/correspondence.py records
          for Hungarian on this material.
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
        bins = np.arange(nbins, dtype=float)
        keys = ('a', 'b', 'c', 'd')
        n = len(keys)
        frames = {k: stft_analyze(sources[k], N, hop, win, n_frames=nf)
                  for k in keys}

        N_PEAKS = int(self.alg_params.get('sms_peaks', 256))
        peaks_at = param_track(self._mm,
                               'sms_peaks', N_PEAKS, to_int=True)
        ws = float(np.clip(self.alg_params.get('sms_res_warp', 1.0), 0.0, 1.0))
        res_at = param_track(self._mm, 'sms_res_warp', ws)
        # Same select as the 2-way path — see the long note in get_frame_fn.
        # The 4-way residual rides `barycentre_dst` (endpoint) or
        # `barycentre_interval` (interval), both imported from transport, so
        # the two SMS paths cannot disagree about the coupling any more than
        # they disagree about the silence rule.
        coupling = _coupling_of(self.alg_params, 'sms_coupling')

        W, _ = corner_weight_track(env_x, env_y, keys)
        # Time-average over the CALLER's frames only: the pre-roll
        # frames all hold the t=0 XY position and would bias the
        # energy_match_n target toward the corner the render opens on.
        w_mean = (W[roll.pre_f:].mean(axis=0) if nf > roll.pre_f
                  else W.mean(axis=0))

        def frame(i):
            w = W[i]
            n_pk = peaks_at(i, nf)
            ws_i = res_at(i, nf)

            mags = []; phs = []; pk_bins = []
            for k in keys:
                mag_k, ph_k = self._frame_interp(frames[k], i, nf, None)
                pk = np.zeros(nbins, bool)
                pk[1:-1] = ((mag_k[1:-1] > mag_k[:-2])
                            & (mag_k[1:-1] > mag_k[2:]))
                idx = np.where(pk)[0]
                if len(idx) > n_pk:
                    idx = idx[np.argsort(mag_k[idx])[::-1][:n_pk]]
                mags.append(mag_k); phs.append(ph_k); pk_bins.append(idx)

            # PER-CORNER peak gating.
            #
            # This was `do_peaks = all(len(idx) > 0 for idx in pk_bins)`: if ONE
            # of four corners had no detected peaks in a frame, the sinusoidal
            # layer was skipped for ALL FOUR and everything routed through the
            # residual. One quiet corner silenced three loud ones.
            #
            # It reduces correctly at N=2, where the two-source rule is the same
            # `and` — but morph4 is only ever N=4, and at N=4 `all()` is a much
            # stronger condition than it looks: a corner needs only to be
            # momentarily silent (a gap, a decay tail, a fade) to have no strict
            # local maximum, and it takes the whole frame's tonal layer with it.
            has_pk = [len(idx) > 0 for idx in pk_bins]

            # Exclude each peak's
            # MAINLOBE (±_LOBE bins), exactly as the 2-way frame path does —
            # the single-bin exclusion left ~48% of every partial's energy in
            # the residual to ride the barycentre as noise while a full copy
            # was deposited at the migrated frequency. Offsets that fall off
            # the spectrum are skipped, not clamped, so the exclusion and the
            # lobe deposit below cover the same bins.
            residuals = []
            for j in range(n):
                r = mags[j].copy()
                if has_pk[j]:
                    for off in range(-_LOBE, _LOBE + 1):
                        ii = pk_bins[j] + off
                        r[ii[(ii >= 0) & (ii < nbins)]] = 0.0
                residuals.append(r)

            # ⚠ The same corner isolation applies here.
            #
            # This was `cdfs = [cumsum(r + 1e-10) / ...]` for every corner and
            # `live = [True] * n`, unconditionally. `barycentre_dst`'s docstring
            # states the contract it was breaching in the same breath: "the
            # destination map renormalises over the LIVE sources only — NEVER
            # WARP TOWARD AN EMPTY DISTRIBUTION". TRN honours it via
            # `_live_cdfs`; SMS hardcoded the mask.
            #
            # The consequence is not subtle. A silent corner's residual is all
            # zeros, so `cumsum(0 + 1e-10)` is a straight ramp — a UNIFORM
            # distribution — and the barycentre then warps all three live
            # corners toward flat, weighted by the dead corner's share.
            # MEASURED, three identical live corners plus one silent at weight
            # 0.25: output spectral centroid 1242 Hz against the source's 3560,
            # i.e. 35%. With four identical corners it is 3558 — 0.9995 of the
            # source — so the transparency is otherwise exact and this was the
            # whole error.
            #
            # `_live_cdfs` is IMPORTED from transport, not restated: it is the
            # same silence rule, scaled per-source so the mapping stays
            # gain-invariant, and duplicated math that must agree is this
            # repo's recurring defect. Mass still blends with the ORIGINAL
            # weights below, so a silent corner still makes the frame quieter —
            # exactly as the two-source silence branch does.
            cdfs, live, _scale = _live_cdfs(residuals, bins)
            if coupling == 'interval':
                # Exact CDFs of the LIVE corners' residual MAGNITUDE (no
                # regulariser — the interval construction never inverts a CDF,
                # see transport's interval block comment), then the weighted
                # quantile-function average on their common refinement.
                # `barycentre_interval` folds `ws_i` in itself, because its
                # destination is per-PIECE; the per-bin mean it returns is what
                # this path's gather needs, and it is the same object the
                # endpoint `wm` below approximates.
                ex = [(_exact_cdf(residuals[j]) if live[j] else None)
                      for j in range(n)]
                # `gather=True` for the same reason as the 2-way path: the
                # mainlobe exclusion leaves every corner's residual full of
                # exact zeros, and the gather below inverts this map with
                # np.interp. See `_gather_fill`.
                dst = barycentre_interval(ex, residuals, live, list(w), ws_i,
                                          bins, nbins, gather=True)[3]
            else:
                dst = barycentre_dst(cdfs, live, list(w), bins)

            mag_out = np.zeros(nbins)
            maps = [None] * n            # kept for the phase gather below
            for j in range(n):
                if dst[j] is None:
                    continue
                wm = dst[j] if coupling == 'interval' else \
                    (1.0 - ws_i) * bins + ws_i * dst[j]
                maps[j] = wm
                mag_out += w[j] * np.interp(bins, wm, residuals[j])

            # The migration matches the
            # 2-way rework commit-for-commit. Travel distance comes from
            # parabolically-refined sub-bin positions but is ANCHORED on the
            # integer home bin — dst = p + SUM_{q != j} w[q]*(near_q_r - p_r)
            # — so a corner-pure frame (its weight 1, every other 0) has zero
            # travel and every lobe bin lands back on itself with frac 0,
            # restoring that corner's spectrum exactly where the residual
            # excluded it. At N=2 the travel sum is one term and this IS the
            # 2-way rule `dst_c = k + toward*(near_r - k_r)`. The whole
            # MAINLOBE rides along (offsets that fall off the spectrum are
            # skipped, matching the exclusion above), so nothing renders
            # twice — the defect was a full-strength single-bin copy on top
            # of ~48% of the partial left behind in the residual.
            if any(has_pk):
                fpk = [idx.astype(float) for idx in pk_bins]
                # Refined positions per corner, and a sorted lookup so a
                # nearest-peak RESULT (a bin value from fpk[q]) can be mapped
                # to its refined position without a Python-level loop.
                rf = [fpk[j] + _parabolic_offsets(mags[j], pk_bins[j])
                      if has_pk[j] else fpk[j] for j in range(n)]
                lookup = []
                for j in range(n):
                    o = np.argsort(fpk[j], kind='stable')
                    lookup.append((fpk[j][o], rf[j][o]))
                # Corners that can CONTRIBUTE a destination: they carry weight
                # and they have peaks to be nearest to. A corner with no peaks
                # has no tonal content to migrate toward, so it is excluded from
                # the correspondence rather than allowed to vote for "stay put".
                contrib = [q for q in range(n) if w[q] > 0.0 and has_pk[q]]
                # ⚠ RENORMALISATION IS LOAD-BEARING HERE, and it was not needed
                # before. The corner weights are bilinear and sum to 1 over all
                # four, so the old sum over positive-weight corners was already
                # normalised and needed no divisor. Excluding a peakless corner
                # breaks that: its weight drops out and the destination — which
                # is a BIN INDEX, not a ratio — would collapse toward bin 0.
                # Every peak in the frame would migrate to DC.
                w_contrib = sum(w[q] for q in contrib)
                # Only divide when gating actually excluded something. When
                # every weighted corner has peaks the divisor is mathematically
                # 1.0, but a float sum of four bilinear weights is not reliably
                # exactly 1.0, and dividing by 0.9999999999999999 would break
                # the bit-identity this path had at 324348b.
                renorm = not all(has_pk[q] for q in range(n) if w[q] > 0.0)
                for j in range(n):
                    if w[j] <= 0.0 or not has_pk[j]:
                        continue
                    # The TRAVEL for every peak of corner j at once:
                    #   d(p) = p + SUM_{q in contrib, q != j} w[q]*(near_q_r - p_r)
                    # renormalised over w_contrib when gating excluded a
                    # corner — algebraically identical to renormalising the
                    # old absolute-destination sum (expand: the w[j]*p term
                    # is what anchoring folds away). The q loop keeps its
                    # original order and the running sum starts at 0.0: float
                    # addition is not associative and determinism is pinned.
                    pj = fpk[j]
                    pj_r = rf[j]
                    travel = np.zeros(len(pj))
                    for q in contrib:
                        if q == j:
                            continue
                        near = _nearest_peak(fpk[q], pj)
                        sk, sref = lookup[q]
                        near_r = sref[np.searchsorted(sk, near)]
                        travel += w[q] * (near_r - pj_r)
                    if renorm and w_contrib > 0.0:
                        travel /= w_contrib
                    # The SPLAT stays a sequential Python loop, deliberately.
                    # Two lobes can land on the same bin, so this is an
                    # accumulation, and np.add.at would re-order the
                    # additions. O(n_pk * (2*_LOBE+1)), still not the hot
                    # part. Out-of-range bins are SKIPPED, not clamped,
                    # mirroring the exclusion above and the 2-way `_migrate`.
                    for t, p in enumerate(pk_bins[j]):
                        d = p + travel[t]
                        for off in range(-_LOBE, _LOBE + 1):
                            src = p + off
                            if src < 0 or src >= nbins:
                                continue
                            e = mags[j][src] * w[j]
                            if e <= 0.0:
                                continue
                            dd = d + off
                            bl = int(np.floor(dd)); frac = dd - bl
                            if 0 <= bl < nbins:
                                mag_out[bl] += e * (1.0 - frac)
                            if 0 <= bl + 1 < nbins:
                                mag_out[bl + 1] += e * frac

            # Phase on the WARPED spectra (as in the 2-way path):
            # the output magnitude has moved through each corner's residual
            # map, so phase from the RAW spectra would hand a migrated bin
            # the phase of whatever sat at its destination. Gather each
            # corner's phase through its own map — nearest-bin, never
            # interpolated (wrapped phase must not be averaged across bins)
            # — and let peak_locked_phase_n weigh the GATHERED magnitudes.
            # A dead-residual corner keeps the identity map (raw), exactly
            # as the 2-way else-branch does; at ws=0 every map IS the
            # identity and this reduces to the raw-spectra rule.
            g_mags = []; g_phs = []
            for j in range(n):
                if maps[j] is None:
                    g_mags.append(mags[j]); g_phs.append(phs[j])
                else:
                    gj = np.clip(np.rint(np.interp(bins, maps[j], bins))
                                 .astype(int), 0, nbins - 1)
                    g_mags.append(np.interp(bins, maps[j], mags[j]))
                    g_phs.append(phs[j][gj])
            return (np.maximum(mag_out, 0.0),
                    peak_locked_phase_n(g_mags, g_phs, w))

        out = ola(self._to_ola_frame(frame), nf, N, hop, win, self.out_n,
                  cancel=self.cfg.cancel, warnings=self.cfg.warnings,
                  alg_name='SMS-4WAY', pre_frames=roll.pre_f)
        return energy_match_n(out, [sources0[k] for k in keys], list(w_mean),
                              warnings=self.cfg.warnings, alg_name='SMS-4WAY')
