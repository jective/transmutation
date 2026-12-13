# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Spectral Transport (CDF Frequency-Axis Warp) Morph Algorithm  v0.7

Computes the cumulative spectral energy distribution (CDF) of each source
from its mean spectrum.  By inverting one CDF against the other, a warp
map is derived: for each bin in A, where is the equivalent-energy position
in B?  During morphing, A's frequency axis is warped toward B's by alpha,
producing genuine timbral character transfer rather than bin-by-bin crossfade.

WARP_STRENGTH (0–1) scales the warp map.  At 0 the result is a plain
crossfade; useful for dialling in the effect when mixing algorithms.
"""
import numpy as np
from numpy.fft import irfft
import traceback

from engine.config import SR_TARGET, NORM_FLOOR_FACTOR

from .base import (MorphAlgorithm, ola, stft_analyze, stft_analyze_if,
                   energy_match, energy_match_n, peak_locked_phase,
                   peak_locked_phase_n, corner_weight_track, RenderAborted,
                   split_warp, param_track, idx_f, circ_lerp,
                   BAD_FRAME_LIMIT, NonFiniteRenderError, _warn_repaired)
# The IF prototype's blend rule is STFT's, deliberately: the whole reason to
# build this path is that STFT — the only engine that ACCUMULATES phase — is
# also the least phasey at alpha 0.5 (0.160 vs TRANSPORT's 0.385 on the steady
# harmonic fixture). Import the primitive rather than restate it; a second copy
# of _blend_if is exactly the duplicated-math defect this branch keeps hitting.
# No cycle: stft.py imports only from .base, and __init__ loads it first.
from .stft import _blend_if


# ── Energy Transport helpers (spec TRANSPORT_ENERGY_MODE 2026-07-12) ──────────
#
# The Magnitude Warp path (below, unchanged) samples a magnitude DENSITY at
# warped coordinates (np.interp), which does not account for the local
# expansion/compression of the frequency axis — power is silently created or
# destroyed where regions stretch or converge. Energy Transport instead treats
# per-bin spectral POWER as transported mass: every source bin's original power
# is conservatively splatted onto its fractional destination, so total power is
# preserved by construction and only redistributed. This is the practical 1-D
# Jacobian/density correction. It is an additive creative mode, NOT a correction
# of Magnitude — different partial balance, not automatically better.

# Silence is judged RELATIVE to the louder source in the frame (scale-free), so
# the policy behaves identically at any input gain. A side whose frame power is
# below this fraction of the frame's peak power is treated as effectively empty.
_TRN_SILENCE_REL = 1e-12


def _splat_weights(power, dst, nbins):
    """The linear-splat decomposition every deposit shares: which two output
    bins each source bin lands between, and how much of its `power` goes to
    each. Factored out (2026-08-16) so the IF path deposits its transported
    instantaneous frequency with the SAME weights that carried the power —
    two copies of this arithmetic is how the mask-grid mismatch happened.
    """
    left = np.clip(np.floor(dst).astype(np.intp), 0, nbins - 1)
    right = np.minimum(left + 1, nbins - 1)
    frac = np.clip(dst - left, 0.0, 1.0)
    return left, right, power * (1.0 - frac), power * frac


def _splat_mean_field(left, right, w_left, w_right, field, dep_power, nbins,
                      default):
    """Deposited-power-weighted MEAN of a linear per-source-bin `field` (here:
    transported IF in radians/hop) onto the destination grid.

    Bins that receive negligible power get `default` rather than 0/0: an
    empty bin's IF is not "zero advance", it is "no information", and a
    zero would park the accumulator while the bin's neighbours advance —
    then jump when the bin next receives energy. The nominal advance
    omega_exp is the honest answer there and is what stft_analyze_if
    itself assumes for frame 0.
    """
    num = (np.bincount(left, weights=w_left * field, minlength=nbins)
           + np.bincount(right, weights=w_right * field, minlength=nbins))
    scale = float(np.max(dep_power)) if dep_power.size else 0.0
    live = dep_power > max(scale, np.finfo(float).tiny) * 1e-12
    return np.where(live, num / np.where(live, dep_power, 1.0), default)


def _splat_power_phase(power, dst, cos_p, sin_p, nbins):
    """Conservatively deposit `power` (and its phase, carried as pre-computed
    cos/sin components) from each source bin onto its fractional destination
    `dst`, splitting between the two adjacent output bins by the fractional
    part. Returns (deposited_power, deposited_phase).

    Conservation: every input bin contributes exactly all of its power, so
    sum(deposited_power) == sum(power) within float tolerance (the discrete
    equivalent of the density/Jacobian correction). Phase at each destination
    is the deposited-power-weighted circular mean of its contributors; bins
    that receive negligible power arctan2(0,0)=0 → phase 0 (their magnitude is
    negligible too, so this is deterministic and inaudible).

    Vectorised via np.bincount — no Python loop over FFT bins.
    """
    left, right, w_left, w_right = _splat_weights(power, dst, nbins)
    dep_power = (np.bincount(left, weights=w_left, minlength=nbins)
                 + np.bincount(right, weights=w_right, minlength=nbins))
    px = (np.bincount(left, weights=w_left * cos_p, minlength=nbins)
          + np.bincount(right, weights=w_right * cos_p, minlength=nbins))
    py = (np.bincount(left, weights=w_left * sin_p, minlength=nbins)
          + np.bincount(right, weights=w_right * sin_p, minlength=nbins))
    dep_phase = np.arctan2(py, px)
    # Anti-phase convergence: two ~equal-power contributors
    # at phases 0 and π splatting onto one bin leave dep_power large but the
    # circular resultant ≈ 0 — the mean is genuinely undefined and arctan2 of
    # the residual rounding noise would be a FRAGILE non-zero angle. Pin those
    # bins (and the negligible-power bins the spec already allows) to a stable
    # 0. Power is conserved by design either way; the fusion synth re-conditions
    # phase downstream. Threshold is relative to the bin's own deposited power.
    resultant = np.hypot(px, py)
    dep_phase[resultant <= 1e-9 * (dep_power + np.finfo(float).tiny)] = 0.0
    return dep_power, dep_phase


def _energy_maps(p_a, p_b, alpha, ws, bins, nbins):
    """Symmetric-McCann destination coordinate per source bin, ENERGY domain.

    ⚠ This is the ENDPOINT coupling (trn_coupling='endpoint', the default and
    the only behaviour before 2026-09-07). It does
    NOT preserve the displacement barycentre's first moment — it maps the END
    of each bin's mass interval, not the interval. It is kept, unchanged and
    byte-pinned, because it is what every existing state, preset and render
    was made with; `_interval_coupling` below is the corrected alternative.

    Both live by contract (callers run the silence policy first). Extracted
    verbatim 2026-08-16 so the IF prototype warps its instantaneous
    frequencies through the SAME map that carries the power — byte identity
    of the established path is pinned by test_transport_if_2026_08_16.

    Regulariser SCALES with each side's own peak power (an
    absolute floor of 1.0 made the CDF eps-dominated — hence gain-variant and
    able to smear the loud side — for quiet frames whose peak power < 1). The
    tiny floor only prevents eps==0 for a live-but-vanishing side; a truly
    silent side never reaches here. Mapping-only: the regulariser is NOT
    deposited into the transported output mass.
    """
    _tiny = np.finfo(float).tiny
    eps_a = max(float(np.max(p_a)), _tiny) * 1e-12
    eps_b = max(float(np.max(p_b)), _tiny) * 1e-12
    cdf_a = np.cumsum(p_a + eps_a); cdf_a /= cdf_a[-1]
    cdf_b = np.cumsum(p_b + eps_b); cdf_b /= cdf_b[-1]

    map_a_to_b = np.interp(cdf_a, cdf_b, bins)   # A bin → B equal-power quantile
    map_b_to_a = np.interp(cdf_b, cdf_a, bins)   # B bin → A equal-power quantile

    # Symmetric McCann intermediate: both masses land on the shared grid.
    target_a = (1.0 - alpha) * bins + alpha * map_a_to_b
    target_b = (1.0 - alpha) * map_b_to_a + alpha * bins
    dst_a = (1.0 - ws) * bins + ws * target_a
    dst_b = (1.0 - ws) * bins + ws * target_b
    # Defensive finiteness + clamp (live/live maps are finite by construction).
    dst_a = np.clip(np.where(np.isfinite(dst_a), dst_a, bins), 0.0, nbins - 1.0)
    dst_b = np.clip(np.where(np.isfinite(dst_b), dst_b, bins), 0.0, nbins - 1.0)
    return dst_a, dst_b


def _magnitude_maps(mag_a, mag_b, alpha, ws_i, bins):
    """Destination coordinate per source bin, MAGNITUDE domain.

    ⚠ ENDPOINT coupling, same defect and same standing as `_energy_maps` —
    see the note there and the interval block comment below.

    Extracted verbatim from _magnitude_frame_fn 2026-08-16 (same reason as
    _energy_maps). ⚠ The expressions are byte-sensitive: this path carries a
    standing byte-identity contract (see the NO-CLAMP note in
    _magnitude_frame_fn), so the arithmetic — including the int `1` literals
    and the operand order — is reproduced exactly, not tidied.
    """
    cdf_a = np.cumsum(mag_a + 1e-10); cdf_a /= cdf_a[-1]
    cdf_b = np.cumsum(mag_b + 1e-10); cdf_b /= cdf_b[-1]

    # Optimal Transport map for this frame:
    # for each bin in A, find the B-bin that holds A's quantile.
    warp_b = np.interp(cdf_a, cdf_b, bins)
    target_warp = (1 - alpha) * bins + alpha * warp_b
    warped_map = (1 - ws_i) * bins + ws_i * target_warp

    warp_a = np.interp(cdf_b, cdf_a, bins)  # B bin -> A's equal-quantile bin
    target_warp_b = (1 - alpha) * warp_a + alpha * bins
    warped_map_b = (1 - ws_i) * bins + ws_i * target_warp_b
    return warped_map, warped_map_b


# ── Interval coupling (trn_coupling='interval', 2026-09-07) ──────────────────
#
# WHY. `_energy_maps` above maps
# each source bin through `np.interp(cdf_a, cdf_b, bins)`. A discrete CDF value
# is the END of that bin's mass interval, so this asks "which B coordinate
# holds A's cumulative total up to and INCLUDING bin j" and then moves ALL of
# bin j's mass there — the interval (cdf_a[j-1], cdf_a[j]] is never transported,
# only its right endpoint is. The +eps regulariser compounds it by letting a
# delta's endpoint resolve back into low-density tails, including its own bin.
#
# THE INVARIANT that catches it is independent of this or any implementation:
# for ANY coupling (X, Y), displacement interpolation is Z = (1-a)X + aY, so
# linearity of expectation forces E[Z] = (1-a)E[X] + a E[Y]. Measured on the
# test fixture (FFT 4096, hop 512, ENERGY, WARP 1, alpha 0.5, equal-power
# windowed tones at bins 100 and 300, 841 frames): the ENDPOINT path's output
# power centroid sits +89.72 Hz above the required value, in BOTH source
# orderings; at bins 20/40 it is +8.97 Hz. In the exact two-delta fixture
# (bins 20 and 40) half the mass lands at bin 30 and half STAYS at bin 40,
# where all of it belongs at 30.
#
# ⚠ A power crossfade satisfies this invariant trivially (measured 1e-10 Hz by
# the control), so passing it is NECESSARY, NOT SUFFICIENT — it
# says the correspondence is admissible, not that it is the optimal one.
#
# THE FIX. Couple mass INTERVALS. Take the common refinement of the two
# normalised CDFs: every breakpoint of either CDF cuts a piece, each piece lies
# wholly inside exactly one A bin and one B bin, and the monotone (= optimal,
# for any convex ground cost in 1-D) coupling sends that piece's mass from A's
# bin j to B's bin k. Displacement interpolation then puts it at
# (1-alpha)j + alpha k. This is exact, not iterative, and it is the same object
# `barycentre_dst`'s docstring describes — the weighted average of quantile
# FUNCTIONS — computed on the quantile axis instead of sampled through interp.
#
# NO REGULARISER HERE, deliberately. The +eps in `_energy_maps`/`_live_cdfs`
# exists because `np.interp` needs a strictly increasing `xp`: a flat CDF run
# (a stretch of zero-power bins) has no invertible map. The interval
# construction never inverts anything — a zero-mass bin simply owns no piece,
# which is the correct answer — so the regulariser has nothing to fix and its
# "mapping-only, never deposited" rule is satisfied by its absence. The same
# gain-invariance holds: everything downstream of the normalised CDF is
# scale-free.
#
# COST. Two searchsorteds and a union over <= 2*nbins pieces per frame, all
# vectorised — no Python loop over bins.


def _exact_cdf(mass):
    """Normalised CDF of a non-negative mass array, with NO regulariser.

    Caller guarantees a positive total (every caller runs the silence policy
    first). `c[-1]` is divided by itself, so the last breakpoint is exactly
    1.0 and `np.searchsorted` can never run off the end.
    """
    c = np.cumsum(np.maximum(np.asarray(mass, dtype=float), 0.0))
    return c / c[-1]


def _interval_pieces(cdfs):
    """Common refinement of a list of normalised CDFs.

    Returns `(mass, idx)`: `mass[i]` is the probability mass of the i-th piece
    of the refinement, and `idx[n][i]` is the bin of the n-th source that owns
    that piece. A piece lies wholly inside one bin of EVERY source, which is
    what makes the coupling exact.

    `searchsorted(c, t, 'left')` is the first index whose CDF value reaches
    `t`, i.e. the bin whose half-open mass interval `(c[j-1], c[j]]` contains
    the piece. Vectorised: O(m log n), no Python loop over bins.
    """
    t = cdfs[0]
    for c in cdfs[1:]:
        t = np.union1d(t, c)
    t = t[t > 0.0]
    mass = np.diff(np.concatenate(((0.0,), t)))
    n = len(cdfs[0])
    idx = [np.clip(np.searchsorted(c, t, side='left'), 0, n - 1) for c in cdfs]
    return mass, idx


def _piece_mass(pmass, src, mass, nbins):
    """Absolute mass each piece carries for ONE source.

    ⚠ The coupling decides WHERE mass goes; the SOURCE ARRAY decides how
    much. `pmass` comes from differencing a normalised cumsum, which does not
    return the original bin masses to the last bit — measured 1.7e-10 relative
    on a 2049-bin noise spectrum, enough to break the exact "ws=0 is a power
    crossfade" contract. So the pieces of bin j are rescaled to sum to exactly
    `mass[j]`. This is a within-bin reweighting only: every piece keeps its own
    destination, so the correspondence is untouched, and the per-bin total is
    now exact by construction.

    A bin whose pieces collapsed to zero width in float (its mass is below the
    ULP of the running cumsum) transports nothing — that mass is smaller than
    the rounding error being fixed here.
    """
    den = np.bincount(src, weights=pmass, minlength=nbins)
    live = den > 0.0
    scale = np.where(live, np.asarray(mass, dtype=float)
                     / np.where(live, den, 1.0), 0.0)
    return pmass * scale[src]


def _gather_fill(mean, live, bins):
    """Make a per-bin destination map safe for a GATHER (`np.interp(bins, map,
    mag)`), by giving the mass-less bins a monotone destination instead of the
    identity one.

    ⚠ WHY THIS EXISTS. When giving the SMS residual
    the interval coupling, `_mean_dst`'s identity fill is the right answer for
    a MAP — a bin owning no mass transports nothing, and inventing a
    destination for it would be inventing mass — and it is harmless for the
    ENERGY splat, which never reads the map at a mass-less bin. A GATHER reads
    it at EVERY bin, and it requires a non-decreasing `xp`. Identity-filling a
    RUN of mass-less bins between two warped live bins breaks that: the map
    walks out to the warped values, drops back to the identity, and climbs
    again.

    MEASURED, SMS's residual (its mainlobe exclusion sets ~760 of 2049 bins to
    EXACTLY zero, so this is its ordinary case, not an edge one), two
    band-limited noise beds at alpha 0.5 / warp 1: the raw map has 18 and 20
    decreasing steps, and the gathered fused residual's total magnitude
    collapses from 1431.6 (endpoint) to 17.0 — a 38.5 dB hole. Filled: 576.3,
    and the fused centroid's error against the barycentric target improves
    from -31.2 bins (endpoint) to -20.4 (interval), where the raw map gave
    +70.8.

    A run of mass-less bins may take ANY monotone path between its live
    neighbours — nothing is transported along it — so linear interpolation
    between them is the least-committal choice, and `maximum.accumulate` pins
    the guarantee rather than trusting it. On material with no exactly-zero
    bins every bin is live and this is a bit-exact NO-OP (measured: full-band
    and 180 dB-dynamic-range noise pairs both report 0 mass-less bins), which
    is why the established magnitude paths can adopt it without their renders
    moving.
    """
    if live.all():
        return mean
    if not live.any():
        return np.array(bins, dtype=float, copy=True)
    return np.maximum.accumulate(np.interp(bins, bins[live], mean[live]))


def _mean_dst(wts, src, dst, bins, nbins, gather=False):
    """Per-source-bin, mass-weighted MEAN of a per-piece destination.

    This is the per-bin map the interval path hands to `_transport_if` (so the
    IF warps through the same correspondence that carries the power) and to the
    MAGNITUDE domain's density gather. Bins that own no mass keep the identity
    coordinate — they transport nothing, so any other answer would be
    inventing a destination for mass that does not exist.

    ⚠ It preserves the FIRST MOMENT exactly: sum_j mass_j * mean_dst[j]
    equals sum_i wts_i * dst_i by construction, so a splat driven by this map
    lands the barycentre in the same place as the exact per-piece splat.

    `gather=True` asks instead for the map a GATHER can consume — same live
    bins, monotone fill across the mass-less runs. See `_gather_fill`. The
    first-moment identity above is untouched by it: it only rewrites bins whose
    weight in that sum is zero.
    """
    num = np.bincount(src, weights=wts * dst, minlength=nbins)
    den = np.bincount(src, weights=wts, minlength=nbins)
    live = den > 0.0
    mean = np.where(live, num / np.where(live, den, 1.0), bins)
    return _gather_fill(mean, live, bins) if gather else mean


def _interval_coupling(mass_a, mass_b, alpha, ws, bins, nbins, gather=False):
    """Exact monotone mass-interval coupling of two 1-D mass distributions.

    `mass_a`/`mass_b` are POWER in the ENERGY domain and MAGNITUDE in the
    magnitude domain — the construction is generic in what it calls mass.

    Returns `(ja, wa, dst_a, kb, wb, dst_b, mean_a, mean_b)`:
      * `ja[i]`/`kb[i]` the A bin and B bin that own piece i,
      * `wa[i]`/`wb[i]` the ABSOLUTE mass that piece carries from A and from B
        (see `_piece_mass` for why these are not one shared array),
      * `dst_a`/`dst_b` the warped destination coordinate of that piece's mass
        coming from A and from B,
      * `mean_a`/`mean_b` the per-source-bin mass-weighted mean destination.

    The displacement-interpolation point of piece i is z = (1-alpha)ja + alpha
    kb; WARP_STRENGTH then blends each side from its own bin toward z, exactly
    as `_energy_maps` does — so ws=0 is still a plain power crossfade and
    alpha 0/1 still collapse the corresponding map to the identity.
    """
    cdf_a = _exact_cdf(mass_a)
    cdf_b = _exact_cdf(mass_b)
    pmass, (ja, kb) = _interval_pieces([cdf_a, cdf_b])
    z = (1.0 - alpha) * ja + alpha * kb
    dst_a = np.clip((1.0 - ws) * ja + ws * z, 0.0, nbins - 1.0)
    dst_b = np.clip((1.0 - ws) * kb + ws * z, 0.0, nbins - 1.0)
    wa = _piece_mass(pmass, ja, mass_a, nbins)
    wb = _piece_mass(pmass, kb, mass_b, nbins)
    return (ja, wa, dst_a, kb, wb, dst_b,
            _mean_dst(wa, ja, dst_a, bins, nbins, gather),
            _mean_dst(wb, kb, dst_b, bins, nbins, gather))


def _interval_maps(mass_a, mass_b, alpha, ws, bins, nbins, gather=False):
    """Per-source-bin destination maps from the interval coupling — the
    drop-in replacement for `_energy_maps`/`_magnitude_maps`' return value.

    `gather=True` for a consumer that inverts the map with
    `np.interp(bins, map, mag)`; see `_gather_fill`. It is a bit-exact no-op
    unless the source has bins of EXACTLY zero mass, and it is not the default
    because the map's other consumers (the IF warp, and the tests that pin what
    a mass-less bin means) want the identity fill.
    """
    out = _interval_coupling(mass_a, mass_b, alpha, ws, bins, nbins, gather)
    return out[6], out[7]


def barycentre_interval(cdfs, masses, live, w, ws, bins, nbins, gather=False):
    """N-way interval coupling — the weighted quantile-function average
    `Qbar(t) = SUM_j w_j Q_j(t)` evaluated on the common refinement of the
    LIVE sources' CDFs rather than sampled through `np.interp`.

    Same contract as `barycentre_dst`: shares renormalise over the live
    sources only (never warp toward an empty distribution) while the caller
    blends mass with the ORIGINAL weights, so a silent corner still quiets the
    frame. WARP_STRENGTH is folded in HERE — unlike `barycentre_dst`, whose
    caller applies it — because the destination is per-piece, not per-bin.

    Returns `(wts, src, dst, mean_dst)`, all lists indexed by source (None for
    a dead one): the absolute mass each piece carries for that source, the bin
    that owns it, its warped destination, and the per-bin mean destination.
    `masses[k]` is that source's own mass array — see `_piece_mass`.

    `gather=True` makes that per-bin mean map safe to invert with `np.interp`
    — see `_gather_fill`; it is what the MAGNITUDE branch and SMS's residual
    want, and a no-op unless a source has exactly-zero bins.
    """
    K = len(cdfs)
    none = [None] * K
    live_w = float(sum(w[j] for j in range(K) if live[j]))
    idxs = [j for j in range(K) if live[j] and cdfs[j] is not None]
    if live_w <= 0.0 or not idxs:
        return list(none), list(none), list(none), list(none)
    pmass, refined = _interval_pieces([cdfs[j] for j in idxs])
    pos = {j: refined[n] for n, j in enumerate(idxs)}
    z = np.zeros(pmass.shape[0])
    for j in idxs:
        if w[j] > 0.0:
            z += (w[j] / live_w) * pos[j]
    src, wts, dst, mean = list(none), list(none), list(none), list(none)
    for k in idxs:
        src[k] = pos[k]
        wts[k] = _piece_mass(pmass, pos[k], masses[k], nbins)
        dst[k] = np.clip((1.0 - ws) * pos[k] + ws * z, 0.0, nbins - 1.0)
        mean[k] = _mean_dst(wts[k], pos[k], dst[k], bins, nbins, gather)
    return wts, src, dst, mean


def _coupling_of(alg_params, key='trn_coupling'):
    """Parse a coupling select — 'interval' selects quantile averaging, EVERYTHING else
    (missing key, junk, explicit 'endpoint', an old state written before this
    param existed) resolves to 'endpoint', which stays byte-identical to the
    pre-2026-09-07 engine. Same legacy-state protection, same case-insensitive
    parse, as `trn_domain`.

    `key` exists because SMS's residual barycentre rides the SAME coupling and
    needs the same tolerant parse under its OWN param name (`sms_coupling`) —
    engines in this repo do not read each other's alg_params, and two engines
    sharing one key would make TRN's select silently retune SMS. One parse
    implementation, two keys; the rule is this repo's duplicated-math rule
    applied to a string contract.
    """
    v = str(alg_params.get(key, 'endpoint')).strip().lower()
    return 'interval' if v == 'interval' else 'endpoint'


def _energy_transport_frame(mag_a, ph_a, mag_b, ph_b, alpha, ws, bins, nbins,
                            coupling='endpoint'):
    """One Energy-Transport frame: (mag_out, ph_out).

    Power is conserved per frame BEFORE later project-level output matching:
      sum(mag_out**2) ≈ (1-alpha)·sum(mag_a**2) + alpha·sum(mag_b**2).
    Endpoints are exact (alpha 0 → A, alpha 1 → B) because the corresponding
    destination map collapses to identity; ws=0 → a power crossfade.
    """
    alpha = float(min(1.0, max(0.0, alpha)))
    # Exact endpoint identity: at the envelope ends the output IS
    # the source frame — magnitude AND phase. Short-circuiting here makes that
    # exact (the general path recovers mag exactly but would zero the phase of
    # any zero-power bin via the identity splat, and the silent-source branch
    # would carry the wrong side's phase). Also skips the splat at endpoints.
    if alpha <= 0.0:
        return np.maximum(mag_a, 0.0), np.asarray(ph_a, dtype=float)
    if alpha >= 1.0:
        return np.maximum(mag_b, 0.0), np.asarray(ph_b, dtype=float)
    p_a = np.square(np.maximum(mag_a, 0.0))
    p_b = np.square(np.maximum(mag_b, 0.0))
    sum_a = float(p_a.sum())
    sum_b = float(p_b.sum())
    scale = max(sum_a, sum_b)

    # ── Silence / degenerate-source policy ──────────────────────────────
    # The equal-power quantile map is undefined for a truly silent source, so
    # never warp toward an empty distribution: give the live side an IDENTITY
    # destination and let the silent side contribute zero power.
    if scale <= 0.0:                                        # both silent
        z = np.zeros(nbins)
        return z, z.copy()
    sil_a = sum_a <= scale * _TRN_SILENCE_REL
    sil_b = sum_b <= scale * _TRN_SILENCE_REL
    if sil_a and not sil_b:
        return np.sqrt(np.maximum(alpha * p_b, 0.0)), ph_b.copy()
    if sil_b and not sil_a:
        return np.sqrt(np.maximum((1.0 - alpha) * p_a, 0.0)), ph_a.copy()

    if coupling == 'interval':
        # Deposit PER PIECE, not per bin: a source bin whose mass spans
        # several destination bins is split, which is the whole point of the
        # interval coupling. `_splat_power_phase` is index-agnostic — it
        # bincounts whatever (power, dst) pairs it is handed — so the splat,
        # its conservation property and its deposited-power-weighted circular
        # phase mean are reused verbatim rather than restated. A piece carries
        # its owning source bin's phase, hence the `[ja]` / `[kb]` gather.
        ja, wa, dst_a, kb, wb, dst_b, _, _ = _interval_coupling(
            p_a, p_b, alpha, ws, bins, nbins)
        p_aw, ph_aw = _splat_power_phase(wa, dst_a,
                                         np.cos(ph_a)[ja], np.sin(ph_a)[ja],
                                         nbins)
        p_bw, ph_bw = _splat_power_phase(wb, dst_b,
                                         np.cos(ph_b)[kb], np.sin(ph_b)[kb],
                                         nbins)
    else:
        dst_a, dst_b = _energy_maps(p_a, p_b, alpha, ws, bins, nbins)

        p_aw, ph_aw = _splat_power_phase(p_a, dst_a, np.cos(ph_a),
                                         np.sin(ph_a), nbins)
        p_bw, ph_bw = _splat_power_phase(p_b, dst_b, np.cos(ph_b),
                                         np.sin(ph_b), nbins)

    p_out = (1.0 - alpha) * p_aw + alpha * p_bw
    mag_out = np.sqrt(np.maximum(p_out, 0.0))
    mag_aw = np.sqrt(np.maximum(p_aw, 0.0))
    mag_bw = np.sqrt(np.maximum(p_bw, 0.0))
    ph_out = peak_locked_phase(mag_aw, ph_aw, mag_bw, ph_bw, alpha)
    return mag_out, ph_out


# ── IF-accumulating synthesis prototype (2026-08-16, trn_synth='if') ─────────
#
# WHY. The owner's "phasiness on sustained content" is a property of the
# BLEND, not of time-stretch or pre-echo: endpoints are clean (they short-
# circuit to a source's own phase) and the fault peaks at alpha 0.5. Measured
# with the magnitude-weighted circular SD of the frame-to-frame CHANGE in each
# bin's phase advance — a coherent partial advances by a CONSTANT amount per
# hop, and phasiness is the failure of that constancy — on a steady harmonic
# pair whose own floor is 0.052:
#
#     STFT (IF accumulation)   0.160    <- lowest of any engine
#     FORMANT                  0.210
#     TRANSPORT warp 0.00      0.212
#     SMS                      0.292
#     TRANSPORT warp 0.85      0.385    <- the owner's settings
#
# The one engine that ACCUMULATES phase is the one that reads cleanest, and
# that comparison is what identifies the fix. TRANSPORT *derives* an absolute
# phase per frame (circular mean of splat contributors, or peak_locked_phase)
# and hands it to irfft with NO state between frames, so nothing constrains
# consecutive frames to agree about a partial's trajectory.
#
# THE NEW MATH the removed-'fusion' note warned about. In STFT, "the IF of bin
# k" is well defined — the partial stays in bin k. Under transport the warp
# MOVES energy between bins, so a destination bin's phase advance has to be
# derived, and the derivation has to answer two questions that do not arise in
# STFT:
#
#   1. WHICH frequency advances? A bin's IF says its partial is not at the bin
#      CENTRE but at the fractional frequency f = if·N/(2π·hop). The warp
#      remaps the frequency AXIS, so the transported partial sits at the
#      destination map evaluated AT f — dst(f), not dst(k). Using the bin
#      centre would quantise every partial's post-warp frequency to the bin
#      grid, which is a detuning of up to half a bin, and detuning is
#      audibly the same failure as phasiness.
#   2. HOW do contributors combine? With the same splat weights that carried
#      the power (energy domain) or the same inverse-map gather that carried
#      the magnitude (magnitude domain). Deriving IF any other way would let
#      the magnitude peak and the phase trajectory disagree about where the
#      partial went — precisely the incoherence being fixed.
#
# Both are answered below, and both reuse the shared map/weight helpers rather
# than restating them.


def _transport_if(if_src, dst, bins, hop, N):
    """Warp per-bin instantaneous frequency (radians/hop) through `dst`.

    See question 1 above: convert IF to the partial's fractional frequency in
    bins, evaluate the destination map THERE, convert back. np.interp clamps
    out-of-range f to the end coordinates, which is the right edge behaviour
    for a bin whose measured IF has run past Nyquist.
    """
    to_bins = N / (2.0 * np.pi * max(hop, 1))
    f = np.asarray(if_src, dtype=float) * to_bins
    return np.interp(f, bins, dst) / to_bins


def _identity_locked_advance(phi, if_val, mag, ph_abs):
    """One hop of IF accumulation with identity phase locking
    (fixes the prototype's overlap inversion).

    Per-bin accumulation (`phi += if_val`) advances every bin of a
    partial's mainlobe by its OWN interpolated IF, so the lobe's internal
    phase relationship drifts hop by hop and the bins partially cancel in
    the WOLA sum — measured raw level -8.6 / -18.0 / -12.7 dB at overlap
    4/8/16 on the identical-spectrum pair, which energy_match's ±6 dB
    clip could not repair at overlap 16.

    Instead: advance only the PEAKS of this frame's output magnitude by
    their own IF, and give every other bin its nearest peak's advanced
    phase plus that bin's phase relative to the peak in `ph_abs` — the
    established path's own absolute phase for this frame, which carries
    the correct intra-lobe structure. Measured after: raw level within
    ~1 dB at every overlap, and the 440x660 doublet collapses to a single
    partial at the correct barycentre frequency.

    A frame with no peaks (silence, near-silence) falls back to plain
    per-bin accumulation — there is no structure to lock to.
    """
    n = len(mag)
    is_peak = np.zeros(n, bool)
    if n > 2:
        pk = (mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:])
        thr = float(np.max(mag)) * 0.001
        is_peak[1:-1] = pk & (mag[1:-1] > thr)
    pk_idx = np.flatnonzero(is_peak)
    if pk_idx.size == 0:
        return phi + if_val
    adv = phi[pk_idx] + if_val[pk_idx]
    # Nearest-peak region of influence by bin distance.
    mid = (pk_idx[:-1] + pk_idx[1:]) / 2.0
    owner = np.searchsorted(mid, np.arange(n))
    ref = np.where(np.isfinite(ph_abs), ph_abs, 0.0)
    return adv[owner] + (ref - ref[pk_idx[owner]])


def _phase_interp(phs, i, nf, warp_fn=None):
    """Circular counterpart of arr_interp for wrapped-phase arrays.

    arr_interp is documented "for real-valued, non-circular data only":
    linear lerp across the ±pi branch cut lands antipodal (+3.10 and
    -3.10 average to 0.0, not ±pi). Same fractional position as
    arr_interp so mag/IF/phase stay on one timeline.
    """
    nfb = len(phs)
    pos = idx_f(i, nf, nfb, warp_fn)
    i0 = int(pos)
    i1 = min(i0 + 1, nfb - 1)
    frac = pos - i0
    if i0 == i1 or frac < 1e-9:
        return phs[i0]
    return circ_lerp(phs[i0], phs[i1], frac)


def _if_transport_frame(mag_a, ph_a, if_a, mag_b, ph_b, if_b,
                        alpha, ws, bins, nbins, domain, hop, N, omega_exp,
                        coupling='endpoint'):
    """One IF-path frame -> (mag, if_val, ph_abs).

    `mag` follows the SAME blend law as the established path for the selected
    domain — this prototype changes phase synthesis only, so that any measured
    difference is attributable to the accumulator and not to a second change.
    `if_val` is the transported, magnitude-weighted phase ADVANCE for this hop
    (what the accumulator integrates); `ph_abs` is the established path's
    absolute phase target, used only to seed frame 0 and to anchor an optional
    onset snap.
    """
    alpha = float(min(1.0, max(0.0, alpha)))
    # Endpoint identity, as the established path: at an envelope end the output
    # IS the source frame, including its own measured IF. This is what keeps
    # alpha=0 clean (the owner's control render) on this path too.
    if alpha <= 0.0:
        return (np.maximum(mag_a, 0.0), np.asarray(if_a, dtype=float),
                np.asarray(ph_a, dtype=float))
    if alpha >= 1.0:
        return (np.maximum(mag_b, 0.0), np.asarray(if_b, dtype=float),
                np.asarray(ph_b, dtype=float))

    if domain == 'energy':
        p_a = np.square(np.maximum(mag_a, 0.0))
        p_b = np.square(np.maximum(mag_b, 0.0))
        sum_a = float(p_a.sum()); sum_b = float(p_b.sum())
        scale = max(sum_a, sum_b)
        # Silence policy mirrors _energy_transport_frame exactly (same
        # relative rule, same threshold): never warp toward an empty
        # distribution, and carry the LIVE side's IF verbatim — a silent
        # side has no trajectory to blend in, only a frame-quieting weight.
        if scale <= 0.0:
            z = np.zeros(nbins)
            return z, omega_exp.copy(), z.copy()
        if sum_a <= scale * _TRN_SILENCE_REL:
            return (np.sqrt(np.maximum(alpha * p_b, 0.0)),
                    np.asarray(if_b, dtype=float), ph_b.copy())
        if sum_b <= scale * _TRN_SILENCE_REL:
            return (np.sqrt(np.maximum((1.0 - alpha) * p_a, 0.0)),
                    np.asarray(if_a, dtype=float), ph_a.copy())

        if coupling == 'interval':
            # PHASE POLICY, interval path. As before,
            # the deposited-power-weighted circular mean is still what
            # sets phase, and the IF is still deposited with the SAME weights
            # that carried the power. What differs is only that the carrier is
            # a PIECE rather than a bin. `_transport_if` needs a per-BIN map to
            # evaluate at a partial's fractional frequency, and the mass-
            # weighted MEAN destination is that map: it reproduces the piece
            # splat's first moment exactly, so "IF warps through the same map
            # that carries the power" still holds.
            (ja, pw_a, dst_a, kb, pw_b, dst_b, mean_a,
             mean_b) = _interval_coupling(p_a, p_b, alpha, ws, bins, nbins)
            if_map_a = _transport_if(if_a, mean_a, bins, hop, N)[ja]
            if_map_b = _transport_if(if_b, mean_b, bins, hop, N)[kb]
            cos_a, sin_a = np.cos(ph_a)[ja], np.sin(ph_a)[ja]
            cos_b, sin_b = np.cos(ph_b)[kb], np.sin(ph_b)[kb]
        else:
            dst_a, dst_b = _energy_maps(p_a, p_b, alpha, ws, bins, nbins)
            pw_a, pw_b = p_a, p_b
            if_map_a = _transport_if(if_a, dst_a, bins, hop, N)
            if_map_b = _transport_if(if_b, dst_b, bins, hop, N)
            cos_a, sin_a = np.cos(ph_a), np.sin(ph_a)
            cos_b, sin_b = np.cos(ph_b), np.sin(ph_b)
        la, ra, wla, wra = _splat_weights(pw_a, dst_a, nbins)
        lb, rb, wlb, wrb = _splat_weights(pw_b, dst_b, nbins)
        p_aw, ph_aw = _splat_power_phase(pw_a, dst_a, cos_a, sin_a, nbins)
        p_bw, ph_bw = _splat_power_phase(pw_b, dst_b, cos_b, sin_b, nbins)
        if_aw = _splat_mean_field(la, ra, wla, wra, if_map_a,
                                  p_aw, nbins, omega_exp)
        if_bw = _splat_mean_field(lb, rb, wlb, wrb, if_map_b,
                                  p_bw, nbins, omega_exp)
        p_out = (1.0 - alpha) * p_aw + alpha * p_bw
        mag_out = np.sqrt(np.maximum(p_out, 0.0))
        mag_aw = np.sqrt(np.maximum(p_aw, 0.0))
        mag_bw = np.sqrt(np.maximum(p_bw, 0.0))
    else:
        sum_a = float(mag_a.sum()); sum_b = float(mag_b.sum())
        m_scale = max(sum_a, sum_b)
        if m_scale <= 0.0:
            z = np.zeros(nbins)
            return z, omega_exp.copy(), z.copy()
        if sum_a <= m_scale * _TRN_SILENCE_REL:
            return alpha * mag_b, np.asarray(if_b, dtype=float), ph_b.copy()
        if sum_b <= m_scale * _TRN_SILENCE_REL:
            return ((1.0 - alpha) * mag_a, np.asarray(if_a, dtype=float),
                    ph_a.copy())

        if coupling == 'interval':
            # gather=True: `np.interp(bins, warped_map, mag)` below inverts
            # this map, which needs it non-decreasing everywhere — see
            # `_gather_fill`. No-op unless a source has exactly-zero bins.
            warped_map, warped_map_b = _interval_maps(mag_a, mag_b, alpha, ws,
                                                      bins, nbins, gather=True)
        else:
            warped_map, warped_map_b = _magnitude_maps(mag_a, mag_b, alpha, ws,
                                                       bins)
        mag_aw = np.interp(bins, warped_map, mag_a)
        mag_bw = np.interp(bins, warped_map_b, mag_b)
        # Cartesian interp of wrapped phase (linear interp is
        # invalid across the ±π wrap). IF is a RATE, not a wrapped angle, so
        # it interpolates linearly and correctly here.
        ph_aw = np.arctan2(np.interp(bins, warped_map, np.sin(ph_a)),
                           np.interp(bins, warped_map, np.cos(ph_a)))
        ph_bw = np.arctan2(np.interp(bins, warped_map_b, np.sin(ph_b)),
                           np.interp(bins, warped_map_b, np.cos(ph_b)))
        if_aw = np.interp(bins, warped_map,
                          _transport_if(if_a, warped_map, bins, hop, N))
        if_bw = np.interp(bins, warped_map_b,
                          _transport_if(if_b, warped_map_b, bins, hop, N))
        mag_out = np.maximum((1.0 - alpha) * mag_aw + alpha * mag_bw, 0.0)

    if_val = _blend_if(mag_aw, if_aw, mag_bw, if_bw, alpha)
    ph_abs = peak_locked_phase(mag_aw, ph_aw, mag_bw, ph_bw, alpha)
    return mag_out, if_val, ph_abs


# ── True N-way barycentre (2026-08-03) ───────────────────────────────────────
#
# For ONE-DIMENSIONAL distributions the Wasserstein barycentre has a CLOSED
# FORM: the barycentre with weights w is the distribution whose quantile
# function is the weighted mean of the inputs' quantile functions,
#
#     Qbar(t) = SUM_j  w_j * Q_j(t).
#
# So source k's bin, which sits at its own quantile t = F_k(bin), lands at
# SUM_j w_j Q_j(F_k(bin)) — and the j == k term is the identity map. That is
# EXACTLY the two-source symmetric McCann formula above
# (`target_a = (1-alpha)*bins + alpha*map_a_to_b`) generalised to N, with no
# iteration, no Sinkhorn and no approximation.
#
# This is why TRANSPORT is the one engine whose 4-way is mathematically the
# real thing rather than a cascade of pair morphs: the pad interior is a true
# 4-corner barycentre, and every corner is EXACT because at weight
# (1,0,0,0) every destination map collapses to the identity.


def _live_cdfs(powers, bins):
    """Per-source normalised CDFs plus a liveness mask.

    The regulariser scales with each source's own peak (the same rule the
    two-source path uses) so the mapping is gain-invariant; it is
    mapping-only and is never deposited into the transported mass.
    """
    _tiny = np.finfo(float).tiny
    sums = [float(p.sum()) for p in powers]
    scale = max(sums) if sums else 0.0
    live = [s > scale * _TRN_SILENCE_REL for s in sums] if scale > 0 else \
           [False] * len(powers)
    cdfs = []
    for p, ok in zip(powers, live):
        if not ok:
            cdfs.append(None)
            continue
        eps = max(float(np.max(p)), _tiny) * 1e-12
        c = np.cumsum(p + eps)
        c = c / c[-1]
        cdfs.append(c)
    return cdfs, live, scale


def barycentre_dst(cdfs, live, w, bins):
    """Destination coordinate array per source for the N-way barycentre.

    `w` are the morph weights. The destination map renormalises over the LIVE
    sources only — never warp toward an empty distribution — while the caller
    blends mass with the ORIGINAL weights, so a silent corner still makes the
    frame quieter exactly as the two-source silence branch does.
    """
    K = len(cdfs)
    live_w = float(sum(w[j] for j in range(K) if live[j]))
    dst = [None] * K
    if live_w <= 0.0:
        return dst
    for k in range(K):
        if not live[k]:
            continue
        d = np.zeros_like(bins)
        for j in range(K):
            if not live[j] or w[j] <= 0.0:
                continue
            share = w[j] / live_w
            d += share * (bins if j == k
                          else np.interp(cdfs[k], cdfs[j], bins))
        dst[k] = d
    return dst


def _transport_frame_n(mags, phs, w, ws, bins, nbins, domain,
                       coupling='endpoint'):
    """One true N-way transport frame -> (mag_out, ph_out).

    `domain` mirrors the two-source dispatch: 'energy' conservatively splats
    power onto the barycentre grid (mass preserved by construction), anything
    else gathers magnitude density through the inverse map, which is the
    N-way generalisation of the established Magnitude Warp. The domain also
    chooses what "mass" MEANS for the CDFs and the silence mask — power for
    energy, magnitude for the magnitude warp — which is what makes that
    generalisation claim true; see the ⚠ note at the `mass =` line.

    `coupling` mirrors it too: 'endpoint' is the legacy `barycentre_dst`
    construction (byte-identical to the pre-2026-09-07 engine, and the
    default), 'interval' is the quantile-function average on the
    common refinement of the live CDFs. The corner identity is exact under
    both — it is short-circuited above, before either coupling is built.
    """
    K = len(mags)
    w = [max(0.0, float(x)) for x in w]
    tot = sum(w)
    if tot <= 0.0:
        z = np.zeros(nbins)
        return z, z.copy()
    w = [x / tot for x in w]

    # Exact corner identity. At a pad corner the output IS that source's
    # frame — magnitude AND phase. The general path recovers the magnitude
    # exactly but the identity splat would zero the phase of any zero-power
    # bin, so short-circuit (the two-source path does this at alpha 0/1 for
    # the same reason).
    for k in range(K):
        if w[k] >= 1.0 - 1e-12:
            return np.maximum(mags[k], 0.0), np.asarray(phs[k], dtype=float)

    powers = [np.square(np.maximum(m, 0.0)) for m in mags]
    # ⚠ THE CDFs MUST BE BUILT FROM THE DOMAIN'S OWN MASS.
    # Until now this line read `_live_cdfs(powers, bins)` unconditionally,
    # so the MAGNITUDE branch below — documented three paragraphs up as "the
    # N-way generalisation of the established Magnitude Warp" — coupled its
    # bins through POWER quantiles while the two-source magnitude path
    # (`_magnitude_maps`) couples them through MAGNITUDE quantiles. It was
    # therefore not that generalisation, and the docstring was false.
    #
    # MEASURED, four band-limited beds at weights (.4,.3,.2,.1), ws=1: the old
    # power-CDF frame differs from the magnitude-CDF frame by 18.23% relative
    # RMS (-14.79 dB). The decisive check is at N=2 with equal weights, where
    # the N-way path MUST reproduce the two-source magnitude frame: against
    # `_magnitude_maps` the power-CDF construction is 1.043e-01 relative RMS
    # away, the magnitude-CDF construction 4.246e-08 (that residue is the
    # regulariser difference alone — `_live_cdfs` scales eps by each source's
    # peak, `_magnitude_maps` carries the historical absolute 1e-10 it may not
    # drop without breaking its byte contract).
    #
    # The silence mask comes along with it, and that is also the fix: the
    # two-source magnitude guard tests `mag.sum()`, not `power.sum()`, so the
    # two paths could disagree about which corner counts as silent.
    #
    # NOT gated on `trn_coupling`: this is not a correspondence policy the
    # owner chooses between, it is one path failing the contract its own
    # docstring states. It changes 4-way MAGNITUDE renders. Nothing pinned the
    # old output — see
    # tests/test_sms_residual_coupling_2026_09_07.py::NWayMagnitudeMass.
    mass = powers if domain == 'energy' else [np.maximum(m, 0.0) for m in mags]
    cdfs, live, scale = _live_cdfs(mass, bins)
    if scale <= 0.0:
        z = np.zeros(nbins)
        return z, z.copy()

    if coupling == 'interval':
        # Exact CDFs (no regulariser — see the interval block comment) on the
        # LIVE sources only, then the weighted quantile-function average on
        # their common refinement. `ws` is folded in inside, because the
        # destination is per-PIECE here rather than per-bin.
        ex = [(_exact_cdf(mass[k]) if live[k] else None) for k in range(K)]
        # The ENERGY branch splats per PIECE and never reads `mean_n` at a
        # mass-less bin; the MAGNITUDE branch inverts `mean_n` with np.interp
        # and needs it non-decreasing there — see `_gather_fill`.
        wts_n, src_n, dst_n, mean_n = barycentre_interval(
            ex, mass, live, w, ws, bins, nbins, gather=(domain != 'energy'))
        dst = mean_n
    else:
        wts_n = src_n = dst_n = None
        dst = barycentre_dst(cdfs, live, w, bins)

    # ── Phase weights are LIVE-MASKED ──
    #
    # A frame-silent corner has no phase to contribute, but the loops below
    # still hand peak_locked_phase_n a zeros() phase array for it. Zeros are
    # not "no contribution": cos(0) = 1, so a dead corner at weight w_k adds
    # (0, w_k) to the circular mean's (sin, cos) sums and drags every non-peak
    # bin toward angle 0.
    #
    # Measured: three identical live corners plus one silent at weight 0.25
    # put the non-peak phase off by up to 0.3398 rad (mean 0.1459) where the
    # correct error is zero — both trn_domain paths, not just one. Peak bins
    # were always safe, because argmax(w_k * mag_k) cannot pick a corner whose
    # magnitude is zero.
    #
    # This is the half of the silence policy that did NOT mirror the
    # two-source branch: mass and mapping did (a dead corner still makes the
    # frame quieter, and never warps the live sides toward an empty
    # distribution), but the two-source path returns the LIVE side's phase
    # verbatim — it never blends a silent side's phase in at all. Masking to
    # zero restores that. No renormalisation is needed: arctan2 is direction-
    # only and argmax is invariant under a common positive scale.
    w_ph = [w[k] if live[k] else 0.0 for k in range(K)]

    if domain == 'energy':
        p_out = np.zeros(nbins)
        mags_w = []
        phs_w = []
        for k in range(K):
            if not live[k] or dst[k] is None:
                mags_w.append(np.zeros(nbins))
                phs_w.append(np.zeros(nbins))
                continue
            if coupling == 'interval':
                # Per-PIECE deposit: source k's mass in each piece of the
                # common refinement lands on that piece's barycentre
                # coordinate. Same splat, same conservation, same
                # deposited-power-weighted phase — only the carrier changes.
                s_k = src_n[k]
                p_kw, ph_kw = _splat_power_phase(
                    wts_n[k], dst_n[k],
                    np.cos(phs[k])[s_k], np.sin(phs[k])[s_k], nbins)
            else:
                d = (1.0 - ws) * bins + ws * dst[k]
                d = np.clip(np.where(np.isfinite(d), d, bins), 0.0,
                            nbins - 1.0)
                p_kw, ph_kw = _splat_power_phase(powers[k], d,
                                                 np.cos(phs[k]),
                                                 np.sin(phs[k]), nbins)
            p_out += w[k] * p_kw
            mags_w.append(np.sqrt(np.maximum(p_kw, 0.0)))
            phs_w.append(ph_kw)
        mag_out = np.sqrt(np.maximum(p_out, 0.0))
        ph_out = peak_locked_phase_n(mags_w, phs_w, w_ph)
        return mag_out, ph_out

    # Magnitude Warp, N-way: gather each source's density at the barycentre
    # coordinates, then blend. np.interp(bins, warped_map, mag) inverts the
    # map exactly as the two-source path does.
    mags_w = []
    phs_w = []
    for k in range(K):
        if not live[k] or dst[k] is None:
            mags_w.append(np.zeros(nbins))
            phs_w.append(np.zeros(nbins))
            continue
        # The interval map already carries `ws` and is already clipped
        # (barycentre_interval folds both in); the endpoint map does not.
        wm = dst[k] if coupling == 'interval' else (1.0 - ws) * bins + ws * dst[k]
        wm = np.clip(np.where(np.isfinite(wm), wm, bins), 0.0, nbins - 1.0)
        mags_w.append(np.interp(bins, wm, mags[k]))
        phs_w.append(np.arctan2(np.interp(bins, wm, np.sin(phs[k])),
                                np.interp(bins, wm, np.cos(phs[k]))))
    mag_out = sum(w[k] * mags_w[k] for k in range(K))
    ph_out = peak_locked_phase_n(mags_w, phs_w, w_ph)
    return np.maximum(mag_out, 0.0), ph_out


class TransportMorph(MorphAlgorithm):

    def morph4(self, sources: dict, env_x, env_y) -> np.ndarray:
        """True simultaneous 4-way morph — a 1-D Wasserstein barycentre.

        Not a cascade: all four corners land on ONE shared quantile grid in a
        single analysis/synthesis pass, so there is no pairing order, no
        re-vocoded intermediate, and every pad corner is exact.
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

        frames = {k: stft_analyze(sources[k], N, hop, win, n_frames=nf)
                  for k in keys}

        domain = str(self.alg_params.get('trn_domain', 'magnitude')).strip().lower()
        coupling = _coupling_of(self.alg_params)
        ws = float(self.alg_params.get('trn_warp', 0.5))
        if domain == 'energy':
            ws = min(1.0, max(0.0, ws))
        ws_at = param_track(self._mm, 'trn_warp', ws)

        W, _ = corner_weight_track(env_x, env_y, keys)
        # Time-average over the CALLER's frames only: the pre-roll
        # frames all hold the t=0 XY position and would bias the
        # energy_match_n target toward the corner the render opens on.
        w_mean = (W[roll.pre_f:].mean(axis=0) if nf > roll.pre_f
                  else W.mean(axis=0))

        def frame(i: int):
            pairs = [self._frame_interp(frames[k], i, nf, None) for k in keys]
            return _transport_frame_n([p[0] for p in pairs],
                                      [p[1] for p in pairs],
                                      list(W[i]), ws_at(i, nf),
                                      bins, nbins, domain, coupling)

        out = ola(self._to_ola_frame(frame), nf, N, hop, win, self.out_n,
                  cancel=self.cfg.cancel, warnings=self.cfg.warnings,
                  alg_name='TRANSPORT-4WAY', pre_frames=roll.pre_f)
        return energy_match_n(out, [sources0[k] for k in keys], list(w_mean),
                              warnings=self.cfg.warnings,
                              alg_name='TRANSPORT-4WAY')

    def get_frame_fn(self, a, b, env, warp_fn=None):
        """Dispatch the per-frame (i) -> (mag, ph) transport on trn_domain.

        trn_domain is parsed case-insensitively; only 'energy' selects the new
        power-conserving path — anything else (missing key, junk, explicit
        'magnitude') resolves to the established Magnitude Warp, which stays
        byte-identical to the pre-change frame path. (The former trn_synth
        fusion/legacy split was removed 2026-07-30 — measured bit-equivalent;
        see the synthesis note below.)

        trn_coupling is orthogonal to trn_domain and parsed the same way: only
        'interval' selects the 2026-09-07 mass-interval correspondence;
        anything else resolves to 'endpoint', the legacy CDF-endpoint map,
        which both domains render byte-identically to the pre-change engine."""
        domain = str(self.alg_params.get('trn_domain', 'magnitude')).strip().lower()
        if domain == 'energy':
            return self._energy_frame_fn(a, b, env, warp_fn)
        return self._magnitude_frame_fn(a, b, env, warp_fn)

    def _energy_frame_fn(self, a, b, env, warp_fn=None):
        """Energy Transport (spec 2026-07-12): conservative power splatting on
        the symmetric McCann grid with deposited-power-weighted phase."""
        N, hop, win = self.N, self.hop, self.win
        nf    = len(env)
        fa    = stft_analyze(a, N, hop, win, n_frames=nf)
        fb    = stft_analyze(b, N, hop, win, n_frames=nf)
        nbins = N // 2 + 1
        bins  = np.arange(nbins, dtype=float)
        # Spec §Parameter validation — clamp warp inside Transport (the
        # magnitude path is left untouched to preserve byte identity). Convert
        # BEFORE clamping so a string param ('0.7', as the magnitude path
        # already tolerates) doesn't TypeError on min()/max().
        # Fallback was 1.0 while the shipped
        # UI value is 0.5. The UI always sends its value, so this only bit
        # callers that omit alg_params entirely: batch mode passes {},
        # which meant batch renders of TRANSPORT — the recommender's
        # most-suggested primary — sounded different from the studio's.
        ws    = float(self.alg_params.get('trn_warp', 0.5))
        ws    = min(1.0, max(0.0, ws))
        # WARP is time-varying when a mod route targets it.
        # The best of the new destinations: 0 = plain crossfade, 1 = full
        # frequency-axis morph, on the DEFAULT engine — routed from a MORPH
        # source this is "how much morph" as a curve over the render.
        # Byte-identical when unrouted (base.param_track returns this float).
        ws_at = param_track(self._mm, 'trn_warp', ws)
        coupling = _coupling_of(self.alg_params)
        wa, wb = split_warp(warp_fn)

        def frame(i: int):
            mag_a, ph_a = self._frame_interp(fa, i, nf, wa)
            mag_b, ph_b = self._frame_interp(fb, i, nf, wb)
            return _energy_transport_frame(mag_a, ph_a, mag_b, ph_b,
                                           float(env[i]), ws_at(i, nf),
                                           bins, nbins, coupling)
        return frame

    def _magnitude_frame_fn(self, a, b, env, warp_fn=None):
        """Core (i) -> (mag, ph) frame logic with dynamic per-frame transport."""
        N, hop, win = self.N, self.hop, self.win
        nf    = len(env)
        # Analysis grid matched to synthesis grid — see base._stft_frames docstring
        fa    = stft_analyze(a, N, hop, win, n_frames=nf)
        fb    = stft_analyze(b, N, hop, win, n_frames=nf)
        nfa = len(fa); nfb = len(fb)
        nbins = N // 2 + 1
        bins  = np.arange(nbins, dtype=float)
        ws    = float(self.alg_params.get('trn_warp', 0.5))
        # ⚠ NO CLAMP HERE — deliberately. An earlier change
        # added `min(1.0, max(0.0, ws))`, which the ENERGY
        # path has and this one has always, deliberately, not: see the comment
        # at the top of _energy_frame_fn, which records that the magnitude path
        # is left untouched to preserve byte identity. Measured: with the clamp
        # in place an out-of-range trn_warp (1.5, -0.5, 2.0) rendered
        # DIFFERENTLY from before the change, breaking the byte-identity
        # contract for a value no live path can currently produce — a latent
        # break, and a comment three lines up silently made false.
        # A MODULATED value needs no clamp either: ModMatrix.get already clips
        # to TARGET_RANGES, so ws_at can only return [0, 1].
        #
        # ⚠ WHAT THAT CONTRACT COVERS AFTER 2026-09-07. `trn_coupling`
        # ('endpoint' default) selects the map below; the byte-identity claim
        # is scoped to ENDPOINT and is now PINNED there rather than asserted
        # in prose — tests/test_transport_invariants_2026_09_07.py renders the
        # magnitude path at in-range AND out-of-range trn_warp (1.5, -0.5,
        # 2.0) with the param absent, junk and explicitly 'endpoint', and
        # requires bit-equality of the decoded arrays. The unclamped ws is
        # part of what is pinned, so a future clamp still breaks a test and
        # not just a comment.
        #
        # INTERVAL carries NO byte contract (it is new), and it does clamp its
        # MAP — not `ws` — into [0, nbins-1], because an out-of-range warp
        # would otherwise push the gather coordinates off the grid. It also
        # does not, and cannot, satisfy the first-moment invariant:
        # this domain GATHERS a magnitude density through the inverse map, so
        # it does not conserve mass at all, which is the documented reason
        # ENERGY exists (see the block comment at the top of this module).
        # What interval fixes here is the CORRESPONDENCE — which source bin
        # is deemed equivalent to which — not the density/Jacobian question.
        # WARP is time-varying when a mod route targets it.
        # The best of the new destinations: 0 = plain crossfade, 1 = full
        # frequency-axis morph, on the DEFAULT engine — routed from a MORPH
        # source this is "how much morph" as a curve over the render.
        # Byte-identical when unrouted (base.param_track returns this float).
        ws_at = param_track(self._mm, 'trn_warp', ws)
        coupling = _coupling_of(self.alg_params)
        # Side-aware onset-align warp (leader select)
        wa, wb = split_warp(warp_fn)

        def frame(i: int):
            alpha = float(env[i])
            # Float-frame interpolation (see base._frame_interp docstring)
            mag_a, ph_a = self._frame_interp(fa, i, nf, wa)
            mag_b, ph_b = self._frame_interp(fb, i, nf, wb)

            ws_i  = ws_at(i, nf)

            # ── Silence / degenerate-source policy ──
            # The quantile map is undefined for a silent source: the absolute
            # +1e-10 regulariser below turns a silent side's CDF into a
            # UNIFORM RAMP, and the surviving side is warped toward flat.
            # Measured pre-fix (silent A × partials at bins 100..500, α=0.5):
            # the whole harmonic series crushed into bins 240-244 — the same
            # collapse SMS's 2-way had before 4d54b20. Never warp toward an
            # empty distribution (barycentre contract): the live side passes
            # through UNWARPED at its own weight in this path's linear-
            # magnitude blend law, and the silent side contributes nothing.
            # Same relative rule and threshold as the energy path
            # (_TRN_SILENCE_REL, sums relative to the louder side), so the
            # two domains cannot disagree about what "silent" means. The
            # guard is about the MAP, not the mix — a silent A still leaves
            # alpha·mag_b, so the frame still gets quieter.
            #
            # ⚠ Byte identity: live/live frames never enter these branches
            # (measured: real-material renders bit-identical pre/post on
            # decoded arrays), preserving byte identity on this
            # deliberately unclamped path.
            sum_a = float(mag_a.sum())
            sum_b = float(mag_b.sum())
            m_scale = max(sum_a, sum_b)
            if m_scale <= 0.0:                              # both silent
                z = np.zeros(nbins)
                return z, z.copy()
            if sum_a <= m_scale * _TRN_SILENCE_REL:          # A silent, B live
                return alpha * mag_b, ph_b.copy()
            if sum_b <= m_scale * _TRN_SILENCE_REL:          # B silent, A live
                return (1.0 - alpha) * mag_a, ph_a.copy()

            # Groundbreaking: Dynamic Per-Frame Spectral Transport.
            # Both destination maps (A->shared grid and its B mirror, see the
            # symmetric-McCann note below) come from _magnitude_maps, which
            # holds this path's map arithmetic verbatim so the IF prototype
            # cannot drift from it. warped_map[k] = "the destination bin
            # position for A's bin k", blended by alpha and warp strength.
            if coupling == 'interval':
                # gather=True — the np.interp inversion below needs a
                # non-decreasing map; see `_gather_fill`. No-op unless a
                # source has exactly-zero bins.
                warped_map, warped_map_b = _interval_maps(mag_a, mag_b, alpha,
                                                          ws_i, bins, nbins,
                                                          gather=True)
            else:
                warped_map, warped_map_b = _magnitude_maps(mag_a, mag_b,
                                                           alpha, ws_i, bins)

            # Transport A's spectrum: gather energy FROM source bins TO their
            # destination positions. For each output bin j, find source bin k
            # such that warped_map[k] == j (i.e. evaluate the inverse map at j)
            # and return mag_a[k]. np.interp(xp=warped_map, fp=mag_a) evaluated
            # at x=bins does exactly that — it inverts the map for us.
            #
            # The previous version had the np.interp arguments inverted
            # (np.interp(warped_map, bins, mag_a)), which evaluates mag_a at
            # the *destination* coordinates rather than gathering source energy
            # to those destinations. Net effect: the algorithm pulled from
            # empty spectral regions and destroyed harmonic structure rather
            # than transporting it.
            mag_w = np.interp(bins, warped_map, mag_a)

            # Cartesian interp of wrapped phase.
            # Linear-interp of raw phase values is invalid across the
            # ±π wrap boundary: adjacent bins at phases +3.10 and -3.10
            # represent nearly identical angles, but linear interp
            # returns 0.0 (the antipodal direction). Symptoms: bin-comb
            # phase incoherence around spectral peaks where TT shoves
            # adjacent bins together, audible as a watery/swept tonality
            # on harmonic content. Converting to complex (cos + j·sin),
            # interpolating components separately, and recovering with
            # arctan2 is the standard fix and preserves circular
            # geometry exactly.
            ph_a_c = np.cos(ph_a)
            ph_a_s = np.sin(ph_a)
            ph_w_c = np.interp(bins, warped_map, ph_a_c)
            ph_w_s = np.interp(bins, warped_map, ph_a_s)
            ph_w   = np.arctan2(ph_w_s, ph_w_c)

            # Symmetric McCann / Wasserstein barycenter.
            # The previous "final blend" cross-faded warped-A against RAW B
            # (mag_b), so B's harmonic ladder survived untouched at every alpha:
            # at alpha=0.5 BOTH source pitches were audible (the dyad). This is
            # one-sided transport, not a displacement interpolation.
            #
            # Fix: mirror the A->B warp with the symmetric B->A warp so BOTH
            # masses are carried onto the shared intermediate grid before
            # blending. For a matched quantile p, A's bin Q_a(p) and B's bin
            # Q_b(p) both map to the McCann point x(p) = (1-a)Q_a(p) + a Q_b(p)
            # — one fused ladder instead of two. Co-location is exact at the
            # continuous-quantile level and FULL only at ws=1; on near-discrete
            # harmonic spectra the +1e-10 CDF plateaus make the quantile
            # inversion coarse, so corresponding partials co-locate only to
            # within a few bins (the residual fusion imperfection — an inherent
            # 1-D-OT limitation, candidate for a later
            # CDF-de-plateau pass). Endpoint
            # byte-identity verified (a=0 -> mag_w=mag_a and the B term is
            # alpha-gated to zero; a=1 -> warped_map_b=bins -> mag_bw=mag_b;
            # ws=0 -> both maps are identity -> exact plain crossfade).
            # (warped_map_b is built alongside warped_map in _magnitude_maps.)
            mag_bw  = np.interp(bins, warped_map_b, mag_b)
            ph_bw_c = np.interp(bins, warped_map_b, np.cos(ph_b))
            ph_bw_s = np.interp(bins, warped_map_b, np.sin(ph_b))
            ph_bw   = np.arctan2(ph_bw_s, ph_bw_c)

            # Final blend — both spectra now live on the shared intermediate grid.
            mag = (1 - alpha) * mag_w + alpha * mag_bw
            ph  = peak_locked_phase(mag_w, ph_w, mag_bw, ph_bw, alpha)
            return mag, ph
        return frame

    # The 'fusion'
    # synth was REMOVED after being measured bit-equivalent to 'legacy'.
    # coherent_ola's accumulator `phi += omega + wrap(target - prev_tgt -
    # omega)` telescopes to `phi ≡ target (mod 2π)` from its `phi = target_0`
    # seed, so it reconstructs exactly the per-frame phase target it is given —
    # the same target ola() renders on the parallel path. Measured on real
    # renders (sine pair + broadband/noise pair, alpha 0.5): normalised diff
    # RMS 4.3e-8 / 4.2e-8, max|diff| 4.8e-7 — float roundoff on the growing
    # accumulator, nothing else. The audible quality of TRN ("a much better
    # baseline than stft", owner ear-QA 2026-06-17) comes from the McCann
    # transport MAGNITUDE correspondence above, which both synths share; the
    # phase-synthesis choice never contributed. A REAL coherent path (true IF
    # accumulation between frame targets) remains a possible future project,
    # but it needs new math and owner listening — not a dispatch flag.
    #
    # ⚠ UPDATED 2026-08-16: that future project is now PROTOTYPED below as
    # `trn_synth='if'` (owner-approved: "prototype the IF-accumulating
    # TRANSPORT path behind a flag"). The paragraph above still holds for
    # every OTHER value — 'fusion', 'legacy', junk and absent are all still
    # accepted-and-ignored and still render the single established path
    # byte-for-byte, so old states/undo payloads load unchanged. The new math
    # it demanded is documented at _if_transport_frame; the owner listening it
    # demanded has NOT happened, which is why this is a flag with no UI
    # control rather than a default. Nothing selects 'if' unless a caller
    # passes it explicitly in alg_params.

    def _onset_point_mask(self, src, n_frames):
        """Exact-onset-frame mask (point, not region) — see stft._if_morph."""
        m = np.zeros(n_frames, bool)
        try:
            from engine.transients import detect_onsets
            for s in detect_onsets(src, SR_TARGET):
                m[min(int(s / self.hop), n_frames - 1)] = True
        except Exception:
            pass
        return m

    def _if_morph(self, a, b, env, warp_fn=None) -> np.ndarray:
        """PROTOTYPE (trn_synth='if'): transport with IF-ACCUMULATING synthesis.

        The established path derives an absolute phase per frame and hands it
        to irfft with no state between frames. This one integrates a phase
        ADVANCE instead — `phi += if_val` — so consecutive frames are
        constrained to agree about each partial's trajectory. See the block
        comment at _if_transport_frame for why that is the fix the phasiness
        measurement points at, and for the transport-specific math (a warped
        partial's IF is the destination map evaluated at its FRACTIONAL
        frequency, deposited with the same weights that carried its power).

        Structure deliberately mirrors stft._if_morph — head pre-roll of
        real frames off a zero-padded input (2026-09-07; see base.HeadRoll),
        frame-0 seed from the established path's frame-0 phase,
        per-frame non-finite accounting that MUTES rather than interpolates
        (a sequential accumulator cannot retro-interpolate a frame once
        phase has advanced past it), and energy_match to close out.

        Optional `trn_if_snap` re-anchors phi to the established path's
        absolute phase at a detected onset in the dominant source. Default
        OFF: the same snap ported to the NON-accumulating path measured 0.0 dB
        (it has no accumulator to anchor and its 7 overlap neighbours simply
        average it away), and detect_onsets finds 28 onsets in a pure 220 Hz
        sine, so on sustained material it fires constantly and would reset the
        very accumulation being measured. It is reachable so the two can be
        A/B'd on transient material, where the anchor is the point.
        """
        N, hop, win = self.N, self.hop, self.win
        win_sq     = win ** 2
        out_n      = self.out_n
        # Head pre-roll (2026-09-07) — see base.HeadRoll. a0/b0/env0 are the
        # caller's own timeline, which is what energy_match must level to.
        a0, b0, env0 = a, b, env
        roll       = self._head_roll(len(env))
        a, b       = roll.pad(a), roll.pad(b)
        env        = roll.env(env)
        warp_fn    = roll.warp(warp_fn)
        nf         = roll.nf
        nbins      = N // 2 + 1
        bins       = np.arange(nbins, dtype=float)
        omega_exp  = 2.0 * np.pi * np.arange(nbins) * hop / N
        norm_floor = np.sum(win_sq) / max(hop, 1) * NORM_FLOOR_FACTOR

        domain = str(self.alg_params.get('trn_domain', 'magnitude')).strip().lower()
        # Clamped on BOTH domains here: the magnitude path's deliberate
        # no-clamp rule (see _magnitude_frame_fn) exists to protect a
        # byte-identity contract this prototype does not have, and an
        # out-of-range warp would push _transport_if's np.interp off the end
        # of the map for every bin.
        ws     = min(1.0, max(0.0, float(self.alg_params.get('trn_warp', 0.5))))
        ws_at  = param_track(self._mm, 'trn_warp', ws)
        coupling = _coupling_of(self.alg_params)
        snap   = str(self.alg_params.get('trn_if_snap', '')).strip().lower() \
            in ('1', 'true', 'on', 'yes')

        mags_a, phs_a, ifs_a = stft_analyze_if(a, N, hop, win, n_frames=nf)
        mags_b, phs_b, ifs_b = stft_analyze_if(b, N, hop, win, n_frames=nf)
        nfa, nfb = len(mags_a), len(mags_b)
        wa, wb = split_warp(warp_fn)

        near_a = self._onset_point_mask(a, nfa) if snap else None
        near_b = self._onset_point_mask(b, nfb) if snap else None

        # The loop runs over roll.nf frames — the caller's nf plus the head
        # pre-roll, whose frames are REAL frames of the zero-padded input.
        # roll.crop drops them from the finished buffer; the seed still lands
        # on the first synthesised frame with no fake hops (see base.HeadRoll).
        phi  = np.zeros(nbins)
        buf  = np.zeros(nf * hop + N, dtype=np.float64)
        norm = np.zeros_like(buf)
        bad_real = []
        cancel = self.cfg.cancel
        _setp = getattr(cancel, 'set_progress', None) if cancel is not None else None

        for j in range(nf):
            if cancel is not None and cancel.is_set():
                raise RenderAborted()

            mag_a = self._arr_interp(mags_a, j, nf, wa)
            ph_a  = _phase_interp(phs_a,  j, nf, wa)
            if_a  = self._arr_interp(ifs_a,  j, nf, wa)
            mag_b = self._arr_interp(mags_b, j, nf, wb)
            ph_b  = _phase_interp(phs_b,  j, nf, wb)
            if_b  = self._arr_interp(ifs_b,  j, nf, wb)

            alpha = float(env[j])
            mag, if_val, ph_abs = _if_transport_frame(
                mag_a, ph_a, if_a, mag_b, ph_b, if_b, alpha, ws_at(j, nf),
                bins, nbins, domain, hop, N, omega_exp, coupling)

            if not (np.isfinite(mag).all() and np.isfinite(if_val).all()):
                bad_real.append(j)
                mag    = np.where(np.isfinite(mag), mag, 0.0)
                if_val = np.where(np.isfinite(if_val), if_val, 0.0)

            if snap and j > 0:
                ia0 = int(self._idx_f(j, nf, nfa, wa))
                ib0 = int(self._idx_f(j, nf, nfb, wb))
                snapped = (near_a[ia0] and alpha < 0.5) or \
                          (near_b[ib0] and alpha >= 0.5)
            else:
                snapped = False

            if snapped:
                # Anchor to the WARPED phase target, not the raw source phase:
                # under transport the partial that was in bin k is no longer
                # in bin k, so snapping to phs_a[ia0] would anchor each bin to
                # a partial that has moved out of it. ph_abs is the
                # established path's own output phase for this frame, which is
                # the transported answer. No `+= if_val` on a snap frame —
                # The snap IS the anchor, and adding a hop's
                # advance on top smears the transient by one hop.
                phi = np.where(np.isfinite(ph_abs), ph_abs, 0.0)
            elif j == 0:
                # Seed with the established path's frame-0 phase. The
                # `(pre_hops + 1) * if_val` advance retired 2026-08-18 with
                # the silent pre-roll it mimicked (see stft._if_morph).
                phi = np.where(np.isfinite(ph_abs), ph_abs, 0.0)
            else:
                # Identity-locked accumulation (2026-08-18) — peaks advance
                # by their own IF, mainlobe bins ride their peak. See
                # _identity_locked_advance for the measured why.
                phi = _identity_locked_advance(phi, if_val, mag, ph_abs)

            frame = irfft(mag * np.exp(1j * phi), n=N)[:N] * win
            if not np.isfinite(frame).all():
                if j not in bad_real[-1:]:
                    bad_real.append(j)
                frame = np.zeros(N, dtype=np.float64)
            s = j * hop; e = min(s + N, len(buf))
            buf[s:e]  += frame[:e - s].astype(np.float64)
            norm[s:e] += win_sq[:e - s]
            if _setp is not None and ((j & 7) == 0 or j == nf - 1):
                _setp(j / max(nf, 1))

        if bad_real:
            if len(bad_real) > max(1, int(BAD_FRAME_LIMIT * nf)):
                raise NonFiniteRenderError('TRANSPORT-IF', len(bad_real), nf)
            _warn_repaired(self.cfg.warnings, 'TRANSPORT-IF', bad_real,
                           action="had their non-finite content muted (IF "
                                  "phase path cannot interpolate frames)")

        norm      = np.where(norm > norm_floor, norm, norm_floor)
        out       = roll.crop(buf / norm, out_n)
        return energy_match(out, a0, b0, env0,
                            warnings=self.cfg.warnings, alg_name='TRANSPORT-IF')

    def _legacy_morph(self, a, b, env, warp_fn=None) -> np.ndarray:
        # Head pre-roll (2026-09-07) — see base.HeadRoll.
        roll = self._head_roll(len(env))
        out = ola(self._to_ola_frame(self.get_frame_fn(
                      roll.pad(a), roll.pad(b), roll.env(env),
                      roll.warp(warp_fn))),
                  roll.nf, self.N, self.hop, self.win, self.out_n,
                  cancel=self.cfg.cancel,
                  warnings=self.cfg.warnings, alg_name='TRANSPORT',
                  pre_frames=roll.pre_f)
        return energy_match(out, a, b, env,
                            warnings=self.cfg.warnings, alg_name='TRANSPORT')

    def morph(self, a, b, env, warp_fn=None) -> np.ndarray:
        # One established path (the former 'fusion' branch was bit-equivalent,
        # as explained above) plus the 2026-08-16 IF prototype, which is reachable
        # ONLY by an explicit trn_synth='if'. Every other value — including
        # the historical 'fusion'/'legacy' and anything junk — takes the
        # established path, so old states and undo payloads are unaffected.
        # Fallback chain: Transport -> outer STFT. RenderAborted must
        # propagate at every level (never downgraded).
        synth = str(self.alg_params.get('trn_synth', '')).strip().lower()
        try:
            if synth == 'if':
                return self._if_morph(a, b, env, warp_fn)
            return self._legacy_morph(a, b, env, warp_fn)
        except RenderAborted:
            raise
        except Exception as e:
            self.cfg.warnings.append(
                f"Transport: legacy synth failed ({str(e)}); rendered with "
                "STFT fallback.")
            from .stft import STFTMorph
            return STFTMorph(self.cfg).morph(a, b, env, warp_fn)
