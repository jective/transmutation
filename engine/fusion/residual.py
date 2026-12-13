# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
The residual lane — a pluggable slot, not a hardcoded crossfade.

WHY. PARTIAL splits a source into tracked partials plus a residual. The partials
morph properly: corresponded frequencies glide. The residual did not — it was a
linear crossfade of two magnitude spectra, re-noised with random phase. So every
bit of energy that is not on a tracked partial was CROSSFADED, and you hear both
sources' beds at once. For material that is mostly residual, that is most of the
sound.

There is no reason the residual has to crossfade. It is a pair of magnitude
spectra; anything that can morph magnitude spectra can morph it. And the measured
baseline already identified which algorithm does that properly: on a 2 kHz noise
band against a 6 kHz one, TRANSPORT glides a SINGLE spectral lobe
2034 -> 2563 -> 3229 -> 3625 -> 4068 -> 4567 -> 5126 -> 5754 -> 6458 Hz, while
ten of the fourteen registered algorithms hold two static lobes at 2034 and 6458
throughout.

Better still, the residual is the material 1-D optimal transport handles BEST.
`transport.py`'s own comment notes that on near-discrete harmonic spectra the
+1e-10 CDF plateaus make the quantile inversion coarse, so partials co-locate
only to within a few bins. A residual has a smooth, dense CDF — no plateaus — so
the quantile map is well conditioned exactly where transport is normally weakest.

MODES
  'crossfade'  the original behaviour, kept for comparison and A/B
  'transport'  symmetric McCann / Wasserstein barycenter on the frequency axis

The seam is deliberately a mode string so further lanes (ERB-band envelope, HPSS
percussive) can be added without touching the caller.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

RESIDUAL_MODES = ('crossfade', 'transport')


def _align(a: np.ndarray, b: np.ndarray):
    """
    Truncate both spectra to the shorter length.

    Guards a bug in my own first draft: the mismatched-length branch of
    `transport_residual` fell back to `crossfade_residual`, which then evaluated
    `(1-alpha)*a + alpha*b` on arrays of different length and raised a broadcast
    error — a "safe fallback" that was less safe than the path it guarded.
    """
    a = np.maximum(np.asarray(a, dtype=np.float64), 0.0)
    b = np.maximum(np.asarray(b, dtype=np.float64), 0.0)
    if len(a) != len(b):
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
    return a, b


def spectral_transport_map(a: np.ndarray, b: np.ndarray):
    """
    The 1-D optimal-transport correspondence between two magnitude spectra.

    Returns `(warp_b, warp_a)`, both indexed by BIN NUMBER on the shared grid:

      warp_b[k]  the bin of B holding the same cumulative quantile as bin k of A
      warp_a[k]  the bin of A holding the same cumulative quantile as bin k of B

    This is the quantile inversion at the heart of `transport_residual`, lifted
    out so the OSCILLATOR BANK can use the same map. The bank's
    unmatched partials had no destination and could only fade in place; this is
    where a destination comes from — the identical rule the residual already
    obeys, so the two lanes stop disagreeing about what morphing means.

    Extracted rather than copied. `transport_residual` calls this, so its output
    is unchanged and the shared-math invariant test against
    `transport.py::_magnitude_frame_fn` keeps its teeth. Duplicating these four
    lines is exactly the boundary-invariant anti-pattern this project keeps
    getting bitten by.

    The +1e-10 is what makes the CDFs strictly increasing so `np.interp` can
    invert them; on a near-discrete harmonic spectrum it also creates plateaus
    that make the map coarse, which is a known limitation noted in transport.py.
    """
    a, b = _align(a, b)
    n = len(a)
    bins = np.arange(n, dtype=np.float64)
    if n < 2:
        return bins, bins
    cdf_a = np.cumsum(a + 1e-10)
    cdf_a /= cdf_a[-1]
    cdf_b = np.cumsum(b + 1e-10)
    cdf_b /= cdf_b[-1]
    return np.interp(cdf_a, cdf_b, bins), np.interp(cdf_b, cdf_a, bins)


def crossfade_residual(res_a: np.ndarray, res_b: np.ndarray,
                       alpha: float) -> np.ndarray:
    """
    Linear magnitude crossfade — the original behaviour.

    Retained so the improvement can be measured rather than asserted. This is
    what makes both sources' noise beds audible simultaneously: at alpha=0.5 a
    source with noise at 2 kHz and one with noise at 6 kHz give you BOTH bands,
    not one band that travelled.
    """
    a, b = _align(res_a, res_b)
    return np.maximum((1.0 - alpha) * a + alpha * b, 0.0)


def transport_residual(res_a: np.ndarray, res_b: np.ndarray, alpha: float,
                       *, strength: float = 1.0) -> np.ndarray:
    """
    Symmetric McCann / Wasserstein barycenter of two residual magnitude spectra.

    Relocates spectral MASS along the frequency axis instead of summing two
    spectra, so a noise band travels rather than one fading in while the other
    fades out.

    ---------------------------------------------------------------------------
    SHARED-MATH INVARIANT: this is the magnitude path of
    `engine/algorithms/transport.py::_magnitude_frame_fn` (lines ~222-294),
    reimplemented here rather than imported.

    Why not import it: that method is a closure over `self.N`, `self.alg_params`
    and per-render STFT state, and it computes phase alongside magnitude. The
    residual needs neither — it is re-noised with random phase — and
    `transport.py` implements a path whose byte-identity matters for a
    shipped algorithm. Refactoring it to expose this core would change a
    registered algorithm to serve a new one.

    Duplicated math is exactly the boundary-invariant anti-pattern this project
    keeps getting bitten by, so the invariant is enforced by CODE rather than by
    this comment: `tests/test_fusion_residual.py` asserts that this function and
    `TransportMorph`'s magnitude path produce identical output on identical
    input. If someone changes one, that test fails.
    ---------------------------------------------------------------------------

    `strength` is transport's `trn_warp`: 0.0 degenerates to an exact crossfade,
    1.0 is full transport. Defaults to full, since partial transport on a
    residual has no obvious musical use.
    """
    a, b = _align(res_a, res_b)
    n = len(a)
    if n < 2:
        return crossfade_residual(a, b, alpha)

    # A residual can legitimately be all-zero (a pure synthetic tone leaves no
    # noise floor). Transport of zero mass is undefined; fall through.
    if float(np.sum(a)) < 1e-20 or float(np.sum(b)) < 1e-20:
        return crossfade_residual(a, b, alpha)

    bins = np.arange(n, dtype=np.float64)
    # A -> B: for each of A's bins, the B bin holding the same quantile; and the
    # mirror. Shared with the oscillator bank's unmatched-partial destinations
    # — see spectral_transport_map.
    warp_b, warp_a = spectral_transport_map(a, b)
    target = (1.0 - alpha) * bins + alpha * warp_b
    map_a = (1.0 - strength) * bins + strength * target
    # Gather A's energy TO its destinations by inverting the map (see the long
    # note in transport.py about the argument order — inverting it evaluates the
    # spectrum at destination coordinates instead, which pulls from empty
    # regions and destroys structure).
    mag_aw = np.interp(bins, map_a, a)

    # Mirror it, so BOTH masses land on the shared intermediate grid. Without
    # this the blend crossfades warped-A against raw B and B's structure survives
    # untouched at every alpha — one-sided transport, which is the dyad again.
    target_b = (1.0 - alpha) * warp_a + alpha * bins
    map_b = (1.0 - strength) * bins + strength * target_b
    mag_bw = np.interp(bins, map_b, b)

    return np.maximum((1.0 - alpha) * mag_aw + alpha * mag_bw, 0.0)


def morph_residual(res_a: np.ndarray, res_b: np.ndarray, alpha: float,
                   mode: str = 'transport', *,
                   strength: float = 1.0,
                   conserve_mass: bool = True) -> np.ndarray:
    """
    Dispatch to the selected residual lane. Unknown modes fall back to crossfade.

    `conserve_mass` rescales a transported spectrum so its total equals the
    crossfade's, and it is on by default because transport does NOT preserve mass:
    the map is applied with `np.interp`, which GATHERS energy to destinations
    rather than conservatively splatting it (TRANSPORT's separate energy mode uses
    `np.bincount` for exactly this reason; its magnitude mode, which this mirrors,
    does not).

    Left unscaled, the residual's loudness drifts with alpha. Since `energy_match`
    then normalises the whole render, that drift would show up as the
    harmonic:noise balance wobbling across the sweep — a slow breathing artefact
    that would be very hard to attribute later.

    The correct target is the interpolated mass (1-alpha)*mass_a + alpha*mass_b,
    which is exactly what a crossfade produces. Transport's job is to relocate
    that mass, not to change how much there is.

    Deliberately applied HERE and not inside `transport_residual`, so that
    function stays byte-identical to `transport.py`'s magnitude path and the
    shared-math invariant test keeps its teeth.
    """
    if mode != 'transport':
        return crossfade_residual(res_a, res_b, alpha)

    out = transport_residual(res_a, res_b, alpha, strength=strength)
    if not conserve_mass:
        return out
    a, b = _align(res_a, res_b)
    target = (1.0 - alpha) * float(np.sum(a)) + alpha * float(np.sum(b))
    got = float(np.sum(out))
    if got > 1e-20 and target > 0.0:
        out = out * (target / got)
    return out
