# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
The spectral-envelope lane — the layer PARTIAL did not have.

WHY THIS EXISTS
===============

PARTIAL synthesises through two lanes that disagree about what morphing means:

  * the RESIDUAL lane (see residual.py) transports spectral MASS — a noise band
    at 2 kHz glides to 6 kHz as one lobe;
  * the OSCILLATOR BANK glides matched pairs, but an UNMATCHED partial just
    fades: `a_only` sings A's own frequency at (1-alpha), `b_only` sings B's at
    alpha. That is a crossfade, per partial. The bank has no notion of where a
    lone partial should travel, so fading it in place is its only honest option.

Two independent observations land on that split.

MEASUREMENT. At alpha=0.5, RMS log-spectral distance from the render's own
cepstral envelope to two predictions — a linear BLEND of the two sources'
envelopes, and a TRANSPORT of their mass halfway:

    pair                  to blend   to transport
    water--seven             9.87        0.80
    bellbirds--water         9.17        4.57
    clarinet--bellbirds     14.97        5.52
    stringplat--clarinet      8.42        5.95
    clarinet--twang           8.27        8.34   (ambiguous)

Blending is refuted. But the residual-DOMINATED pairs land almost exactly on
transport (0.80 dB), while the bank-dominated tonal pairs sit 6-9 dB from BOTH:
an envelope corresponding to no coherent source-like shape at all. Measured
residual share of output energy: clarinet 8%, waterphone 37%, bellbirds 38%,
tabla 53%, water 80%.

EARS. On a bellbirds->water traverse the owner hears water being *constructed*
progressively but bellbirds merely *crossfading out*, not deconstructing to meet
it. Same cause, heard from the other side: water's energy is 80% residual so it
ARRIVES by transport, which is what "being constructed" sounds like; bellbirds is
62% bank so it LEAVES by fading oscillators, which is what a crossfade sounds
like. Deconstruction is not construction run backwards in that architecture.

WHAT THIS LANE DOES
===================

CDP keeps the time-varying spectral envelope as a separate, extractable object —
`Formants Get` pulls a `.for` file out of an analysis file and `Specenv` applies
one sound's envelope to another's frequencies. PARTIAL had no such layer: it
interpolates each partial's amplitude independently and the resulting envelope is
whatever falls out.

So: extract the envelope of each source per frame, morph THAT as a first-class
object, and impose the result on what the two lanes produced. An unmatched A
partial sitting in a region the morphed envelope has vacated is pushed down
faster than (1-alpha); the region the envelope is moving into is lifted from
whatever is there. The bank stops being a pure crossfade without having to invent
a destination for every partial.

Deliberately SHAPE ONLY. `envelope_gain(normalize=True)` removes the broadband
component of the correction, so this lane cannot silently redo the lane-level
balance derived for the sinusoidal and residual lanes. Overall level stays
with `sin_gain` / `res_gain` and `energy_match`, and this layer only says where
the energy sits.

MODES
  'off'        no envelope layer — bit-identical to the original render path
  'blend'      log-domain interpolation of the two envelopes
  'transport'  the residual lane's own barycentre, applied to the envelopes

'transport' is the default because the measurement above refutes 'blend', and
because it is the same mass-moving rule the residual already obeys — which is the
point: the two lanes should agree about what morphing means.
"""
from __future__ import annotations

import numpy as np

ENVELOPE_MODES = ('off', 'blend', 'transport')

# Envelope resolution, expressed as the finest spectral ripple the envelope is
# allowed to follow, in Hz. A cepstral lifter cut at quefrency q samples
# preserves ripples of period >= sr/q Hz, so this constant IS q in physical
# units and stays meaningful if the sample rate changes.
#
# 800 Hz sits above the formant scale (which is what we want to keep) and below
# the harmonic spacing of anything with an f0 under 800 Hz (which is what we want
# to smooth away). The owner's material is mostly well under that: bass clarinet
# d3 ~147 Hz, the string sources 84-92 Hz.
_LIFTER_HZ = 800.0

# Relative dynamic-range floor before taking logs. Without it a magnitude
# spectrum's exact zeros become -inf and the cepstrum is meaningless; with an
# ABSOLUTE floor the envelope would depend on the render's gain staging, which is
# exactly the coupling this module is trying to avoid.
_LOG_FLOOR_DB = -100.0


def cepstral_envelope(
    mag: np.ndarray,
    sr: int,
    *,
    lifter_hz: float = _LIFTER_HZ,
    floor_db: float = _LOG_FLOOR_DB,
) -> np.ndarray:
    """
    Smooth spectral envelope of one magnitude frame, by cepstral liftering.

    Returns a LINEAR-magnitude envelope on the same rfft grid as `mag`.

    The real cepstrum is the inverse transform of the log magnitude spectrum;
    slow variation of the spectrum (the envelope) lives at low quefrency and the
    harmonic comb lives at the quefrency of the period. Truncating to
    q = round(sr / lifter_hz) coefficients keeps the first and discards the
    second.

    Scale-equivariant by construction: multiplying `mag` by k multiplies the
    result by k, because the relative floor moves with the peak and log turns the
    scale into an additive constant that survives the lifter (it is c[0]). That
    matters — `envelope_gain` divides two envelopes, and any scale dependence here
    would leak the render's gain staging into the correction.
    """
    mag = np.asarray(mag, dtype=np.float64)
    k = mag.size
    if k < 4:
        return np.maximum(mag, 0.0).astype(np.float64)

    peak = float(np.max(mag)) if k else 0.0
    if not np.isfinite(peak) or peak <= 0.0:
        return np.zeros(k, dtype=np.float64)

    n = 2 * (k - 1)
    floor = peak * (10.0 ** (float(floor_db) / 20.0))
    log_mag = np.log(np.maximum(mag, floor))

    # irfft then rfft round-trips exactly, so the 1/n convention of the inverse
    # transform cancels and does not have to be corrected for.
    cep = np.fft.irfft(log_mag, n=n)
    q = int(round(float(sr) / max(float(lifter_hz), 1e-6)))
    q = max(1, min(q, n // 2 - 1))
    cep[q + 1: n - q] = 0.0
    env_log = np.fft.rfft(cep, n=n).real[:k]
    return np.exp(env_log)


def _align(a: np.ndarray, b: np.ndarray):
    a = np.maximum(np.asarray(a, dtype=np.float64), 0.0)
    b = np.maximum(np.asarray(b, dtype=np.float64), 0.0)
    if len(a) != len(b):
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
    return a, b


def blend_envelope(env_a: np.ndarray, env_b: np.ndarray,
                   alpha: float) -> np.ndarray:
    """
    Log-domain (dB) interpolation of two envelopes.

    Retained so the improvement can be measured rather than asserted, and because
    it is what most spectral morphs actually do. The measurement in this module's
    docstring refutes it as a description of what a convincing morph produces: a
    blend holds BOTH sources' formant regions at reduced level rather than one
    region that travelled, which is the "you hear both" tell.

    Log rather than linear because envelope perception is logarithmic and because
    a linear blend of two envelopes is dominated by the louder one at every bin,
    so at alpha=0.5 it barely moves off the loud source.
    """
    a, b = _align(env_a, env_b)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    lo = 1e-30
    return np.exp((1.0 - alpha) * np.log(np.maximum(a, lo))
                  + alpha * np.log(np.maximum(b, lo)))


def morph_envelope(env_a: np.ndarray, env_b: np.ndarray, alpha: float,
                   mode: str = 'transport', *,
                   strength: float = 1.0) -> np.ndarray:
    """
    Dispatch to the selected envelope lane. Unknown modes fall back to blend.

    'transport' delegates to `residual.morph_residual`, which is the SAME
    symmetric McCann barycentre the residual lane uses, mass conserved. Delegated
    rather than reimplemented: the whole argument of this module is that the two
    lanes should obey one rule, and two copies of that rule would be free to
    drift. `tests/test_fusion_envelope.py` pins the delegation.
    """
    if mode == 'transport':
        from engine.fusion.residual import morph_residual
        return morph_residual(env_a, env_b, alpha, 'transport',
                              strength=strength)
    return blend_envelope(env_a, env_b, alpha)


def band_strength(
    n_bins: int,
    sr: int,
    *,
    corner_hz: float,
    lo: float = 1.0,
    hi: float = 0.0,
    octaves: float = 1.0,
) -> np.ndarray:
    """
    Per-bin envelope strength: `lo` below `corner_hz`, `hi` above it.

    WHY A BAND AT ALL. The envelope lane imposes one correction across the whole
    spectrum, and the two ends of the spectrum are not the same problem. Below
    ~2 kHz the envelope IS the formant structure — the thing that says which
    instrument this is, and the thing `transport` moves well. Above it the
    envelope is mostly the noise floor's tilt, where imposing a target shape on
    a bank of high partials buys a brightness change nobody asked for and costs
    the source's own air. This lets the correction be spent where it reads.

    RAISED COSINE IN LOG FREQUENCY, over `octaves` centred on the corner. Log
    because a linear ramp across a corner at 2 kHz would still be transitioning
    at 6 kHz; raised-cosine because a hard step puts a discontinuity into a
    per-bin gain array, and a discontinuity in a gain array is a click when the
    frame it multiplies is overlap-added against its neighbour.

    Bin 0 (DC) is clamped to `lo` rather than evaluated: its frequency is zero
    and log(0) is undefined. Nothing musical lives there and the envelope's own
    floor already handles it.
    """
    n_bins = int(n_bins)
    if n_bins <= 0:
        return np.ones(0, dtype=np.float64)
    lo = float(lo)
    hi = float(hi)
    corner_hz = float(corner_hz)
    if corner_hz <= 0.0 or lo == hi:
        return np.full(n_bins, lo, dtype=np.float64)

    freqs = np.arange(n_bins, dtype=np.float64) * (float(sr) / 2.0) / max(n_bins - 1, 1)
    octaves = max(float(octaves), 1e-6)
    with np.errstate(divide='ignore', invalid='ignore'):
        # Position across the transition in octaves, 0 at the bottom edge.
        u = (np.log2(np.maximum(freqs, 1e-9) / corner_hz) / octaves) + 0.5
    u = np.clip(np.nan_to_num(u, nan=0.0, neginf=0.0, posinf=1.0), 0.0, 1.0)
    ramp = 0.5 - 0.5 * np.cos(np.pi * u)          # 0 below, 1 above, smooth across
    out = lo + (hi - lo) * ramp
    out[0] = lo
    return out


def envelope_gain(
    model_env: np.ndarray,
    target_env: np.ndarray,
    *,
    strength=1.0,
    max_db: float = 12.0,
    floor_db: float = -90.0,
    normalize: bool = True,
) -> np.ndarray:
    """
    Per-bin linear gain that moves `model_env` toward `target_env`.

    `strength` interpolates in dB: 0.0 returns all-ones (an exact no-op, so the
    lane can be A/B'd against itself), 1.0 imposes the target fully. It may be a
    SCALAR or a per-bin ARRAY (see `band_strength`) — the array form is applied
    to the centred, clamped shape term, so a band where strength is 0 is left
    exactly as the model had it while the rest is corrected. An all-zero array
    is the same exact no-op as the scalar 0.0.

    `max_db` clamps the SHAPE term. This is not decoration — where the model has
    almost nothing and the target wants something, the ratio is unbounded, and an
    unclamped gain would try to manufacture a formant out of the numerical floor
    and amplify whatever noise is sitting there. 12 dB is a large correction to a
    spectral envelope; it is a limiter, not an operating point.

    Note what the clamp does and does not bound. It bounds the per-bin correction
    RELATIVE TO the frame's own broadband offset, not the returned gain: with
    `normalize` on, a broadband factor is applied afterwards to conserve energy
    exactly, so an individual gain can reach 2*max_db. That is the deliberate
    trade — the property worth having exactly is energy conservation, because a
    systematic level drift would be absorbed by `energy_match` and become
    invisible, whereas the clamp is a safety limiter on the one term that can run
    away, and it still binds there.

    `floor_db` is a RELATIVE dynamic-range floor applied to each envelope against
    its own peak, so bins that are silent in both stay silent instead of
    generating a ratio of two near-zeros.

    `normalize` makes the correction ENERGY-CONSERVING against the model:
    sum((model*gain)^2) == sum(model^2). With it on this function can only
    redistribute energy, never change how much there is — the same invariant
    `residual.morph_residual` enforces with `conserve_mass`, and for the same
    reason. It keeps the lane-gain derivations authoritative, so any level
    change in an A/B is attributable to something other than this lane, and it
    stops `energy_match` from having to absorb a drift that would otherwise show
    up as the harmonic:noise balance breathing across the sweep.

    Done in two steps, and the order matters. The weighted mean is removed BEFORE
    the clamp so the clamp bites symmetrically — a correction that is uniformly
    +9 dB before centring would otherwise clip only on one side and turn a pure
    level offset into a shape change. The energy rescale is applied AFTER, so
    conservation holds for what is actually returned rather than for a
    pre-clamp intermediate.
    """
    m, t = _align(model_env, target_env)
    n = len(m)
    if n == 0:
        return np.ones(0, dtype=np.float64)

    if np.isscalar(strength):
        strength = float(strength)
        if strength == 0.0:
            return np.ones(n, dtype=np.float64)
    else:
        strength = np.asarray(strength, dtype=np.float64)
        if strength.size != n:
            # Resample a curve built for a different grid rather than failing a
            # render: the caller's bin count is authoritative.
            strength = np.interp(np.linspace(0.0, 1.0, n),
                                 np.linspace(0.0, 1.0, max(strength.size, 1)),
                                 strength if strength.size else np.ones(1))
        if not np.any(strength):
            return np.ones(n, dtype=np.float64)

    peak_m = float(np.max(m)) if n else 0.0
    peak_t = float(np.max(t)) if n else 0.0
    if peak_m <= 0.0 or peak_t <= 0.0:
        return np.ones(n, dtype=np.float64)

    rel = 10.0 ** (float(floor_db) / 20.0)
    m = np.maximum(m, peak_m * rel)
    t = np.maximum(t, peak_t * rel)

    g_db = 20.0 * np.log10(t / m)
    if normalize:
        w = t / max(float(np.sum(t)), 1e-30)
        g_db = g_db - float(np.sum(w * g_db))
    g_db = np.clip(g_db, -float(max_db), float(max_db)) * strength
    gain = np.power(10.0, g_db / 20.0)

    if normalize:
        m2 = float(np.sum(m ** 2))
        got = float(np.sum((m * gain) ** 2))
        if m2 > 1e-30 and got > 1e-30:
            gain = gain * float(np.sqrt(m2 / got))
    return gain
