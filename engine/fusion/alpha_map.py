# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
The morph slider does not mean the same thing on two different pairs.

THE REPORT. The owner, on a bellbirds->water traverse: *"what i hear is source b
rising in amplitude too quickly. i tend toward an enveloping shape where a/b
enter / exit slowly and plenty of time spent not morphing much (little movement)
around the centre of the two (where it's both)."*

THE MEASUREMENT. Sweep alpha at constant hold, take each render's MFCC mean, and
project it onto the A->B axis built from the SOURCES. That says where the render
actually sits, on a scale where 0 is A and 1 is B. Nine steps, 10 s, shipped
defaults:

    pair                  algorithm    alpha at the perceptual halfway point
    bellbirds--water      PARTIAL      0.246
    bellbirds--water      TRANSPORT    0.322
    clarinet--bellbirds   PARTIAL      0.835
    clarinet--bellbirds   TRANSPORT    0.713
    stringplat--clarinet  PARTIAL      0.465
    stringplat--clarinet  TRANSPORT    0.806

On the owner's reference pair a render is halfway to water by alpha=0.246, and
77% of the way by alpha=0.5 — so the whole second half of the slider covers 23%
of the distance. That is the report, in a number.

TWO THINGS THE TABLE SETTLES.

  * It is NOT a defect in PARTIAL's amplitude lane. TRANSPORT front-loads on the
    same pair while sharing none of that code, and on stringplat--clarinet the
    two algorithms are skewed in OPPOSITE directions (0.465 against 0.806). The
    alpha->perception mapping is a property of the MATERIAL as much as of the
    algorithm. Changing how `_blend_matched` interpolates amplitude was the
    obvious suspect and the measurement does not support it; it is recorded here
    so it is not re-attempted.
  * A fixed curve cannot fix it either. The three pairs need corrections in
    different directions, so any single global reshaping helps one pair and
    hurts another. `alpha_response` in morph.py is exactly such a curve, and it
    bends the wrong way for this complaint: at full it maps 0.25 -> 0.51, which
    makes B arrive sooner still.

SO THE CORRECTION HAS TO BE MEASURED PER PAIR. `linearising_alpha` inverts the
measured curve: the alpha that actually delivers the position asked for.
`dwell_curve` composes that with the owner's requested shape — slow out of A, a
long stretch near the perceptual middle, slow into B — and returns MSEG points,
which is what the morph envelope already eats.

WHY A RENDERED PROBE AND NOT A STATISTIC. Four separate analysis-side proxies
have been tried on this branch and all four measured FALSE (see partial.py:
track length, residual frame size, minimum-distance correspondence, and every proxy in window_fit.py).
A statistic describing the analysis is not a statement about what the synthesis
will sound like, and this is a question about the synthesis. The probe costs
renders and is honest; a cheap number would not be.

PROBE LENGTH. Measured at 2 s and at 10 s on all three pairs: 0.215/0.246,
0.765/0.835, 0.456/0.465. A 2 s probe predicts the 10 s answer within 0.07,
which is the same result `window_fit` found for the window probe and the
same reason it is trusted — the cheap version agrees with the expensive one.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from engine.config import SR_TARGET

# Default sweep resolution. Nine is enough to invert without the interpolation
# inventing structure, and it is nine renders — the cost is linear in this.
_DEFAULT_STEPS = 9


def alpha_positions(
    renders: Sequence[np.ndarray],
    a: np.ndarray,
    b: np.ndarray,
    sr: int = SR_TARGET,
) -> List[float]:
    """Where each render sits on the A->B axis: 0 is source A, 1 is source B.

    Delegates to `metrics.mfcc_path` and `metrics.trajectory_metrics` rather
    than projecting here. Duplicated math is the recurring defect on this branch
    (including the mask-grid mismatch), and the axis
    convention in particular has one correct definition — built from the
    SOURCES, never from the render's own endpoints, which would make any morph
    look complete by construction.
    """
    from engine.fusion.metrics import mfcc_path, trajectory_metrics

    refs = mfcc_path([np.asarray(a, dtype=np.float64),
                      np.asarray(b, dtype=np.float64)], sr)
    path = mfcc_path([np.asarray(r, dtype=np.float64) for r in renders], sr)
    return list(trajectory_metrics(path, ref_a=refs[0], ref_b=refs[1]).positions)


def alpha_at_position(alphas: Sequence[float], positions: Sequence[float],
                      target: float = 0.5) -> float:
    """The alpha that first reaches `target` along the A->B axis.

    FIRST crossing, not nearest: a curve that overshoots and settles back should
    be reported where the ear first arrives, which is when B takes over.
    """
    a = np.asarray(alphas, dtype=np.float64)
    p = np.asarray(positions, dtype=np.float64)
    for i in range(1, len(p)):
        if p[i - 1] < target <= p[i] and (p[i] - p[i - 1]) > 1e-9:
            t = (target - p[i - 1]) / (p[i] - p[i - 1])
            return float(a[i - 1] + t * (a[i] - a[i - 1]))
    return float('nan')


def _monotone(positions: Sequence[float]) -> np.ndarray:
    """Running maximum — 'the morph does not go backwards'.

    The measured curve wobbles: MFCC means over nine renders are not noiseless,
    and a non-monotone curve has no single inverse. Taking the running maximum
    is the honest repair rather than smoothing, because it leaves genuinely flat
    stretches flat instead of inventing detail across them — and a flat stretch
    is real information (it is a range of the slider where nothing happens).
    """
    return np.maximum.accumulate(np.asarray(positions, dtype=np.float64))


def _pin_endpoints(alpha: np.ndarray) -> np.ndarray:
    """alpha still has to start at exactly 0 and end at exactly 1.

    Endpoint transparency is the property of this algorithm most closely held by
    test, and an inverse read off a noisy measurement will cheerfully violate
    it: on clarinet--bellbirds the alpha=0 render measured at -0.01, so the
    inverse of "position 0" is an alpha above zero, and the corrected traverse
    would never play source A at all. That is measurement noise promoted into
    the render.
    """
    out = np.clip(np.asarray(alpha, dtype=np.float64).copy(), 0.0, 1.0)
    if out.size:
        out[0] = 0.0
        out[-1] = 1.0
    return np.maximum.accumulate(out)


def linearising_alpha(
    alphas: Sequence[float],
    positions: Sequence[float],
    targets: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """The alpha curve whose PERCEIVED position moves evenly from A to B.

    Inverts the measured curve. `targets` defaults to an even ramp; pass
    `dwell_shape(...)` for the owner's shape instead.

    Clamped to the measured alpha range at both ends: extrapolating an inverse
    past the data is how a correction ends up asking for alpha 1.4.
    """
    a = np.asarray(alphas, dtype=np.float64)
    p = _monotone(positions)
    if targets is None:
        targets = np.linspace(0.0, 1.0, len(a))
    t = np.asarray(targets, dtype=np.float64)
    return _pin_endpoints(np.interp(t, p, a, left=a[0], right=a[-1]))


def smoothstep(t):
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def dwell_shape(t, flat: float = 0.45) -> np.ndarray:
    """The owner's requested shape, as PERCEIVED position over time.

    Slow out of A, a plateau at the halfway point, slow into B. `flat` is the
    fraction of the traverse spent at the centre.

    Smoothstep in and smoothstep out, so there is no corner anywhere. A corner
    in an alpha curve is a simultaneous step in every partial's frequency and
    every band of the residual, which is audible as a click even though nothing
    in the signal path is discontinuous.

    Note this describes POSITION, not alpha. Feed it to `linearising_alpha` as
    the target and the returned alpha curve is what the MSEG should draw.
    """
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    flat = float(np.clip(flat, 0.0, 0.98))
    edge = (1.0 - flat) / 2.0
    out = np.full(t.shape, 0.5, dtype=np.float64)
    if edge <= 1e-9:
        return out
    rise = t < edge
    out[rise] = 0.5 * smoothstep(t[rise] / edge)
    fall = t > edge + flat
    out[fall] = 0.5 + 0.5 * smoothstep((t[fall] - edge - flat) / edge)
    return out


def as_mseg(alpha: Sequence[float]) -> List[dict]:
    """MSEG points for `_MSEG_PRESETS` / `state.engine.mseg`.

    x is normalised time, y is alpha. Tension 0 — the shaping is already in the
    y values, and a tension on top would bend a curve that was measured.
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    n = len(alpha)
    xs = np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(1)
    return [{'x': round(float(x), 4), 'y': round(float(y), 4), 'tension': 0.0}
            for x, y in zip(xs, alpha)]


def probe_pair(
    a: np.ndarray,
    b: np.ndarray,
    *,
    alg_key: str = 'partial',
    steps: int = _DEFAULT_STEPS,
    length: float = 2.0,
    fft_size: int = 4096,
    overlap: int = 4,
    alg_params: Optional[dict] = None,
    sr: int = SR_TARGET,
) -> dict:
    """Measure one pair and return the corrections for it.

    `length` defaults to 2 s on the evidence in this module's docstring: the
    short probe agreed with the 10 s answer within 0.07 on all three pairs
    measured. It is still `steps` renders, so on PARTIAL this is tens of
    seconds, not milliseconds — call it from an explicit analyse action, not
    from the render path.

    Returns positions, alpha50, and both correction curves as MSEG points.
    """
    from engine.fusion.trajectory import frame_count, run_algorithm

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    alphas = np.linspace(0.0, 1.0, max(2, int(steps)))
    nf = frame_count(length, fft_size, overlap)

    renders = []
    for al in alphas:
        env = np.full(nf, float(al), dtype=np.float64)
        out, _ = run_algorithm(alg_key, a, b, env, length=length,
                               fft_size=fft_size, overlap=overlap,
                               alg_params=alg_params)
        renders.append(out)

    positions = alpha_positions(renders, a, b, sr)
    t = np.linspace(0.0, 1.0, len(alphas))
    return {
        'algorithm': alg_key,
        'alphas': [float(x) for x in alphas],
        'positions': positions,
        'alpha50': alpha_at_position(alphas, positions, 0.5),
        'linear_mseg': as_mseg(linearising_alpha(alphas, positions, t)),
        'dwell_mseg': as_mseg(
            linearising_alpha(alphas, positions, dwell_shape(t))),
    }
