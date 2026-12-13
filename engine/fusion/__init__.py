# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
TRANSMUTATION — Fusion package

Machinery for making a morph sound like ONE object rather than two, plus the
measurement needed to tell whether it worked.

  metrics.py      fusion measurement — pitch candidates, roughness, endpoint
                  transparency, harmonic/noise ratio, trajectory shape
  trajectory.py   alpha-sweep driver + SVG plotting

  diagnose.py     will PARTIAL work on this material? capture / match / travel
  correspondence.py  pluggable partial-pairing policies
  residual.py     the residual lane: crossfade | transport
  window_fit.py   analysis window chosen per pair by probe
  envelope.py     the spectral-envelope lane — CDP's Specenv shape
  alpha_map.py    what the morph slider actually means on THIS pair, measured,
                  and the corrected alpha curve as MSEG points
  fixtures.py     synthetic source pairs with known correct answers

Planned modules:
  f0.py           unified f0 estimation and log-Hz interpolation
  transient.py    attack segmentation, parameterisation, re-injection
  micromod.py     vibrato / tremolo / jitter analysis and re-imposition
  axes.py         the AxisSet that steers all of the above independently

Deliberately NOT re-exported here: everything below `metrics`. Those modules
import `engine.algorithms.partial`, which imports back into this package at call
time, so eagerly importing them from `__init__` would turn a working late-bound
cycle into an import-order bug. Import them by module.

Nothing in this package imports from engine.ui_* or touches templates/static —
it is backend-only by construction.
"""
from .metrics import (  # noqa: F401
    ModeVerdict,
    PitchCandidate,
    PitchVerdict,
    RenderMetrics,
    TrajectoryVerdict,
    average_spectrum,
    endpoint_transparency,
    segment_report,
    STEADY_STATE_FRAC,
    harmonic_noise_ratio,
    measure_render,
    mfcc_path,
    pitch_candidates,
    roughness,
    spectral_modes,
    trajectory_metrics,
)

from .onset_match import match_onsets

__all__ = [
    'match_onsets',
    'ModeVerdict',
    'PitchCandidate',
    'PitchVerdict',
    'RenderMetrics',
    'TrajectoryVerdict',
    'average_spectrum',
    'endpoint_transparency',
    'segment_report',
    'STEADY_STATE_FRAC',
    'harmonic_noise_ratio',
    'measure_render',
    'mfcc_path',
    'pitch_candidates',
    'roughness',
    'spectral_modes',
    'trajectory_metrics',
]
