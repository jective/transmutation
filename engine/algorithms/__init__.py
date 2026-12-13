# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
TRANSMUTATION — Algorithm Registry  v0.7

Maps algorithm name strings to their MorphAlgorithm subclasses.
SpectralMorpher imports REGISTRY and STFT_DOMAIN from here.

Adding a new algorithm:
    1. Create engine/algorithms/myalg.py with class MyAlgMorph(MorphAlgorithm)
    2. Add it to REGISTRY below
    3. Optionally add to STFT_DOMAIN if it implements get_frame_fn()
"""
from .stft       import STFTMorph
from .sms        import SMSMorph
from .formant    import FormantMorph
from .transport  import TransportMorph
from .nmf        import NMFMorph
from .granular   import GranularMorph
from .erb         import ERBEnvelopeMorph
from .partial     import PartialMorph

REGISTRY: dict = {
    'stft':       STFTMorph,
    'sms':        SMSMorph,
    'formant':    FormantMorph,
    'transport':  TransportMorph,
    'nmf':        NMFMorph,
    'granular':   GranularMorph,
    'erb':        ERBEnvelopeMorph,
    'partial':    PartialMorph,
}

# Algorithms that implement get_frame_fn() for in-domain spectral blending.
# All others (NMF, Granular, Resonator, Partial) are blended in the audio
# domain.
STFT_DOMAIN: frozenset = frozenset({'stft', 'sms', 'formant', 'transport', 'erb'})

# Algorithms with a TRUE 4-way path — morph4(sources, env_x, env_y) renders
# all four corners in ONE simultaneous pass instead of the 2x2-way cascade.
#
# DERIVED from the registry, never restated as a literal. A hand-written set
# is how five retired engines rendered as blank picker chips for three
# commits; the same trap applies here, where a stale literal would make the
# render-time estimator disagree with the dispatch about which path runs.
# engine/morph.py asks the algorithm INSTANCE directly (the most direct
# question); engine/render_estimate.py needs the answer by engine_key, which
# is what this is for.
TRUE_4WAY: frozenset = frozenset(
    key for key, cls in REGISTRY.items()
    if callable(getattr(cls, 'morph4', None)))
