# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
HPSS-Assisted Morph

Splits each source into a HARMONIC (pitched/tonal) and a PERCUSSIVE
(transient/stochastic) component via median-filter HPSS, then morphs each
component with the right tool for the job:

  • Harmonic  → STFTMorph phase-vocoder. Pitch/resonance morph cleanly,
                no transient smearing (there are no transients here).
  • Percussive → transient-aware time-domain crossfade. Attacks stay sharp
                and punchy instead of going 'watery' through a phase vocoder.

Recombined as harmonic + percussive, then energy-matched.

Audio-domain algorithm (no get_frame_fn): it does whole-signal source
separation + an internal STFTMorph pass + a time-domain crossfade, so it
could never participate in in-domain STFT blending — the mixer ran it via
.morph() and weighted-summed the result. (That mixer was removed
2026-08-01, and HPS was unregistered 2026-07-31; the file is kept because
its harmonic/percussive split is where the SNT lane engine starts.)

Transient awareness: the morph envelope `env` handed to this algorithm has
ALREADY been shaped by engine.transients.transient_envelope upstream
(engine/morph.py — applied to `env` before the algorithm sees it) whenever
the global Transient-Aware toggle is on. So the percussive crossfade weight
is inherently transient-aware; we do not (and must not) re-derive it here.
Use the pre-shaped `env` directly. There is no separate
`build_transient_envelope` helper.

Exposed parameters (UI code HPS → engine keys hpss_*):
  hpss_margin_harm (1.0–5.0): harmonic separation margin (higher = stricter,
      more energy assigned to percussive).
  hpss_margin_perc (1.0–5.0): percussive separation margin.
"""
import numpy as np

# Import order matters: .base pulls engine.config, which pins NUMBA_CACHE_DIR
# in os.environ. numba reads that env var at import time and numba is loaded by
# `import librosa`, so engine.config MUST run before librosa is imported.
from .base import MorphAlgorithm, energy_match, trim_pad
from .stft import STFTMorph

import librosa  # noqa: E402  — after engine.config (via .base) sets NUMBA_CACHE_DIR


class HPSSMorph(MorphAlgorithm):
    """Harmonic→phase-vocoder, percussive→transient-aware crossfade."""

    def morph(self, a: np.ndarray, b: np.ndarray, env: np.ndarray,
              warp_fn=None) -> np.ndarray:
        out_n = self.out_n

        # Separation margins. librosa requires margin >= 1.0; clamp to the
        # UI-declared [1, 5] range to block junk presets from producing
        # degenerate (all-harmonic / all-percussive) splits.
        margin_h = max(1.0, min(5.0, float(self.alg_params.get('hpss_margin_harm', 1.0))))
        margin_p = max(1.0, min(5.0, float(self.alg_params.get('hpss_margin_perc', 1.0))))

        # Median-filter kernel size.
        # Larger kernels give a cleaner harmonic/percussive split (less
        # cross-bleed between the two morph paths) for more analysis time.
        # Clamp to [17, 127] and force odd (median filters need an odd window).
        kernel = int(round(float(self.alg_params.get('hpss_kernel', 31))))
        kernel = max(17, min(127, kernel)) | 1

        a32 = np.ascontiguousarray(a, dtype=np.float32)
        b32 = np.ascontiguousarray(b, dtype=np.float32)

        # 1. Harmonic / percussive source separation (median-filter HPSS).
        a_harm, a_perc = librosa.effects.hpss(a32, margin=(margin_h, margin_p),
                                              kernel_size=kernel)
        b_harm, b_perc = librosa.effects.hpss(b32, margin=(margin_h, margin_p),
                                              kernel_size=kernel)

        # 2. Harmonic components → standard phase-vocoder morph (returns out_n).
        #    Reuse the existing STFTMorph wired to the same AlgConfig so FFT
        #    size / overlap / cancellation all match the rest of the render.
        harm_morpher = STFTMorph(self.cfg)
        morphed_harm = harm_morpher.morph(
            a_harm.astype(np.float64), b_harm.astype(np.float64), env, warp_fn)

        # 3. Percussive components → transient-aware time-domain crossfade.
        #    `env` is already transient-shaped upstream (see module docstring).
        #    Interpolate the per-frame alpha onto the per-sample output grid,
        #    and length-match the percussive components to out_n (the draft's
        #    original code multiplied source-length perc arrays by an out_n
        #    envelope — a shape mismatch; trim_pad fixes it).
        nf = len(env)
        if nf > 1:
            env_samp = np.interp(
                np.arange(out_n),
                np.linspace(0.0, out_n - 1, nf),
                np.asarray(env, dtype=np.float64))
        else:
            env_samp = np.full(out_n, float(env[0]) if nf else 0.0)

        a_perc_n = trim_pad(a_perc.astype(np.float64), out_n)
        b_perc_n = trim_pad(b_perc.astype(np.float64), out_n)
        morphed_perc = (1.0 - env_samp) * a_perc_n + env_samp * b_perc_n

        # 4. Recombine harmonic + percussive, then energy-match to the
        #    morph-weighted input RMS (single output gain).
        out = trim_pad(np.asarray(morphed_harm, dtype=np.float64), out_n) + morphed_perc
        return energy_match(out, a, b, env,
                            warnings=self.cfg.warnings, alg_name='HPSS')
