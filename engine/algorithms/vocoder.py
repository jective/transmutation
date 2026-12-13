# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Classic Cross-Synthesis (Vocoder) Morph Algorithm

Extracts the spectral envelope of one source ("modulator") and applies it
to the excitation of the other ("carrier"). Classic vocoder character:
vocal formants on a synth pad, drum-loop dynamics gating a guitar, etc.

Carrier provides:  fine harmonic structure (excitation) + phase / pitch.
Modulator provides: spectral envelope (formant / coarse timbre).

Slots into STFT_DOMAIN via get_frame_fn(), so it participates in IN-DOMAIN
spectral blending with other STFT-family algorithms (STFT, SIN, SMS, FMT,
TRN) when mixed.

Defaults: carrier='MORPH', modulator='MORPH' so a
bare engine call FOLLOWS the morph envelope (collapses toward a normal STFT
morph), matching the UI default. Classic cross-synthesis is
opt-in by setting carrier='A', modulator='B' (the asymmetric, morph-independent
preset). Previously the engine default was asymmetric, which made a direct
engine call morph-independent and contradicted the UI default.

`_frame_interp` and `_to_ola_frame` are inherited from MorphAlgorithm.
"""
import numpy as np
import scipy.ndimage as ndimage

from .base import (MorphAlgorithm, ola, stft_analyze,
                   energy_match, peak_locked_phase, split_warp)


class VocoderMorph(MorphAlgorithm):
    """Spectral cross-synthesis: modulator envelope × carrier excitation."""

    def get_frame_fn(self, a, b, env, warp_fn=None):
        N, hop, win = self.N, self.hop, self.win
        nf = len(env)

        # Analyse both sources up front; ola() drives frame() per-output-frame
        fa = stft_analyze(a, N, hop, win, n_frames=nf)
        fb = stft_analyze(b, N, hop, win, n_frames=nf)

        # ── Parameters ────────────────────────────────────────────────
        # bands controls envelope smoothing width: more bands = narrower
        # smoothing window = finer timbre detail. Clamped to [1, 500] to
        # block junk presets from collapsing win_len to 1 or thrashing on
        # absurd values.
        bands = max(1, min(500, int(self.alg_params.get('voc_bands', 30))))
        win_len = max(3, N // (2 * bands))

        # Case-insensitive carrier/modulator selectors. UI sends 'A'/'B'/
        # 'MORPH' (uppercase); we lowercase here so either casing works.
        carrier_mode = str(self.alg_params.get('voc_carrier', 'MORPH')).lower()
        modulator_mode = str(self.alg_params.get('voc_modulator', 'MORPH')).lower()
        # Imprint clamped to [0, 1] — values outside this range produce
        # extrapolated envelopes that can invert or runaway-amplify
        # (envelope blend is (1-imprint)*car + imprint*mod).
        imprint = max(0.0, min(1.0, float(self.alg_params.get('voc_imprint', 1.0))))
        # voc_imprint as a continuous mod
        # destination (formant motion). When a route targets it the imprint is
        # re-read per frame; with no route mm.get returns the static `imprint`
        # unchanged → byte-identical.
        _mm = self._mm
        _mod_imprint = _mm is not None and _mm.has_target('voc_imprint')

        def extract_envelope(mag):
            """Smooth magnitude spectrum along frequency to extract envelope."""
            return ndimage.uniform_filter1d(mag, size=win_len, mode='nearest')

        def resolve_excitation(mode, alpha, mag_a, mag_b, exc_a, exc_b, ph_a, ph_b):
            """Pick excitation + phase based on mode string.

            For the 'morph' case the phase is peak-locked against the RAW
            magnitudes (not the excitations), matching the convention used
            by STFTMorph / SinusoidalMorph / FormantMorph. Excitations are
            the mag/env ratio, so peak detection on them would chase the
            residual rather than the spectral peaks the listener actually
            hears as harmonic content. Owner-flagged 2026-05-23.
            """
            if mode == 'a':
                return exc_a, ph_a
            if mode == 'b':
                return exc_b, ph_b
            exc = (1.0 - alpha) * exc_a + alpha * exc_b
            ph = peak_locked_phase(mag_a, ph_a, mag_b, ph_b, alpha)
            return exc, ph

        def resolve_envelope(mode, alpha, env_a, env_b):
            """Pick envelope based on mode string."""
            if mode == 'a':
                return env_a
            if mode == 'b':
                return env_b
            return (1.0 - alpha) * env_a + alpha * env_b

        # Side-aware onset-align warp (leader select). Sides stay
        # sides: carrier/modulator roles are resolved AFTER the reads, so
        # warping A instead of B never swaps the cross-synthesis roles.
        wa, wb = split_warp(warp_fn)

        def frame(i):
            alpha = float(env[i])

            mag_a, ph_a = self._frame_interp(fa, i, nf, wa)
            mag_b, ph_b = self._frame_interp(fb, i, nf, wb)

            env_a = extract_envelope(mag_a)
            env_b = extract_envelope(mag_b)

            # Floor the envelope at 1% of its own peak — prevents
            # the mag/env division from amplifying sub-noise-floor bins into
            # screaming spikes that then get re-imprinted by the modulator.
            #
            # The excitation itself is no
            # longer hard-clipped. A narrow harmonic sits far above the
            # smoothed envelope (probe: -10.6 dB peak loss at alpha 0 with
            # defaults), so clip(mag/env, 0, 10) attenuated peaks even at
            # the endpoints. The floored envelope is now used on BOTH sides
            # of the divide/reconstruct, making the default MORPH/MORPH
            # route algebraically exact at alpha 0/1 (env_floor * mag /
            # env_floor == mag, any imprint, any band count); spike
            # protection moves to a RELATIVE per-bin ceiling on the product
            # below, which cannot touch an identity endpoint.
            env_a_floor = np.maximum(env_a, 0.01 * np.max(env_a) + 1e-12)
            env_b_floor = np.maximum(env_b, 0.01 * np.max(env_b) + 1e-12)
            exc_a = mag_a / env_a_floor
            exc_b = mag_b / env_b_floor

            exc, ph = resolve_excitation(
                carrier_mode, alpha, mag_a, mag_b, exc_a, exc_b, ph_a, ph_b)
            mod_env = resolve_envelope(modulator_mode, alpha,
                                       env_a_floor, env_b_floor)

            imp_i = _mm.get('voc_imprint', imprint, i, nf) if _mod_imprint else imprint
            if imp_i < 1.0:
                car_env = resolve_envelope(carrier_mode, alpha,
                                           env_a_floor, env_b_floor)
                applied_env = (1.0 - imp_i) * car_env + imp_i * mod_env
            else:
                applied_env = mod_env

            mag_out = applied_env * exc
            # Relative spike ceiling: a bin may run up to 10x the
            # applied envelope (the old absolute cap's intent) OR 10x the
            # source crossfade at this alpha, whichever is larger. Bins loud
            # in neither the envelope nor either source — the pathological
            # near-silence divisions the old clip guarded — stay bounded;
            # a genuine source peak always passes (mag <= 10*mag holds
            # trivially), so endpoints remain exact.
            mag_ref = (1.0 - alpha) * mag_a + alpha * mag_b
            np.minimum(mag_out, 10.0 * np.maximum(applied_env, mag_ref),
                       out=mag_out)
            # Magnitudes must be non-negative. Float error from the
            # division can produce vanishing negatives.
            np.maximum(mag_out, 0.0, out=mag_out)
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
                  warnings=self.cfg.warnings, alg_name='VOCODER',
                  pre_frames=roll.pre_f)
        return energy_match(out, a, b, env,
                            warnings=self.cfg.warnings, alg_name='VOCODER')
