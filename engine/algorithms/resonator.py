# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Physical Resonator Morph Algorithm  v1.3

Changelog:
v1.3 - Eliminated inner-loop array allocations. Pre-allocated a single `out_block` 
       scratch buffer outside the block processing loop, using highly optimized 
       `.fill(0.0)` to clear it per-iteration, reducing GC pressure and overhead.
v1.2 - Transitioned the filter bank to block-wise processing. Pre-calculates SOS matrices 
       and maintains filter state (zi) between blocks to eliminate full-length array 
       allocations and large array additions that caused cache thrashing. Cancellation 
       checks now occur per block for tighter thread abort responsiveness.
v1.1 - Optimized envelope follower (hop=512 + interp), precomputed exciter, and 
       capped max modes for short renders.

Treats Source A as an 'exciter' (energy/impact) and Source B as a 
'resonator' (timbre/harmonic structure).

Architecture:
  1. Extract amplitude envelope of Source A.
  2. Extract spectral peaks (modes) of Source B.
  3. Create a bank of high-Q resonators (bandpass filters) tuned to 
     Source B's strongest harmonics.
  4. Excite the resonator bank using Source A's signal, gated by its envelope.
  5. Alpha mapping (equal-power crossfade between resonator and Source B):
     0.0 → 100% resonator (Source A exciting Source B's modes)
     0.5 → Equal-power mix of resonator and Source B direct
     1.0 → 100% Source B direct
"""
import numpy as np
from scipy.signal import butter, sosfilt, find_peaks
from .base import MorphAlgorithm, stft_analyze, energy_match, check_cancel
from engine.config import SR_TARGET

class ResonatorMorph(MorphAlgorithm):
    """
    Physical Modal Synthesis morphing.
    Best for 'plucking' a harmonic sound with a noisy/transient sound.
    """

    def morph(self, a, b, env, warp_fn=None) -> np.ndarray:
        # warp_fn was accepted and silently
        # discarded. The resonator has no B-side timeline at all (B is
        # reduced to a static mode bank from its MEAN spectrum), so a pair
        # warp cannot apply. Declare it instead of eating it.
        if warp_fn is not None:
            self.cfg.warnings.append(
                "RESONATOR: onset alignment is not supported by this engine "
                "— the pair warp was ignored (source B contributes a static "
                "mode bank, not a timeline).")
        # Parameters
        n_modes = int(self.alg_params.get('res_modes', 24))
        decay   = float(self.alg_params.get('res_decay', 0.5))  # 0 to 1
        
        out_n = self.out_n
        nf    = len(env)

        # Honor the user's MODES fully.
        # Was `min(n_modes, max(4, int(out_n/SR*12)))`, which silently dropped
        # high mode counts on short renders. Modal density is a TIMBRAL property,
        # independent of render duration (64 resonant modes on a 0.5 s hit is a
        # legitimate, audibly-different sound), and CPU is irrelevant for this
        # offline tool — 64 filters on 0.5 s is trivial.
        # The 4–256 UI clamp on res_modes stays
        # as the real bound; floor at 1 here purely defensively.
        n_modes_effective = max(1, n_modes)

        # 1. Analyze Source B for Modes (Spectral Peaks)
        N, hop, win = self.N, self.hop, self.win
        fb = stft_analyze(b, N, hop, win)
        mean_mag_b = np.mean([m for m, _ in fb], axis=0)
        
        # Find strongest peaks
        peaks, props = find_peaks(mean_mag_b, height=np.max(mean_mag_b)*0.01)
        sorted_indices = np.argsort(mean_mag_b[peaks])[::-1]
        top_peaks = peaks[sorted_indices][:n_modes_effective]
        
        freqs = top_peaks * (SR_TARGET / N)
        freqs = np.clip(freqs, 20.0, SR_TARGET/2 - 100)
        
        if len(freqs) == 0:
            # The no-peak fallback
            # returned `b` at its SOURCE length, not out_n, so a peakless B
            # (silence/noise) produced a wrong-length render that the caller then
            # mis-aligned. Trim/pad to out_n, matching the normal return path's
            # b_p handling below.
            b_p = b[:out_n] if len(b) >= out_n else np.pad(b, (0, out_n - len(b)))
            return energy_match(b_p, a, b, env,
                                warnings=self.cfg.warnings, alg_name='RESONATOR')

        # 2. Extract Amplitude Envelope of Source A
        from engine.modmatrix import compute_envelope
        # Use hop=512 for performance, then interpolate up to per-sample resolution
        env_a_coarse = compute_envelope(a, SR_TARGET, attack=0.005, release=0.05, hop=512)
        
        len_a = len(a)
        if len(env_a_coarse) > 1:
            coarse_x = np.linspace(0, len_a - 1, len(env_a_coarse))
            fine_x = np.arange(len_a)
            env_a_fine = np.interp(fine_x, coarse_x, env_a_coarse)
        elif len(env_a_coarse) == 1:
            env_a_fine = np.full(len_a, env_a_coarse[0])
        else:
            env_a_fine = np.zeros(len_a)

        if len(env_a_fine) < out_n:
            env_a = np.pad(env_a_fine, (0, out_n - len(env_a_fine)), mode='edge')
        else:
            env_a = env_a_fine[:out_n]

        # 3. Create Resonator Bank
        Q = 10.0 + decay * 500.0
        a_p = a[:out_n] if len(a) >= out_n else np.pad(a, (0, out_n - len(a)))
        exciter = a_p * env_a
        
        out_res = np.zeros(out_n)
        cancel = self.cfg.cancel
        
        # Pre-calculate SOS matrices and initialize filter states
        sos_list = []
        zi_list = []
        for f in freqs:
            bw = f / Q
            nyq = SR_TARGET / 2.0
            lo = np.clip((f - bw/2) / nyq, 0.001, 0.999)
            hi = np.clip((f + bw/2) / nyq, lo + 0.001, 0.999)
            sos = butter(1, [lo, hi], btype='band', output='sos')
            sos_list.append(sos)
            
            # Initial state matches the sos matrix shape: (n_sections, 2)
            zi_list.append(np.zeros((sos.shape[0], 2)))

        # Block Processing to maximize L1 cache locality and avoid heavy allocations
        bs = 512
        # Pre-allocate a single scratch buffer for the accumulated modes
        out_block = np.zeros(bs)
        
        for i in range(0, out_n, bs):
            check_cancel(cancel)
            
            end = min(i + bs, out_n)
            n_samps = end - i
            exciter_block = exciter[i:end]
            
            # Reset only the portion of the scratch buffer we are using this iteration
            out_block[:n_samps].fill(0.0)
            
            for m, sos in enumerate(sos_list):
                # Filter block and carry state forward
                mode_out, zi_list[m] = sosfilt(sos, exciter_block, zi=zi_list[m])
                out_block[:n_samps] += mode_out
                
            out_res[i:end] = out_block[:n_samps]
            
        # 4. Final Morphing — equal-power crossfade between resonator and B
        env_samp = np.interp(np.arange(out_n),
                             np.linspace(0, out_n - 1, nf), env)
        b_p = b[:out_n] if len(b) >= out_n else np.pad(b, (0, out_n - len(b)))

        w_r = np.cos(env_samp * np.pi / 2.0)
        w_b = np.sin(env_samp * np.pi / 2.0)
        out = w_r * out_res + w_b * b_p

        return energy_match(out, a, b, env,
                            warnings=self.cfg.warnings, alg_name='RESONATOR')
