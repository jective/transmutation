# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Granular Mosaicing Morph Algorithm  v1.3

Physically reconstructs the 'content' sound (Source A) using tiny grains
sampled from a 'corpus' (Source B) with efficient spectral-feature matching.

Key improvements in v1.2 / v1.3:
  - Batched spectral feature extraction: one continuous STFT + feature
    computation per source instead of per-grain librosa calls (v1.2). Drops
    librosa.feature.* call count from O(n_grains) to O(1).
  - Clean frame-to-grain aggregation for robust per-grain descriptors (v1.2).
  - Cross-thread determinism (v1.3): float64 STFT input keeps BLAS noise
    below the 1e-10 deterministic tie-breaker injected into `dists`, and
    np.sort on argpartition output makes top-k presentation order stable.
    Two API calls with the same `grn_seed` produce identical audio
    samples on the SAME machine / library build / BLAS thread count. Across
    thread counts this is a tolerance, not an equality: measurements
    showed NMF's factors array-unequal between 1 and
    4 BLAS threads (reconstruction -261.77 dB), and the same reduction-order
    mechanism applies to the STFT/feature matmuls here. The 1e-10
    tie-breaker keeps grain SELECTION stable against that noise; it does
    not make the descriptors bit-identical. Unmeasured for this engine.

Architecture:
  1. Slice Source B into grains (10–100ms) → build corpus.
  2. Perform batched STFT + spectral feature extraction on both A and B.
  3. For each output grain position, aggregate frame-level features that
     fall inside the grain window.
  4. Replace RMS-only matching with weighted nearest-neighbour over
     (RMS, centroid, bandwidth, flatness, MFCC) depending on mode.
  5. Probabilistic top-k selection controlled by grn_jitter.
  6. Alpha interpolation between spectral match (A shape) and linear
     corpus order (B shape).

Supported grn_match_mode values:
    'RMS'    - RMS energy only (original behaviour)
    'Tone'   - RMS + centroid + bandwidth + flatness
    'MFCC'   - MFCC coefficients only
    'Hybrid' - Weighted combination (RMS 0.4, centroid 0.2, bandwidth 0.1,
               flatness 0.1, MFCC 0.2)
"""

import numpy as np
from .base import MorphAlgorithm, trim_pad, energy_match, check_cancel
from engine.config import SR_TARGET

import librosa


# NUM2-02 (2026-08-18): cap on the grain RMS-matching gain ratio. The raw
# ratio is unbounded — a corpus grain just above the 1e-10 silence threshold
# matched (by tone/MFCC features) against a loud target frame produced
# +193 dB of gain, one grain of amplified noise
# dominating the render. +24 dB is generous for legitimate dynamics matching.
_GAIN_RATIO_CAP = 10.0 ** (24.0 / 20.0)


def _grain_gain(amp_target: float, amp_actual: float, alpha: float) -> float:
    """Per-grain gain: capped RMS ratio, crossfaded toward unity by alpha.

    Module-level so the cap is pinned by a direct unit test rather than
    inferred from render statistics (energy_match's global rescale hides a
    uniform explosion from any output-level assertion)."""
    if amp_actual > 1e-10:
        ratio = min(amp_target / amp_actual, _GAIN_RATIO_CAP)
        return ratio * (1.0 - alpha) + alpha * 1.0
    return 1.0


class GranularMorph(MorphAlgorithm):
    """
    Corpus-based granular reconstruction with efficient spectral matching.
    Best for turning one sound into the timbral matter of another while
    following the target's rhythmic or dynamic shape.
    """

    # Reasonable analysis parameters for feature extraction.
    # These are independent of the synthesis grain size.
    _FEATURE_N_FFT = 2048
    _FEATURE_HOP = 512

    def _compute_batched_features(self, audio: np.ndarray) -> dict:
        """
        Compute spectral features once on the full signal using a single
        STFT. Returns frame-level features + timing information so we can
        later aggregate per grain.
        """
        if len(audio) < 64:
            n_frames = 1
            return {
                'rms': np.zeros(n_frames),
                'centroid': np.zeros(n_frames),
                'bandwidth': np.zeros(n_frames),
                'flatness': np.zeros(n_frames),
                'mfcc': np.zeros((13, n_frames)),
                'times': np.array([0.0]),
                'n_frames': n_frames,
            }

        # Single efficient STFT for the whole signal.
        # float64 is required (not float32) so that downstream BLAS reductions
        # in librosa.feature.* keep their LSB noise floor below the 1e-10
        # deterministic tie-breaker injected into `dists` later. float32 BLAS
        # reductions produce ~1e-7 noise which would dominate the tie-breaker
        # on cross-thread runs (Flask spawns a worker thread per request, so
        # BLAS thread assignment varies between calls and noise patterns differ).
        S = np.abs(librosa.stft(
            audio.astype(np.float64),
            n_fft=self._FEATURE_N_FFT,
            hop_length=self._FEATURE_HOP,
            win_length=self._FEATURE_N_FFT,
            window='hann',
            center=True,
        ))

        times = librosa.frames_to_time(
            np.arange(S.shape[1]),
            sr=SR_TARGET,
            hop_length=self._FEATURE_HOP,
            n_fft=self._FEATURE_N_FFT,
        )

        # Vectorised feature computation over all frames
        centroid = librosa.feature.spectral_centroid(
            S=S, sr=SR_TARGET, n_fft=self._FEATURE_N_FFT, hop_length=self._FEATURE_HOP
        )[0]

        bandwidth = librosa.feature.spectral_bandwidth(
            S=S, sr=SR_TARGET, n_fft=self._FEATURE_N_FFT, hop_length=self._FEATURE_HOP
        )[0]

        flatness = librosa.feature.spectral_flatness(
            S=S, n_fft=self._FEATURE_N_FFT, hop_length=self._FEATURE_HOP
        )[0]

        mfcc = librosa.feature.mfcc(
            S=librosa.power_to_db(S ** 2),
            sr=SR_TARGET,
            n_mfcc=13,
            n_fft=self._FEATURE_N_FFT,
            hop_length=self._FEATURE_HOP,
        )

        rms = librosa.feature.rms(
            S=S, frame_length=self._FEATURE_N_FFT, hop_length=self._FEATURE_HOP
        )[0]

        return {
            'rms': rms,
            'centroid': centroid,
            'bandwidth': bandwidth,
            'flatness': flatness,
            'mfcc': mfcc,           # shape (13, n_frames)
            'times': times,
            'n_frames': S.shape[1],
        }

    def _aggregate_grain_features(
        self,
        feat: dict,
        grain_start: float,
        grain_end: float,
    ) -> dict:
        """
        Aggregate frame-level features whose times fall inside the grain window.
        Returns a single averaged feature vector per grain.
        """
        times = feat['times']
        mask = (times >= grain_start) & (times < grain_end)

        if not np.any(mask):
            # Fallback to nearest frame
            idx = np.argmin(np.abs(times - (grain_start + grain_end) / 2.0))
            mask = np.zeros_like(times, dtype=bool)
            mask[idx] = True

        def safe_mean(arr):
            return float(np.mean(arr[mask])) if np.any(mask) else 0.0

        return {
            'rms': safe_mean(feat['rms']),
            'centroid': safe_mean(feat['centroid']),
            'bandwidth': safe_mean(feat['bandwidth']),
            'flatness': safe_mean(feat['flatness']),
            'mfcc': np.mean(feat['mfcc'][:, mask], axis=1) if np.any(mask) else np.zeros(13),
        }

    def morph(self, a, b, env, warp_fn=None) -> np.ndarray:
        # warp_fn was accepted and silently
        # discarded. Granular has no follower timeline to warp — the corpus
        # is read by feature match, not by position — so a pair warp cannot
        # apply. Declare it instead of eating it.
        if warp_fn is not None:
            self.cfg.warnings.append(
                "GRANULAR: onset alignment is not supported by this engine — "
                "the pair warp was ignored (grain timing follows the target's "
                "own analysis grid).")
        # Parameters
        # Clamp engine-side. The UI bounds grn_size
        # to [5, 500] ms, but a preset / direct alg_params could pass a tiny
        # value (e.g. 0.05 ms → 2 samples/grain → hundreds of thousands of
        # grains → effective hang) or a huge one. Clamp to the same [5, 500] ms
        # so the engine is safe regardless of the param source. No-op for normal
        # UI-sourced values.
        grain_ms = float(self.alg_params.get('grn_size', 40.0))
        grain_ms = float(np.clip(grain_ms, 5.0, 500.0))
        grain_n = int(grain_ms * SR_TARGET / 1000.0)
        hop_n = max(1, grain_n // 2)
        jitter = float(self.alg_params.get('grn_jitter', 0.1))
        seed = int(self.alg_params.get('grn_seed', 42))
        match_mode = str(self.alg_params.get('grn_match_mode', 'RMS')).upper().strip()

        if match_mode not in ('RMS', 'TONE', 'MFCC', 'HYBRID'):
            match_mode = 'RMS'

        rng = np.random.default_rng(seed)
        out_n = self.out_n
        nf = len(env)

        # 1. Build corpus from Source B
        corpus_grains_list = []
        for i in range(0, len(b) - grain_n, hop_n):
            g = b[i:i + grain_n]
            if len(g) == grain_n:
                corpus_grains_list.append(g)

        if not corpus_grains_list:
            return trim_pad(b, out_n)

        corpus_grains = np.array(corpus_grains_list)
        n_corpus = len(corpus_grains_list)

        # 2. Efficient batched feature extraction (one STFT per source)
        feat_b = self._compute_batched_features(b)
        feat_a = self._compute_batched_features(a)

        # Aggregate features per corpus grain
        corpus_rms = np.zeros(n_corpus)
        corpus_cent = np.zeros(n_corpus)
        corpus_bw = np.zeros(n_corpus)
        corpus_flat = np.zeros(n_corpus)
        corpus_mfcc = np.zeros((n_corpus, 13))

        for i in range(n_corpus):
            start_time = (i * hop_n) / SR_TARGET
            end_time = start_time + (grain_n / SR_TARGET)
            gfeat = self._aggregate_grain_features(feat_b, start_time, end_time)
            corpus_rms[i] = gfeat['rms']
            corpus_cent[i] = gfeat['centroid']
            corpus_bw[i] = gfeat['bandwidth']
            corpus_flat[i] = gfeat['flatness']
            corpus_mfcc[i] = gfeat['mfcc']

        # Normalisation stats
        rms_mu, rms_sig = np.mean(corpus_rms), np.std(corpus_rms) + 1e-12
        cent_mu, cent_sig = np.mean(corpus_cent), np.std(corpus_cent) + 1e-12
        bw_mu, bw_sig = np.mean(corpus_bw), np.std(corpus_bw) + 1e-12
        flat_mu, flat_sig = np.mean(corpus_flat), np.std(corpus_flat) + 1e-12
        mfcc_mu = np.mean(corpus_mfcc, axis=0)
        mfcc_sig = np.std(corpus_mfcc, axis=0) + 1e-12

        # 3. Target features for output grain positions
        n_out_grains = 0
        target_rms_list = []
        target_cent_list = []
        target_bw_list = []
        target_flat_list = []
        target_mfcc_list = []

        pos = 0
        while pos + grain_n <= out_n:
            idx_a = min(pos, len(a) - grain_n)
            if idx_a < 0:
                gfeat = {'rms': 0.0, 'centroid': 0.0, 'bandwidth': 0.0,
                         'flatness': 0.0, 'mfcc': np.zeros(13)}
            else:
                start_time = idx_a / SR_TARGET
                end_time = start_time + (grain_n / SR_TARGET)
                gfeat = self._aggregate_grain_features(feat_a, start_time, end_time)

            target_rms_list.append(gfeat['rms'])
            target_cent_list.append(gfeat['centroid'])
            target_bw_list.append(gfeat['bandwidth'])
            target_flat_list.append(gfeat['flatness'])
            target_mfcc_list.append(gfeat['mfcc'])
            pos += hop_n
            n_out_grains += 1

        if n_out_grains == 0:
            return trim_pad(b, out_n)

        target_rms = np.array(target_rms_list)
        target_cent = np.array(target_cent_list)
        target_bw = np.array(target_bw_list)
        target_flat = np.array(target_flat_list)
        target_mfcc = np.array(target_mfcc_list)

        env_grn = np.interp(
            np.linspace(0, 1, n_out_grains),
            np.linspace(0, 1, nf),
            env
        )

        # 4. Reconstruction
        out = np.zeros(out_n + grain_n, dtype=np.float64)
        win = np.hanning(grain_n)
        k = max(1, 1 + int(jitter * 20))
        cancel = self.cfg.cancel
        # Progress hook: granular's per-grain output loop is a
        # separate progress path from ola() in base.py — duck-type so
        # we work with both bare threading.Event (no set_progress) and
        # the new _RenderToken.
        _setp = getattr(cancel, 'set_progress', None) if cancel is not None else None

        for i in range(n_out_grains):
            if (i & 31) == 0:
                check_cancel(cancel)
                if _setp is not None:
                    _setp(i / max(n_out_grains, 1))

            alpha = float(env_grn[i])

            target_idx_b = int(round(i * (n_corpus - 1) / max(n_out_grains, 1)))
            target_idx_b = int(np.clip(target_idx_b, 0, n_corpus - 1))

            # Distance computation
            if match_mode == 'RMS':
                dists = np.abs(corpus_rms - target_rms[i])
            elif match_mode == 'TONE':
                feats_c = np.column_stack([corpus_rms, corpus_cent, corpus_bw, corpus_flat])
                mu = np.array([rms_mu, cent_mu, bw_mu, flat_mu])
                sig = np.array([rms_sig, cent_sig, bw_sig, flat_sig])
                tfeat = np.array([target_rms[i], target_cent[i], target_bw[i], target_flat[i]])
                dists = np.linalg.norm(((feats_c - mu) / sig) - ((tfeat - mu) / sig), axis=1)
            elif match_mode == 'MFCC':
                tfeat = target_mfcc[i]
                dists = np.linalg.norm(
                    ((corpus_mfcc - mfcc_mu) / mfcc_sig) - ((tfeat - mfcc_mu) / mfcc_sig),
                    axis=1
                )
            else:  # HYBRID
                d_rms = np.abs(((corpus_rms - rms_mu) / rms_sig) - ((target_rms[i] - rms_mu) / rms_sig))
                d_cent = np.abs(((corpus_cent - cent_mu) / cent_sig) - ((target_cent[i] - cent_mu) / cent_sig))
                d_bw = np.abs(((corpus_bw - bw_mu) / bw_sig) - ((target_bw[i] - bw_mu) / bw_sig))
                d_flat = np.abs(((corpus_flat - flat_mu) / flat_sig) - ((target_flat[i] - flat_mu) / flat_sig))
                d_mfcc = np.linalg.norm(
                    ((corpus_mfcc - mfcc_mu) / mfcc_sig) - ((target_mfcc[i] - mfcc_mu) / mfcc_sig),
                    axis=1
                )
                dists = (0.4 * d_rms + 0.2 * d_cent + 0.1 * d_bw + 0.1 * d_flat + 0.2 * d_mfcc)

            # Determinism: even with the float64 cast above keeping BLAS noise
            # to ~1e-15, inject a strictly-monotonic 1e-10 index offset into
            # `dists` so argmin/argpartition pick the same grain on every run
            # regardless of any residual noise. The offset prefers lower
            # corpus indices when distances are within ~1e-10 of each other,
            # well below the magnitude of any meaningful feature-distance
            # difference (typically O(1e-3) for similar grains post z-score).
            # The np.sort on the partition output is also required because
            # argpartition's internal order is not guaranteed even with a
            # tie-free input — rng.choice(arr) indexes by position, so
            # topk_idx must be in a deterministic order.
            dists = dists + np.arange(len(dists), dtype=np.float64) * 1e-10

            k_eff = min(k, len(dists))
            if k_eff <= 1:
                match_idx = int(np.argmin(dists))
            else:
                topk_idx = np.sort(np.argpartition(dists, k_eff - 1)[:k_eff])
                match_idx = int(rng.choice(topk_idx))

            idx = int(round((1.0 - alpha) * match_idx + alpha * target_idx_b))
            idx = int(np.clip(idx, 0, n_corpus - 1))

            grain = corpus_grains[idx] * win

            gain = _grain_gain(target_rms[i], corpus_rms[idx], alpha)

            s = i * hop_n
            out[s:s + grain_n] += grain * gain

        return energy_match(out[:out_n], a, b, env,
                            warnings=self.cfg.warnings, alg_name='GRANULAR')
