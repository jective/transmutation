# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Energy-preserving stereo→mono downmix.

WHY. Every ingest path used `d.mean(axis=1)`. On wide or anti-correlated
stereo material the mid sum comb-filters BEFORE any engine sees the audio:
measured on the owner's own library, 4 of 14 files lost 2-6 dB UNEVENLY
across the spectrum (`lord gurgletron the 6th` L/R correlation -0.44, mean
band loss -4.1 dB, worst band -6.1 dB). That is not a level error — it is a
wrong spectrum, and TRANSPORT/NMF/PARTIAL treat that spectrum as the thing
to transport/factorise/track. The two cheap alternatives measured worse: a
global polarity flip only helps anti-correlated files; picking the louder
channel was catastrophic (-10.6 dB in one band) when content is genuinely
split across channels.

WHAT. STFT both channels, keep the MID's phase, and rescale each bin's
magnitude to the channel-energy average sqrt((|L|²+|R|²)/2). Measured: mean
band loss -4.1 → -0.15 dB on the worst file, exact bypass on identical
channels, ~0 dB change on correlated material.

ONE implementation for every ingest site (render, batch, analysis buffers,
auto-trim) — the analysis cards and the trim detector must hear the same
mono the render hears, or their decisions drift from the audio (this
project's recurring defect).

NOT a stereo path: output is mono, no imaging is invented, and per-channel
engine decisions (the reason dual-mono was rejected) never arise.

Never raises: any failure falls back to the old mean(), because a downmix
that fails must cost the user nothing worse than the pre-2026-08-18 sound.
"""
import numpy as np

# Analysis grid. Fixed (not tied to the render FFT) for the same reason as
# engine/denoise.py: this runs at ingest, before any render grid exists, and
# a downmix that changed character with the render FFT would be a trap.
_N_FFT = 4096
_HOP = 1024

# Bins where the mid magnitude is a deep null get their energy restored at
# the mid's (noisy) phase; cap the make-up so numerical junk in a true
# digital-silence bin cannot be amplified into content. +40 dB covers every
# real cancellation depth measured in the library sweep.
_RATIO_CAP = 100.0


def downmix_mono(d):
    """Multichannel array (n, ch) → mono float64 (n,), energy-preserving.

    Mono input (1-D or single-channel) passes through untouched. Identical
    channels short-circuit to the plain mean — an EXACT bypass, pinned.
    """
    d = np.asarray(d)
    if d.ndim == 1:
        return d.astype(np.float64, copy=False)
    if d.shape[1] == 1:
        return d[:, 0].astype(np.float64)
    try:
        chans = [d[:, c].astype(np.float64) for c in range(d.shape[1])]
        mid = np.mean(chans, axis=0)
        if all(np.array_equal(c, chans[0]) for c in chans[1:]):
            return mid                     # identical channels: exact bypass
        from scipy.signal import stft, istft
        n = len(mid)
        if n < _N_FFT:
            return mid                     # too short for the grid; mid is fine
        kw = dict(fs=1.0, nperseg=_N_FFT, noverlap=_N_FFT - _HOP,
                  window='hann', boundary='zeros', padded=True)
        Zm = stft(mid, **kw)[2]
        Z0 = None
        pow_sum = np.zeros_like(Zm, dtype=np.float64)
        for c in chans:
            Zc = stft(c, **kw)[2]
            if Z0 is None:
                Z0 = Zc
            pow_sum += np.abs(Zc) ** 2
        target = np.sqrt(pow_sum / len(chans))
        mag_m = np.abs(Zm)
        eps = 1e-12 * float(np.max(target) + 1e-300)
        ratio = np.minimum(target / np.maximum(mag_m, eps), _RATIO_CAP)
        out_spec = Zm * ratio
        # A TRUE mid null (exactly anti-phase content) has no phase to
        # rescale — the capped ratio times ~0 is still ~0 and the band
        # stays annihilated. Rebuild those bins at the target magnitude
        # with the FIRST channel's phase: any consistent source phase is
        # correct for content the mid never carried.
        null = mag_m < 1e-3 * target
        if np.any(null):
            mag0 = np.abs(Z0[null])
            ph0 = np.where(mag0 > 0.0, Z0[null] / np.maximum(mag0, 1e-300),
                           1.0)
            out_spec[null] = target[null] * ph0
        _, y = istft(out_spec, fs=1.0, nperseg=_N_FFT,
                     noverlap=_N_FFT - _HOP, window='hann', boundary=True)
        y = np.real(np.asarray(y, dtype=np.float64))
        if len(y) >= n:
            return y[:n]
        return np.pad(y, (0, n - len(y)))
    except Exception:
        return np.asarray(d, dtype=np.float64).mean(axis=1)
