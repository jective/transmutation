# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Pre-morph denoise (owner request 2026-08-16) — two ported algorithms.

WHY THIS EXISTS. Recorded material carries a broadband noise floor, and the
spectral engines do not treat it as noise: TRANSPORT's equal-power quantile
map is built from the WHOLE frame spectrum, so a noise floor is mass that
gets transported like any other mass; PARTIAL re-noises its residual lane
with random phase; NMF will happily learn a noise component as a basis. The
floor therefore does not merely survive the morph, it is redistributed by it.
Removing it before analysis is the only place the fix is cheap.

⚠ THE ARTEFACT PROFILE MATTERS MORE HERE THAN THE SUPPRESSION DEPTH. A gate's
residue is "musical noise" — isolated, inharmonic, time-varying spectral
peaks. Those are exactly the thing the warp then smears across the spectrum,
so an aggressive denoise can leave a WORSE morph than no denoise at all. Both
methods below are therefore tuned conservative by default, and MMSE-LSA is
offered precisely because its residue is smooth rather than peaky.

TWO METHODS, both implemented natively on numpy/scipy (librosa is present but
not needed. Neural denoisers would add dependencies —
DeepFilterNet and friends need torch):

  'spectral_gate'  Spectral gating, the algorithm behind Tim Sainburg's
                   `noisereduce` (MIT). A per-bin threshold is set from the
                   noise statistics, a mask is built from it, and — the step
                   that actually matters — the mask is SMOOTHED over time and
                   frequency before it is applied. The smoothing is what
                   separates this from 1979-vintage spectral subtraction: an
                   unsmoothed binary mask is a musical-noise generator.
                   Character: clean, slightly "gated", very predictable.

  'mmse_lsa'       Ephraim & Malah's Minimum Mean-Square Error Log-Spectral
                   Amplitude estimator (1985), driven by the decision-directed
                   a-priori SNR estimator from their 1984 paper. This is the
                   classical result that musical noise is caused by the
                   VARIANCE of the gain across frames, and that estimating in
                   the log-amplitude domain with a smoothed a-priori SNR
                   suppresses it. Character: smoother and more natural than
                   gating, less "surgical", no gate chatter.

BOTH ARE STATIONARY-NOISE ESTIMATORS. The noise profile is learned from the
quietest frames of the clip itself (see `_noise_profile`) because the UI has
no noise-region selector yet. That is the right default for the material this
app is used on — foley, textures, field recordings, which almost always open
or close on room tone — but it will underperform on a clip that is loud from
the first sample to the last. If a noise-region selector is ever added, both
functions already take an explicit `noise` argument; nothing else changes.

Neither function ever raises into a caller: `denoise` catches everything and
returns the input unchanged, because a failed denoise must not sink a render.
"""
import numpy as np
from scipy.signal import stft, istft
from scipy.special import exp1

# Analysis grid. 32 ms window at 44.1 k with 75% overlap — long enough for a
# usable noise estimate in the low bins, short enough that the mask can track
# a transient instead of gating across it. Deliberately NOT tied to the render
# FFT: this runs on the source before the engine's grid exists, and a denoise
# that changed character when the user changed the render FFT would be a trap.
_NFFT_MS = 32.0
_OVERLAP = 4

# Per-bin percentile across frames taken as the noise level. See _noise_profile
# for why this is a per-BIN percentile and not a selection of quiet FRAMES.


_NOISE_PCTL = 5.0

# Tonality gate on the noise estimate — see _noise_profile. Below LO the bin is
# treated as fully tonal (estimate faded to zero, nothing subtracted); above HI
# as fully noise-like. The window brackets neither constant tightly on purpose:
# noise sits near 9.5 dB and a tone near 0, so anything inside 3..8 separates
# them with margin on both sides.
_TONE_GATE_LO_DB = 3.0
_TONE_GATE_HI_DB = 8.0

METHODS = ('spectral_gate', 'mmse_lsa')

# MEASURED 2026-08-16 — and these numbers REPLACE an earlier claim of "+8 dB
# at three noise levels" that was wrong twice over. It was fixture-specific,
# and it was produced by a noise estimator that was simultaneously destroying
# sustained tonal material (see the tonality gate in `_noise_profile`). The
# honest figures, after that gate, are much smaller. Scored as change in SNR
# against a known clean signal, plus RMS change on a real source with an
# already-low floor (`lord gurgletron the 6th.wav`) where the right answer is
# "do nothing":
#
#                  sparse hits, in-SNR      sustained    real source
#                   4.8    14.8    29.8        tone       RMS change
#   spectral_gate   +2.1   +0.5    -4.0        -4.5        -0.35 dB
#   mmse_lsa        +1.1   +1.1    +1.1        +1.1        -0.01 dB
#
# READ THIS BEFORE TRUSTING THE FEATURE. MMSE-LSA is consistent, safe on every
# input tried, and essentially transparent on material that does not need it —
# but the benefit is about 1 dB, not the order of magnitude first claimed. It
# is worth having because the floor it removes is the floor the morph would
# otherwise redistribute, not because it is a dramatic cleaner.
#
# ⚠ SUPERSEDED FOR mmse_lsa 2026-08-18 (NUM2-01/-01b): the ~1 dB ceiling was
# itself two defects — the p5 noise estimate fed in ~12.9 dB low (gamma 19.5x
# high, gain pinned near 1) and a gamma<1 gain blow-up that the [0,1] clip
# turned into unity gain on below-floor bins. Fixed in mmse_lsa; measured
# after: noise-only clip -20 dB, tone+noise SNR 26.5 -> 42.8 dB, steady
# 440 Hz tone still bit-transparent. spectral_gate numbers above are
# unchanged — it still reads the raw p5 profile its thresholds were tuned on.
#
# Spectral gating is NEGATIVE on clean and on tonal material: a hard threshold
# with `prop_decrease` always removes something, so the less noise there is the
# more it costs. Its defaults are the least-harm corner of a 3x3x2 sweep, not a
# good result. It is kept because the owner asked for both and its gated
# character is a legitimate creative choice; it is not the safe pick.
#
# THE REAL FIX, not done: a user-selected noise region. Every limitation above
# comes from estimating the noise blindly from the clip itself. Both functions
# already accept an explicit `noise` argument — the work is UI, not DSP.
DEFAULT_METHOD = 'mmse_lsa'


def _grid(sr: int):
    n_fft = 1 << int(round(np.log2(max(256.0, _NFFT_MS * 1e-3 * sr))))
    return n_fft, n_fft // _OVERLAP


def _noise_profile(mag: np.ndarray):
    """Per-bin noise magnitude and its robust spread in dB.

    Returns (noise_mag, spread_db), both length `bins`.

    ⚠ THIS IS A PER-BIN PERCENTILE ACROSS ALL FRAMES, not the mean of the
    quietest FRAMES. The first version of this function ranked whole frames by
    energy and averaged the quietest tenth, and it was measurably wrong: on
    material containing true digital silence those frames are all zero, so the
    noise estimate collapsed to ~0 (-240 dB) while the dB-domain standard
    deviation across them exploded. `spectral_gate`'s threshold then sat above
    every real bin, the mask went to zero everywhere, and `prop_decrease`
    applied a flat -16.5 dB to the whole file — measured on
    `lord gurgletron the 6th.wav`, and it turned a 14.8 dB input SNR into 8.8 dB
    on the synthetic fixture. A per-bin percentile cannot fail that way: it
    describes the level each bin spends most of its time at, which is what a
    stationary noise floor IS.

    Spread uses the interquartile range scaled by 1/1.349 (the IQR-to-sigma
    factor for a normal) and is CLAMPED. An unclamped spread is the same
    failure by another route — one wild bin sets a threshold nothing can pass.
    """
    n_bins = mag.shape[0]
    if mag.shape[1] < 4:
        return np.zeros(n_bins), np.full(n_bins, 3.0)
    lo, hi = np.percentile(mag, [_NOISE_PCTL, 75.0], axis=1)
    eps = 1e-12
    spread_db = (20.0 * np.log10(hi + eps) - 20.0 * np.log10(lo + eps)) / 1.349
    # ⚠ TONALITY GATE, and the reason it exists is worth the paragraph.
    # A percentile across frames only finds the noise floor in a bin that is
    # SOMETIMES QUIET. A bin carrying a continuously sounding tone never is, so
    # its 5th percentile IS the tone, and the estimator then hands the
    # suppressor the signal to remove. Measured before this gate: a steady
    # 440 Hz sine at 21 dB input SNR came out at 0.4 dB — the algorithm
    # destroyed 20.6 dB of the signal it exists to protect.
    #
    # The discriminator is the bin's own p50/p5 ratio, which is a KNOWN
    # constant for noise and not a tuned threshold: Rayleigh-distributed
    # magnitude puts it near 9.5 dB, while a steady tone sits at its own median
    # and puts it near 0 dB. Bins that look noise-like get their full estimate;
    # bins that look tonal have it faded out, so their content is never
    # subtracted.
    #
    # A first attempt capped the estimate at a fixed -14 dB below each bin's
    # median instead. It was rejected on measurement: it fixed the tone case
    # but crippled the useful one, because in a bin that is MOSTLY noise the
    # median IS the noise, so a median-relative cap under-estimates the very
    # thing it is meant to find. The ratio gate is better in every column.
    eps2 = 1e-12
    p50 = np.percentile(mag, 50.0, axis=1)
    tonality = 20.0 * np.log10((p50 + eps2) / (lo + eps2))
    w = np.clip((tonality - _TONE_GATE_LO_DB)
                / max(_TONE_GATE_HI_DB - _TONE_GATE_LO_DB, 1e-9), 0.0, 1.0)
    lo = lo * w
    return lo, np.clip(spread_db, 1.0, 12.0)


def _smooth2d(m: np.ndarray, n_freq: int, n_time: int) -> np.ndarray:
    """Separable box smoothing over (bins, frames), edge-replicating.

    Separable and box rather than a true 2-D Gaussian because the mask is
    already a soft quantity — the point is to remove the ISOLATED
    time-frequency islands that become musical noise, and a box of the right
    size does that as well as a Gaussian for a fraction of the cost. Edge
    replication (not zero padding) keeps the first and last frames from being
    pulled toward "gate everything".
    """
    out = m
    for axis, n in ((0, n_freq), (1, n_time)):
        if n < 2:
            continue
        k = np.ones(n) / float(n)
        pad = [(0, 0), (0, 0)]
        pad[axis] = (n // 2, n // 2)
        p = np.pad(out, pad, mode='edge')
        out = np.apply_along_axis(
            lambda v: np.convolve(v, k, mode='same'), axis, p)
        sl = [slice(None), slice(None)]
        sl[axis] = slice(n // 2, n // 2 + m.shape[axis])
        out = out[tuple(sl)]
    return out


def spectral_gate(x, sr, *, n_std=1.0, prop_decrease=0.60,
                  freq_smooth_hz=500.0, time_smooth_ms=50.0, noise=None):
    """Spectral gating (the `noisereduce` algorithm, MIT, ported natively).

    n_std          threshold in noise standard deviations above the noise mean
                   (both in dB). Higher = more aggressive.
    prop_decrease  how much of the masked energy to actually remove, 0..1.
                   NOT 1.0 by default — leaving a little floor in is what
                   keeps the result sounding like a recording rather than a
                   gate, and it gives the morph something continuous to
                   transport instead of digital silence.
    """
    n_fft, hop = _grid(sr)
    f, _, Z = stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                   window='hann', boundary='zeros', padded=True)
    mag, phase = np.abs(Z), np.angle(Z)
    eps = 1e-12
    db = 20.0 * np.log10(mag + eps)

    if noise is None:
        noise, n_std_db = _noise_profile(mag)
    else:
        noise = np.asarray(noise, dtype=np.float64)
        n_std_db = np.full(noise.shape, 3.0)
    n_db = 20.0 * np.log10(noise + eps)

    thresh = (n_db + n_std * n_std_db)[:, None]
    mask = (db > thresh).astype(np.float64)

    # THE step that separates this from spectral subtraction — see _smooth2d.
    n_freq = max(1, int(round(freq_smooth_hz / (sr / float(n_fft)))))
    n_time = max(1, int(round((time_smooth_ms * 1e-3 * sr) / hop)))
    mask = _smooth2d(mask, n_freq, n_time)

    gain = 1.0 - prop_decrease * (1.0 - mask)
    _, y = istft(mag * gain * np.exp(1j * phase), fs=sr, nperseg=n_fft,
                 noverlap=n_fft - hop, window='hann', boundary=True)
    return _fit(y, len(x))


def mmse_lsa(x, sr, *, alpha=0.98, xi_min_db=-25.0, noise=None):
    """Ephraim–Malah MMSE Log-Spectral-Amplitude estimator.

    alpha      decision-directed smoothing of the a-priori SNR. 0.98 is the
               paper's value and it is the whole musical-noise story: the
               a-priori SNR is smoothed across frames, so the gain cannot
               jump frame to frame, so isolated peaks never form.
    xi_min_db  floor on the a-priori SNR — the maximum attenuation, i.e. how
               much noise floor is left behind. -25 dB rather than -inf for
               the same reason spectral_gate keeps `prop_decrease` < 1.

    Gain per bin:  G = (xi / (1 + xi)) * exp( 0.5 * E1(v) ),
                   v = xi / (1 + xi) * gamma
    with gamma the a-posteriori SNR and E1 the exponential integral
    (scipy.special.exp1).
    """
    n_fft, hop = _grid(sr)
    _, _, Z = stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                   window='hann', boundary='zeros', padded=True)
    mag, phase = np.abs(Z), np.angle(Z)
    eps = 1e-12

    if noise is None:
        noise, _ = _noise_profile(mag)
        # NUM2-01b (2026-08-18): _noise_profile returns the per-bin 5th
        # PERCENTILE of Rayleigh-distributed magnitudes, which sits ~12.9 dB
        # below the noise RMS (p5 = 0.320σ vs RMS = 1.414σ). Feeding it in
        # as `noise_pow` made gamma ~19.5x too large, so xi tracked high and
        # the gain sat near 1 — the measured "~1 dB suppression". The factor
        # is the exact Rayleigh p→RMS ratio derived from _NOISE_PCTL, so it
        # cannot drift from the estimator. An EXPLICIT noise argument is a
        # true noise magnitude and is deliberately not scaled. Measured
        # after: noise-only clip -20 dB (was -1.1), 440 Hz tone still
        # bit-transparent (the tonality gate is upstream of this scaling).
        p = _NOISE_PCTL / 100.0
        noise = noise * float(np.sqrt(-1.0 / np.log1p(-p)))
    noise_pow = np.maximum(np.asarray(noise, dtype=np.float64) ** 2, eps)
    xi_min = 10.0 ** (xi_min_db / 10.0)

    n_bins, n_frames = mag.shape
    G = np.ones((n_bins, n_frames))
    # Frame 0 has no previous amplitude estimate; seed the decision-directed
    # recursion with the maximum-likelihood a-priori SNR (gamma - 1), which is
    # what the paper's own initialisation does.
    prev_amp_pow = None
    for t in range(n_frames):
        y_pow = mag[:, t] ** 2
        gamma = np.minimum(y_pow / noise_pow, 1e6)      # a-posteriori SNR
        ml = np.maximum(gamma - 1.0, 0.0)
        if prev_amp_pow is None:
            xi = np.maximum(ml, xi_min)
        else:
            xi = np.maximum(alpha * (prev_amp_pow / noise_pow)
                            + (1.0 - alpha) * ml, xi_min)
        ratio = xi / (1.0 + xi)
        # NUM2-01 (2026-08-18): gamma < 1 means the bin is BELOW the noise
        # floor. Unfloored, v -> 0 there and exp1 blows the raw gain past 1
        # (measured 4.207 at gamma=1e-4), which the clip below then turned
        # into UNITY gain — no suppression exactly where the content is pure
        # noise, and the inflated amplitude re-seeded xi through the
        # decision-directed recursion. Flooring gamma at 1 gives those bins
        # the maximum attenuation the xi_min floor already intends (~-27 dB).
        v = np.clip(ratio * np.maximum(gamma, 1.0), 1e-8, 500.0)
        # exp1 underflows to 0 for large v, where the gain correctly -> ratio.
        g = ratio * np.exp(0.5 * exp1(v))
        g = np.clip(np.where(np.isfinite(g), g, ratio), 0.0, 1.0)
        G[:, t] = g
        prev_amp_pow = (g * mag[:, t]) ** 2

    _, y = istft(mag * G * np.exp(1j * phase), fs=sr, nperseg=n_fft,
                 noverlap=n_fft - hop, window='hann', boundary=True)
    return _fit(y, len(x))


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    """istft returns a length set by the frame grid, not the input length."""
    y = np.real(np.asarray(y, dtype=np.float64))
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y)))


def denoise(x, sr, method=DEFAULT_METHOD, enabled=True):
    """Public entry. Returns `x` unchanged when disabled, too short, silent,
    the method is unknown, or the algorithm raises for any reason.

    ⚠ Never raises. A denoise that fails must cost the user nothing worse than
    an un-denoised render — the same fail-quiet contract app_settings uses for
    persistence and stft.py uses for onset detection.
    """
    x = np.asarray(x, dtype=np.float64)
    if not enabled or x.size < 2048 or not np.any(np.abs(x) > 1e-9):
        return x
    try:
        if method == 'spectral_gate':
            return spectral_gate(x, sr)
        if method == 'mmse_lsa':
            return mmse_lsa(x, sr)
    except Exception:
        pass
    return x
