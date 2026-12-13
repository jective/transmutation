# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Synthetic source pairs with analytically known morph answers.

There is no audio in this repository — no .wav, .aiff or .flac anywhere; the
`.audio/` directory holds render scripts. So every fixture here is generated,
and that is a feature rather than a workaround: for a synthetic pair we know
what a correct morph must produce, which is what makes an acceptance number
mean something. A real recording can only be judged by ear.

Each pair is chosen to isolate ONE claim, so a metric moving tells you which
claim moved. The `expect` field records what a convincing morph must do at
alpha=0.5, in the same units the metrics report, and `primary_metric` names
which measurement actually decides that pair.

Real material is still required for judging *convincingness* — see
`--file-a/--file-b` in tools/fusion_report.py. These fixtures prove
correctness, not musicality.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt

from engine.config import SR_TARGET

DEFAULT_DUR = 2.0


# ── Primitives ───────────────────────────────────────────────────────────────

def _t(dur: float, sr: int) -> np.ndarray:
    return np.arange(int(dur * sr), dtype=np.float64) / sr


def _norm(x: np.ndarray, amp: float = 0.4) -> np.ndarray:
    peak = float(np.max(np.abs(x)))
    return (amp * x / peak) if peak > 1e-12 else x


def saw(f0: float, dur: float = DEFAULT_DUR, sr: int = SR_TARGET,
        n_harm: int = 12, amp: float = 0.4) -> np.ndarray:
    """Band-limited sawtooth — harmonic ladder with 1/n rolloff."""
    t = _t(dur, sr)
    out = np.zeros_like(t)
    for h in range(1, n_harm + 1):
        if f0 * h >= sr / 2:
            break
        out += np.sin(2 * np.pi * f0 * h * t) / h
    return _norm(out, amp)


def tone(f0: float, dur: float = DEFAULT_DUR, sr: int = SR_TARGET,
         amp: float = 0.4) -> np.ndarray:
    return amp * np.sin(2 * np.pi * f0 * _t(dur, sr))


def stretched(f0: float, stretch: float, dur: float = DEFAULT_DUR,
              sr: int = SR_TARGET, n_harm: int = 12,
              amp: float = 0.4) -> np.ndarray:
    """
    Inharmonic ladder via the stiff-string form f_n = n*f0*sqrt(1 + B*n^2).

    B ~ 1e-4 is piano-like; B ~ 1e-2 is bell-like. Inharmonicity as a
    morphable parameter needs this to have anything to fit a stretch model to.
    """
    t = _t(dur, sr)
    out = np.zeros_like(t)
    for n in range(1, n_harm + 1):
        f = n * f0 * np.sqrt(1.0 + stretch * n * n)
        if f >= sr / 2:
            break
        out += np.sin(2 * np.pi * f * t) / n
    return _norm(out, amp)


def band_noise(lo: float, hi: float, dur: float = DEFAULT_DUR,
               sr: int = SR_TARGET, amp: float = 0.4,
               seed: int = 7) -> np.ndarray:
    """Band-limited noise — deterministic for a given seed."""
    x = np.random.default_rng(seed).standard_normal(int(dur * sr))
    nyq = sr / 2
    sos = butter(4, [max(lo, 20.0) / nyq, min(hi, nyq * 0.95) / nyq],
                 btype='band', output='sos')
    return _norm(sosfilt(sos, x), amp)


def breathy(f0: float, noise_gain: float = 0.4, dur: float = DEFAULT_DUR,
            sr: int = SR_TARGET, amp: float = 0.45) -> np.ndarray:
    """Tone plus band-limited breath around the pitch (bow / flute texture)."""
    t = _t(dur, sr)
    n = band_noise(f0 * 0.5, min(f0 * 3.0, sr * 0.45), dur, sr, amp=1.0,
                   seed=int(f0) % 9973)
    return _norm(0.55 * np.sin(2 * np.pi * f0 * t) + noise_gain * n, amp)


def vibrato(f0: float, rate_hz: float, depth_cents: float = 50.0,
            dur: float = DEFAULT_DUR, sr: int = SR_TARGET,
            n_harm: int = 8, amp: float = 0.4) -> np.ndarray:
    """
    Harmonic ladder with coherent f0 vibrato.

    Crossfading a 5.2 Hz vibrato against a 6.1 Hz one
    produces beating that is unmistakably two performers, and a convincing
    morph must instead produce ONE modulation at the interpolated rate.
    """
    t = _t(dur, sr)
    dev = (depth_cents / 1200.0) * np.log(2.0)
    # Integrate instantaneous frequency so phase stays continuous.
    inst = np.exp(dev * np.sin(2 * np.pi * rate_hz * t))
    phase = 2 * np.pi * f0 * np.cumsum(inst) / sr
    out = np.zeros_like(t)
    for h in range(1, n_harm + 1):
        if f0 * h * 1.1 >= sr / 2:
            break
        out += np.sin(h * phase) / h
    return _norm(out, amp)


def pluck(f0: float, decay_s: float = 0.18, dur: float = DEFAULT_DUR,
          sr: int = SR_TARGET, n_harm: int = 10,
          amp: float = 0.5) -> np.ndarray:
    """Sharp attack, exponential decay — transient identity material."""
    t = _t(dur, sr)
    out = np.zeros_like(t)
    for h in range(1, n_harm + 1):
        if f0 * h >= sr / 2:
            break
        out += np.sin(2 * np.pi * f0 * h * t) / h
    return _norm(out * np.exp(-t / decay_s), amp)


def chord(freqs: List[float], dur: float = DEFAULT_DUR, sr: int = SR_TARGET,
          n_harm: int = 6, amp: float = 0.4) -> np.ndarray:
    out = np.zeros(int(dur * sr), dtype=np.float64)
    for f in freqs:
        out += saw(f, dur, sr, n_harm=n_harm, amp=1.0)
    return _norm(out, amp)


# ── Pair registry ────────────────────────────────────────────────────────────

@dataclass
class Pair:
    """One test pair plus what a convincing morph must do with it."""
    key: str
    label: str
    make_a: Callable[[float], np.ndarray]
    make_b: Callable[[float], np.ndarray]
    tests: str                        # which claim this isolates
    expect: str                       # the analytic answer at alpha=0.5
    # WHICH metric decides this pair. No single number judges every pair, and
    # reading the wrong one gives a confident wrong answer: `pitches` saturates
    # at the candidate cap on noise-first material (noise has no pitch, so
    # harmonic summation finds spurious peaks everywhere), while `modes` counts
    # individual partials on a harmonic ladder rather than objects. The first
    # baseline run reported pitches=8 for almost every algorithm on both noise
    # fixtures, which looked like a verdict and was not one.
    primary_metric: str = 'pitches'    # pitches | modes | hnr | endpoint
    fused_hz: Optional[float] = None   # geometric target, where one exists

    def build(self, dur: float = DEFAULT_DUR) -> Tuple[np.ndarray, np.ndarray]:
        return self.make_a(dur), self.make_b(dur)


def _geom(x: float, y: float) -> float:
    return float(np.sqrt(x * y))


PAIRS: Dict[str, Pair] = {
    'fifth': Pair(
        key='fifth',
        label='220 Hz saw ↔ 330 Hz saw (perfect fifth)',
        make_a=lambda d: saw(220.0, d),
        make_b=lambda d: saw(330.0, d),
        tests='item 1 — pitch fusion. THE canonical case.',
        expect='ONE pitch candidate at ~269.4 Hz. Two means a dyad; the 110 Hz '
               'residue must not be reported as the fused pitch.',
        primary_metric='pitches',
        fused_hz=_geom(220.0, 330.0)),

    'octave': Pair(
        key='octave',
        label='220 Hz saw ↔ 440 Hz saw (octave)',
        make_a=lambda d: saw(220.0, d),
        make_b=lambda d: saw(440.0, d),
        tests='item 1 — the octave trap. A 220 ladder is a SUBSET of the 440 '
              'ladder, so correspondence can collapse to identity and the morph '
              'does nothing.',
        expect='ONE pitch at ~311 Hz. Reading 220 or 440 throughout means '
               'correspondence collapsed instead of gliding.',
        primary_metric='pitches',
        fused_hz=_geom(220.0, 440.0)),

    'tone_noise': Pair(
        key='tone_noise',
        label='220 Hz saw ↔ 2–8 kHz noise',
        make_a=lambda d: saw(220.0, d),
        make_b=lambda d: band_noise(2000.0, 8000.0, d),
        tests='item 3 — harmonic/noise balance must travel. NECESSARY BUT NOT '
              'SUFFICIENT: the baseline showed all 14 algorithms pass this, so '
              'it rules out a failure mode rather than discriminating between '
              'algorithms. `noise_bands` is the discriminating noise test.',
        expect='HNR moves monotonically ~1.0 → ~0.0. My original expectation '
               'here was WRONG: I predicted a crossfade would pin HNR near the '
               'mean, and the measured hnrΔ is 0.97 for 13 of 14 algorithms. A '
               'crossfade of a tone and noise genuinely does produce an '
               'intermediate BALANCE — the ratio is a scalar and cannot express '
               '"both textures present at once". Only GRANULAR fails (0.00), '
               'and that is because it does not travel at all rather than '
               'because it sums.',
        primary_metric='hnr'),

    'noise_bands': Pair(
        key='noise_bands',
        label='2 kHz noise band ↔ 6 kHz noise band',
        make_a=lambda d: band_noise(1600.0, 2400.0, d, seed=11),
        make_b=lambda d: band_noise(5000.0, 7000.0, d, seed=23),
        tests='item 3 — THE acid test for a modelled residual.',
        expect='At alpha=0.5 the noise energy sits in ONE lobe near 3.5 kHz '
               '(modes=1). TWO lobes, at ~2 kHz and ~6 kHz, means the noise was '
               'crossfaded rather than morphed. Note both cases have a similar '
               'spectral centroid, so centroid cannot tell them apart and lobe '
               'count can. Beware the false positive: GRANULAR also reports '
               'modes=1, at 6458 Hz — it is simply outputting B (progress '
               '-0.01), so read modes together with progress. '
               'BASELINE RESULT: TRANSPORT passes, gliding one lobe 2034 → '
               '2563 → 3229 → 3625 → 4068 → 4567 → 5126 → 5754 → 6458 Hz. Ten '
               'algorithms hold two static lobes at 2034 and 6458 throughout. '
               'SMS is partial (2034 + 4068): it transports the residual on the '
               'McCann grid but its peak-zeroing leaves tonal residue behind.',
        primary_metric='modes'),

    'breathy': Pair(
        key='breathy',
        label='440 Hz breathy ↔ 587 Hz breathy',
        make_a=lambda d: breathy(440.0, dur=d),
        make_b=lambda d: breathy(587.33, dur=d),
        tests='items 1 + 3 together — tonal fusion with a noise bed present.',
        expect='ONE pitch at ~508.4 Hz with the breath retained. This is the '
               'case round 2 measured at residual ratio 0.051.',
        primary_metric='pitches',
        fused_hz=_geom(440.0, 587.33)),

    'chord': Pair(
        key='chord',
        label='{220, 277} ↔ {330, 392} (two-voice)',
        make_a=lambda d: chord([220.0, 277.18], d),
        make_b=lambda d: chord([330.0, 392.0], d),
        tests='item 1 — polyphonic correspondence.',
        expect='TWO fused voices at ~269.4 and ~329.6 Hz. Four pitches means '
               'the voices did not pair; one means they collapsed.',
        primary_metric='pitches'),

    'vibrato': Pair(
        key='vibrato',
        label='440 Hz @ 5.2 Hz vibrato ↔ 587 Hz @ 6.1 Hz vibrato',
        make_a=lambda d: vibrato(440.0, 5.2, dur=d),
        make_b=lambda d: vibrato(587.33, 6.1, dur=d),
        tests='item 6 — micro-modulation. Also exercises F5: these tracks have '
              'frequency std above the 12 Hz tonality threshold in partial.py, '
              'so they are the material the current filter misclassifies.',
        expect='ONE modulation at ~5.65 Hz. Two peaks, or beating between 5.2 '
               'and 6.1, means the vibratos were crossfaded. Needs the item-6 '
               'modulation-spectrum metric to judge fully; pitch count is only '
               'a partial read here.',
        primary_metric='pitches',
        fused_hz=_geom(440.0, 587.33)),

    'pluck': Pair(
        key='pluck',
        label='220 Hz pluck ↔ 330 Hz pluck (B decays 2× faster)',
        make_a=lambda d: pluck(220.0, dur=d),
        make_b=lambda d: pluck(330.0, 0.09, dur=d),
        tests='item 9 — transient morph.',
        expect='Attack rise time and decay constant both land BETWEEN the two '
               'sources. Snapping to one source is the current behaviour. Needs '
               'the item-9 attack metric to judge fully.',
        primary_metric='pitches',
        fused_hz=_geom(220.0, 330.0)),

    'inharmonic': Pair(
        key='inharmonic',
        label='bell-like (B=8e-3) ↔ harmonic saw, both 300 Hz',
        make_a=lambda d: stretched(300.0, 8e-3, d),
        make_b=lambda d: saw(300.0, d),
        tests='item 7 — inharmonicity as a morphable parameter.',
        expect='The stretch coefficient interpolates, so partials converge '
               'smoothly onto the harmonic ladder. Crossfading gives '
               'bell-PLUS-voice: both ladders present at once, which shows as '
               'extra spectral lobes.',
        primary_metric='modes'),

    'unison': Pair(
        key='unison',
        label='220 Hz saw ↔ 220 Hz saw (identical)',
        make_a=lambda d: saw(220.0, d),
        make_b=lambda d: saw(220.0, d),
        tests='control. Any algorithm must be transparent here.',
        expect='Endpoint distance ~0 dB at BOTH ends, one pitch throughout, '
               'roughness ~0. Non-zero anywhere is pure algorithm artefact, '
               'with no morph to blame. Progress is undefined (NaN) because the '
               'A→B axis has zero length.',
        primary_metric='endpoint',
        fused_hz=220.0),
}


def get_pair(key: str) -> Pair:
    if key not in PAIRS:
        raise KeyError(f'unknown pair {key!r}; available: {", ".join(sorted(PAIRS))}')
    return PAIRS[key]


def pair_keys() -> List[str]:
    return sorted(PAIRS)
