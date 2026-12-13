# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Fusion metrics — does a morph sound like ONE object or like TWO?

Every metric in this module answers a question the existing test suite cannot,
because every prior acceptance test held alpha constant (`demo_partial_morph.py`
line 106: `env = np.full(nf, alpha)`). A morph that never moves alpha is not a
morph, so the whole class of defects that only appears during a traverse was
untested by construction.

The four measurements, mapped to the perceptual tells they detect:

  pitch_candidates()      — tell (1): two pitches audible. One dominant f0
                            candidate means fused; two competing means a dyad.
  roughness()             — tells (1) and (3): beating. Amplitude modulation in
                            the 20-200 Hz band, which two detuned sources
                            generate and one fused source does not.
  endpoint_transparency() — is alpha=0 actually source A? Several algorithms are
                            algebraically exact here and several are not, and
                            there has never been a number that says which.
  harmonic_noise_ratio()  — tell (2): the noise bed. Whether the tonal/noise
                            balance travels A->B or just sums both.

  trajectory_metrics()    — the shape of the whole traverse. A convincing morph
                            traces a roughly straight monotone path A->B; a bad
                            one loops, stalls or doubles back.

  segment_report()        — FULL COVERAGE. head / body / tail residual, level
                            and spectral distance, plus whole-clip figures.
                            Exists because every metric above is centre-cropped;
                            see the next block.

CENTRE-CROP SCOPE — READ THIS BEFORE QUOTING ANY NUMBER FROM THIS MODULE.

Every measurement above that takes a single signal runs it through
`_steady_segment` first, which keeps only the centre `STEADY_STATE_FRAC`
(0.5) of the samples. That is DELIBERATE — an attack transient or an OLA ramp
at the tail is not steady-state timbre and would swamp the very thing these
functions measure — and it is why the affected functions are described as
steady-state measurements rather than as whole-render checks. The croppers are
`pitch_candidates`, `roughness`, `endpoint_transparency`, `harmonic_noise_ratio`,
`ghost_ratio`, `spectral_modes` and `mfcc_path` (and therefore
`trajectory_metrics`, which consumes an `mfcc_path`). `temporal_fidelity` and
`segment_report` are the two that do NOT crop.

The consequence, measured and
pinned by `tests/test_metrics_coverage_2026_09_07.py`: replace the first and
last two seconds of a ten-second clip with RMS-matched noise — 40% of the audio
destroyed — and `mfcc_path` reports a vector distance of 0.0 while
`endpoint_transparency` reports 0.0 dB. Those readings are CORRECT for what
those functions promise, and they are worthless as a statement about the render
as a whole. NONE OF THESE FUNCTIONS IS A QUALITY CERTIFICATE, and a conjunction
of them is not one either. When the question is "is this render intact?", call
`segment_report`, which covers every sample and reports the edges separately.

DESIGN CONSTRAINT: these are measurements, not judgements. Every function
returns a number with a documented definition, and the unit tests assert
against inputs whose answers are known analytically (a pure tone must report
one pitch candidate; a real dyad must report two; identical signals must report
zero spectral distance). If a metric disagrees with hand-computed ground truth,
the metric is wrong, not the ground truth.

Absorbs and hardens the five fusion helpers that already existed inside the
unregistered `engine/algorithms/partial.py` (`measure_dominant_peaks`,
`fusion_test_pass`, `measure_residual_energy_ratio`,
`measure_envelope_rise_time_ms`, `detect_fused_fundamentals`) — those were
written for constant-alpha pass/fail on synthetic input; these are written to
be swept.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import get_window, sosfilt, butter


# ── Shared analysis primitives ────────────────────────────────────────────────

def _as_mono_f64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=tuple(range(1, x.ndim)))
    return np.ascontiguousarray(x)


# Fraction of a signal the steady-state metrics keep. Named, and read by
# `_steady_bounds`, so `segment_report` DERIVES the blind region from the crop
# itself rather than restating 0.5 as a literal in two places.
STEADY_STATE_FRAC = 0.5


def _steady_bounds(n: int, frac: float = STEADY_STATE_FRAC) -> Tuple[int, int]:
    """
    [start, stop) sample bounds of the centre `frac` window for a length-`n`
    signal — the single definition of the crop, used by `_steady_segment` to
    take it and by `segment_report` to report on what it leaves out.
    """
    if n < 512:
        return 0, n
    keep = max(256, int(n * frac))
    start = (n - keep) // 2
    return start, min(start + keep, n)


def _steady_segment(x: np.ndarray, *, frac: float = STEADY_STATE_FRAC) -> np.ndarray:
    """
    Centre `frac` of the signal, to avoid onset/offset edge effects.

    Metrics that characterise steady-state timbre should not be contaminated by
    the attack or by an OLA ramp at the tail. Returns the whole signal when it
    is too short to trim meaningfully.

    THIS DISCARDS HALF THE CLIP AT THE DEFAULT `frac`, a quarter off each end,
    and every caller inherits that blind spot: corruption living wholly in the
    outer 25% is invisible to them, by construction and not by accident. That
    is a scope limit, not a defect, and it is only a defect when a cropped
    number is quoted as if it described the whole render. `segment_report`
    covers the discarded regions; see the module docstring.
    """
    x = _as_mono_f64(x)
    start, stop = _steady_bounds(len(x), frac)
    return x[start:stop]


def average_spectrum(
    x: np.ndarray,
    *,
    n_fft: int = 4096,
    hop: Optional[int] = None,
    window: str = 'hann',
) -> np.ndarray:
    """
    Median magnitude spectrum across frames.

    Median rather than mean: a single transient frame should not dominate the
    timbre estimate, and the median is what makes this stable enough to compare
    across alpha steps.
    """
    x = _as_mono_f64(x)
    if hop is None:
        hop = n_fft // 4
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    win = get_window(window, n_fft, fftbins=True)
    n_frames = 1 + (len(x) - n_fft) // hop
    if n_frames < 1:
        n_frames = 1
    mags = np.empty((n_frames, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_frames):
        s = i * hop
        mags[i] = np.abs(np.fft.rfft(x[s:s + n_fft] * win))
    return np.median(mags, axis=0)


def _interp_mag(mag: np.ndarray, freqs_hz: np.ndarray, sr: int, n_fft: int) -> np.ndarray:
    """Linearly-interpolated magnitude lookup at arbitrary frequencies."""
    bins = freqs_hz * n_fft / sr
    k0 = np.floor(bins).astype(int)
    frac = bins - k0
    k0 = np.clip(k0, 0, len(mag) - 1)
    k1 = np.clip(k0 + 1, 0, len(mag) - 1)
    return (1.0 - frac) * mag[k0] + frac * mag[k1]


# ── Metric 1: pitch candidates (tell 1 — two pitches audible) ────────────────

@dataclass
class PitchCandidate:
    """One f0 hypothesis with the evidence supporting it."""
    freq_hz: float
    salience: float       # harmonic-sum strength, normalised to the best candidate
    completeness: float   # fraction of expected harmonics actually present
    score: float          # salience * completeness — the ranking quantity


@dataclass
class PitchVerdict:
    candidates: List[PitchCandidate] = field(default_factory=list)
    n_competing: int = 0
    dominance: float = 0.0   # best score / second-best score; inf if only one

    @property
    def fused(self) -> bool:
        """One clearly dominant pitch object."""
        return self.n_competing <= 1


def pitch_candidates(
    x: np.ndarray,
    sr: int,
    *,
    fmin: float = 60.0,
    fmax: float = 1200.0,
    n_harmonics: int = 8,
    cents_step: float = 10.0,
    rel_threshold: float = 0.45,
    min_sep_cents: float = 90.0,
    sub_floor_db: float = -30.0,
    n_fft: int = 4096,
) -> PitchVerdict:
    """
    Count competing pitch objects via harmonic-summation salience.

    SCOPE: steady-state — measured on the centre 50% only (`_steady_segment`).

    Method
    ------
    1. Median magnitude spectrum over the steady segment.
    2. Harmonic sum on a log-frequency f0 grid: S(f) = sum_h mag(h*f) / h.
       The 1/h weighting matches the amplitude rolloff of most pitched sources
       and keeps a strong fundamental from being outvoted by a dense upper
       spectrum.
    3. Peak-pick S, merge peaks closer than `min_sep_cents`.
    4. Score each peak by salience * harmonic completeness.

    Why completeness is required
    ----------------------------
    Harmonic summation has a known failure mode: a 220 Hz + 330 Hz dyad (a
    perfect fifth) produces a spurious salience peak at their common
    subharmonic, 110 Hz, because 220 = 2*110 and 330 = 3*110. That peak is the
    classic residue/virtual pitch and it is *perceptually* real, but it would
    make a dyad look like a single fused object, which is the exact opposite of
    what this metric exists to detect.

    Completeness separates them. A genuine 269 Hz ladder has energy at 269,
    538, 807, 1076 ... — every harmonic present. The spurious 110 Hz hypothesis
    has energy only at multiples shared with 220 or 330 (220, 330, 440, 660),
    and nothing at 110 itself or at 550. Weighting by the fraction of expected
    harmonics actually present therefore demotes the phantom and keeps the two
    real ladders.

    Completeness alone is not sufficient, and the failing case is the simplest
    one: a pure 440 Hz sine. Every hypothesis is equally incomplete there (only
    one harmonic exists to find), so completeness cancels out and the 220 Hz
    subharmonic — which collects mag(440) at weight 1/2 — scores exactly 0.5 and
    reads as a second competing pitch. Hence the explicit subharmonic-rejection
    pass below: a candidate that is an integer submultiple of a stronger
    accepted candidate is kept only if its OWN fundamental carries real energy
    (above `sub_floor_db` relative to the spectral peak). For the pure sine,
    mag(220) is essentially zero and the phantom is dropped; for a genuine
    110+220 dyad, mag(110) is strong and both survive. This also kills the
    220+330 residue pitch at 110 Hz more cleanly than completeness does.

    Returns
    -------
    PitchVerdict, where `n_competing` is the count of candidates scoring within
    `rel_threshold` of the best. 1 = fused, 2+ = a dyad or worse.
    """
    x = _steady_segment(x)
    if len(x) < 256 or float(np.max(np.abs(x))) < 1e-12:
        return PitchVerdict()

    mag = average_spectrum(x, n_fft=n_fft)
    peak_mag = float(np.max(mag))
    if peak_mag < 1e-14:
        return PitchVerdict()
    mag = mag / peak_mag
    floor = 10.0 ** (-40.0 / 20.0)   # -40 dB relative: "harmonic is present"

    # Log-spaced f0 grid — equal resolution in cents, as pitch perception is.
    n_steps = max(2, int(np.ceil(1200.0 * np.log2(fmax / fmin) / cents_step)))
    grid = fmin * 2.0 ** (np.arange(n_steps) * cents_step / 1200.0)

    harmonics = np.arange(1, n_harmonics + 1, dtype=np.float64)
    # salience[i] = sum_h mag(grid[i] * h) / h
    hf = grid[:, None] * harmonics[None, :]
    valid = hf < (sr * 0.5)
    hmag = _interp_mag(mag, np.clip(hf, 0.0, sr * 0.5 - 1.0), sr, n_fft)
    hmag = np.where(valid, hmag, 0.0)
    salience = (hmag / harmonics[None, :]).sum(axis=1)
    completeness = (hmag > floor).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)

    # Local maxima of the salience curve
    if len(salience) < 3:
        return PitchVerdict()
    is_peak = np.zeros(len(salience), dtype=bool)
    is_peak[1:-1] = (salience[1:-1] > salience[:-2]) & (salience[1:-1] >= salience[2:])
    idx = np.where(is_peak)[0]
    if len(idx) == 0:
        idx = np.array([int(np.argmax(salience))])

    scores = salience[idx] * completeness[idx]
    order = np.argsort(scores)[::-1]
    idx, scores = idx[order], scores[order]

    # Merge peaks within min_sep_cents, keeping the higher-scoring one, then
    # reject subharmonic phantoms (see docstring).
    sub_floor = 10.0 ** (sub_floor_db / 20.0)   # mag is already peak-normalised
    kept: List[int] = []
    for gi in idx:
        f = float(grid[gi])
        if any(abs(1200.0 * np.log2(f / grid[k])) < min_sep_cents for k in kept):
            continue
        is_sub = False
        for k in kept:
            upper = float(grid[k])
            if upper <= f:
                continue
            ratio = upper / f
            mult = int(round(ratio))
            if mult >= 2 and abs(1200.0 * np.log2(ratio / mult)) < min_sep_cents:
                is_sub = True
                break
        if is_sub:
            own = float(_interp_mag(mag, np.array([f]), sr, n_fft)[0])
            if own < sub_floor:
                continue
        kept.append(gi)
        if len(kept) >= 8:
            break

    best = max(salience[k] * completeness[k] for k in kept)
    if best <= 0.0:
        return PitchVerdict()

    cands = [
        PitchCandidate(
            freq_hz=float(grid[k]),
            salience=float(salience[k] / max(salience[kept[0]], 1e-20)),
            completeness=float(completeness[k]),
            score=float(salience[k] * completeness[k] / best),
        )
        for k in kept
    ]
    cands.sort(key=lambda c: c.score, reverse=True)

    n_competing = sum(1 for c in cands if c.score >= rel_threshold)
    dominance = (cands[0].score / cands[1].score) if len(cands) > 1 and cands[1].score > 0 \
        else float('inf')
    return PitchVerdict(candidates=cands, n_competing=n_competing, dominance=dominance)


# ── Metric 2: roughness / beating (tells 1 and 3) ─────────────────────────────

def roughness(
    x: np.ndarray,
    sr: int,
    *,
    mod_lo: float = 20.0,
    mod_hi: float = 200.0,
    n_bands: int = 12,
    band_lo: float = 100.0,
    band_hi: float = 8000.0,
) -> float:
    """
    Beating energy: amplitude modulation in the 20-200 Hz band, per critical band.

    SCOPE: steady-state — measured on the centre 50% only (`_steady_segment`).

    Two sources at slightly different frequencies beat at their difference
    frequency. Below ~20 Hz that reads as tremolo (a musical effect); between 20
    and 200 Hz it reads as roughness — the specific harshness that says "two
    things", which is exactly tell (1) and part of tell (3).

    Method: split into `n_bands` log-spaced bands, take each band's amplitude
    envelope, and measure what fraction of the envelope's AC energy sits in
    [mod_lo, mod_hi]. Per-band rather than broadband because two partials an
    octave apart beat within their own bands and cancel out in a broadband
    envelope.

    Returns a dimensionless ratio in [0, 1]. A single steady tone -> ~0.
    Two tones 40 Hz apart -> large. Lower is more fused.
    """
    x = _steady_segment(x)
    if len(x) < 1024 or float(np.max(np.abs(x))) < 1e-12:
        return 0.0

    nyq = sr * 0.5
    edges = np.geomspace(max(band_lo, 20.0), min(band_hi, nyq * 0.95), n_bands + 1)
    total_ac = 0.0
    total_mod = 0.0

    for lo, hi in zip(edges[:-1], edges[1:]):
        sos = butter(2, [lo / nyq, hi / nyq], btype='band', output='sos')
        band = sosfilt(sos, x)
        # Amplitude envelope: rectify + decimate-by-averaging is enough here and
        # avoids a Hilbert transform over the whole signal per band.
        env = np.abs(band)
        # Remove DC — we want modulation, not level.
        env = env - float(np.mean(env))
        if len(env) < 256:
            continue
        spec = np.abs(np.fft.rfft(env * get_window('hann', len(env), fftbins=True))) ** 2
        freqs = np.fft.rfftfreq(len(env), 1.0 / sr)
        ac = float(np.sum(spec[freqs > 1.0]))
        if ac <= 1e-20:
            continue
        sel = (freqs >= mod_lo) & (freqs <= mod_hi)
        total_mod += float(np.sum(spec[sel]))
        total_ac += ac

    if total_ac <= 1e-20:
        return 0.0
    return float(total_mod / total_ac)


# ── Metric 3: endpoint transparency ──────────────────────────────────────────

def endpoint_transparency(
    out: np.ndarray,
    ref: np.ndarray,
    sr: int,
    *,
    n_fft: int = 4096,
    floor_db: float = -50.0,
) -> float:
    """
    STEADY-STATE (CENTRE 50%) log-spectral distance in dB between a render and
    the source it should equal.

    SCOPE: both signals are passed through `_steady_segment` first, so this
    number describes the middle half of each and says NOTHING about the outer
    quarters. Measured: a ten-second crossfade with its first and last two
    seconds overwritten by RMS-matched noise reads 0.00 dB here. That is the
    contract working, not a bug — but it means this value alone never certifies
    a render. Pair it with `segment_report` when the question is coverage.

    At alpha=0 a morph should BE source A. Several algorithms are algebraically
    exact there and several are not — CQT and NEURAL resynthesise both
    endpoints, GRANULAR and RESONATOR do not have A as an endpoint at all — and
    until now there has been no number that says so.

    Returns RMS difference of the two median log-magnitude spectra, in dB.
    0.0 = spectrally identical. Level-normalised first, so this measures
    spectral shape rather than gain (gain is `energy_match`'s business, and is
    reported separately).

    THE FLOOR MATTERS, and choosing it badly is a real trap I walked into. This
    defaulted to -80 dB, which lets bins carrying essentially no energy dominate
    an RMS-in-dB average. Measured on a 12-harmonic sawtooth: bins below -80 dB
    hold 0.0000% of total power, below -60 dB 0.0006%, below -40 dB 0.0269%. So
    at a -80 dB floor the metric is largely comparing the window skirts and the
    inter-harmonic noise floor — inaudible content — and it penalises any
    algorithm that RESYNTHESISES rather than crossfades, because a parametric
    model reproduces partials and not skirts.

    Concretely, the same PARTIAL render measures 2.89 dB at a -80 dB floor and
    0.85 dB at -40 dB, where SINUSOIDAL measures 1.72 and 0.94. The floor decides
    which of the two looks better.

    -50 dB is the default because 50 dB below a partial is masked by that partial
    in any real listening situation, and only 0.0036% of a source's power lives
    below it. Two consequences to hold onto:

      * An algebraically exact algorithm reads 0.00 at EVERY floor (STFT does).
        So "is it exact?" is still answerable — just check more than one floor.
      * A resynthesis algorithm cannot read 0.00 at any floor, and should be
        judged against a resynthesis bar, not against a crossfade's.

    Always report the floor alongside the number.
    """
    return _log_spectral_distance(_steady_segment(out), _steady_segment(ref), sr,
                                  n_fft=n_fft, floor_db=floor_db)


def _log_spectral_distance(
    out: np.ndarray,
    ref: np.ndarray,
    sr: int,
    *,
    n_fft: int = 4096,
    floor_db: float = -50.0,
) -> float:
    """
    RMS difference of two median log-magnitude spectra, in dB, level-normalised.

    The arithmetic core of `endpoint_transparency`, factored out so that
    `segment_report` can run the SAME distance on regions the steady-state crop
    discards. This one crops NOTHING: it measures whatever samples it is given.
    """
    out = _as_mono_f64(out)
    ref = _as_mono_f64(ref)
    if len(out) < 256 or len(ref) < 256:
        return float('inf')

    mo = average_spectrum(out, n_fft=n_fft)
    mr = average_spectrum(ref, n_fft=n_fft)
    # Normalise total energy so this is shape-only.
    eo, er = float(np.sqrt(np.sum(mo ** 2))), float(np.sqrt(np.sum(mr ** 2)))
    if eo < 1e-20 or er < 1e-20:
        return float('inf')
    mo, mr = mo / eo, mr / er

    ref_peak = float(np.max(mr))
    lin_floor = ref_peak * 10.0 ** (floor_db / 20.0)
    do = 20.0 * np.log10(np.maximum(mo, lin_floor))
    dr = 20.0 * np.log10(np.maximum(mr, lin_floor))
    return float(np.sqrt(np.mean((do - dr) ** 2)))


# ── Metric 3b: FULL-COVERAGE segment report ──────────────────

_REL_DB_FLOOR = -400.0   # "no residual at all", in the same unit as the rest


def _abs_db(v: float) -> float:
    """20*log10 of a non-negative level, floored so silence is a finite number."""
    return float(max(20.0 * np.log10(max(float(v), 1e-30)), _REL_DB_FLOOR))


def _rel_db(num: float, den: float) -> float:
    """20*log10(num/den), floored; NaN when the denominator carries no energy."""
    den = float(den)
    if den < 1e-30:
        return float('nan')
    return float(max(20.0 * np.log10(max(float(num), 1e-30) / den), _REL_DB_FLOOR))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2))) if len(x) else 0.0


def _region_figures(out: np.ndarray, ref: np.ndarray, sr: int, *,
                    n_fft: int, floor_db: float) -> dict:
    """Residual / level / spectral-shape figures for one stretch of samples."""
    ro, rr = _rms(out), _rms(ref)
    return {
        'rms_db': _abs_db(ro),
        'ref_rms_db': _abs_db(rr),
        'level_err_db': _rel_db(ro, rr),
        'residual_rms': _rms(out - ref),
        'residual_db': _rel_db(_rms(out - ref), rr),
        'lsd_db': (_log_spectral_distance(out, ref, sr, n_fft=n_fft, floor_db=floor_db)
                   if len(out) >= 256 else float('nan')),
        'n_samples': int(len(out)),
    }


def segment_report(
    out: np.ndarray,
    ref: np.ndarray,
    sr: int,
    *,
    n_fft: int = 2048,
    floor_db: float = -50.0,
    frac: float = STEADY_STATE_FRAC,
) -> dict:
    """
    EVERY sample compared, split head / body / tail — the coverage companion to
    the steady-state metrics. Returns plain floats in a plain dict; no plotting.

    WHY THIS EXISTS. `endpoint_transparency`, `mfcc_path` and the rest analyse
    `_steady_segment(x)` — the centre `frac` — so damage confined to the outer
    quarters is invisible to them. Consider
    a ten-second 440/660 Hz crossfade with its first and last
    two seconds overwritten by RMS-matched seeded noise scores an MFCC-vector
    distance of exactly 0.0 and an endpoint spectral distance of exactly 0.0 dB,
    with 40% of the audio destroyed and a whole-clip error RMS only ~1 dB below
    the reference's own RMS. The crop is the documented contract of those
    functions; the defect was that NOTHING reported the edges. This does.

    `body` is EXACTLY the window `_steady_segment` keeps — both come from
    `_steady_bounds`, so the split cannot drift away from the crop it describes
    — and `head`/`tail` are exactly what that crop throws away.

    Per region and for the whole clip:
      `residual_db`   RMS of (out - ref) relative to ref's RMS, in dB. THE
                      headline. Identical signals floor at -400; a region
                      replaced by uncorrelated noise of the same RMS reads
                      about +3 dB (the difference of two uncorrelated equal-RMS
                      signals is louder than either).
      `residual_rms`  the same quantity unnormalised, for a level-free read.
      `lsd_db`        `_log_spectral_distance` over that region — the same
                      arithmetic `endpoint_transparency` uses, applied without
                      the crop. Level-normalised, so it sees SHAPE only.
      `level_err_db`  out's RMS relative to ref's. This is the one `lsd_db`
                      cannot see: a -40 dB gain change leaves every shape
                      figure at ~0 and shows up only here.
      `rms_db`, `ref_rms_db`, `n_samples`  the raw levels and the span.

    Plus, at the top level:
      `worst_region` / `worst_residual_db`  which third is most damaged.
      `edge_excess_db`  worst edge residual minus the body residual — how much
                        of the damage sits precisely where the cropped metrics
                        cannot look. Large and positive means those metrics'
                        clean scores are meaningless for this render.
      `head_frac`, `body_frac`, `tail_frac`, `length_mismatch_samples`.

    READ `residual_db`, NOT `lsd_db`, WHEN THE QUESTION IS DAMAGE. `lsd_db`
    inherits `average_spectrum`'s MEDIAN over frames, so corruption occupying a
    minority of a region's frames is voted out of the estimate. Measured on the
    Example: two seconds of noise inside the 2.5-second head are 80% of its
    frames and read 25.13 dB, but the SAME two seconds moved into the 5-second
    body are 40% of its frames and read 0.118 dB — while `residual_db` reports
    -0.97 dB in both cases, because it is a sample-by-sample difference and has
    no vote to lose. The whole-clip `lsd_db` is the extreme case of this and is
    the weakest number in the dict; it is here to characterise shape, not to
    certify integrity. This is the same class of blindness as the centre crop,
    one level down, and it is stated rather than left to be discovered.

    NOT a verdict, and deliberately not thresholded: it is a residual, a level
    and a shape distance per region. What counts as acceptable depends on the
    algorithm — a resynthesis engine has a large residual everywhere and is not
    thereby broken. Read it against a control render, not against zero.

    Signals of unequal length are compared over the shorter one and the
    difference is reported in `length_mismatch_samples`.
    """
    out = _as_mono_f64(out)
    ref = _as_mono_f64(ref)
    mismatch = int(abs(len(out) - len(ref)))
    n = int(min(len(out), len(ref)))
    if n < 2:
        empty = {'rms_db': _REL_DB_FLOOR, 'ref_rms_db': _REL_DB_FLOOR,
                 'level_err_db': float('nan'), 'residual_rms': 0.0,
                 'residual_db': float('nan'), 'lsd_db': float('nan'),
                 'n_samples': 0}
        return {'regions': {k: dict(empty) for k in ('head', 'body', 'tail')},
                'whole': dict(empty), 'worst_region': None,
                'worst_residual_db': float('nan'), 'edge_excess_db': float('nan'),
                'head_frac': 0.0, 'body_frac': 0.0, 'tail_frac': 0.0,
                'length_mismatch_samples': mismatch}

    out, ref = out[:n], ref[:n]
    start, stop = _steady_bounds(n, frac)
    spans = {'head': (0, start), 'body': (start, stop), 'tail': (stop, n)}

    regions = {
        name: _region_figures(out[s:e], ref[s:e], sr, n_fft=n_fft, floor_db=floor_db)
        for name, (s, e) in spans.items()
    }
    whole = _region_figures(out, ref, sr, n_fft=n_fft, floor_db=floor_db)

    scored = [(name, regions[name]['residual_db']) for name in ('head', 'body', 'tail')
              if regions[name]['n_samples'] > 0 and np.isfinite(regions[name]['residual_db'])]
    if scored:
        worst_region, worst_db = max(scored, key=lambda kv: kv[1])
    else:
        worst_region, worst_db = None, float('nan')

    edges = [regions[k]['residual_db'] for k in ('head', 'tail')
             if regions[k]['n_samples'] > 0 and np.isfinite(regions[k]['residual_db'])]
    body_db = regions['body']['residual_db']
    edge_excess = (float(max(edges) - body_db)
                   if edges and np.isfinite(body_db) else float('nan'))

    return {
        'regions': regions,
        'whole': whole,
        'worst_region': worst_region,
        'worst_residual_db': float(worst_db),
        'edge_excess_db': edge_excess,
        'head_frac': float(start / n),
        'body_frac': float((stop - start) / n),
        'tail_frac': float((n - stop) / n),
        'length_mismatch_samples': mismatch,
    }


# ── Metric 4: harmonic / noise ratio (tell 2 — the noise bed) ────────────────

def temporal_fidelity(
    out: np.ndarray,
    ref: np.ndarray,
    sr: int,
    *,
    n_fft: int = 2048,
    hop: int = 512,
    floor_db: float = -50.0,
    n_bands: int = 24,
) -> dict:
    """
    Does the render FOLLOW the source through time? Returns a dict.

    ---------------------------------------------------------------------------
    WHY THIS EXISTS: EVERY OTHER METRIC IN THIS FILE IS TIME-AVERAGED.

    `endpoint_transparency` compares the MEDIAN log-magnitude spectrum of two
    signals — one spectrum each, computed across the whole render. So does
    `average_spectrum`, and so, through it, do `harmonic_noise_ratio`,
    `spectral_modes`, `ghost_ratio` and `pitch_candidates`. `roughness` is
    per-band modulation energy, aggregated. Not one of them can tell a render
    that tracks its source apart from a render that has merely the same
    long-term spectrum.

    That gap is not theoretical. It let a PARTIAL render measure 1.5-2.5 dB of
    endpoint transparency — which I reported as good — while the owner listened
    and heard something "barely recognisable" with "sinewaves singing through it
    constantly". Both descriptions were accurate about the same audio. A bank of
    steady oscillators whose long-term average matches the source scores well on
    every spectral statistic and sounds nothing like it.

    THREE NUMBERS, because they fail differently:

      `lsd_db`        median PER-FRAME log-spectral distance. The time-resolved
                      counterpart of endpoint_transparency. A render with the
                      right average spectrum but no time evolution scores well on
                      that and badly here.
      `envelope_corr` mean correlation of per-band amplitude envelopes across
                      `n_bands` log-spaced bands. This is the one that catches
                      "steady tone where there should be texture": a constant
                      envelope correlates with nothing.
      `flux_corr`     correlation of spectral-flux curves — whether the render
                      CHANGES when the source changes. Catches a model that is
                      smooth through the source's transients.

    Deliberately NOT waveform correlation. A sinusoidal model resynthesises with
    its own phase, so waveform correlation is near zero for a perfect
    reconstruction and the number would be unusable as a fidelity bar.
    ---------------------------------------------------------------------------
    """
    out = _as_mono_f64(out)
    ref = _as_mono_f64(ref)
    n = min(len(out), len(ref))
    if n < n_fft * 2:
        return {'lsd_db': float('inf'), 'envelope_corr': 0.0, 'flux_corr': 0.0,
                'n_frames': 0}
    # `.copy()` is load-bearing, not defensive habit. The level-normalisation
    # below was written as `sig /= r`, which is IN-PLACE on the caller's array —
    # so calling this metric silently rescaled the render AND the source that
    # were passed to it, and any measurement taken afterwards on the same arrays
    # was reading mutated data. Found when a level check downstream reported
    # exactly +20.00 dB for every signal: 1.0 / 0.1, the metric's own
    # normalisation showing through.
    out, ref = out[:n].copy(), ref[:n].copy()
    for sig in (out, ref):
        r = float(np.sqrt(np.mean(sig ** 2)))
        if r > 1e-12:
            sig /= r

    win = get_window('hann', n_fft, fftbins=True)
    starts = np.arange(0, n - n_fft + 1, hop)
    if len(starts) < 2:
        return {'lsd_db': float('inf'), 'envelope_corr': 0.0, 'flux_corr': 0.0,
                'n_frames': 0}

    mo = np.empty((len(starts), n_fft // 2 + 1), dtype=np.float64)
    mr = np.empty_like(mo)
    for i, s in enumerate(starts):
        mo[i] = np.abs(np.fft.rfft(out[s:s + n_fft] * win))
        mr[i] = np.abs(np.fft.rfft(ref[s:s + n_fft] * win))

    # Per-frame log-spectral distance, each frame floored against its OWN peak so
    # a quiet frame is not judged against a loud one's noise floor.
    def db_floor(m):
        peak = np.maximum(m.max(axis=1, keepdims=True), 1e-20)
        d = 20.0 * np.log10(np.maximum(m, peak * 10.0 ** (floor_db / 20.0)) / peak)
        return d
    d_out, d_ref = db_floor(mo), db_floor(mr)
    lsd = np.sqrt(np.mean((d_out - d_ref) ** 2, axis=1))

    # Per-band envelopes on a log frequency grid.
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    lo, hi = 50.0, min(sr * 0.45, 16000.0)
    edges = np.geomspace(lo, hi, n_bands + 1)
    corrs = []
    for k in range(n_bands):
        sel = (freqs >= edges[k]) & (freqs < edges[k + 1])
        if not np.any(sel):
            continue
        eo = mo[:, sel].sum(axis=1)
        er = mr[:, sel].sum(axis=1)
        corrs.append(_corr(eo, er))
    env_corr = float(np.mean(corrs)) if corrs else 0.0

    fo = np.sum(np.maximum(np.diff(mo, axis=0), 0.0), axis=1)
    fr = np.sum(np.maximum(np.diff(mr, axis=0), 0.0), axis=1)

    return {
        'lsd_db': float(np.median(lsd)),
        'envelope_corr': env_corr,
        'flux_corr': _corr(fo, fr),
        'n_frames': int(len(starts)),
    }


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation, 0.0 when either side is constant (no information)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or y.size < 2:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    d = float(np.sqrt(np.sum(x ** 2) * np.sum(y ** 2)))
    return float(np.dot(x, y) / d) if d > 1e-30 else 0.0


def harmonic_noise_ratio(
    x: np.ndarray,
    sr: int,
    *,
    f0_hz: Optional[float] = None,
    n_harmonics: int = 24,
    width_cents: float = 60.0,
    n_fft: int = 4096,
) -> float:
    """
    Fraction of spectral energy sitting on the harmonic ladder, in [0, 1].

    SCOPE: steady-state — measured on the centre 50% only (`_steady_segment`).

    1.0 = purely tonal, 0.0 = purely noise. Used swept rather than absolute:
    a convincing morph between a tonal source and a breathy one should move
    this monotonically A->B, whereas summing two residuals leaves it pinned
    near the mean.

    `f0_hz` defaults to the strongest pitch candidate. Harmonic bands are
    `width_cents` wide so the measurement survives slight inharmonicity and
    vibrato instead of falling off the ladder.

    AREA NORMALISATION: the raw in-mask energy fraction has a floor set purely
    by how much of the spectrum the mask covers. With 24 harmonics at +/-60
    cents the mask spans ~4.6 kHz of a 22 kHz band, so white noise scores ~0.21
    on raw fraction alone — a number that says nothing about tonality. The
    return value is therefore normalised against that flat-spectrum
    expectation, so white noise reads ~0.0 and a pure ladder reads ~1.0, and
    the value in between is interpretable as an actual harmonic/noise balance.
    """
    x = _steady_segment(x)
    if len(x) < 256 or float(np.max(np.abs(x))) < 1e-12:
        return 0.0

    if f0_hz is None:
        v = pitch_candidates(x, sr, n_fft=n_fft)
        if not v.candidates:
            return 0.0
        f0_hz = v.candidates[0].freq_hz
    if f0_hz <= 0.0:
        return 0.0

    mag = average_spectrum(x, n_fft=n_fft)
    power = mag ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    total = float(np.sum(power))
    if total <= 1e-20:
        return 0.0

    mask = np.zeros(len(power), dtype=bool)
    half = 2.0 ** (width_cents / 1200.0)
    for h in range(1, n_harmonics + 1):
        f = f0_hz * h
        if f >= sr * 0.5:
            break
        mask |= (freqs >= f / half) & (freqs <= f * half)

    raw = float(np.sum(power[mask]) / total)
    area = float(np.count_nonzero(mask)) / float(len(mask))
    if area >= 1.0 - 1e-9:
        return raw
    return float(np.clip((raw - area) / (1.0 - area), 0.0, 1.0))


# ── Metric 4b: ghost energy — the direct test of "do I hear both?" ───────────

def ghost_ratio(
    out: np.ndarray,
    f0_a: float,
    f0_b: float,
    sr: int,
    *,
    n_harmonics: int = 8,
    width_cents: float = 45.0,
    n_fft: int = 4096,
) -> dict:
    """
    Energy still sitting on the SOURCES' ladders, versus on the fused ladder.

    SCOPE: steady-state — measured on the centre 50% only (`_steady_segment`).

    THIS IS THE MEASURE THAT ACTUALLY TESTS THE CLAIM, and it exists because two
    of my earlier metrics turned out to have diagnosable blind spots:

      * `roughness` measures AM in the 20-200 Hz band, so it only detects a dyad
        whose beat rate lands inside that band. For a pair 85 Hz against 92 Hz the
        beating is at 7 Hz — below the band — and a plain crossfade scores as
        SMOOTH. For a pair an octave apart the partials never interact within a
        critical band and it scores smooth again. It is reliable only for
        mid-interval pairs like the 220/330 fifth it was calibrated on.
      * `pitch_candidates` counts objects, which can be satisfied by emitting one
        source, and saturates on noise.

    Ghost energy has no such window. If the output still has energy on A's ladder
    AND on B's ladder, you hear two objects, whatever the interval and whatever
    the material. If the energy has moved onto the interpolated ladder, you hear
    one.

    Returns a dict with, all as fractions of in-band harmonic energy:
      ghost_a, ghost_b — energy on each source's original ladder
      fused           — energy on the geometric-interpolated ladder
      ghost_total     — ghost_a + ghost_b
      fused_dominance — fused / max(ghost_total, eps); > 1 means the fused ladder
                        carries more than the two originals combined

    Note the ladders can overlap (an octave pair shares every even harmonic), so
    the fractions are not required to sum to 1. Read `fused_dominance`.
    """
    out = _steady_segment(out)
    if len(out) < 256 or f0_a <= 0 or f0_b <= 0:
        return {'ghost_a': 0.0, 'ghost_b': 0.0, 'fused': 0.0,
                'ghost_total': 0.0, 'fused_dominance': 0.0}

    mag = average_spectrum(out, n_fft=n_fft)
    power = mag ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    half = 2.0 ** (width_cents / 1200.0)
    f_fused = float(np.sqrt(f0_a * f0_b))

    def ladder(f0: float) -> np.ndarray:
        m = np.zeros(len(power), dtype=bool)
        for h in range(1, n_harmonics + 1):
            f = f0 * h
            if f >= sr * 0.5:
                break
            m |= (freqs >= f / half) & (freqs <= f * half)
        return m

    ma, mb, mf = ladder(f0_a), ladder(f0_b), ladder(f_fused)
    # A source ladder only counts as a GHOST where it does not coincide with the
    # fused ladder — otherwise an octave pair would report its own fused energy
    # as a ghost of itself.
    ga, gb = ma & ~mf, mb & ~mf
    denom = float(np.sum(power[ma | mb | mf])) + 1e-30
    g_a = float(np.sum(power[ga]) / denom)
    g_b = float(np.sum(power[gb]) / denom)
    fu = float(np.sum(power[mf]) / denom)
    gt = g_a + g_b
    return {'ghost_a': g_a, 'ghost_b': g_b, 'fused': fu, 'ghost_total': gt,
            'fused_dominance': float(fu / max(gt, 1e-6))}


# ── Metric 5: spectral modes (tell 2, for broadband material) ────────────────

@dataclass
class ModeVerdict:
    """Lobes in the spectral envelope."""
    count: int = 0
    freqs_hz: List[float] = field(default_factory=list)
    prominences_db: List[float] = field(default_factory=list)

    @property
    def unimodal(self) -> bool:
        return self.count <= 1


def spectral_modes(
    x: np.ndarray,
    sr: int,
    *,
    bins_per_octave: int = 6,
    fmin: float = 60.0,
    prominence_db: float = 8.0,
    floor_db: float = -28.0,
    n_fft: int = 4096,
) -> ModeVerdict:
    """
    Count prominent lobes in the log-frequency spectral envelope.

    SCOPE: steady-state — measured on the centre 50% only (`_steady_segment`).

    WHY THIS EXISTS, and it is a correction to my own first pass: for noise-first
    material `pitch_candidates` is not a fusion measure. Noise has no pitch, so
    harmonic summation finds spurious peaks everywhere and the count saturates at
    the candidate cap — in the first baseline run nearly every algorithm reported
    the maximum 8 on both noise fixtures, which says nothing about whether the
    morph fused. Reading that as a fusion verdict would have been wrong.

    This is the measurement the envelope test actually needs. Morph a 2 kHz
    noise band against a 6 kHz one:

      crossfaded (what every registered algorithm does today)
          -> TWO lobes at 2 kHz and 6 kHz. You hear both sources.
      morphed via a modelled envelope
          -> ONE lobe near 3.5 kHz. You hear one source, moving.

    Both cases have a similar spectral CENTROID — around 4 kHz — which is why
    centroid alone cannot tell them apart and lobe count can.

    SCOPE, stated rather than discovered later: this measures the spectral
    ENVELOPE, so it is meaningful for broadband/noise material and for formant
    structure. On a harmonic ladder at 6 bins/octave the low harmonics are
    individually resolved, so the count reflects partials rather than objects —
    use `pitch_candidates` there. Each fixture in `fixtures.py` names the metric
    that decides it.

    `prominence_db` is how far a lobe must rise above its surrounding valleys to
    count, which is what stops ripple in a single broad band from reading as
    several lobes.
    """
    from scipy.signal import find_peaks

    x = _steady_segment(x)
    if len(x) < 256 or float(np.max(np.abs(x))) < 1e-12:
        return ModeVerdict()

    mag = average_spectrum(x, n_fft=n_fft)
    power = mag ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    fmax = sr * 0.45
    if fmax <= fmin:
        return ModeVerdict()
    n_bins = max(4, int(np.ceil(bins_per_octave * np.log2(fmax / fmin))))
    edges = fmin * 2.0 ** (np.arange(n_bins + 1) / bins_per_octave)
    centres = np.sqrt(edges[:-1] * edges[1:])

    band = np.zeros(n_bins, dtype=np.float64)
    idx = np.searchsorted(edges, freqs, side='right') - 1
    keep = (idx >= 0) & (idx < n_bins)
    np.add.at(band, idx[keep], power[keep])
    if float(np.max(band)) < 1e-20:
        return ModeVerdict()

    db = 10.0 * np.log10(np.maximum(band, 1e-20))
    db -= float(np.max(db))
    peaks, props = find_peaks(db, prominence=prominence_db, height=floor_db)
    if len(peaks) == 0:
        # A single monotone slope has no interior maximum; the loudest bin is
        # still one lobe.
        return ModeVerdict(count=1, freqs_hz=[float(centres[int(np.argmax(db))])],
                           prominences_db=[0.0])
    return ModeVerdict(
        count=int(len(peaks)),
        freqs_hz=[float(centres[p]) for p in peaks],
        prominences_db=[float(v) for v in props.get('prominences', [])],
    )


# ── Metric 6: trajectory shape ───────────────────────────────────────────────

@dataclass
class TrajectoryVerdict:
    """
    Shape of a morph's path through timbre space across an alpha sweep.

    progress      — fraction of the true A->B distance actually covered. THE
                    headline number: a morph that stops halfway reports ~0.5.
                    (This is what shows the Wavelet envelope-truncation bug —
                    its trajectory simply stops.) REQUIRES the external
                    reference axis; see `trajectory_metrics`.
    straightness  — achieved displacement / path length. 1.0 = a straight line;
                    lower means the morph wanders through timbres that are
                    neither source.
    monotonicity  — fraction of steps that move toward B rather than away.
    backtrack     — total reverse motion, as a fraction of |B-A|.
    max_stall     — longest run of alpha steps making no progress, as a fraction
                    of the sweep. Catches a morph that sits on A then jumps.
    """
    progress: float = 0.0
    straightness: float = 0.0
    monotonicity: float = 0.0
    backtrack: float = 0.0
    max_stall: float = 0.0
    step_distances: List[float] = field(default_factory=list)

    # ABSOLUTE position along the A->B axis, one per point in `path`, measured
    # from `ref_a`. `progress` above is a single number about the whole sweep
    # and is referenced to the render's own first point; this says where each
    # step actually SITS, which is what you need to ask "at alpha=0.25, how far
    # across is the sound?" — see engine/fusion/alpha_map.py. Empty without the
    # external reference axis, because without it the question is meaningless:
    # the axis would be built from the very points being placed on it.
    positions: List[float] = field(default_factory=list)


def trajectory_metrics(
    path: np.ndarray,
    *,
    ref_a: Optional[np.ndarray] = None,
    ref_b: Optional[np.ndarray] = None,
) -> TrajectoryVerdict:
    """
    Path metrics for a sequence of feature vectors, one per alpha step.

    `path` is (n_steps, n_features) — typically MFCC means from `mfcc_path()`,
    ordered alpha=0 -> alpha=1. Progress and backtrack are measured by
    projecting each step onto the straight A->B axis, which is the only
    direction that means "toward B".

    PASS `ref_a` AND `ref_b`. They are the feature vectors of the SOURCES,
    measured independently of any render, and they define the true A->B axis.
    Without them the axis is taken from the render's own endpoints, which makes
    `progress` ~1.0 by construction and structurally unable to detect a
    truncated morph: if the render stops at alpha=0.5, the measured endpoint
    stops with it and the axis shrinks to match. That is the exact failure this
    metric exists to catch, so the reference-free path is a convenience for
    shape-only inspection (straightness, backtrack, stalls) and its `progress`
    should be ignored.
    """
    p = np.asarray(path, dtype=np.float64)
    if p.ndim != 2 or len(p) < 2:
        return TrajectoryVerdict()

    disp = p[-1] - p[0]
    if ref_a is not None and ref_b is not None:
        axis = np.asarray(ref_b, dtype=np.float64) - np.asarray(ref_a, dtype=np.float64)
    else:
        axis = disp
    axis_len = float(np.linalg.norm(axis))
    disp_len = float(np.linalg.norm(disp))
    steps = np.diff(p, axis=0)
    step_d = np.linalg.norm(steps, axis=1)
    path_len = float(np.sum(step_d))

    if axis_len < 1e-12:
        # A and B measure identically (the unison control, or a pair whose
        # timbres are indistinguishable). There is no axis to project onto, so
        # progress is UNDEFINED rather than zero — reporting 0.0 here would make
        # a passing control look like a total failure to travel. Straightness
        # and the stall flag still carry meaning: any path length at all means
        # the algorithm moved when it should have stood still.
        return TrajectoryVerdict(
            progress=float('nan'),
            straightness=0.0 if path_len > 1e-12 else 1.0,
            monotonicity=0.0,
            backtrack=0.0,
            max_stall=1.0 if path_len <= 1e-12 else 0.0,
            step_distances=[float(d) for d in step_d],
        )

    unit = axis / axis_len
    proj = steps @ unit                     # signed progress per step
    net = float(np.sum(proj))
    forward = proj > (1e-9 * axis_len)

    # Absolute placement, only when the axis came from the sources. Referenced
    # to ref_a rather than to path[0], so a render that does not actually reach
    # source A at alpha=0 reports that instead of defining itself as the origin.
    positions: List[float] = []
    if ref_a is not None and ref_b is not None:
        rel = p - np.asarray(ref_a, dtype=np.float64)
        positions = [float(v) for v in (rel @ unit) / axis_len]

    # Longest run of non-progressing steps
    stall, longest = 0, 0
    for ok in forward:
        stall = 0 if ok else stall + 1
        longest = max(longest, stall)

    return TrajectoryVerdict(
        progress=float(net / axis_len),
        straightness=float(disp_len / path_len) if path_len > 1e-12 else 1.0,
        monotonicity=float(np.mean(forward)),
        backtrack=float(-np.sum(proj[proj < 0]) / axis_len),
        max_stall=float(longest / len(proj)),
        step_distances=[float(d) for d in step_d],
        positions=positions,
    )


def mfcc_path(
    renders: Sequence[np.ndarray],
    sr: int,
    *,
    n_mfcc: int = 20,
    n_fft: int = 2048,
) -> np.ndarray:
    """
    One STEADY-STATE (CENTRE 50%) MFCC mean-vector per render → the
    (n_steps, n_mfcc) path for `trajectory_metrics`.

    SCOPE: each render is cropped by `_steady_segment` before analysis and the
    coefficients are then averaged over time, so the vector describes the middle
    half's average timbre. Two renders that differ ONLY outside that window are
    the same point on this path: the test fixture with 40% of a ten-second clip
    replaced by RMS-matched noise gives an MFCC distance of 0.0 from the clean
    original, while an all-noise control moves 205.95. Distances on this path
    measure timbral travel, not integrity — `segment_report` measures integrity.

    MFCC coefficient 0 is dropped: it is overall loudness, and including it
    would let a level change masquerade as timbral travel. That matters here
    because `energy_match` is already normalising level per render, so
    coefficient 0 carries no morph information at all.
    """
    import librosa

    rows = []
    for r in renders:
        seg = _steady_segment(r)
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        m = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft,
                                 hop_length=n_fft // 4)
        rows.append(np.mean(m[1:], axis=1))
    return np.asarray(rows, dtype=np.float64)


# ── Combined per-render summary ──────────────────────────────────────────────

@dataclass
class RenderMetrics:
    """Every scalar we measure for a single alpha step."""
    alpha: float
    n_competing: int
    dominant_hz: float
    dominance: float
    roughness: float
    hnr: float
    modes: int
    mode_freqs: List[float]
    peak: float
    rms: float

    def as_row(self) -> dict:
        return {
            'alpha': round(self.alpha, 4),
            'pitches': self.n_competing,
            'dominant_hz': round(self.dominant_hz, 2),
            'dominance': (round(self.dominance, 2)
                          if np.isfinite(self.dominance) else None),
            'roughness': round(self.roughness, 5),
            'hnr': round(self.hnr, 4),
            'modes': self.modes,
            'mode_freqs': [round(f, 1) for f in self.mode_freqs[:6]],
            'peak': round(self.peak, 4),
            'rms': round(self.rms, 5),
        }


def measure_render(x: np.ndarray, sr: int, alpha: float) -> RenderMetrics:
    """All per-render scalars in one pass, for one alpha step."""
    x = _as_mono_f64(x)
    v = pitch_candidates(x, sr)
    dom = v.candidates[0].freq_hz if v.candidates else 0.0
    m = spectral_modes(x, sr)
    return RenderMetrics(
        alpha=float(alpha),
        n_competing=v.n_competing,
        dominant_hz=float(dom),
        dominance=float(v.dominance),
        roughness=roughness(x, sr),
        hnr=harmonic_noise_ratio(x, sr, f0_hz=dom if dom > 0 else None),
        modes=m.count,
        mode_freqs=list(m.freqs_hz),
        peak=float(np.max(np.abs(x))) if len(x) else 0.0,
        rms=float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0,
    )
