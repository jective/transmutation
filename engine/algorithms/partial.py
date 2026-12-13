# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Sinusoidal Partial-Tracking Morph  (research prototype)

Unlike per-frame STFT magnitude crossfade (which produces a dyad — both pitches
audible), this algorithm:
  1. Peak-picks spectral partials per STFT frame (parabolic sub-bin refinement)
  2. Tracks partials over time into trajectories (nearest-frequency continuation)
  3. Matches A's trajectories to B's (frequency-order greedy pairing)
  4. Interpolates FREQUENCY (geometric/log) and AMPLITUDE (linear) per match
  5. Resynthesises via a phase-continuous sinusoidal oscillator bank

Extensions (hard-case stress tests):
  • SMS-style residual: subtract tracked sinusoids, morph residual envelopes, re-noise
  • Transient preservation: spectral-flux onset frames blend dry crossfade to keep attacks
  • Polyphony: cluster tracks into voices, match voices then harmonics within voice

Unmatched partials fade in/out with (1-alpha) / alpha respectively.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from numpy.fft import irfft, rfft
from scipy.signal import get_window

from .base import AlgConfig, MorphAlgorithm, energy_match, trim_pad

# ── Synthesis-rate constants ──────────────────────────────────────────────────
# Oscillator control rate, in samples. 256 @ 44.1 kHz = 5.8 ms, i.e. ~172 Hz —
# fast enough that a partial glide reads as continuous, cheap enough that a 2 s
# render is 345 control blocks rather than the 21 the FFT hop grid allows at the
# shipped BALANCED default. See the synthesis grid in synthesize_morphed_partials.
_CTRL_HOP = 256

# Ceiling on the noise-resynthesis frame. A frame carries ONE residual magnitude
# across its whole length, so the overlap-add smooths the amplitude envelope by
# roughly the frame duration and modulation faster than ~1/(2*frame) is lost.
# Synthesising at n_fft smears noise over 371 ms at N=16384.
#
# Lowered from 2048 to 1024. AM depth recovered at the modulation
# rate against the long-term spectral accuracy it costs:
#
#     res_n   dur     2 Hz   8 Hz   20 Hz   50 Hz   band-noise LSD   white LSD
#      2048   46ms   1.256  1.023   0.373   0.016       0.19            0.70
#      1024   23ms   1.267  1.101   0.562   0.005       0.18            0.76
#       512   12ms   1.389  1.228   0.669   0.022       1.11            0.77
#       256    6ms   4.652  4.209   2.225   0.098      14.54            0.82
#
# 1024 recovers half again as much 20 Hz modulation at NO spectral cost — the
# band-noise error actually improves. 512 buys more envelope and blurs a narrow
# noise band nearly six times worse, because the residual is re-binned onto the
# synthesis grid and 512 gives 86 Hz bins. 256 is broken.
#
# Overridable per render via `partial_residual_frame` when material wants the
# other side of that trade.
_RES_N_MAX = 1024

# Ceiling on the ANALYSIS window used for partial tracking.
#
# A frequency-modulated partial is not stationary inside a long window: it smears
# across bins, stops being a local maximum, and the tracker loses it. Measured on
# a 440 Hz tone with 50 cents of vibrato at 5.2 Hz (period 192 ms), reporting
# median track length as a fraction of the frame count:
#
#     window            % of vib. period    tracks unbroken
#     1024  (23.2 ms)         12%                1.00
#     2048  (46.4 ms)         24%                1.00
#     4096  (92.9 ms)         48%                0.64   fragments
#     8192  (185.8 ms)        97%                0.74   + 15 spurious tracks
#
# The user's `fft_size` is a quality/latency control for the STFT family and has
# no business setting a partial tracker's time resolution — the same category of
# error as when synthesis inherited the FFT hop. Capped here instead, and
# overridable via `partial_track_fft`.
#
# THE TRADEOFF IS REAL, not a free win: a shorter window has coarser frequency
# resolution, so closely-spaced partials separate less well. At 2048 the bin
# width is 21.5 Hz, so partials closer than ~43 Hz merge. That is fine for the
# `chord` fixture (220 vs 277 Hz) and a genuine cost for dense polyphony, which
# is what `partial_track_fft` exists to let you raise.
_TRACK_N_MAX = 2048

# Taper, in ANALYSIS FRAMES, applied at each end of a track's measured lifetime.
# See _interp_track_at_frame for what this fixes and why the unit is
# frames: a track's observation grid IS the analysis grid, so one frame is the
# finest ramp that carries any information. At the default (2048/x4) it is
# 11.6 ms — long enough not to click, short enough not to invent sustain.
_LIFETIME_FADE_FRAMES = 1.0


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class PartialPoint:
    """
    One observation of a partial at a single analysis frame.

    `live` is a synthesis-time lifetime gain, not an observation: 1.0 inside the
    track's measured lifetime, tapering to 0 outside it. Analysis
    always produces 1.0. It is carried on the point rather than computed
    separately so the amplitude taper and the frequency weighting that consumes it
    come from ONE calculation and cannot drift apart.
    """
    frame: int
    freq_hz: float
    amp: float
    phase: float
    live: float = 1.0


@dataclass
class F0Voice:
    """Fundamental estimate aggregated over time for one concurrent voice."""
    f0_hz: float
    confidence: float  # 0–1 harmonic-support score


@dataclass
class PartialTrack:
    """A partial trajectory over time."""
    track_id: int
    source: str  # 'a' or 'b'
    points: List[PartialPoint] = field(default_factory=list)
    _cache: object = field(default=None, init=False, repr=False, compare=False)
    voice_f0: float = 0.0  # assigned fundamental (multi-F0 guided)

    @property
    def mean_freq(self) -> float:
        if not self.points:
            return 0.0
        return float(np.mean([p.freq_hz for p in self.points]))

    @property
    def median_freq(self) -> float:
        if not self.points:
            return 0.0
        return float(np.median([p.freq_hz for p in self.points]))

    def arrays(self):
        """
        Cached (frames, freqs, amps, phases) as float64 arrays.

        `_interp_track_at_frame` rebuilt
        `np.array([p.frame for p in track.points])` on EVERY call — once per
        oscillator per control block. That was tolerable at 21 blocks per render
        and is not at 345, which is what decoupling the control rate from the FFT
        hop makes it. Invalidated on point count, the only thing that
        changes while tracks are being built.
        """
        n = len(self.points)
        if self._cache is None or self._cache[0].size != n:
            self._cache = (
                np.fromiter((p.frame for p in self.points), dtype=np.float64, count=n),
                np.fromiter((p.freq_hz for p in self.points), dtype=np.float64, count=n),
                np.fromiter((p.amp for p in self.points), dtype=np.float64, count=n),
                np.fromiter((p.phase for p in self.points), dtype=np.float64, count=n),
            )
        return self._cache


@dataclass
class _OscSlot:
    """
    Phase-continuous oscillator slot for resynthesis.

    `prev_f` / `prev_amp` carry the previous control block's targets so frequency
    and amplitude can be RAMPED across the block rather than stepped at its edge.
    Without them every block boundary is a discontinuity in
    amplitude — an audible zipper at the control rate — and frequency moves in
    stairs rather than gliding, which is the one thing a sinusoidal model exists
    to do.
    """
    kind: str  # 'matched', 'a_only', 'b_only'
    ta: Optional[PartialTrack] = None
    tb: Optional[PartialTrack] = None
    tr: Optional[PartialTrack] = None
    phase: float = 0.0
    primed: bool = False
    prev_f: float = 0.0
    prev_amp: float = 0.0


# ── Analysis helpers ──────────────────────────────────────────────────────────

def bin_to_hz(bin_f: float, sr: int, n_fft: int) -> float:
    return bin_f * sr / n_fft


def hz_to_bin(freq_hz: float, sr: int, n_fft: int) -> float:
    return freq_hz * n_fft / sr


def parabolic_peak(mag: np.ndarray, k: int) -> Tuple[float, float]:
    """
    Sub-bin peak location via parabolic interpolation around local maximum bin k.
    Returns (refined_bin, refined_amplitude).
    """
    if k <= 0 or k >= len(mag) - 1:
        return float(k), float(mag[k])
    alpha, beta, gamma = mag[k - 1], mag[k], mag[k + 1]
    denom = alpha - 2.0 * beta + gamma
    if abs(denom) < 1e-20:
        return float(k), float(beta)
    delta = 0.5 * (alpha - gamma) / denom
    delta = float(np.clip(delta, -0.5, 0.5))
    amp = beta - 0.25 * (alpha - gamma) * delta
    return k + delta, max(amp, 0.0)


def pick_frame_partials(
    mag: np.ndarray,
    phase: np.ndarray,
    sr: int,
    n_fft: int,
    *,
    max_partials: int = 64,
    rel_threshold_db: float = -50.0,
) -> List[PartialPoint]:
    """Peak-pick partials in one STFT magnitude frame."""
    nbins = len(mag)
    if nbins < 3:
        return []

    local_max = np.zeros(nbins, dtype=bool)
    local_max[1:-1] = (mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:])

    peak_max = float(np.max(mag))
    if peak_max < 1e-14:
        return []
    threshold = peak_max * (10.0 ** (rel_threshold_db / 20.0))
    local_max &= mag > threshold

    bins = np.where(local_max)[0]
    if len(bins) == 0:
        return []

    if len(bins) > max_partials:
        bins = bins[np.argsort(mag[bins])[::-1][:max_partials]]

    partials: List[PartialPoint] = []
    for k in bins:
        bin_f, amp = parabolic_peak(mag, int(k))
        freq = bin_to_hz(bin_f, sr, n_fft)
        # Phase at sub-bin via linear interpolation of wrapped phase
        k0 = int(np.clip(np.floor(bin_f), 0, nbins - 1))
        k1 = min(k0 + 1, nbins - 1)
        frac = bin_f - k0
        ph0, ph1 = phase[k0], phase[k1]
        dph = ph1 - ph0
        dph -= 2.0 * np.pi * np.round(dph / (2.0 * np.pi))
        ph = ph0 + frac * dph
        partials.append(PartialPoint(frame=-1, freq_hz=freq, amp=amp, phase=ph))

    return partials


def track_partials_over_time(
    frames: List[Tuple[np.ndarray, np.ndarray]],
    sr: int,
    n_fft: int,
    source: str,
    *,
    max_partials: int = 64,
    rel_threshold_db: float = -50.0,
    max_jump_hz: float = 80.0,
    max_miss_frames: int = 2,
) -> List[PartialTrack]:
    """
    Link per-frame peaks into trajectories via nearest-frequency continuation.
    Handles birth (new peaks) and death (missed frames with short grace).

    ---------------------------------------------------------------------------
    MEASURED AND REJECTED: the continuation rule is not what limits track
    lifetime. Left here so nobody spends the day I spent.

    `max_jump_hz` is an absolute tolerance.
    80 Hz is 600 cents at 200 Hz and 28 cents at 5 kHz, so the gate is
    promiscuous low and punishing high. That reads like an obvious bug, and the
    measured deaths agreed with the story — they cluster at 3.5-4 kHz with the
    nearest free peak 200-280 cents away, far outside a 34-cent gate.

    So I prototyped the fixes and measured median track length / frame count over
    the eight real sources. Mean across sources:

        shipped (80 Hz absolute)                     0.448
        relative gate, 120 / 200 / 300 cents         0.427 / 0.443 / 0.454
        + linear frequency extrapolation             0.400
        + amplitude-continuity cost term             0.444
        + both, with miss-grace raised to 6 frames   0.452
        + post-hoc stitching of death to birth       0.460

    Nothing. Best case +0.012, and slope prediction actively HURTS. The reason is
    that on chaotic material the peak genuinely is not there in the next frame —
    a local maximum in a noise spectrum exists for a few frames and then stops
    being a local maximum. There is no partner to link to, so no gate finds one.

    Two further traps this exposed, both worth keeping in mind:
      * A wide gate INFLATES the stability number by letting one track hop across
        unrelated noise peaks forever. Median track length is gameable, so it is a
        diagnostic, never an acceptance target.
      * Widening the gate stops tracks dying, actives accumulate, and the
        candidate loop goes quadratic. The prototype took ten minutes.

    What actually mattered was enforcing track lifetimes —
    stopping dead ones from sounding. See _interp_track_at_frame.
    ---------------------------------------------------------------------------
    """
    active: List[PartialTrack] = []
    finished: List[PartialTrack] = []
    next_id = 0
    miss_counts: dict = {}

    for fi, (mag, phase) in enumerate(frames):
        peaks = pick_frame_partials(
            mag, phase, sr, n_fft,
            max_partials=max_partials,
            rel_threshold_db=rel_threshold_db,
        )
        for p in peaks:
            p.frame = fi

        used_peak = set()
        used_track = set()

        # Greedy nearest-frequency matching (tracks sorted by last frequency)
        candidates = []
        for ti, tr in enumerate(active):
            if not tr.points:
                continue
            last = tr.points[-1]
            for pi, pk in enumerate(peaks):
                jump = abs(pk.freq_hz - last.freq_hz)
                if jump <= max_jump_hz:
                    candidates.append((jump, ti, pi))
        candidates.sort(key=lambda x: x[0])

        for jump, ti, pi in candidates:
            if ti in used_track or pi in used_peak:
                continue
            active[ti].points.append(peaks[pi])
            used_track.add(ti)
            used_peak.add(pi)
            miss_counts[ti] = 0

        # Unmatched peaks → birth
        for pi, pk in enumerate(peaks):
            if pi in used_peak:
                continue
            tr = PartialTrack(track_id=next_id, source=source)
            next_id += 1
            tr.points.append(pk)
            active.append(tr)
            miss_counts[len(active) - 1] = 0

        # Unmatched tracks → miss / death
        still_active: List[PartialTrack] = []
        new_miss = {}
        for ti, tr in enumerate(active):
            if ti in used_track:
                still_active.append(tr)
                new_miss[len(still_active) - 1] = miss_counts.get(ti, 0)
                continue
            miss = miss_counts.get(ti, 0) + 1
            if miss <= max_miss_frames:
                still_active.append(tr)
                new_miss[len(still_active) - 1] = miss
            else:
                finished.append(tr)
        active = still_active
        miss_counts = new_miss

    finished.extend(active)
    return finished


def _track_strength(track: PartialTrack) -> float:
    """Total spectral energy proxy for ranking tracks."""
    return float(sum(p.amp ** 2 for p in track.points))


def correspond_tracks(
    tracks_a: List[PartialTrack],
    tracks_b: List[PartialTrack],
    policy: str = 'nearest_log',
    **kw,
):
    """
    The pairing itself, as a serialisable Correspondence — see
    `engine/fusion/correspondence.py` for the policies and the importance of overlap.

    Exposed separately from `match_tracks` so diagnostics can read the map, its
    costs and its temporal overlaps without rendering, and so a recorded pairing
    can eventually be edited and replayed.
    """
    from engine.fusion.correspondence import correspond, describe_tracks
    return correspond(describe_tracks(tracks_a), describe_tracks(tracks_b),
                      policy, **kw)


def match_tracks(
    tracks_a: List[PartialTrack],
    tracks_b: List[PartialTrack],
    *,
    max_rel_dist: float = 2.0,
    policy: str = 'consensus',
    **kw,
) -> Tuple[List[Tuple[PartialTrack, PartialTrack]], List[PartialTrack], List[PartialTrack]]:
    """
    Pair A/B trajectories so partials GLIDE instead of crossfading, and return
    (matched_pairs, unmatched_a, unmatched_b).

    This docstring used to claim equal-rank pairing ("sort by median
    frequency and match equal-rank partials (1st<->1st, 2nd<->2nd)") while the code
    did greedy nearest-in-log-frequency with a two-octave tolerance. Those are
    different algorithms with different failure modes, and the divergence had
    survived long enough that the comment was being cited as the design. Both are
    now named policies in engine/fusion/correspondence.py, selectable and
    measurable, rather than one wearing the other's description.

    `policy` defaults to 'consensus' — order-preserving assignment against the
    single transposition that best explains both partial sets. It reproduces
    'nearest_log' (the historical path) EXACTLY on every synthetic fixture with
    known ground truth, and on real material it produces a strictly more coherent
    alignment: interval spread tightens on all four of the owner's test pairs, and
    stationary partials — a source partial sitting still through the whole morph,
    which is the "you hear both" tell in its purest form — drop from 9 to 0 on
    water/bellbirds and 2 to 1 on the close string pair.
    """
    corr = correspond_tracks(tracks_a, tracks_b, policy,
                             max_rel_dist=max_rel_dist, **kw)
    # corr.pairs are indices into THESE lists — see the index-space note in
    # correspondence._finish.
    matched = [(tracks_a[ia], tracks_b[ib]) for ia, ib in corr.pairs]
    matched_a_ids = {m[0].track_id for m in matched}
    matched_b_ids = {m[1].track_id for m in matched}
    unmatched_a = [t for t in tracks_a if t.track_id not in matched_a_ids]
    unmatched_b = [t for t in tracks_b if t.track_id not in matched_b_ids]
    return matched, unmatched_a, unmatched_b


def _nearest_harmonic_number(freq: float, f0: float, *, tol_cents: float = 35.0) -> Optional[int]:
    """Return harmonic index k if freq ≈ k*f0, else None."""
    if f0 < 1e-3 or freq < 1e-3:
        return None
    k = int(round(freq / f0))
    if k < 1:
        return None
    cents = 1200.0 * abs(np.log2(freq / (k * f0)))
    return k if cents <= tol_cents else None


# ── Multi-F0 estimation (harmonic peak clustering) ───────────────────────────

def _harmonic_comb_score(
    mag: np.ndarray,
    f0: float,
    sr: int,
    n_fft: int,
    *,
    n_harm: int = 10,
    tol_cents: float = 35.0,
) -> float:
    """Score how well magnitude spectrum energy aligns with f0 harmonic series."""
    if f0 < 1e-3:
        return 0.0
    score = 0.0
    for k in range(1, n_harm + 1):
        f_k = k * f0
        if f_k >= sr * 0.48:
            break
        bin_f = hz_to_bin(f_k, sr, n_fft)
        k0 = int(round(bin_f))
        if k0 < 1 or k0 >= len(mag) - 1:
            continue
        lo = max(1, k0 - 2)
        hi = min(len(mag) - 2, k0 + 2)
        peak_val = float(np.max(mag[lo:hi + 1]))
        hn = _nearest_harmonic_number(f_k, f0, tol_cents=tol_cents)
        if hn is None:
            continue
        score += peak_val / float(hn)
    return score


# The YIN lane is DELETED, not corrected. Its lag bounds
# carried a spurious sr/n_fft (the time-domain ACF convention applied to a
# spectral-bin ACF, where f0 = lag·sr/n_fft), so at every a_fft the shipped
# code could reach (≤ _TRACK_N_MAX = 2048) the scanned band could not intersect
# the 80–2000 Hz acceptance filter: measured 0 candidates on 344/344 frames of
# real material, and lag_min > lag_max outright at n_fft 1024. The lane never
# ran in production.
#
# Correcting the bounds was implemented and MEASURED before choosing deletion:
#   · summarised voices on real material were identical either way — the
#     peak + subharmonic pool below already finds everything;
#   · on its signature case, a missing-fundamental stack (harmonics 5–12 of
#     150 Hz), the corrected lane returned 732 Hz junk, not 150 — one ACF lag
#     is sr/n_fft ≈ 21.5 Hz ABSOLUTE at a_fft 2048, a 27% error floor at
#     80 Hz, so the low f0s the case needs sit below its resolution;
#   · on synthetic two-voice material it ADDED a junk voice (409 Hz for
#     147+220).
# Meanwhile the broken form was a live hazard: TRACK FFT is user-exposed, and
# past n_fft ≈ sr^1.5/fmax ≈ 4630 the inverted bounds start emitting ACF lag
# MULTIPLES (3·f0, 4·f0 …) as candidates. Deletion removes the hazard and
# loses nothing that was measured to exist.


def _frame_spectral_peaks(
    mag: np.ndarray,
    sr: int,
    n_fft: int,
    *,
    rel_threshold_db: float = -45.0,
    max_peaks: int = 16,
) -> List[Tuple[float, float]]:
    """Return (freq_hz, amplitude) peaks for one STFT magnitude frame."""
    nbins = len(mag)
    if nbins < 3:
        return []
    peak_max = float(np.max(mag))
    if peak_max < 1e-14:
        return []
    threshold = peak_max * (10.0 ** (rel_threshold_db / 20.0))
    out: List[Tuple[float, float]] = []
    for k in range(1, nbins - 1):
        if mag[k] <= threshold:
            continue
        if mag[k] > mag[k - 1] and mag[k] >= mag[k + 1]:
            bin_f, amp = parabolic_peak(mag, k)
            out.append((bin_to_hz(bin_f, sr, n_fft), amp))
    out.sort(key=lambda x: x[1], reverse=True)
    return out[:max_peaks]


def estimate_frame_multi_f0(
    mag: np.ndarray,
    sr: int,
    n_fft: int,
    *,
    max_voices: int = 4,
    fmin: float = 80.0,
    fmax: float = 2000.0,
    rel_threshold_db: float = -45.0,
    tol_cents: float = 35.0,
    octave_dup_ratio: float = 0.45,
) -> List[Tuple[float, float]]:
    """
    Per-frame multi-F0 via spectral-peak harmonic clustering: every strong peak
    is a candidate, plus its /2, /3, /4 subharmonics comb-scored against the
    frame. Returns list of (f0_hz, confidence) sorted by f0 ascending.
    """
    peaks = _frame_spectral_peaks(mag, sr, n_fft, rel_threshold_db=rel_threshold_db)
    peak_freqs = [f for f, _ in peaks]
    amp_by_f: dict = {f: a for f, a in peaks}

    def _is_peak_freq(f0: float) -> bool:
        return any(1200.0 * abs(np.log2(f0 / pf)) < 40.0 for pf in peak_freqs)

    def _spurious_subharmonic_parent(f0: float) -> bool:
        """Reject f0 = peak/k when f0 is not itself a spectral peak."""
        if _is_peak_freq(f0):
            return False
        for pf in peak_freqs:
            hn = _nearest_harmonic_number(pf, f0, tol_cents=tol_cents)
            if hn is not None and hn >= 2:
                return True
        return False

    # Candidate pool: strong peaks, boosted over their inferred subharmonics
    pool: dict = {}
    for freq, amp in peaks:
        pool[freq] = max(pool.get(freq, 0.0), amp * 1.35)
        for div in (2, 3, 4):
            f0 = freq / div
            if fmin <= f0 <= fmax and not _spurious_subharmonic_parent(f0):
                sc = _harmonic_comb_score(mag, f0, sr, n_fft, tol_cents=tol_cents)
                pool[f0] = max(pool.get(f0, 0.0), sc * 0.65)

    if not pool:
        return []

    peak_max = max(pool.values()) + 1e-20
    ranked = sorted(pool.items(), key=lambda x: x[1], reverse=True)

    selected: List[Tuple[float, float]] = []

    for f0, raw_score in ranked:
        if len(selected) >= max_voices:
            break
        if _spurious_subharmonic_parent(f0):
            continue
        conf = float(np.clip(raw_score / peak_max, 0.0, 1.0))
        if conf < 0.08:
            continue

        skip = False
        for sel_f0, _ in selected:
            hn = _nearest_harmonic_number(f0, sel_f0, tol_cents=tol_cents)
            if hn is None or hn < 2:
                continue
            parent_amp = amp_by_f.get(sel_f0, 0.0)
            self_amp = amp_by_f.get(f0, 0.0)
            if hn == 2 and self_amp >= octave_dup_ratio * max(parent_amp, 1e-20):
                continue
            skip = True
            break
        if skip:
            continue

        if any(1200.0 * abs(np.log2(f0 / s[0])) < 40.0 for s in selected):
            continue

        selected.append((f0, conf))

    # Ensure strong bare peaks become voices (pure sine chords)
    for freq, amp in sorted(peaks, key=lambda x: x[0]):
        if len(selected) >= max_voices:
            break
        if any(1200.0 * abs(np.log2(freq / s[0])) < 40.0 for s in selected):
            continue
        skip = False
        for sel_f0, _ in selected:
            hn = _nearest_harmonic_number(freq, sel_f0, tol_cents=tol_cents)
            if hn is None:
                continue
            if hn == 2 and amp >= octave_dup_ratio * max(amp_by_f.get(sel_f0, 0.0), 1e-20):
                continue
            skip = True
            break
        if not skip:
            selected.append((freq, float(np.clip(amp / peak_max, 0.0, 1.0))))

    selected.sort(key=lambda x: x[0])
    return selected[:max_voices]


def estimate_multi_f0_over_time(
    frames: List[Tuple[np.ndarray, np.ndarray]],
    sr: int,
    n_fft: int,
    *,
    max_voices: int = 4,
    rel_threshold_db: float = -45.0,
) -> List[List[Tuple[float, float]]]:
    """Multi-F0 estimates for every STFT frame."""
    return [
        estimate_frame_multi_f0(
            mag, sr, n_fft,
            max_voices=max_voices,
            rel_threshold_db=rel_threshold_db,
        )
        for mag, _ in frames
    ]


def prune_f0_voices(
    voices: List[F0Voice],
    *,
    max_voices: int = 4,
    tol_cents: float = 50.0,
    octave_dup_ratio: float = 0.45,
) -> List[F0Voice]:
    """
    Drop spurious subharmonic F0 estimates (110 Hz for a 220 Hz tone) while
    keeping concurrent octave doublings (220 + 440 in a chord).
    """
    if not voices:
        return voices

    ranked = sorted(voices, key=lambda v: v.confidence, reverse=True)
    kept: List[F0Voice] = []

    for v in ranked:
        drop = False
        for k in kept:
            hn = _nearest_harmonic_number(v.f0_hz, k.f0_hz, tol_cents=tol_cents)
            if hn is not None and hn >= 2:
                if hn == 2 and v.confidence >= octave_dup_ratio * k.confidence:
                    continue  # concurrent octave line — keep both
                drop = True
                break
            hn_parent = _nearest_harmonic_number(k.f0_hz, v.f0_hz, tol_cents=tol_cents)
            if hn_parent is not None and hn_parent >= 2:
                drop = True
                break
        if not drop:
            kept.append(v)

    kept.sort(key=lambda v: v.f0_hz)
    return kept[:max_voices]


def summarize_f0_voices(
    frame_f0s: List[List[Tuple[float, float]]],
    *,
    max_voices: int = 4,
    link_tol_cents: float = 50.0,
) -> List[F0Voice]:
    """
    Link per-frame F0 estimates into stable voice tracks; return sorted voices.
    """
    if not frame_f0s:
        return []

    # Greedy temporal linking of (frame, f0, conf) observations
    tracks: List[List[Tuple[int, float, float]]] = []

    for fi, frame_est in enumerate(frame_f0s):
        used_tr = set()
        for f0, conf in frame_est:
            best_ti = -1
            best_cents = np.inf
            for ti, tr in enumerate(tracks):
                if ti in used_tr or not tr:
                    continue
                last_f0 = tr[-1][1]
                cents = 1200.0 * abs(np.log2(f0 / max(last_f0, 1e-3)))
                if cents < best_cents:
                    best_cents = cents
                    best_ti = ti
            if best_ti >= 0 and best_cents <= link_tol_cents:
                tracks[best_ti].append((fi, f0, conf))
                used_tr.add(best_ti)
            else:
                tracks.append([(fi, f0, conf)])

    voices: List[F0Voice] = []
    for tr in tracks:
        if len(tr) < max(2, len(frame_f0s) // 8):
            continue
        f0s = np.array([t[1] for t in tr], dtype=np.float64)
        confs = np.array([t[2] for t in tr], dtype=np.float64)
        voices.append(F0Voice(
            f0_hz=float(np.median(f0s)),
            confidence=float(np.mean(confs)),
        ))

    if not voices:
        # Fallback: median of all frame estimates clustered by frequency
        all_est = [(f, c) for frame in frame_f0s for f, c in frame]
        all_est.sort(key=lambda x: x[1], reverse=True)
        for f0, conf in all_est:
            if any(1200.0 * abs(np.log2(f0 / v.f0_hz)) < link_tol_cents for v in voices):
                continue
            voices.append(F0Voice(f0_hz=f0, confidence=conf))
            if len(voices) >= max_voices:
                break

    voices.sort(key=lambda v: v.f0_hz)
    return prune_f0_voices(voices, max_voices=max_voices)


def _assign_track_f0(
    track: PartialTrack,
    f0_voices: List[F0Voice],
    *,
    tol_cents: float = 35.0,
) -> float:
    """Return best-matching fundamental for a partial track."""
    freq = track.median_freq
    if not f0_voices:
        return freq
    best_f0 = freq
    best_score = np.inf
    for voice in f0_voices:
        hn = _nearest_harmonic_number(freq, voice.f0_hz, tol_cents=tol_cents)
        if hn is None:
            continue
        cents = 1200.0 * abs(np.log2(freq / (hn * voice.f0_hz)))
        # Prefer lower harmonic number (true fundamental) over subharmonic parents
        score = cents + 8.0 * (hn - 1)
        if score < best_score:
            best_score = score
            best_f0 = voice.f0_hz
    return best_f0


def assign_tracks_to_f0_voices(
    tracks: List[PartialTrack],
    f0_voices: List[F0Voice],
    *,
    tol_cents: float = 35.0,
) -> None:
    """Tag each track with its assigned voice fundamental (in-place)."""
    for tr in tracks:
        tr.voice_f0 = _assign_track_f0(tr, f0_voices, tol_cents=tol_cents)


def group_tracks_into_voices(
    tracks: List[PartialTrack],
    *,
    max_voices: int = 4,
    tol_cents: float = 35.0,
    f0_voices: Optional[List[F0Voice]] = None,
) -> List[List[PartialTrack]]:
    """
    Cluster partial trajectories into concurrent voices (fundamental + harmonics).

    When f0_voices is supplied (multi-F0 front end), groups by assigned fundamental
    instead of inferring voices from the strongest partial trajectory.
    """
    if not tracks:
        return []

    if f0_voices:
        buckets: dict = {v.f0_hz: [] for v in f0_voices}
        for tr in tracks:
            best_key = min(
                buckets.keys(),
                key=lambda f0, mf=tr.median_freq: abs(
                    np.log2(max(mf, 1e-3) / max(f0, 1e-3)),
                ),
            )
            tr.voice_f0 = best_key
            buckets[best_key].append(tr)
        voices = [
            sorted(bucket, key=lambda t: t.median_freq)
            for bucket in buckets.values() if bucket
        ]
        voices.sort(key=lambda v: v[0].voice_f0)
        return voices[:max_voices]

    remaining = sorted(tracks, key=_track_strength, reverse=True)
    voices: List[List[PartialTrack]] = []

    while remaining and len(voices) < max_voices:
        seed = remaining.pop(0)
        f0 = seed.median_freq
        if f0 < 50.0:
            continue
        voice = [seed]
        still = []
        for tr in remaining:
            if _nearest_harmonic_number(tr.median_freq, f0, tol_cents=tol_cents) is not None:
                voice.append(tr)
            else:
                still.append(tr)
        remaining = still
        voices.append(sorted(voice, key=lambda t: t.median_freq))

    for tr in remaining[: max(0, max_voices - len(voices))]:
        voices.append([tr])

    voices.sort(key=lambda v: v[0].median_freq)
    return voices


def match_tracks_polyphonic(
    tracks_a: List[PartialTrack],
    tracks_b: List[PartialTrack],
    *,
    max_voices: int = 4,
    max_rel_dist: float = 2.0,
    tol_cents: float = 35.0,
    f0_voices_a: Optional[List[F0Voice]] = None,
    f0_voices_b: Optional[List[F0Voice]] = None,
) -> Tuple[List[Tuple[PartialTrack, PartialTrack]], List[PartialTrack], List[PartialTrack]]:
    """
    Match A/B voices by sorted fundamental, then pair harmonics within each voice.
    Multi-F0 voices (when provided) seed grouping — avoids 2f-mistaken-for-f traps.
    """
    voices_a = group_tracks_into_voices(
        tracks_a, max_voices=max_voices, tol_cents=tol_cents, f0_voices=f0_voices_a,
    )
    voices_b = group_tracks_into_voices(
        tracks_b, max_voices=max_voices, tol_cents=tol_cents, f0_voices=f0_voices_b,
    )

    def voice_fundamental(va: List[PartialTrack]) -> float:
        if not va:
            return 0.0
        if va[0].voice_f0 > 1e-3:
            return va[0].voice_f0
        return va[0].median_freq

    matched: List[Tuple[PartialTrack, PartialTrack]] = []
    used_b = set()

    for va in voices_a:
        if not va:
            continue
        f0a = voice_fundamental(va)
        best_j = -1
        best_cost = np.inf
        for j, vb in enumerate(voices_b):
            if j in used_b or not vb:
                continue
            f0b = voice_fundamental(vb)
            rel = abs(np.log2(max(f0b, 1e-3) / max(f0a, 1e-3)))
            if rel < best_cost:
                best_cost = rel
                best_j = j
        if best_j < 0 or best_cost > max_rel_dist:
            continue
        used_b.add(best_j)
        vb = voices_b[best_j]
        f0b = voice_fundamental(vb)

        b_by_h: dict = {}
        for tb in vb:
            hn = _nearest_harmonic_number(tb.median_freq, f0b, tol_cents=tol_cents)
            if hn is not None and hn not in b_by_h:
                b_by_h[hn] = tb

        for ta in va:
            hn = _nearest_harmonic_number(ta.median_freq, f0a, tol_cents=tol_cents)
            if hn is None:
                continue
            tb = b_by_h.get(hn)
            if tb is not None:
                matched.append((ta, tb))

    matched_a_ids = {m[0].track_id for m in matched}
    matched_b_ids = {m[1].track_id for m in matched}
    unmatched_a = [t for t in tracks_a if t.track_id not in matched_a_ids]
    unmatched_b = [t for t in tracks_b if t.track_id not in matched_b_ids]
    return matched, unmatched_a, unmatched_b


_KERNEL_OVERSAMPLE = 32
_KERNEL_HALF_WIDTH = 6.0          # bins either side of a peak
_WIN_KERNEL_CACHE: dict = {}


def _window_kernel(win: np.ndarray) -> np.ndarray:
    """
    |DTFT| of the analysis window, normalised to 1.0 at the peak, sampled every
    1/_KERNEL_OVERSAMPLE of a bin out to _KERNEL_HALF_WIDTH bins.

    This IS the shape a single sinusoid puts into the magnitude spectrum, so it
    is what has to be subtracted to get a residual. Computed from the window
    array the analysis actually used rather than from a closed form for Hann, so
    changing the window cannot silently invalidate the model.
    """
    win = np.asarray(win, dtype=np.float64)
    key = (len(win), round(float(np.sum(win)), 6), round(float(win[1]), 9))
    kern = _WIN_KERNEL_CACHE.get(key)
    if kern is None:
        m = int(len(win) * _KERNEL_OVERSAMPLE)
        w = np.abs(np.fft.rfft(win, n=m))
        peak = float(w[0]) if w[0] > 0 else 1.0
        n_take = int(_KERNEL_HALF_WIDTH * _KERNEL_OVERSAMPLE) + 1
        kern = (w[:n_take] / peak).astype(np.float64)
        _WIN_KERNEL_CACHE[key] = kern
    return kern


def _sinusoidal_frame_model(
    mag: np.ndarray,
    peaks: List[PartialPoint],
    sr: int,
    n_fft: int,
    *,
    spread_bins: int = 2,
    win: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Per-frame sinusoidal magnitude model — what gets subtracted to form the
    residual.

    ---------------------------------------------------------------------------
    THE MODEL WAS A RECTANGLE, AND IT ATE THE RESIDUAL.

    This painted a FLAT blob `spread_bins` wide at the peak's full amplitude:
    five bins, all at A, regardless of the window. A real Hann-windowed sinusoid
    occupies about three bins and TAPERS — roughly -6 dB one bin out and into the
    null by two. So the rectangle claimed several times the partial's actual
    energy, and because the result is clipped with `np.minimum(model, mag)` it
    took everything in those bins: the partial, the noise floor underneath it,
    and the noise beside it.

    Measured over 10 s windows: the model touches 1-4% of the bins and removed
    82-93% of the spectral energy. What the residual was left with —

        source        tracks   bins touched   residual keeps   at spread=0
        clarinet          9         4%             7.5%           70.9%
        stringplat       10         2%            11.7%           57.1%
        twang            16         3%             9.2%           56.3%
        waterphone       26         2%             6.8%           59.4%
        tabla            33         2%             7.4%           60.9%
        bellbirds        64         2%            18.4%           66.7%
        water            64         2%            59.3%           87.3%
        seven            29         1%            12.2%           59.5%

    Everything the model claimed was re-emitted by the oscillator bank as a
    STEADY SINE. So the texture that makes a sound recognisable was deleted from
    the residual and replaced with 9 to 64 pure tones, which `energy_match` then
    scaled up to full source level. The owner's description on listening —
    "barely recognisable", "sinewaves singing through them constantly" — is
    exactly that, and no metric in the suite caught it because every one of them
    was time-averaged. See `metrics.temporal_fidelity`.

    FIX: subtract the window's own transform, scaled to each peak. For a partial
    of amplitude A at fractional bin p, its contribution at bin k is
    A * |W(k - p)|, which is what `_window_kernel` provides. That leaves the
    noise between and beneath partials in the residual, where it belongs and
    where the transport lane can morph it.

    `win=None` keeps the old rectangle, for A/B only.
    ---------------------------------------------------------------------------
    """
    model = np.zeros_like(mag)
    n = len(mag)

    if win is None:
        for pk in peaks:
            bin_f = hz_to_bin(pk.freq_hz, sr, n_fft)
            k0 = int(np.clip(np.floor(bin_f), 0, n - 1))
            for dk in range(-spread_bins, spread_bins + 1):
                k = k0 + dk
                if 0 <= k < n:
                    model[k] = max(model[k], pk.amp)
        return model

    kern = _window_kernel(win)
    k_max = len(kern) - 1
    for pk in peaks:
        if pk.amp <= 0.0:
            continue
        bin_f = hz_to_bin(pk.freq_hz, sr, n_fft)
        lo = max(0, int(np.floor(bin_f - _KERNEL_HALF_WIDTH)))
        hi = min(n - 1, int(np.ceil(bin_f + _KERNEL_HALF_WIDTH)))
        if hi < lo:
            continue
        ks = np.arange(lo, hi + 1, dtype=np.float64)
        idx = np.abs(ks - bin_f) * _KERNEL_OVERSAMPLE
        lobe = pk.amp * np.interp(idx, np.arange(k_max + 1, dtype=np.float64),
                                  kern, left=kern[0], right=0.0)
        # `maximum`, not `+`: overlapping partials sum as COMPLEX spectra, so
        # adding magnitudes over-counts and would re-open the over-subtraction
        # this defect is about. Taking the max under-subtracts where partials
        # collide, which errs toward keeping energy in the residual.
        sl = slice(lo, hi + 1)
        model[sl] = np.maximum(model[sl], lobe)
    return model


def _bank_frame_spectrum(
    freqs: np.ndarray,
    amps: np.ndarray,
    sr: int,
    n_fft: int,
    *,
    win: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    """
    Magnitude spectrum the oscillator bank is ABOUT to produce this block
    — the model side of the envelope correction.

    Same window kernel as `_sinusoidal_frame_model`, so this lives in the same
    |STFT| units as the analysis frames the target envelope is derived from, and
    the ratio of the two is dimensionless. That consistency is the whole reason
    this is here rather than in `engine/fusion/envelope.py`: the kernel is the
    thing that has to match, and it lives in this module.

    Two deliberate differences from the subtraction model:

      * energy SUMS where lobes overlap (`np.add.at` on power) rather than taking
        the maximum. `_sinusoidal_frame_model` takes the max because
        over-subtracting is the failure mode there — it must not claim more than
        a partial owns. Here the quantity wanted is "how much is in this region",
        for which the incoherent sum is the right estimator.
      * vectorised over peaks rather than looped, because this runs once per
        CONTROL block (1875 of them in a 10 s render) rather than once per
        analysis frame.

    Precision beyond envelope resolution is wasted anyway: the result is
    immediately liftered at 800 Hz, which smooths over tens of bins.
    """
    out = np.zeros(int(n_bins), dtype=np.float64)
    freqs = np.asarray(freqs, dtype=np.float64)
    amps = np.asarray(amps, dtype=np.float64)
    if freqs.size == 0:
        return out

    kern = _window_kernel(win)
    k_max = len(kern) - 1
    # Matches hz_to_bin(); vectorised rather than called per peak.
    bin_f = freqs * (float(n_fft) / float(sr))
    half = int(_KERNEL_HALF_WIDTH)
    d = np.arange(-half, half + 1, dtype=np.float64)
    centre = np.round(bin_f)
    idx = centre[:, None] + d[None, :]
    dist = np.abs(idx - bin_f[:, None]) * _KERNEL_OVERSAMPLE
    w = np.interp(dist, np.arange(k_max + 1, dtype=np.float64), kern,
                  left=kern[0], right=0.0)
    contrib = (amps[:, None] * w) ** 2

    flat = idx.ravel().astype(np.int64)
    ok = (flat >= 0) & (flat < out.size)
    np.add.at(out, flat[ok], contrib.ravel()[ok])
    return np.sqrt(out)


def _is_tonal_track(track: PartialTrack, *, max_std_cents: float = 120.0) -> bool:
    """
    Reject wandering/noise peaks; keep stable sinusoidal trajectories.

    This used an ABSOLUTE 12 Hz standard-deviation threshold, which is
    not a musical quantity. 12 Hz is 47 cents at 440 Hz but 8 cents at 2.6 kHz, so
    the test got monotonically stricter with frequency and rejected the upper
    harmonics of anything that moves. A 440 Hz tone with 50 cents of vibrato
    swings +/-12.8 Hz and its 8th harmonic swings +/-102 Hz — the fundamental
    passed and its own harmonics did not.

    Now relative, in cents, so one threshold means the same thing everywhere.
    120 cents (a whole tone of total spread) admits vibrato and portamento while
    still rejecting the peaks that wander freely across the spectrum, which is
    what the test is actually for.
    """
    if len(track.points) < 2:
        return True
    freqs = np.array([p.freq_hz for p in track.points], dtype=np.float64)
    freqs = freqs[freqs > 1e-3]
    if freqs.size < 2:
        return True
    cents = 1200.0 * np.log2(freqs / float(np.median(freqs)))
    return float(np.std(cents)) <= max_std_cents


def _tracked_frame_peaks(
    tracks: List[PartialTrack],
    frame_f: float,
    *,
    tonal_only: bool = True,
    enforce_lifetime: bool = True,
    fade_frames: float = _LIFETIME_FADE_FRAMES,
) -> List[PartialPoint]:
    """
    Partial observations from tracked trajectories at a fractional frame.

    `tonal_only=False` is what the residual path must use: the
    sinusoidal model subtracted from the residual has to describe the SAME set of
    partials the oscillator bank emits, or a track that fails the tonality test
    is rendered twice — once as a sinusoid and once as leftover noise.

    The `amp > 1e-12` filter is what enforces track lifetimes here: a track outside its
    lifetime returns None or a zero amplitude, so it drops out of the subtracted
    model at the same moment it drops out of the oscillator bank.
    """
    peaks: List[PartialPoint] = []
    for tr in tracks:
        if tonal_only and not _is_tonal_track(tr):
            continue
        p = _interp_track_at_frame(tr, frame_f, enforce_lifetime=enforce_lifetime,
                                   fade_frames=fade_frames)
        if p is not None and p.amp > 1e-12:
            peaks.append(p)
    return peaks


# `_tonal_frame_peaks_f0_guided`, `_frame_f0_voices_at`
# and `_peak_harmonic_confidence` are DELETED. Their only caller was the
# residual-subtraction branch, where filtering by harmonic confidence broke
# The invariant (subtract exactly what the bank sings): the oscillator bank
# synthesises every pruned track, so every track the confidence gate dropped
# was rendered twice — sung, and re-noised in the residual. The subtraction
# now uses `_tracked_frame_peaks(tonal_only=False)` unconditionally.


def _energy_onset_mask(
    a: np.ndarray,
    b: np.ndarray,
    hop: int,
    nf: int,
    *,
    threshold: float = 0.35,
) -> np.ndarray:
    """Time-domain energy-derivative onset mask (complements spectral flux).

    Previously had a `protect_frames` parameter that the body never read.
    Dilation happens in detect_transient_frames, which does use its own.
    """
    def hop_rms(x: np.ndarray) -> np.ndarray:
        rms = np.zeros(nf, dtype=np.float64)
        for i in range(nf):
            s0 = i * hop
            seg = x[s0:s0 + hop]
            rms[i] = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        return rms

    ea = hop_rms(a)
    eb = hop_rms(b)
    def onset_strength(e: np.ndarray) -> np.ndarray:
        de = np.maximum(np.diff(e, prepend=e[0]), 0.0)
        pk = float(de.max()) if de.size else 0.0
        return de / pk if pk > 1e-12 else de

    flux = np.maximum(onset_strength(ea), onset_strength(eb))
    return _adaptive_onset_mask(flux, threshold=threshold, min_ratio=2.5)


def _spectral_flux(frames: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Positive spectral flux per analysis frame."""
    if not frames:
        return np.array([], dtype=np.float64)
    flux = np.zeros(len(frames), dtype=np.float64)
    prev = frames[0][0]
    for i in range(1, len(frames)):
        cur = frames[i][0]
        flux[i] = float(np.sqrt(np.sum(np.maximum(cur - prev, 0.0) ** 2)))
        prev = cur
    if flux.max() > 1e-12:
        flux /= flux.max()
    return flux


def _adaptive_onset_mask(flux: np.ndarray, *, threshold: float, min_ratio: float = 3.0) -> np.ndarray:
    """
    Onset mask with median-adaptive threshold — ignores steady-state frame-0
    artefacts and constant-tones where flux stays near zero after normalisation.
    """
    if flux.size == 0:
        return flux
    flux = flux.copy()
    flux[0] = 0.0  # skip STFT startup frame
    baseline = float(np.median(flux[1:])) if flux.size > 1 else 0.0
    cut = max(threshold, baseline * min_ratio, 0.08)
    return np.where(flux >= cut, flux, 0.0)


def detect_transient_frames(
    frames_a: List[Tuple[np.ndarray, np.ndarray]],
    frames_b: List[Tuple[np.ndarray, np.ndarray]],
    *,
    threshold: float = 0.25,
    protect_frames: int = 3,
) -> np.ndarray:
    """
    Mark analysis frames containing onsets / broadband bursts.
    Uses max(A-flux, B-flux) with short temporal dilation.
    """
    nf = max(len(frames_a), len(frames_b))
    flux_a = _adaptive_onset_mask(_spectral_flux(frames_a), threshold=threshold) if frames_a else np.zeros(nf)
    flux_b = _adaptive_onset_mask(_spectral_flux(frames_b), threshold=threshold) if frames_b else np.zeros(nf)
    n = min(len(flux_a), len(flux_b), nf)
    flux = np.maximum(flux_a[:n], flux_b[:n])

    mask = flux > 0.0
    if protect_frames > 0:
        dilated = np.zeros(n, dtype=bool)
        for i in range(n):
            if mask[i]:
                lo = max(0, i - protect_frames)
                hi = min(n, i + protect_frames + 1)
                dilated[lo:hi] = True
        out = np.zeros(n, dtype=np.float64)
        out[dilated] = np.maximum(flux[dilated], 0.25)
        return out
    return flux


def prune_weak_tracks(
    tracks: List[PartialTrack],
    *,
    max_tracks: int = 64,
    min_strength_ratio: float = 0.02,
) -> List[PartialTrack]:
    """Keep only the strongest partial trajectories."""
    if not tracks:
        return tracks
    strengths = [_track_strength(t) for t in tracks]
    peak = max(strengths)
    kept = [
        t for t, s in zip(tracks, strengths)
        if s >= peak * min_strength_ratio
    ]
    kept.sort(key=_track_strength, reverse=True)
    return kept[:max_tracks]


def _interp_track_at_frame(
    track: PartialTrack,
    frame_f: float,
    *,
    enforce_lifetime: bool = True,
    fade_frames: float = _LIFETIME_FADE_FRAMES,
) -> Optional[PartialPoint]:
    """
    Linear interpolation of track parameters at a fractional frame index.

    ---------------------------------------------------------------------------
    A TRACK USED TO OUTLIVE ITS OWN OBSERVATIONS, FOREVER.

    This function clamped: below the first observed frame it returned the FIRST
    point, above the last it returned the LAST point — frequency AND amplitude.
    Since it never returned None for a non-empty track, every track was
    synthesised across the WHOLE render as a constant sine held at whatever
    amplitude it happened to have when the tracker last saw it.

    Measured share of PARTIAL's sinusoidal energy emitted outside the emitting
    track's own lifetime, at the shipped defaults:

        source              stability     frozen-sine energy
        bass_clarinet          1.00              0.0%
        stringplatf           0.99              0.0%
        AT_string_twang       0.41             16.7%
        tabla                 0.40             15.7%
        waterphone            0.29             44.1%
        7.wav                 0.21             18.6%
        8.wav (water)         0.16             65.6%
        bellbirds             0.12             74.9%

    So on sustained harmonic material the defect is invisible, and on everything
    chaotic it IS the output: three quarters of the bellbirds oscillator bank was
    47 frozen sine tones. That is a drone, and it explains two effects previously
    attributed elsewhere — PARTIAL reading rougher than STFT on chaotic pairs, and
    the A->B trajectory overshoot, are both what a bed of stuck sinusoids does.

    The synthesis loop already carried the correct intent in a comment — "a track
    that has ended holds its last frequency and RAMPS its amplitude to zero" — but
    its guard was `f_hz < 1e-3`, which the clamp guaranteed could never fire. The
    intent was right and unreachable; this makes it reachable.

    FIX. Outside [first_frame, last_frame] the amplitude tapers to zero over
    `fade_frames` and the point then stops existing. Frequency still clamps, so a
    dying partial holds pitch while it fades instead of sliding somewhere.

    Note what this does NOT do: it does not try to make tracks live longer. That
    was ineffective in measurements — see
    track_partials_over_time. Short tracks on chaotic material are a property of
    the material. The fix is to stop lying about them.

    WHERE THE ENERGY GOES. Both residual peak-pickers reach observations through
    this same function and drop anything with amp <= 1e-12, so a dead track is now
    absent from the subtracted sinusoidal model too and its energy stays in the
    residual — where the transport lane morphs it properly. The invariant
    ("subtract exactly what you synthesise") is not just preserved but tightened
    from set-consistent to amplitude-consistent, and it holds because there is one
    function, not two that agree by convention.

    `enforce_lifetime=False` restores the old clamp for A/B comparison.
    ---------------------------------------------------------------------------
    """
    if not track.points:
        return None
    frames, freqs, amps, phases = track.arrays()

    live = 1.0
    if enforce_lifetime:
        fade = max(float(fade_frames), 1e-9)
        if frame_f < frames[0]:
            live = 1.0 - (float(frames[0]) - frame_f) / fade
        elif frame_f > frames[-1]:
            live = 1.0 - (frame_f - float(frames[-1])) / fade
        if live <= 0.0:
            return None
        live = min(live, 1.0)

    if frame_f <= frames[0]:
        return PartialPoint(int(round(frame_f)), float(freqs[0]),
                            float(amps[0]) * live, float(phases[0]), live)
    if frame_f >= frames[-1]:
        return PartialPoint(int(round(frame_f)), float(freqs[-1]),
                            float(amps[-1]) * live, float(phases[-1]), live)

    idx = int(np.searchsorted(frames, frame_f, side='right') - 1)
    idx = max(0, min(idx, frames.size - 2))
    f0, f1 = float(frames[idx]), float(frames[idx + 1])
    if f1 <= f0:
        return PartialPoint(int(round(frame_f)), float(freqs[idx]),
                            float(amps[idx]) * live, float(phases[idx]), live)
    frac = (frame_f - f0) / (f1 - f0)
    freq = (1.0 - frac) * freqs[idx] + frac * freqs[idx + 1]
    amp = (1.0 - frac) * amps[idx] + frac * amps[idx + 1]
    dph = float(phases[idx + 1] - phases[idx])
    dph -= 2.0 * np.pi * np.round(dph / (2.0 * np.pi))
    return PartialPoint(int(round(frame_f)), float(freq), float(amp) * live,
                        float(phases[idx] + frac * dph), live)


def _geom_freq_lerp(fa: float, fb: float, alpha: float) -> float:
    fa = max(fa, 1e-3)
    fb = max(fb, 1e-3)
    return float(np.exp((1.0 - alpha) * np.log(fa) + alpha * np.log(fb)))


def _migrate_hz(
    freq_hz: float,
    warp: np.ndarray,
    map_bins: np.ndarray,
    sr: int,
    n_fft: int,
    travel: float,
) -> float:
    """
    Where an UNMATCHED partial should be right now.

    ---------------------------------------------------------------------------
    AN UNMATCHED PARTIAL HAD NOWHERE TO GO.

    A matched pair glides: `_blend_matched` interpolates between two known
    frequencies. An unmatched partial has no partner, so the bank could only sing
    it at its OWN frequency and scale it by (1-alpha) or alpha. That is a
    crossfade, per partial.

    The two lanes disagreed about what morphing means. The residual TRANSPORTS —
    a band at 2 kHz glides to 6 kHz as one lobe. The bank CROSSFADED. Whichever
    source is residual-dominated therefore arrives by transport (which sounds
    like construction) and whichever is bank-dominated leaves by fading (which
    sounds like a crossfade). Measured residual share of output energy: clarinet
    8%, waterphone 37%, bellbirds 38%, tabla 53%, water 80%.

    SCOPE. This function only affects tracks without partners.
    The census in `_blend_matched` is the one that matters: on bellbirds--water,
    the pair the owner listened to, 63 of 64 tracks are matched and only two are
    unmatched, so this function is very nearly a no-op there and `_blend_matched` is what
    bites. It is the other way round on the clarinet pairs, which carry 43
    unmatched B tracks and almost no disjoint pairs. Two mechanisms, two flags,
    each dead where the other works — which is exactly why neither was safe to
    infer from the other.

    FIX. Give the partial the destination the residual already computes.
    `warp` is one direction of `residual.spectral_transport_map`: the bin of the
    other source holding the same cumulative spectral quantile. So an A-only
    partial travels toward the place in B's spectrum that occupies its own rank,
    and a B-only partial arrives FROM the corresponding place in A. Same rule,
    same map, both lanes.

    `travel` is how far along that path to be — alpha for an A-only partial,
    (1-alpha) for a B-only one, scaled by `unmatched_strength`. At travel=0 this
    returns `freq_hz` unchanged, which is what keeps the endpoints exact: at
    alpha=0 every A partial sings its own frequency and every B partial is
    silent.

    GEOMETRIC, not linear in bins. The transport map is computed on the linear
    bin axis, but a partial sweeping 3500 -> 300 Hz linearly spends most of its
    travel in the top octave and then falls off a cliff. Matched pairs already
    glide geometrically (`_geom_freq_lerp`), so this keeps the bank internally
    consistent: two partials of the same pair sound the same kind of glide
    whether or not the correspondence stage happened to pair them.
    ---------------------------------------------------------------------------
    """
    if travel <= 0.0 or freq_hz <= 1e-3 or warp.size < 2:
        return freq_hz
    bin_f = freq_hz * (float(n_fft) / float(sr))
    dest_bin = float(np.interp(bin_f, map_bins, warp))
    dest_hz = dest_bin * (float(sr) / float(n_fft))
    if dest_hz <= 1e-3:
        return freq_hz
    return _geom_freq_lerp(freq_hz, dest_hz, min(float(travel), 1.0))


def _blend_matched(
    pa: Optional[PartialPoint],
    pb: Optional[PartialPoint],
    alpha: float,
    *,
    travel: bool = False,
    ghost_a: Optional[PartialPoint] = None,
    ghost_b: Optional[PartialPoint] = None,
) -> Tuple[float, float]:
    """
    Frequency and amplitude for one matched oscillator pair. Returns (hz, amp).

    REDUCES EXACTLY to the previous two lines — geometric frequency lerp at alpha,
    linear amplitude lerp — whenever both sides are fully live, which is the only
    case that existed before lifetime enforcement. `tests/test_partial_morph.py` pins that identity.

    What it adds is the one-sided case lifetime enforcement creates. Once a track stops outliving
    its observations, a matched pair spends part of the render with only one side
    alive, and interpolating frequency at a fixed alpha then drags the pair toward
    a partial that is no longer there: at alpha=0.5 a dead A still claims half the
    say in the pitch, with a value that has been stale for two seconds.

    So the frequency weights are alpha scaled by each side's LIVENESS and
    renormalised. Dead A means the pair sings B's frequency, which is what a
    listener would call correct. Amplitude keeps the plain alpha crossfade,
    because a dead side's amplitude has already been tapered to zero by
    _interp_track_at_frame — applying liveness again would square it.

    ---------------------------------------------------------------------------
    AND THAT IS WHY A DOES NOT DECONSTRUCT.

    The liveness weighting above is what a listener would call correct only if
    the job is to sound the surviving partial. It is not what a listener would
    call a morph. Dead A means the pair sings B's frequency AT ITS OWN
    FREQUENCY, scaled by alpha — a crossfade, per pair, and the owner heard
    exactly that: on a bellbirds->water traverse, water being *constructed*
    progressively while bellbirds merely *faded out*.

    I first assumed the culprit was UNMATCHED partials (`_migrate_hz`).
    Measured on the owner's reference pair, at 10 s with the shipped defaults:

        pair                  tracks    matched   a_only   b_only   pairs that
                                                                    NEVER coexist
        bellbirds--water       64/64       63        1        1       54 / 63
        clarinet--bellbirds    21/64       21        0       43        1 / 21
        stringplat--clarinet   32/21       13       19        8        0 / 13
        clarinet--twang        21/64       21        0       43        1 / 21

    So on bellbirds--water there are TWO unmatched tracks in the whole render and
    Unmatched migration can do nothing — median matched-pair overlap is ZERO frames, against a
    1723-frame render. The crossfade is not coming from partials with no partner.
    It is coming from partials whose partner is real, corresponded, and simply
    not sounding at this instant. (On clarinet pairs it is the other way round:
    43 b_only tracks and almost no disjoint pairs. Different material, different
    mechanism, and each fix is a no-op where the other one bites — which is why
    they are separate flags.)

    FIX. A pair's destination does not depend on whether its far end happens to
    be observed right now. `ghost_a` / `ghost_b` are the partner's point read
    with `enforce_lifetime=False`, i.e. its clamped frequency — used for
    FREQUENCY ONLY. With them supplied the frequency interpolates at plain alpha
    again, so the pair travels from A's pitch to B's pitch across the render
    whether or not both ends are alive at the same time.

    This preserves track lifetimes. The original defect was AMPLITUDE held forever at its last
    observed value, and amplitude here still comes from the tapered points, so a
    dead side contributes none. Frequency was always the safe quantity to clamp —
    `_interp_track_at_frame` already holds pitch through a partial's fade for the
    same reason. What changes is only that a stale frequency is now read as a
    DESTINATION rather than as a stale observation.
    ---------------------------------------------------------------------------
    """
    la = pa.live if pa is not None else 0.0
    lb = pb.live if pb is not None else 0.0
    fa = pa.freq_hz if pa is not None else 0.0
    fb = pb.freq_hz if pb is not None else 0.0
    amp = ((1.0 - alpha) * (pa.amp if pa is not None else 0.0)
           + alpha * (pb.amp if pb is not None else 0.0))

    if travel:
        # Liveness is dropped from the FREQUENCY weighting entirely, not just
        # where a ghost fills in. Dropping it only for fully-dead partners would
        # step the weight from ~0 to 1 at the instant a track's fade completes,
        # which is an audible pitch jump exactly where a partial is at its most
        # exposed. Amplitude is untouched and still tapers.
        if fa <= 1e-3 and ghost_a is not None:
            fa = ghost_a.freq_hz
        if fb <= 1e-3 and ghost_b is not None:
            fb = ghost_b.freq_hz
        la = 1.0 if fa > 1e-3 else 0.0
        lb = 1.0 if fb > 1e-3 else 0.0

    wa = (1.0 - alpha) * la
    wb = alpha * lb
    if fa > 1e-3 and fb > 1e-3 and (wa + wb) > 1e-12:
        return _geom_freq_lerp(fa, fb, wb / (wa + wb)), amp
    # One side has no usable frequency: follow the other rather than collapsing.
    if fb > 1e-3 and (lb > 0.0 or fa <= 1e-3):
        return fb, amp
    if fa > 1e-3:
        return fa, amp
    return 0.0, 0.0


def synthesize_morphed_partials(
    a: np.ndarray,
    b: np.ndarray,
    env: np.ndarray,
    *,
    sr: int,
    n_fft: int = 4096,
    track_fft: int = 0,   # 0 = auto-cap at _TRACK_N_MAX
    overlap: int = 4,
    max_partials: int = 64,
    rel_threshold_db: float = -50.0,
    max_jump_hz: float = 80.0,
    min_strength_ratio: float = 0.002,
    warp_fn=None,
    enable_residual: bool = True,
    enable_transients: bool = False,   # See the transient layer below
    enable_polyphony: bool = False,
    enable_multi_f0: bool = True,
    max_voices: int = 4,
    transient_threshold: float = 0.25,
    transient_blend: float = 0.85,
    residual_seed: int = 42,
    residual_mode: str = 'transport',
    residual_transport_strength: float = 1.0,
    residual_frame: int = 0,              # 0 = _RES_N_MAX
    enforce_lifetime: bool = True,
    lifetime_fade_frames: float = _LIFETIME_FADE_FRAMES,
    correspondence: str = 'consensus',
    correspondence_params: Optional[dict] = None,
    envelope_mode: str = 'off',
    envelope_strength: float = 1.0,
    envelope_max_db: float = 12.0,
    envelope_lifter_hz: float = 0.0,     # 0 = engine/fusion/envelope.py default
    envelope_band_hz: float = 0.0,       # 0 = one strength everywhere
    envelope_band_strength: float = 0.0,  # strength ABOVE the corner
    unmatched_mode: str = 'fade',
    unmatched_strength: float = 1.0,
    matched_travel: bool = False,
) -> np.ndarray:
    """
    Core partial-tracking morph: analyze → track → match → oscillator-bank synth.

    Optional layers:
      enable_residual   — SMS-style morphed noise floor (re-noised residual STFT)
      enable_transients — dry crossfade near onset frames to preserve attacks
      enable_polyphony  — voice-aware harmonic matching for concurrent pitches
      enable_multi_f0   — harmonic-clustering F0 voices seeding the polyphonic
                          matcher; no effect unless enable_polyphony is on
                          (the residual now subtracts the entire bank)
      enforce_lifetime  — a track stops sounding when its observations stop
      correspondence    — which partial of A becomes which partial of B
      envelope_mode     — impose a morphed spectral envelope on both lanes
      unmatched_mode    — give unmatched partials a destination to travel to
      matched_travel    — a matched pair travels even when one end is silent
    """
    from .base import stft_analyze, idx_f, frame_interp, split_warp
    # Imported INSIDE the function deliberately. engine/fusion/diagnose.py imports
    # from this module, so a module-level import here would be a cycle the moment
    # anything touches diagnose first. A call-time import breaks it, and matches
    # how this function already imports its base helpers.
    from engine.fusion.residual import morph_residual as _morph_residual

    hop = n_fft // max(overlap, 1)
    nf = len(env)
    # Output length stays tied to the CALLER's grid so the length contract with
    # SpectralMorpher is unchanged.
    out_n = int(nf * hop)
    a_pad = trim_pad(a, out_n)
    b_pad = trim_pad(b, out_n)

    # Analysis window for tracking, capped independently of the user's fft_size
    # (see _TRACK_N_MAX). Three rates are now decoupled, each chosen
    # for its own job: this analysis window, the oscillator control rate
    # (_CTRL_HOP), and the noise-resynthesis frame (_RES_N_MAX).
    a_fft = int(track_fft) if track_fft else int(min(n_fft, _TRACK_N_MAX))
    a_fft = max(256, min(a_fft, n_fft))
    a_hop = max(1, a_fft // max(overlap, 1))
    win = get_window('hann', a_fft, fftbins=True)
    n_an = max(2, int(np.ceil(out_n / a_hop)))

    fa = stft_analyze(a_pad, a_fft, a_hop, win, n_frames=n_an)
    fb = stft_analyze(b_pad, a_fft, a_hop, win, n_frames=n_an)
    nfa, nfb = len(fa), len(fb)

    # The polyphonic matcher is the ONLY multi-F0
    # consumer left. The residual used to be the other one (enable_residual
    # sat in this expression), and its per-frame F0 estimation over every
    # frame of BOTH sources was most of what made a default PARTIAL render
    # slow; with the residual now subtracting the full bank set, running
    # it at defaults would be pure waste.
    use_multi_f0 = enable_multi_f0 and enable_polyphony
    f0_voices_a: List[F0Voice] = []
    f0_voices_b: List[F0Voice] = []

    if use_multi_f0:
        f0_voices_a = summarize_f0_voices(estimate_multi_f0_over_time(
            fa, sr, a_fft, max_voices=max_voices, rel_threshold_db=rel_threshold_db,
        ), max_voices=max_voices)
        f0_voices_b = summarize_f0_voices(estimate_multi_f0_over_time(
            fb, sr, a_fft, max_voices=max_voices, rel_threshold_db=rel_threshold_db,
        ), max_voices=max_voices)

    # The strength floor, not `max_partials`, is what binds. At the
    # old 0.02 a bass clarinet kept NINE tracks out of 64 available; raising the
    # cap changed nothing. Everything culled here is resynthesised by the residual
    # as random-phase noise, so a harmonic instrument's upper partials became
    # hiss. Surviving tracks at each floor, 10 s windows:
    #
    #     source        raw   0.02   0.005   0.001   0.0
    #     clarinet     5425      9      17      29    64
    #     stringplat   3511     10      22      47    64
    #     twang        3242     16      27      63    64
    #     waterphone   4859     26      51      64    64
    #     tabla        5687     33      52      64    64
    #     bellbirds    2690     64      64      64    64
    #
    # 0.002 is -27 dB in amplitude relative to the strongest track, which is well
    # inside audibility, and `max_partials` remains the real budget.
    prune_kw = dict(max_tracks=max_partials, min_strength_ratio=min_strength_ratio)
    tracks_a = prune_weak_tracks(track_partials_over_time(
        fa, sr, a_fft, 'a',
        max_partials=max_partials,
        rel_threshold_db=rel_threshold_db,
        max_jump_hz=max_jump_hz,
    ), **prune_kw)
    tracks_b = prune_weak_tracks(track_partials_over_time(
        fb, sr, a_fft, 'b',
        max_partials=max_partials,
        rel_threshold_db=rel_threshold_db,
        max_jump_hz=max_jump_hz,
    ), **prune_kw)

    if enable_polyphony:
        matched, unmatched_a, unmatched_b = match_tracks_polyphonic(
            tracks_a, tracks_b, max_voices=max_voices,
            f0_voices_a=f0_voices_a if use_multi_f0 else None,
            f0_voices_b=f0_voices_b if use_multi_f0 else None,
        )
    else:
        matched, unmatched_a, unmatched_b = match_tracks(
            tracks_a, tracks_b, policy=correspondence,
            **dict(correspondence_params or {}))

    oscs: List[_OscSlot] = []
    for ta, tb in matched:
        oscs.append(_OscSlot(kind='matched', ta=ta, tb=tb))
    for ta in unmatched_a:
        oscs.append(_OscSlot(kind='a_only', tr=ta))
    for tb in unmatched_b:
        oscs.append(_OscSlot(kind='b_only', tr=tb))

    if enable_transients:
        # INVARIANT: both masks must live on the SAME grid, and it has to be the
        # ANALYSIS grid (a_hop / n_an) because detect_transient_frames derives its
        # length from fa/fb. Before the analysis-window cap this was true only
        # by accident — the analysis grid and the caller's envelope grid were the
        # same thing — so decoupling them silently produced a broadcast mismatch
        # (86 vs 43). Stated here, next to the thing it constrains, rather than
        # left to convention.
        spec_mask = detect_transient_frames(fa, fb, threshold=transient_threshold)
        energy_mask = _energy_onset_mask(
            a_pad, b_pad, a_hop, len(spec_mask),
            threshold=transient_threshold * 0.85,
        )
        n_mask = min(len(spec_mask), len(energy_mask))
        transient_mask = np.maximum(spec_mask[:n_mask], energy_mask[:n_mask])
    else:
        transient_mask = np.zeros(max(2, n_an), dtype=np.float64)

    # Side-aware onset-align warp (leader select).
    # The previous implementation passed
    # `warp_fn` straight to the B-side reads and None to A, which is exactly what
    # split_warp() returns for a bare callable, so this is behaviour-preserving
    # for every existing caller while adding PairWarp (leader-select) support.
    # Leader select must NOT be implemented by swapping operands — that would
    # break the asymmetric algorithms.
    wa, wb = split_warp(warp_fn)

    # ONE binding for the track-lifetime rule, splatted at all three
    # read sites — the oscillator bank and both residual peak-pickers. They must
    # agree, so they read the same dict rather than each taking the default.
    # Separate defaults have drifted out of sync before.
    life = dict(enforce_lifetime=enforce_lifetime,
                fade_frames=lifetime_fade_frames)

    # ── Synthesis grid, decoupled from the analysis hop ───────────
    # A sinusoidal model's state is parametric curves freq(t) and amp(t), sampled
    # at analysis frames but interpolable to ANY rate — _interp_track_at_frame
    # already takes a fractional frame index. So synthesis does not have to run on
    # the FFT hop grid, and it must not: at the shipped BALANCED default
    # (FFT 16384 / x4) that hop is 4096 samples = 92.9 ms, giving 21 updates
    # across a 2 s render. A partial gliding 220 -> 330 Hz would climb it in 21
    # audible stairs.
    #
    # This is precisely where a sinusoidal model differs in kind from every
    # STFT-bin algorithm in the bank. For an OLA algorithm the synthesis frame
    # count IS duration/hop — one spectrum per frame, therefore one alpha per
    # frame — so no amount of restructuring buys finer resolution. Here the finer
    # grid carries real information.
    ctrl_hop = int(min(_CTRL_HOP, max(16, out_n)))
    n_ctrl = int(np.ceil(out_n / ctrl_hop)) if out_n > 0 else 0

    rng = np.random.default_rng(residual_seed)
    sin_out = np.zeros(out_n, dtype=np.float64)

    # ── Residual synthesis frame, also decoupled from n_fft ───────
    # Random phase spreads each frame's noise across the WHOLE frame, so
    # synthesising the residual at n_fft smears noise over 371 ms at N=16384 and
    # dissolves every noise transient. Cap the noise frame at 2048 (46 ms) and
    # re-bin the residual magnitudes onto it.
    res_n = int(residual_frame) if residual_frame else int(
        min(_RES_N_MAX, max(256, a_fft)))
    res_n = max(64, min(res_n, a_fft))
    res_win = get_window('hann', res_n, fftbins=True)
    res_win_sq = res_win ** 2
    res_buf = np.zeros(out_n + res_n, dtype=np.float64)
    res_norm = np.zeros(out_n + res_n, dtype=np.float64)
    res_norm_floor = float(np.sum(res_win_sq) / max(ctrl_hop, 1) * 0.01)
    res_f_src = np.fft.rfftfreq(a_fft, 1.0 / sr)
    res_f_dst = np.fft.rfftfreq(res_n, 1.0 / sr)

    # ── Residual level ───────────────────────────────────────────
    # This was `res_n / (2 * sqrt(ctrl_hop * a_fft))`, which is a factor of two —
    # 6.02 dB — too quiet. Measured directly by pushing pure noise through the
    # residual path at alpha=0, where the render should return the source:
    #
    #     white noise        0.513x   -5.79 dB
    #     pink-ish noise     0.401x   -7.95 dB
    #     band noise 2 kHz   0.528x   -5.54 dB
    #
    # against a pure tone through the OSCILLATOR path, which returns 0.98x
    # (-0.17 dB). So the two layers of the model were 6 dB out of balance with
    # each other, and `energy_match` then scaled the total back up to the source
    # level — which makes up the missing noise energy by AMPLIFYING THE SINES.
    # That is what the owner heard as "sinewaves singing through them
    # constantly" on material that was otherwise "barely recognisable".
    #
    # This mirrors the SINUSOID gain error, where the gain was 6.02 dB
    # low for the same reason: a scale factor written as a power of the FFT size
    # instead of a window sum. I corrected one side of the balance and did not
    # check the other.
    #
    # DERIVATION, so the constant is not a fudge. For stationary noise of
    # variance s^2 analysed with window w_a: E|X(k)|^2 = s^2 * S2a, S2a = sum(w_a^2).
    # Summed over rfft bins and re-binned to res_n, sum|M|^2 ~= res_n * s^2 * S2a / 2.
    # A random-phase irfft of length res_n has per-sample variance
    # 2 * g^2 * sum|M|^2 / res_n^2, and WOLA at hop h with normalisation by
    # sum(w_r^2) divides the accumulated variance by S2r / h. Setting the result
    # equal to s^2:
    #
    #     g = sqrt(res_n * S2r / (S2a * h))
    #
    # For Hann on both sides that reduces to res_n / sqrt(a_fft * h) — the shipped
    # expression without its stray 2. Written in window-sum form rather than
    # reduced, so it stays correct if either window ever changes.
    res_gain = float(np.sqrt(
        res_n * np.sum(res_win_sq) / max(np.sum(win ** 2) * ctrl_hop, 1e-30)))

    # ── COHERENT EXCITATION: MEASURED AND REJECTED ─────────────────────
    # Left as a note so nobody re-derives it. The residual smears amplitude
    # detail, and the obvious suspect was the INDEPENDENT random phase drawn per
    # frame: eight res_n frames overlap at ctrl_hop, so decorrelated phase should
    # average the envelope away. The fix would be to shape one fixed white-noise
    # excitation instead — frame m reads nz[t0_m : t0_m+res_n] and is written back
    # at t0_m, so every overlapping frame carries the same noise sample at the
    # same absolute time and the overlap-add is coherent.
    #
    # Built it. AM depth recovered at the modulation rate, 1.0 being exact:
    #
    #     config                  2 Hz    8 Hz   20 Hz   level
    #     random,     res_n 2048  0.962   0.811  0.345   +0.04 dB
    #     random,     res_n 1024  0.968   0.855  0.446   -0.13 dB
    #     excitation, res_n 2048  1.255   1.022  0.371   +2.07 dB
    #     excitation, res_n 1024  1.268   1.107  0.563   +2.13 dB
    #
    # It recovers more modulation and OVERSHOOTS — 1.27 at 2 Hz is exaggerating
    # slow AM by a quarter, which is as wrong as smearing it, and it lands 2 dB
    # hot because coherent overlap does not obey the incoherent gain derivation.
    # Both are structural: coherent overlap-add of a time-varying filter amplifies
    # the modulation, and the frame is a CIRCULAR convolution whose wrap
    # contaminates the edges. Not shipped rather than shipped with a known level
    # error and a distortion.
    #
    # The phase was never the cause. Each frame paints ONE amplitude across its
    # whole length, so the overlap-add smooths the envelope by the FRAME LENGTH
    # whatever the phase does — which is why both columns fall off together.

    # A Hann-windowed rfft peak for a sinusoid of amplitude A is
    # A*sum(win)/2, so recovering A needs 2/sum(win). The previous 2/n_fft is
    # 6.02 dB low (measured, not derived), and because the residual path
    # reconstructs at ~unity through WOLA that error skewed the whole
    # harmonic:noise balance toward noise — then energy_match hid it by fixing
    # the total. Window-sum form rather than 4/n_fft so it stays correct if the
    # analysis window ever changes.
    sin_gain = 2.0 / float(np.sum(win))

    # ── Spectral-envelope lane ───────────────────────────────────
    # An unknown mode is OFF, not a fallback to some other lane: this layer
    # rewrites the spectrum of every frame, so a typo must not silently choose a
    # behaviour. (The residual lane falls back to crossfade because that IS its
    # historical behaviour; there is no historical behaviour to fall back to
    # here.) See engine/fusion/envelope.py for what it does and why.
    #
    # NOT INDEPENDENT OF `residual_mode`. Competing pitches on the vibrato
    # fixture at the uncapped analysis window, alpha swept in 7 steps:
    #
    #     residual lane   envelope off   envelope transport
    #     transport            2                1
    #     crossfade            2                3
    #
    # An imposed transported envelope over a CROSSFADED residual is worse than
    # either alone, and it should be: the correction is a per-bin gain, so it can
    # only scale what the lanes produced. Where the crossfade has left energy at
    # both sources' positions, pushing toward a transported target amplifies
    # whichever of the two happens to sit nearer the target and leaves the other
    # standing. The lanes have to agree about what morphing means.
    # Pair `envelope_mode='transport'` with
    # `residual_mode='transport'`, which is the default on both.
    env_mode = str(envelope_mode or 'off').strip().lower()
    env_on = (env_mode in ('blend', 'transport')
              and abs(float(envelope_strength)) > 1e-9)
    if env_on:
        from engine.fusion.envelope import (
            cepstral_envelope as _cep_env,
            morph_envelope as _morph_env,
            envelope_gain as _env_gain,
        )
        _env_kw = ({'lifter_hz': float(envelope_lifter_hz)}
                   if float(envelope_lifter_hz) > 0.0 else {})

        # Spend the correction where it reads. Below the corner the
        # envelope IS the formant structure; above it, it is mostly the noise
        # floor's tilt, and imposing a target shape there trades the source's own
        # air for a brightness change nobody asked for. A corner of 0 keeps the
        # single scalar, so every earlier measurement reproduces unchanged.
        _env_strength = float(envelope_strength)
        if float(envelope_band_hz) > 0.0:
            from engine.fusion.envelope import band_strength as _band_strength
            _env_strength = _band_strength(
                a_fft // 2 + 1, sr,
                corner_hz=float(envelope_band_hz),
                lo=float(envelope_strength),
                hi=float(envelope_band_strength))

    # ── Partial destinations ─────────────────────────────────────
    # Two independent flags because they fix the same symptom on DIFFERENT
    # material and each is a no-op where the other bites — see the track census
    # in `_blend_matched`. Unmatched migration moves partials that have no partner; matched travel lets a
    # pair travel when its partner is corresponded but not currently sounding.
    # Same rule as the envelope lane: an unrecognised mode is the historical
    # behaviour ('fade'), not a guess.
    mig_strength = float(unmatched_strength)
    mig_on = (str(unmatched_mode or 'fade').strip().lower() == 'migrate'
              and abs(mig_strength) > 1e-9)
    travel_on = bool(matched_travel)
    if mig_on:
        from engine.fusion.residual import (
            spectral_transport_map as _transport_map,
        )

    # Both new lanes read the interpolated SOURCE frames, so they are needed
    # whenever either is on — not just when the residual is.
    need_frames = bool(enable_residual or env_on or mig_on)

    env_x = np.linspace(0.0, 1.0, nf) if nf > 1 else np.zeros(1, dtype=np.float64)
    # Derived from the mask's OWN length, so the transient mask and the morph
    # envelope no longer have to share a grid (see the invariant note above).
    tmask_x = (np.linspace(0.0, 1.0, len(transient_mask))
               if len(transient_mask) > 1 else np.zeros(1, dtype=np.float64))
    two_pi = 2.0 * np.pi

    for c in range(n_ctrl):
        t0 = c * ctrl_hop
        n_samp = int(min(ctrl_hop, out_n - t0))
        if n_samp <= 0:
            break

        # Block centre as a position along the render, so control values are
        # sampled where they apply rather than at the leading edge.
        u = (t0 + 0.5 * n_samp) / max(out_n, 1)
        i_env = u * max(nf - 1, 0)
        alpha = (float(np.interp(u, env_x, env)) if nf > 1 else float(env[0]))
        frame_a = idx_f(i_env, nf, nfa, wa)
        frame_b = idx_f(i_env, nf, nfb, wb)

        sin_chunk = np.zeros(n_samp, dtype=np.float64)
        ramp = (np.arange(n_samp, dtype=np.float64) + 1.0) / n_samp

        res_mag = None
        if need_frames:
            # Hoisted out of the residual branch: the envelope target
            # and the unmatched-partial destinations are both derived from the
            # SOURCE frames, so they are needed even when the residual lane is
            # off, and partial migration needs them BEFORE pass 1 rather than after it.
            mag_a, _ = frame_interp(fa, i_env, nf, wa)
            mag_b, _ = frame_interp(fb, i_env, nf, wb)

        if mig_on:
            warp_b, warp_a = _transport_map(mag_a, mag_b)
            map_bins = np.arange(len(warp_b), dtype=np.float64)

        # ── Pass 1: decide every oscillator's target, render none of them ─────
        # Envelope correction split this loop in two. The envelope correction needs to
        # know what the bank is ABOUT to emit before any of it is emitted, so
        # targets are collected here and the phase-continuous render happens in
        # pass 2 below. Everything between the two passes may scale `hot_amp`
        # and `res_mag`; nothing between them may touch frequency, phase or
        # `osc.prev_*`, which stay the property of the two passes that own them.
        #
        # With the lane off the two passes are exactly the old single loop —
        # same order, same guards, same state updates — which is what makes
        # `envelope_mode='off'` bit-identical to the original path.
        hot_osc: List[_OscSlot] = []
        hot_f: List[float] = []
        hot_amp: List[float] = []

        for osc in oscs:
            f_hz = 0.0
            amp = 0.0
            if osc.kind == 'matched':
                pa = _interp_track_at_frame(osc.ta, frame_a, **life)
                pb = _interp_track_at_frame(osc.tb, frame_b, **life)
                # `or`, not `and`: once tracks have lifetimes, a
                # matched pair spends part of the render one-sided, and requiring
                # both would silence the surviving partial too.
                if pa is not None or pb is not None:
                    # A pair's destination does not depend on
                    # whether its far end happens to be sounding right now. The
                    # ghost read is only taken when the point is missing, so the
                    # common both-alive case costs nothing extra.
                    gh_a = gh_b = None
                    if travel_on:
                        if pa is None:
                            gh_a = _interp_track_at_frame(
                                osc.ta, frame_a, enforce_lifetime=False)
                        if pb is None:
                            gh_b = _interp_track_at_frame(
                                osc.tb, frame_b, enforce_lifetime=False)
                    f_hz, amp = _blend_matched(pa, pb, alpha, travel=travel_on,
                                               ghost_a=gh_a, ghost_b=gh_b)
                    if not osc.primed and f_hz > 1e-3:
                        pha = pa.phase if pa is not None else 0.0
                        phb = pb.phase if pb is not None else 0.0
                        ka = (1.0 - alpha) * (pa.live if pa is not None else 0.0)
                        kb = alpha * (pb.live if pb is not None else 0.0)
                        if ka + kb <= 1e-12:
                            ka, kb = 1.0 - alpha, alpha
                        osc.phase = float(np.arctan2(
                            ka * np.sin(pha) + kb * np.sin(phb),
                            ka * np.cos(pha) + kb * np.cos(phb),
                        ))
                        osc.prev_f, osc.prev_amp = f_hz, 0.0
                        osc.primed = True
            elif osc.kind == 'a_only':
                pa = _interp_track_at_frame(osc.tr, frame_a, **life)
                if pa is not None:
                    f_hz, amp = pa.freq_hz, pa.amp * (1.0 - alpha)
                    if mig_on:
                        f_hz = _migrate_hz(f_hz, warp_b, map_bins, sr, a_fft,
                                           alpha * mig_strength)
                    if not osc.primed:
                        osc.phase = pa.phase
                        osc.prev_f, osc.prev_amp = f_hz, 0.0
                        osc.primed = True
            else:
                pb = _interp_track_at_frame(osc.tr, frame_b, **life)
                if pb is not None:
                    f_hz, amp = pb.freq_hz, pb.amp * alpha
                    if mig_on:
                        f_hz = _migrate_hz(f_hz, warp_a, map_bins, sr, a_fft,
                                           (1.0 - alpha) * mig_strength)
                    if not osc.primed:
                        osc.phase = pb.phase
                        osc.prev_f, osc.prev_amp = f_hz, 0.0
                        osc.primed = True

            if not osc.primed:
                continue
            # A track that has ended holds its last frequency and RAMPS its
            # amplitude to zero rather than cutting out, which would click.
            if f_hz < 1e-3:
                f_hz = osc.prev_f
                amp = 0.0
            if f_hz < 1e-3 or (amp < 1e-12 and osc.prev_amp < 1e-12):
                osc.prev_f, osc.prev_amp = f_hz, amp
                continue

            hot_osc.append(osc)
            hot_f.append(f_hz)
            hot_amp.append(amp)

        # ── SMS residual ──────────────────────────────────────────────────────
        if enable_residual:
            # Subtract the SAME track set
            # the oscillator bank synthesises — UNCONDITIONALLY. The bank
            # builds an _OscSlot for every pruned track (matched, a_only,
            # b_only), so any per-frame filter here leaves the filtered
            # tracks sung by the bank AND in the residual to be re-noised —
            # rendered twice.
            #
            # The fix (tonal_only=False) originally sat on the ELSE arm of
            # a multi-F0 branch, and the f0-guided arm above it — the one
            # actually taken at defaults, since the peak-clustered voice pool
            # is never empty on real material — still filtered by
            # _is_tonal_track AND harmonic confidence >= 0.25. Measured at
            # a_fft 2048, mid-frame: waterphone 29 of 76 bank tracks dropped
            # by those filters (38%), bellbirds 32 of 49 (65%), essentially
            # all of it the confidence gate — inharmonic partials belong to
            # no harmonic series, so the engine's own target material lost
            # the most. "Low-confidence peaks stay in the residual" is only a
            # coherent design if the bank also does not sing them; it sings
            # everything.
            peaks_a = _tracked_frame_peaks(tracks_a, frame_a,
                                           tonal_only=False, **life)
            peaks_b = _tracked_frame_peaks(tracks_b, frame_b,
                                           tonal_only=False, **life)
            # `win` is the SAME array stft_analyze used, so the subtracted lobe
            # shape cannot drift from the analysis that produced the peaks.
            sin_a = _sinusoidal_frame_model(mag_a, peaks_a, sr, a_fft, win=win)
            sin_b = _sinusoidal_frame_model(mag_b, peaks_b, sr, a_fft, win=win)
            res_a = np.maximum(mag_a - sin_a, 0.0)
            res_b = np.maximum(mag_b - sin_b, 0.0)
            # The residual lane is a PLUGGABLE SLOT, not a hardcoded crossfade
            # (see engine/fusion/residual.py). Everything not on a tracked
            # partial lands here, so for material that is mostly residual this
            # line decides most of the sound — and a linear crossfade means you
            # hear both sources' noise beds at once.
            res_mag = _morph_residual(res_a, res_b, alpha, residual_mode,
                                      strength=residual_transport_strength)

        # ── Spectral-envelope correction ─────────────────────────
        # Applied HERE — after both lanes have decided, before either has been
        # rendered — because it is a statement about the whole frame, not about
        # either lane. Both get the same per-bin gain, so the harmonic:noise
        # balance the lane gains establish is preserved bin by bin and only the
        # spectral SHAPE moves.
        #
        # On the a_fft grid, so the model, the two source frames and the gain all
        # live on one axis; the residual re-bin to res_n happens after.
        if env_on:
            tgt_env = _morph_env(
                _cep_env(mag_a, sr, **_env_kw),
                _cep_env(mag_b, sr, **_env_kw),
                alpha, env_mode)
            model_mag = _bank_frame_spectrum(
                hot_f, hot_amp, sr, a_fft, win=win, n_bins=len(mag_a))
            if res_mag is not None:
                # Power sum, matching how _bank_frame_spectrum combines lobes:
                # the two lanes are mutually incoherent by construction (the
                # residual is re-noised with random phase), so their magnitudes
                # do not add.
                model_mag = np.sqrt(model_mag ** 2 + res_mag ** 2)
            gain = _env_gain(_cep_env(model_mag, sr, **_env_kw), tgt_env,
                             strength=_env_strength,
                             max_db=float(envelope_max_db))
            if res_mag is not None:
                res_mag = res_mag * gain
            if hot_f:
                hot_amp = list(np.asarray(hot_amp, dtype=np.float64)
                               * np.interp(np.asarray(hot_f, dtype=np.float64),
                                           res_f_src, gain))

        if enable_residual:
            if res_n != a_fft:
                res_mag = np.interp(res_f_dst, res_f_src, res_mag)
            rand_ph = rng.uniform(0.0, two_pi, size=len(res_mag))
            res_frame = irfft((res_mag * res_gain) * np.exp(1j * rand_ph), n=res_n)
            e = min(t0 + res_n, len(res_buf))
            n_grain = e - t0
            res_buf[t0:e] += res_frame[:n_grain] * res_win[:n_grain]
            res_norm[t0:e] += res_win_sq[:n_grain]

        # ── Pass 2: render the bank ───────────────────────────────────────────
        for osc, f_hz, amp in zip(hot_osc, hot_f, hot_amp):
            # Ramp frequency and amplitude ACROSS the block. The
            # phase is the running integral of the frequency ramp, so a linear
            # frequency ramp gives quadratic phase and a genuinely continuous
            # glide — not a piecewise-constant staircase.
            f_ramp = osc.prev_f + (f_hz - osc.prev_f) * ramp
            a_ramp = osc.prev_amp + (amp - osc.prev_amp) * ramp
            phases = osc.phase + (two_pi / sr) * np.cumsum(f_ramp)
            sin_chunk += a_ramp * np.sin(phases)
            # Keep phase bounded; unbounded accumulation loses precision on long
            # renders.
            osc.phase = float(phases[-1] % two_pi)
            osc.prev_f, osc.prev_amp = f_hz, amp

        sin_chunk *= sin_gain

        # ── Transient layer ───────────────────────────────────────
        # This blends in a RAW TIME-DOMAIN CROSSFADE of the two unaligned
        # sources at up to transient_blend=0.85, which comb-filters and is
        # exactly the "you hear both" tell the algorithm exists to remove.
        # Measurements showed NO improvement in attack rise time
        # (1.00 ms with and without), so it is off by default until a transient model
        # replaces it. Opt back in with
        # partial_transients=True.
        if enable_transients and nf > 0:
            tw = float(np.interp(u, tmask_x, transient_mask)) * transient_blend
            if tw > 0.0:
                t1 = t0 + n_samp
                dry_seg = ((1.0 - alpha) * a_pad[t0:t1] + alpha * b_pad[t0:t1])
                sin_chunk = sin_chunk + tw * (dry_seg - sin_chunk)

        sin_out[t0:t0 + n_samp] = sin_chunk

    out = sin_out
    if enable_residual:
        res_ola = res_buf[:out_n] / np.where(
            res_norm[:out_n] > res_norm_floor, res_norm[:out_n], res_norm_floor)
        out = out + res_ola

    return out.astype(np.float32)


# ── Engine integration ────────────────────────────────────────────────────────

# Every boolean param arrives from the UI as a STRING, and
# `bool()` makes all of them True.
#
# `_alg_params_flat` (engine/ui_routes.py) copies each param's value through
# verbatim, and a select's value is whatever text the <option> carried. So a
# user picking 'off' hands the engine the string 'off', and `bool('off')` is
# True — a switch that only ever turns on. Seven params read this way:
# residual, transients, polyphony, multi_f0, track_auto, lifetime,
# matched_travel. None of them was reachable from the UI before this, which is
# the only reason it never fired.
#
# Coerced HERE, at the engine boundary, rather than trusting the type: the
# same choice NMF made for `_alpha_override` (nmf.py) after the UI's numeric
# default silently froze its timbre alpha. The engine is the last place that
# knows what these values MEAN, and it is called by tests and tools that pass
# real bools as well as by the UI that passes text.
#
# An unrecognised value resolves to the DEFAULT, not to True. A typo in a
# preset should leave the lane where the algorithm put it, not flip it.
_TRUE_TOKENS = frozenset({'1', 'true', 'on', 'yes', 'y', 't'})
_FALSE_TOKENS = frozenset({'0', 'false', 'off', 'no', 'n', 'f', 'none', ''})


def _as_bool(value, default: bool) -> bool:
    """Coerce a UI/preset param to a bool, falling back to `default`.

    Handles the three shapes a value can arrive in: a real bool (tests, tools,
    the engine's own defaults), a number (0/1 from a JSON preset), or a string
    (every UI select and text input). See the boolean parser above.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        tok = value.strip().lower()
        if tok in _TRUE_TOKENS:
            return True
        if tok in _FALSE_TOKENS:
            return False
        return default
    return default


class PartialMorph(MorphAlgorithm):
    """MorphAlgorithm wrapper around the partial-tracking prototype."""

    def morph(self, a: np.ndarray, b: np.ndarray, env: np.ndarray,
              warp_fn=None) -> np.ndarray:
        from engine.config import SR_TARGET
        max_partials = int(self.alg_params.get('partial_max_partials', 64))
        rel_db = float(self.alg_params.get('partial_threshold_db', -50.0))
        max_jump = float(self.alg_params.get('partial_max_jump_hz', 80.0))

        # ── Analysis window chosen by measurement ────────────────
        # The tracking window is a trade with no universal answer, and the
        # default is wrong for exactly the chaotic material this algorithm is
        # meant to help: measured alpha=0 reconstruction picks 1024 for bellbirds
        # and running water (envelope correlation 0.656 -> 0.719 and
        # 0.688 -> 0.799) and 2048 for the six tonal sources.
        #
        # Chosen by a SELF-RESYNTHESIS PROBE rather than a cheap statistic. Every
        # analysis-side proxy tried agrees with the measured winner on 2 of 8
        # sources; see engine/fusion/window_fit.py. The probe morphs each source
        # with itself at alpha=0 through this same code path on a 2 s excerpt,
        # which agreed with the full-length answer on 8 of 8 at ~1.1 s per probe.
        #
        # Lives HERE and not in synthesize_morphed_partials so it cannot recurse:
        # the probe calls that function with an explicit track_fft.
        track_fft = int(self.alg_params.get('partial_track_fft', 0))
        if track_fft <= 0 and _as_bool(
                self.alg_params.get('partial_track_auto'), True):
            from engine.fusion.window_fit import choose_track_fft_for_pair
            try:
                track_fft = choose_track_fft_for_pair(
                    a, b, SR_TARGET, n_fft=self.N, overlap=self.cfg.overlap)
            except Exception as exc:      # never fail a render over a probe
                self.cfg.warnings.append(
                    f'PARTIAL: window probe failed ({exc}); using the default')
                track_fft = 0

        out = synthesize_morphed_partials(
            a, b, env,
            sr=SR_TARGET,
            n_fft=self.N,
            # The tracking analysis window is NOT the user's
            # fft_size. 0 auto-caps at _TRACK_N_MAX; raise it for dense
            # polyphony, at the cost of losing frequency-modulated partials.
            # By default this now arrives already chosen by probe.
            track_fft=track_fft,
            overlap=self.cfg.overlap,
            max_partials=max_partials,
            rel_threshold_db=rel_db,
            max_jump_hz=max_jump,
            # This floor, not max_partials, decides how many
            # partials survive. Everything it culls is re-emitted as noise.
            min_strength_ratio=float(
                self.alg_params.get('partial_min_strength', 0.002)),
            warp_fn=warp_fn,
            enable_residual=_as_bool(
                self.alg_params.get('partial_residual'), True),
            # Defaults OFF. The transient layer blends in a raw
            # time-domain crossfade of two unaligned sources, which comb-filters
            # and reintroduces the exact "you hear both" tell this algorithm
            # exists to remove. Measurements showed no improvement in
            # attack rise time (1.00 ms with and without).
            enable_transients=_as_bool(
                self.alg_params.get('partial_transients'), False),
            enable_polyphony=_as_bool(
                self.alg_params.get('partial_polyphony'), False),
            enable_multi_f0=_as_bool(
                self.alg_params.get('partial_multi_f0'), True),
            max_voices=int(self.alg_params.get('partial_max_voices', 4)),
            # Residual lane. 'transport' relocates spectral mass so the noise
            # bed TRAVELS; 'crossfade' is the original behaviour, kept for A/B.
            residual_mode=str(self.alg_params.get('partial_residual_mode',
                                                  'transport')),
            residual_transport_strength=float(
                self.alg_params.get('partial_residual_strength', 1.0)),
            # The noise frame trades envelope detail against
            # spectral resolution. 0 uses _RES_N_MAX (1024 / 23 ms).
            residual_frame=int(self.alg_params.get('partial_residual_frame', 0)),
            # A track stops sounding when its observations stop.
            # False restores the old hold-forever clamp, which on chaotic material
            # emitted up to 75% of the sinusoidal energy as frozen sines.
            enforce_lifetime=_as_bool(
                self.alg_params.get('partial_lifetime'), True),
            lifetime_fade_frames=float(
                self.alg_params.get('partial_lifetime_fade', _LIFETIME_FADE_FRAMES)),
            # Which partial of A becomes which partial of B.
            # 'consensus' is the default; 'nearest_log' is the historical rule,
            # kept selectable because every earlier measurement was taken against
            # it. See engine/fusion/correspondence.py for the policy evidence.
            correspondence=str(self.alg_params.get('partial_correspondence',
                                                   'consensus')),
            correspondence_params={
                k[len('partial_corr_'):]: v
                for k, v in self.alg_params.items()
                if k.startswith('partial_corr_')
            },
            # The spectral-envelope lane. PARTIAL had no envelope
            # layer at all: it interpolates each partial's amplitude
            # independently and the resulting envelope is whatever falls out,
            # which measured 6-9 dB away from BOTH a blend and a transport of
            # the sources' envelopes on tonal pairs. 'transport' makes the
            # envelope travel by the same rule the residual already obeys.
            # 'off' is the original path; 'blend' is the conventional choice,
            # kept because the measurement that refutes it should stay
            # reproducible. See engine/fusion/envelope.py.
            envelope_mode=str(self.alg_params.get('partial_envelope',
                                                  'transport')),
            envelope_strength=float(
                self.alg_params.get('partial_envelope_strength', 1.0)),
            envelope_max_db=float(
                self.alg_params.get('partial_envelope_max_db', 12.0)),
            envelope_lifter_hz=float(
                self.alg_params.get('partial_envelope_lifter_hz', 0.0)),
            # Per-band envelope strength. Defaults to 0 (one
            # strength across the spectrum), so the defaults are unchanged
            # and every earlier measurement still reproduces.
            envelope_band_hz=float(
                self.alg_params.get('partial_envelope_band_hz', 0.0)),
            envelope_band_strength=float(
                self.alg_params.get('partial_envelope_band_strength', 0.0)),
            # An unmatched partial used to have nowhere to go, so
            # the bank crossfaded it in place while the residual transported.
            # 'migrate' sends it along the residual's own transport map.
            #
            # DEFAULTS OFF, unlike envelope correction and matched travel, because it is the one of the
            # three with no measured benefit yet. On clarinet--bellbirds — the
            # pair where it actually fires, with 43 unmatched B tracks — it moved
            # the alpha=0.5 envelope from 5.11 to 5.26 dB off the transport
            # target, a touch WORSE, and left endpoints, lsd and roughness
            # unchanged. It is also the most speculative of the three: matched travel sends
            # a partial to a destination the correspondence stage chose for it,
            # whereas this sends it to a spectral quantile that can be an octave
            # away with nothing but the CDF to justify it. Built, tested and
            # selectable; not on by default until it earns it by ear.
            unmatched_mode=str(self.alg_params.get('partial_unmatched',
                                                   'fade')),
            unmatched_strength=float(
                self.alg_params.get('partial_unmatched_strength', 1.0)),
            # On chaotic material almost every track IS matched;
            # what it is not is CONCURRENT. 54 of 63 matched pairs on
            # bellbirds--water never coexist, so the pair spent the render being
            # sung by whichever end was alive. This lets it travel anyway.
            matched_travel=_as_bool(
                self.alg_params.get('partial_matched_travel'), True),
        )
        out = trim_pad(out, self.out_n)
        # Warnings sink + alg name ported forward from the engine copy (commit
        # dd7c1fb). Without them an energy_match trim of any magnitude is silent,
        # which makes the render level hard to interpret.
        # PARTIAL needs the trim visible, because a large trim here
        # is the symptom of the 6 dB sinusoid scale error.
        return energy_match(out, a, b, env,
                            warnings=self.cfg.warnings, alg_name='PARTIAL')


# ── Standalone test helpers ───────────────────────────────────────────────────

def measure_dominant_peaks(
    signal: np.ndarray,
    sr: int,
    *,
    n_peaks: int = 8,
    min_freq: float = 50.0,
) -> List[Tuple[float, float]]:
    """
    Return list of (frequency_hz, magnitude) for spectral peaks in signal.
    Uses middle 50% to avoid edge effects.
    """
    n = len(signal)
    seg = signal[n // 4: 3 * n // 4]
    if len(seg) < 256:
        seg = signal
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)

    valid = freqs >= min_freq
    spec_v = spec.copy()
    spec_v[~valid] = 0.0

    peaks = []
    for k in range(1, len(spec_v) - 1):
        if spec_v[k] > spec_v[k - 1] and spec_v[k] > spec_v[k + 1]:
            # Parabolic refinement
            bf, mag = parabolic_peak(spec_v, k)
            freq = bf * sr / len(seg)
            peaks.append((freq, mag))

    peaks.sort(key=lambda x: x[1], reverse=True)
    return peaks[:n_peaks]


def fusion_test_pass(
    peaks: List[Tuple[float, float]],
    targets: Tuple[float, float],
    *,
    expected_fused: float,
    tol_hz: float = 25.0,
    ghost_ratio: float = 0.15,
) -> Tuple[bool, str]:
    """
    Check single-object fusion: one dominant peak near expected_fused,
    no significant ghosts at original source frequencies.
    """
    if not peaks:
        return False, "no peaks detected"

    freqs = [p[0] for p in peaks]
    mags = [p[1] for p in peaks]
    dom_f, dom_m = freqs[0], mags[0]

    lines = [f"Dominant peak: {dom_f:.2f} Hz (mag={dom_m:.4g})"]
    fused_ok = abs(dom_f - expected_fused) <= tol_hz
    lines.append(
        f"  Expected fused ~{expected_fused:.2f} Hz ±{tol_hz}: "
        f"{'OK' if fused_ok else 'MISS'}"
    )

    ghosts = []
    for tf in targets:
        for f, m in zip(freqs[1:], mags[1:]):
            if abs(f - tf) < 15.0 and m / dom_m > ghost_ratio:
                ghosts.append((f, m / dom_m))
    if ghosts:
        for f, ratio in ghosts:
            lines.append(f"  Ghost at {f:.2f} Hz ({ratio:.1%} of dominant) — FAIL")
        ghost_ok = False
    else:
        lines.append("  No significant ghosts at source frequencies")
        ghost_ok = True

    # Also reject clear dyad: two peaks within 30% of dominant magnitude
    dyad = False
    if len(mags) > 1 and mags[1] / dom_m > 0.35:
        # If second peak is far from fused target, it's a dyad
        if abs(freqs[1] - expected_fused) > tol_hz:
            dyad = True
            lines.append(
                f"  Second peak {freqs[1]:.2f} Hz at {mags[1]/dom_m:.1%} — dyad suspected"
            )

    passed = fused_ok and ghost_ok and not dyad
    lines.append(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return passed, "\n".join(lines)


def measure_residual_energy_ratio(
    signal: np.ndarray,
    sr: int,
    *,
    tonal_freq: Optional[float] = None,
    tonal_bw_hz: float = 15.0,
    noise_band: Tuple[float, float] = (300.0, 4000.0),
) -> Tuple[float, float]:
    """
    Estimate residual vs tonal energy ratio.
    Tonal = narrow band around fundamental; residual = noise-band minus tonal.
    """
    n = len(signal)
    seg = signal[n // 4: 3 * n // 4]
    if len(seg) < 256:
        seg = signal
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    band = (freqs >= noise_band[0]) & (freqs <= noise_band[1])
    band_e = float(np.sum(spec[band])) + 1e-20

    if tonal_freq is not None:
        mask = (np.abs(freqs - tonal_freq) <= tonal_bw_hz) & band
        tonal_e = float(np.sum(spec[mask]))
    else:
        tonal_e = 0.0
        for k in range(1, len(spec) - 1):
            if spec[k] > spec[k - 1] and spec[k] > spec[k + 1]:
                if noise_band[0] <= freqs[k] <= noise_band[1]:
                    tonal_e += float(spec[max(0, k - 2): k + 3].sum())
        tonal_e = min(tonal_e, band_e)

    res_e = max(band_e - tonal_e, 0.0)
    total = float(np.sum(spec)) + 1e-20
    return res_e / total, tonal_e / total


def measure_envelope_rise_time_ms(
    signal: np.ndarray,
    sr: int,
    *,
    pct_lo: float = 0.10,
    pct_hi: float = 0.90,
) -> float:
    """
    10–90% attack rise time (ms) relative to detected onset.
    Uses ~1 ms hops and onset = max positive energy derivative.
    """
    hop = max(16, sr // 1000)
    env = []
    for i in range(0, len(signal), hop):
        chunk = signal[i:i + hop]
        env.append(float(np.sqrt(np.mean(chunk ** 2))))
    env = np.array(env, dtype=np.float64)
    if env.size < 3 or env.max() < 1e-12:
        return float('inf')

    de = np.diff(env, prepend=0.0)
    onset_idx = int(np.argmax(de))
    peak = float(env.max())
    seg = env[onset_idx: min(onset_idx + max(4, int(0.05 * sr / hop)), len(env))]
    if seg.size < 2 or peak < 1e-12:
        return float('inf')
    seg_n = seg / peak

    lo_idx = next((i for i, v in enumerate(seg_n) if v >= pct_lo), None)
    hi_idx = next((i for i, v in enumerate(seg_n) if v >= pct_hi), None)
    if lo_idx is None or hi_idx is None or hi_idx <= lo_idx:
        if seg_n[0] >= pct_hi:
            return hop * 1000.0 / sr
        return float('inf')
    return (hi_idx - lo_idx) * hop * 1000.0 / sr


def detect_fused_fundamentals(
    signal: np.ndarray,
    sr: int,
    *,
    n_voices: int = 2,
    min_freq: float = 80.0,
    max_freq: float = 2000.0,
    min_sep_hz: float = 40.0,
) -> List[float]:
    """
    Find N lowest strong spectral peaks as fused fundamental estimates.
    Skips harmonics by rejecting peaks that are integer multiples of a lower peak.
    """
    peaks = measure_dominant_peaks(signal, sr, n_peaks=24, min_freq=min_freq)
    fundamentals: List[float] = []
    for freq, mag in peaks:
        if freq > max_freq:
            continue
        is_harmonic = False
        for f0 in fundamentals:
            for k in range(2, 8):
                if abs(freq - k * f0) < 25.0:
                    is_harmonic = True
                    break
            if is_harmonic:
                break
        if is_harmonic:
            continue
        if fundamentals and any(abs(freq - f) < min_sep_hz for f in fundamentals):
            continue
        fundamentals.append(freq)
        if len(fundamentals) >= n_voices:
            break
    return sorted(fundamentals)