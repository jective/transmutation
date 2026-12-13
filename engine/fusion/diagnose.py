# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Will PARTIAL work on this material? Two numbers that answer it before rendering.

WHY THIS MODULE EXISTS. The fusion metrics in `metrics.py` count pitch objects
and measure beating. Those are real, but they say nothing about HOW MUCH OF THE
SOUND ACTUALLY MORPHED — and on a partial-tracking morph that is the question
that decides everything, because there are two distinct paths by which audio
gets CROSSFADED rather than morphed:

  1. Energy not captured by any tracked partial goes into the residual, and the
     residual is a linear crossfade of two magnitude spectra (re-noised with
     random phase). Off-partial energy therefore does not travel — you hear both
     sources' noise beds summed.

  2. Partials that ARE tracked but do not get MATCHED fade out with (1-alpha)
     while the other source's fade in with alpha. That is a crossfade too, per
     partial.

So a morph can score perfectly on pitch-object count while most of its actual
energy was crossfaded. `capture_ratio` measures leak (1) and `match_ratio`
measures leak (2). Together they predict where the algorithm is strong and where
it is wasting its time.

Both are computed with PARTIAL's OWN analysis functions, at its own default
settings, so they describe what the algorithm really does rather than an
idealisation of it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import get_window

from engine.algorithms.base import stft_analyze
from engine.algorithms.partial import (
    _CTRL_HOP,
    _LIFETIME_FADE_FRAMES,
    _TRACK_N_MAX,
    _blend_matched,
    _interp_track_at_frame,
    _sinusoidal_frame_model,
    _tracked_frame_peaks,
    match_tracks,
    match_tracks_polyphonic,
    prune_weak_tracks,
    track_partials_over_time,
)
from engine.config import SR_TARGET


@dataclass
class CaptureReport:
    """How much of a source PARTIAL's sinusoidal model can actually hold."""
    capture_ratio: float = 0.0     # fraction of spectral energy on tracked partials
    residual_ratio: float = 0.0    # the remainder, which will be CROSSFADED
    n_tracks: int = 0
    median_track_frames: float = 0.0
    frame_count: int = 0
    track_len_fraction: float = 0.0  # median track length / frames; 1.0 = unbroken

    @property
    def verdict(self) -> str:
        if self.capture_ratio >= 0.60 and self.track_len_fraction >= 0.7:
            return 'strong — most energy is on stable trackable partials'
        if self.capture_ratio >= 0.35:
            return 'mixed — a substantial fraction will be crossfaded, not morphed'
        return 'weak — most energy bypasses the partial model entirely'


@dataclass
class MatchReport:
    """How much of two sources' partial energy finds a partner."""
    matched_pairs: int = 0
    unmatched_a: int = 0
    unmatched_b: int = 0
    match_ratio_a: float = 0.0     # energy-weighted fraction of A's partials matched
    match_ratio_b: float = 0.0
    partial_count_a: int = 0
    partial_count_b: int = 0

    @property
    def imbalance(self) -> float:
        """
        Ratio of partial counts, >= 1. A pair with 4 partials against 40 cannot
        morph most of its content no matter how good the correspondence policy
        is — 36 partials have no partner and must fade.
        """
        lo = min(self.partial_count_a, self.partial_count_b)
        hi = max(self.partial_count_a, self.partial_count_b)
        return (hi / lo) if lo > 0 else float('inf')

    @property
    def verdict(self) -> str:
        m = min(self.match_ratio_a, self.match_ratio_b)
        if m >= 0.75:
            return 'strong — most partial energy has a partner to morph toward'
        if m >= 0.45:
            return 'mixed — a large minority of partials will fade rather than morph'
        return 'weak — most partials are unmatched, so the result is mostly a crossfade'


def _analyse(x: np.ndarray, sr: int, *, track_fft: int, overlap: int,
             max_partials: int, rel_threshold_db: float, max_jump_hz: float):
    """Run PARTIAL's analysis front end exactly as the algorithm does."""
    x = np.asarray(x, dtype=np.float64)
    a_fft = int(min(track_fft or _TRACK_N_MAX, max(256, len(x))))
    a_hop = max(1, a_fft // max(overlap, 1))
    win = get_window('hann', a_fft, fftbins=True)
    n_an = max(2, int(np.ceil(len(x) / a_hop)))
    frames = stft_analyze(x, a_fft, a_hop, win, n_frames=n_an)
    tracks = prune_weak_tracks(
        track_partials_over_time(frames, sr, a_fft, 'a',
                                 max_partials=max_partials,
                                 rel_threshold_db=rel_threshold_db,
                                 max_jump_hz=max_jump_hz),
        max_tracks=max_partials)
    # The window travels with the frames: `_sinusoidal_frame_model` needs the
    # exact array the analysis used to build the lobe it subtracts.
    return frames, tracks, a_fft, win


def capture_ratio(
    x: np.ndarray,
    sr: int = SR_TARGET,
    *,
    track_fft: int = 0,
    overlap: int = 4,
    max_partials: int = 64,
    rel_threshold_db: float = -50.0,
    max_jump_hz: float = 80.0,
) -> CaptureReport:
    """
    Fraction of a source's spectral energy that PARTIAL's tracked sinusoidal
    model accounts for.

    Uses `_sinusoidal_frame_model` — the exact model the algorithm subtracts to
    form the residual — so `residual_ratio` is precisely the share of the sound
    that will be crossfaded rather than morphed.

    Interpretation: a sustained harmonic tone should land high. Running water,
    breath, cymbals and dense field recordings should land low, and for those the
    partial model is doing almost nothing — whatever you hear morph is the
    residual crossfade, i.e. both sources at once.
    """
    frames, tracks, a_fft, win = _analyse(
        x, sr, track_fft=track_fft, overlap=overlap, max_partials=max_partials,
        rel_threshold_db=rel_threshold_db, max_jump_hz=max_jump_hz)
    if not tracks:
        return CaptureReport(capture_ratio=0.0, residual_ratio=1.0, n_tracks=0,
                             frame_count=len(frames))

    tot = 0.0
    mod = 0.0
    for i, (mag, _ph) in enumerate(frames):
        peaks = _tracked_frame_peaks(tracks, float(i), tonal_only=False)
        if not peaks:
            tot += float(np.sum(mag ** 2))
            continue
        sin_m = _sinusoidal_frame_model(mag, peaks, sr, a_fft, win=win)
        # Clip the model to the observed magnitude: the model paints flat blobs
        # `spread_bins` wide, so without this it can exceed the signal in a bin
        # and overstate capture.
        sin_m = np.minimum(sin_m, mag)
        tot += float(np.sum(mag ** 2))
        mod += float(np.sum(sin_m ** 2))
    cap = (mod / tot) if tot > 1e-30 else 0.0

    lens = [len(t.points) for t in tracks]
    med = float(np.median(lens)) if lens else 0.0
    return CaptureReport(
        capture_ratio=float(np.clip(cap, 0.0, 1.0)),
        residual_ratio=float(np.clip(1.0 - cap, 0.0, 1.0)),
        n_tracks=len(tracks),
        median_track_frames=med,
        frame_count=len(frames),
        track_len_fraction=float(med / max(len(frames), 1)),
    )


def match_ratio(
    a: np.ndarray,
    b: np.ndarray,
    sr: int = SR_TARGET,
    *,
    polyphonic: bool = False,
    track_fft: int = 0,
    overlap: int = 4,
    max_partials: int = 64,
    rel_threshold_db: float = -50.0,
    max_jump_hz: float = 80.0,
) -> MatchReport:
    """
    Energy-weighted fraction of each source's partials that find a partner.

    Unmatched partials do not morph — they fade in or out with alpha, which is a
    crossfade per partial. So this is a ceiling on how much of the sound the
    partial model can actually morph, independent of how good the pairing is.

    `imbalance` matters as much as the ratio: a pair with 4 partials against 40
    has 36 with no possible partner, and no correspondence policy fixes that.
    """
    kw = dict(track_fft=track_fft, overlap=overlap, max_partials=max_partials,
              rel_threshold_db=rel_threshold_db, max_jump_hz=max_jump_hz)
    _fa, ta, _, _ = _analyse(a, sr, **kw)
    _fb, tb, _, _ = _analyse(b, sr, **kw)
    if not ta or not tb:
        return MatchReport(partial_count_a=len(ta), partial_count_b=len(tb))

    if polyphonic:
        matched, un_a, un_b = match_tracks_polyphonic(ta, tb)
    else:
        matched, un_a, un_b = match_tracks(ta, tb)

    def strength(t):
        return float(sum(p.amp ** 2 for p in t.points))

    tot_a = sum(strength(t) for t in ta) or 1e-30
    tot_b = sum(strength(t) for t in tb) or 1e-30
    m_a = sum(strength(m[0]) for m in matched)
    m_b = sum(strength(m[1]) for m in matched)
    return MatchReport(
        matched_pairs=len(matched),
        unmatched_a=len(un_a),
        unmatched_b=len(un_b),
        match_ratio_a=float(np.clip(m_a / tot_a, 0.0, 1.0)),
        match_ratio_b=float(np.clip(m_b / tot_b, 0.0, 1.0)),
        partial_count_a=len(ta),
        partial_count_b=len(tb),
    )


@dataclass
class TravelReport:
    """How much of the oscillator bank actually MOVES, rather than fading."""
    matched_pairs: int = 0
    unmatched_a: int = 0
    unmatched_b: int = 0
    slots_both_alive: int = 0      # (pair, control block) samples with both ends live
    slots_one_alive: int = 0       # exactly one end live — where matched travel bites
    slots_silent: int = 0
    energy_moved: float = 0.0      # fraction of bank energy matched travel relocates
    median_shift_cents: float = 0.0
    mean_shift_cents: float = 0.0  # energy-weighted
    max_shift_cents: float = 0.0

    @property
    def verdict(self) -> str:
        if self.energy_moved >= 0.5:
            return ('most of the bank was standing still and now travels — '
                    'expect an audible change F21 metrics cannot see')
        if self.energy_moved >= 0.15:
            return 'a meaningful minority of the bank now travels'
        return 'the bank was already gliding; matched travel changes little here'


def travel_census(
    a: np.ndarray,
    b: np.ndarray,
    sr: int = SR_TARGET,
    *,
    alpha: float = 0.5,
    track_fft: int = 0,
    overlap: int = 4,
    max_partials: int = 64,
    rel_threshold_db: float = -50.0,
    max_jump_hz: float = 80.0,
    correspondence: str = 'consensus',
    ctrl_hop: int = 0,
) -> TravelReport:
    """
    What matched travel changes, measured where the envelope metrics cannot see it.

    WHY THIS IS NOT REDUNDANT WITH `match_ratio`. That counts partials with no
    partner. This counts matched pairs whose partner is not SOUNDING right now —
    a different and, on chaotic material, far larger population. On
    bellbirds--water, 61 of 64 tracks are matched (so `match_ratio` reads as
    healthy) while only 377 of 63074 pair-blocks have both ends alive. The pair
    was corresponded and still rendered as a crossfade.

    AND WHY IT IS NOT REDUNDANT WITH THE ENVELOPE DISTANCE. `->transport` on the
    render's median cepstral envelope moved 5.25 -> 5.25 dB when matched travel was
    switched on for that pair — a flat no-op — while this census says 84.5% of
    bank energy started travelling, by a median 440 cents. Both are true. A
    median spectrum liftered at 800 Hz cannot resolve a third of an octave on the
    8% of control blocks where the bank is sounding at all, and the residual
    carries 80% of that render. This is the same lesson as `temporal_fidelity`:
    a time-averaged statistic cannot see a per-partial behaviour change, so it
    must not be used to conclude one did not happen.

    Analysis-side only — no synthesis — so it is cheap enough to run before a
    render. Returns a report; `energy_moved` is the number to read.
    """
    kw = dict(track_fft=track_fft, overlap=overlap, max_partials=max_partials,
              rel_threshold_db=rel_threshold_db, max_jump_hz=max_jump_hz)
    _fa, ta, a_fft, _ = _analyse(a, sr, **kw)
    _fb, tb, _, _ = _analyse(b, sr, **kw)
    if not ta or not tb:
        return TravelReport(unmatched_a=len(ta), unmatched_b=len(tb))

    matched, un_a, un_b = match_tracks(ta, tb, policy=correspondence)
    rep = TravelReport(matched_pairs=len(matched),
                       unmatched_a=len(un_a), unmatched_b=len(un_b))
    if not matched:
        return rep

    n_an = max(len(_fa), len(_fb))
    hop = int(ctrl_hop) if ctrl_hop else _CTRL_HOP
    out_n = max(len(a), len(b))
    n_ctrl = max(1, int(np.ceil(out_n / max(hop, 1))))
    life = dict(enforce_lifetime=True, fade_frames=_LIFETIME_FADE_FRAMES)

    e_all = 0.0
    e_moved = 0.0
    shifts: List[Tuple[float, float]] = []
    for c in range(n_ctrl):
        frame_f = ((c + 0.5) * hop / max(out_n, 1)) * max(n_an - 1, 0)
        for tr_a, tr_b in matched:
            pa = _interp_track_at_frame(tr_a, frame_f, **life)
            pb = _interp_track_at_frame(tr_b, frame_f, **life)
            if pa is None and pb is None:
                rep.slots_silent += 1
                continue
            if pa is not None and pb is not None:
                rep.slots_both_alive += 1
            else:
                rep.slots_one_alive += 1
            gh_a = (_interp_track_at_frame(tr_a, frame_f, enforce_lifetime=False)
                    if pa is None else None)
            gh_b = (_interp_track_at_frame(tr_b, frame_f, enforce_lifetime=False)
                    if pb is None else None)
            f_plain, amp = _blend_matched(pa, pb, alpha)
            f_travel, _ = _blend_matched(pa, pb, alpha, travel=True,
                                         ghost_a=gh_a, ghost_b=gh_b)
            if amp <= 1e-12:
                continue
            e_all += amp ** 2
            if f_plain > 1e-3 and f_travel > 1e-3:
                d = abs(1200.0 * float(np.log2(f_travel / f_plain)))
                if d > 1.0:            # below a cent is not a move
                    shifts.append((d, amp ** 2))
                    e_moved += amp ** 2

    rep.energy_moved = float(e_moved / e_all) if e_all > 0 else 0.0
    if shifts:
        cents = np.array([c for c, _ in shifts], dtype=np.float64)
        wts = np.array([w for _, w in shifts], dtype=np.float64)
        rep.median_shift_cents = float(np.median(cents))
        rep.mean_shift_cents = float(np.sum(cents * wts) / max(np.sum(wts), 1e-30))
        rep.max_shift_cents = float(np.max(cents))
    return rep


@dataclass
class PairDiagnosis:
    """Combined prediction for one source pair."""
    label: str = ''
    cap_a: CaptureReport = field(default_factory=CaptureReport)
    cap_b: CaptureReport = field(default_factory=CaptureReport)
    match: MatchReport = field(default_factory=MatchReport)

    # DELIBERATELY NO COMPOSITE SCORE.
    #
    # The first version of this class had `morphable_fraction`, the mean of
    # capture x match across the two sides. It reported "PARTIAL should be strong
    # here" for ALL FIVE test pairs, including running water against a bellbirds
    # field recording. Two reasons it failed, both instructive:
    #
    #   * It ignored track stability, which the measurements show is the actual
    #     discriminator. Capture ratio is 0.90-0.99 for nearly every real source,
    #     including noise, because a noise spectrum is full of local maxima that
    #     peak-pick and track happily — just not the SAME peaks frame to frame.
    #   * match_ratio for the SMALLER track set is ~1.000 by construction:
    #     match_tracks iterates A's tracks and claims the nearest unused B, so the
    #     smaller side is fully consumed and its ratio carries no information.
    #     Averaging the two sides washed out the informative one.
    #
    # A single number invites exactly the false confidence it produced. Read the
    # three measurements below as MINIMA across the two sources, with stability
    # leading.

    @property
    def stability(self) -> float:
        """Shorter-lived of the two sources' median track lifetimes, 0..1.

        THE leading indicator. A track that exists for 13% of the render cannot
        morph across it; it is born, matched to whatever is nearby, and dies.
        """
        return min(self.cap_a.track_len_fraction, self.cap_b.track_len_fraction)

    @property
    def matched(self) -> float:
        """Worse of the two match ratios — the informative side (see note above)."""
        return min(self.match.match_ratio_a, self.match.match_ratio_b)

    @property
    def captured(self) -> float:
        return min(self.cap_a.capture_ratio, self.cap_b.capture_ratio)

    def summary(self) -> str:
        return (f'stability={self.stability:.2f} matched={self.matched:.2f} '
                f'captured={self.captured:.2f} imbalance={self.match.imbalance:.2f}x')


def diagnose_pair(a: np.ndarray, b: np.ndarray, sr: int = SR_TARGET,
                  label: str = '', **kw) -> PairDiagnosis:
    return PairDiagnosis(
        label=label,
        cap_a=capture_ratio(a, sr, **kw),
        cap_b=capture_ratio(b, sr, **kw),
        match=match_ratio(a, b, sr, **kw),
    )
