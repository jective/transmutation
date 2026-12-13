# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Which partial of A becomes which partial of B — a pluggable lane, like the
residual.

WHY THIS EXISTS. A partial-tracking morph is only as good as its pairing. A
matched pair GLIDES: 220 Hz travels to 330 Hz and you hear one note move. An
unmatched partial CROSSFADES: it fades out at (1-alpha) while the other source's
fades in at alpha, and you hear both. So correspondence decides, per partial,
whether the morph morphs.

Measured on the owner's material, energy-weighted fraction of each side's partial
energy that finds a partner under the shipped rule:

    pair               match_a   match_b   pairs   unmatched_b   imbalance
    strings-close       1.000     0.586      8          8          2.00x
    clar-waterphone     0.927     0.333      8          9          1.70x
    7-bellbirds         0.476     0.425      9         38          3.62x

Two thirds of the waterphone's partial energy has no partner. Some of that is
structural — 9 tracks against 17 means 8 cannot pair no matter what — but WHICH
eight get dropped is a policy choice, and the shipped rule makes it by accident.

CORRESPONDENCE IS BLIND TO TIME.

`match_tracks` pairs tracks by median frequency over the WHOLE render, with no
regard for whether the two tracks ever coexist. That was harmless when the bank
held every track alive forever: both sides were always sounding, so every
matched pair always fused. Once tracks have lifetimes it breaks, and measurement
says how badly — strength-weighted share of matched energy in pairs whose frame
spans do not intersect AT ALL:

    7-bellbirds        69%        median overlap 0.000
    water-bellbirds    67%        median overlap 0.000
    strings-close       0%        median overlap 1.000
    clar-waterphone     0%        median overlap 0.997

For the bellbirds pairs two thirds of "matched" is a pair that emits A's
frequency early and B's late — a sequential crossfade wearing a matched pair's
clothes. The other two overlap totally but have asymmetric LIFETIMES
(stringplatf 0.99 against AT_string_twang 0.41; bass clarinet 1.00 against
waterphone 0.29), so the pair spends most of the render emitting the
longer-lived side alone. Same defect, two shapes.

Comment rot, fixed here. `match_tracks`' docstring claimed equal-rank
pairing ("a 440 Hz A-partial must mate with the 587 Hz B-partial") and the code
did greedy nearest-in-log-frequency with a two-octave tolerance. Those are
different algorithms with different failure modes: nearest-log leaves the
fundamental unmatched when the interval is wide, equal-rank never does but will
happily pair unrelated partials when the counts differ. Both are now named
policies you can select and measure, rather than one pretending to be the other.

POLICIES
  'nearest_log'      the shipped rule, preserved exactly — greedy nearest in
                     log frequency, A's tracks claim B's in ascending order
  'equal_rank'       sort both by frequency, pair 1st<->1st, 2nd<->2nd.
                     Guarantees the fundamentals mate.
  'harmonic_number'  pair by harmonic index against each side's own f0, so
                     harmonic 3 of A mates with harmonic 3 of B whatever the
                     interval
  'hungarian'        global minimum-cost assignment (scipy linear_sum_assignment)
                     over a cost that can include interval, temporal overlap and
                     track strength
  'monotone'         global minimum cost SUBJECT TO PRESERVING ORDER, by dynamic
                     programming. Costs the same terms as hungarian and cannot
                     cross partials — see the note below on why that matters

WHY MONOTONE, AND WHY MINIMUM-SUM ALONE IS THE WRONG OBJECTIVE. Measured on the
synthetic fifth, `hungarian` scored WORSE than the greedy rule it was meant to
beat: ghost dominance 138.9 against 195.1, roughness 0.035 against 0.001 — with
the same pair count and the same energy-weighted match ratios. Same totals,
different pairing.

The reason is that minimising the SUM of log-frequency distances does not require
the assignment to preserve order. Take A = 220/440/660 against B = 330/660/990.
Pairing each rung to the rung above it costs 0.585 octaves three times, total
1.755. But pairing 660<->660 costs nothing, and 440<->990 plus 220<->330 costs
1.170 — total 1.755 again. An exact tie, broken arbitrarily, and the second
pairing contains a partial that DOES NOT MOVE at any alpha. A stationary partial
is the "you hear both" tell this algorithm exists to remove.

Greedy nearest-log avoided that by accident: iterating A in ascending frequency
and claiming the nearest free B tends to preserve order on a clean ladder. That
accident is the only reason the shipped rule beat a globally optimal one.

So order preservation is a CONSTRAINT, not a preference, and a constrained
optimum wants dynamic programming rather than Hungarian — the same shape as DTW.
`monotone` gets global optimality and no crossings at once, which is why it, and
not `hungarian`, is the default.

DESIGN NOTE — why plain descriptors. This module never imports PartialTrack.
`engine/algorithms/partial.py` imports this at call time, so a reverse import
would be a cycle; more usefully, a policy that operates on (index, frequency,
strength, frame span, f0) can be tested exhaustively without building an STFT.
The caller maps returned index pairs back onto its own objects.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

POLICIES = ('nearest_log', 'equal_rank', 'harmonic_number', 'hungarian',
            'monotone', 'consensus')

# Cost of a pair that never coexists, in the same units as the frequency term
# (octaves). 1.0 means "no temporal overlap is as bad as being an octave apart",
# which is the scale at which the shipped two-octave gate already operates.
_DEFAULT_OVERLAP_WEIGHT = 1.0


@dataclass(frozen=True)
class TrackDesc:
    """
    What a correspondence policy needs to know about one partial track.

    `first_frame`/`last_frame` are inclusive, on the ANALYSIS frame grid — the
    same grid `_interp_track_at_frame` reads, which is what makes the overlap term
    mean the same thing here as lifetime does there.
    """
    index: int
    freq_hz: float
    strength: float = 1.0
    first_frame: int = 0
    last_frame: int = 0
    voice_f0: float = 0.0

    @property
    def n_frames(self) -> int:
        return max(1, self.last_frame - self.first_frame + 1)


@dataclass
class Correspondence:
    """
    The pairing, plus enough context to explain and to edit it.

    Serialisable on purpose so the pairing can be edited
    and replayed. A morph you can re-run from a
    recorded pairing is the difference between an effect and an instrument.
    """
    pairs: List[Tuple[int, int]] = field(default_factory=list)
    unmatched_a: List[int] = field(default_factory=list)
    unmatched_b: List[int] = field(default_factory=list)
    policy: str = 'nearest_log'
    costs: List[float] = field(default_factory=list)
    overlaps: List[float] = field(default_factory=list)

    @property
    def n_pairs(self) -> int:
        return len(self.pairs)

    @property
    def total_cost(self) -> float:
        return float(sum(self.costs)) if self.costs else 0.0

    @property
    def mean_overlap(self) -> float:
        """Unweighted mean temporal overlap of the pairs. 0 means none coexist."""
        return float(np.mean(self.overlaps)) if self.overlaps else 0.0

    def zero_overlap_fraction(self) -> float:
        """Share of pairs that never coexist."""
        if not self.overlaps:
            return 0.0
        return float(np.mean(np.asarray(self.overlaps) <= 0.0))

    def to_dict(self) -> dict:
        return {
            'policy': self.policy,
            'pairs': [
                {'a': int(ia), 'b': int(ib),
                 'cost': float(c), 'overlap': float(o)}
                for (ia, ib), c, o in zip(self.pairs, self.costs, self.overlaps)
            ],
            'unmatched_a': [int(i) for i in self.unmatched_a],
            'unmatched_b': [int(i) for i in self.unmatched_b],
            'n_pairs': self.n_pairs,
            'total_cost': round(self.total_cost, 6),
            'mean_overlap': round(self.mean_overlap, 4),
            'zero_overlap_fraction': round(self.zero_overlap_fraction(), 4),
        }


# ── Cost terms ────────────────────────────────────────────────────────────────

def overlap_fraction(x: TrackDesc, y: TrackDesc) -> float:
    """
    Temporal overlap of two tracks as a fraction of the SHORTER one.

    Normalising by the shorter track is the question a listener asks: a 30-frame
    track fully inside a 250-frame one is completely accompanied (1.0), even
    though it covers only 12% of the long one. Normalising by the longer track
    would score that pair 0.12 and reject a perfectly good match.
    """
    inter = (min(x.last_frame, y.last_frame)
             - max(x.first_frame, y.first_frame) + 1)
    if inter <= 0:
        return 0.0
    return float(inter) / float(min(x.n_frames, y.n_frames))


def interval_octaves(x: TrackDesc, y: TrackDesc) -> float:
    """Absolute frequency distance in octaves. Inf if either is unusable."""
    if x.freq_hz < 1e-3 or y.freq_hz < 1e-3:
        return float('inf')
    return float(abs(np.log2(y.freq_hz / x.freq_hz)))


def harmonic_number(freq: float, f0: float, *, tol_cents: float = 35.0) -> Optional[int]:
    """Harmonic index k where freq ~= k*f0, else None. Mirrors partial.py's rule."""
    if f0 < 1e-3 or freq < 1e-3:
        return None
    k = int(round(freq / f0))
    if k < 1:
        return None
    cents = 1200.0 * abs(np.log2(freq / (k * f0)))
    return k if cents <= tol_cents else None


def pair_cost(
    x: TrackDesc,
    y: TrackDesc,
    *,
    overlap_weight: float = _DEFAULT_OVERLAP_WEIGHT,
    strength_weight: float = 0.0,
    max_strength: float = 1.0,
    ratio: Optional[float] = None,
) -> float:
    """
    Cost of pairing x with y. Lower is better. Units are octaves throughout.

    `ratio` is the consensus transposition in octaves. When given, the frequency
    term is the DEVIATION from it rather than the raw interval — the difference
    that decides whether this module fuses or not. Minimising raw interval rewards
    a partial for not moving, since a stationary pair costs zero; deviation from a
    consensus ratio penalises exactly that, unless the two sources really are at
    the same pitch, in which case ratio ~= 0 and stationary is correct.

    The strength term is a BONUS (negative cost) rather than a penalty, and it
    exists for the imbalanced case. When A has 9 tracks and B has 17, exactly 8 of
    B's cannot pair; the assignment then decides which, and without this term it
    decides on frequency proximity alone — happily spending a loud B partial on a
    quiet A one and dropping a louder B. It is left at 0.0 by default because
    measured at any weight large enough to matter it overrides correct frequency
    pairings; `monotone` expresses the same preference safely, as a skip cost.
    """
    raw = interval_octaves(x, y)
    if not np.isfinite(raw):
        return float('inf')
    if ratio is None:
        cost = raw
    else:
        cost = float(abs(np.log2(y.freq_hz / x.freq_hz) - ratio))
    if overlap_weight:
        cost += overlap_weight * (1.0 - overlap_fraction(x, y))
    if strength_weight and max_strength > 0.0:
        s = 0.5 * (min(x.strength, max_strength) + min(y.strength, max_strength))
        cost -= strength_weight * (s / max_strength)
    return float(cost)


# ── Policies ──────────────────────────────────────────────────────────────────

def _finish(
    pairs: List[Tuple[int, int]],
    a: Sequence[TrackDesc],
    b: Sequence[TrackDesc],
    policy: str,
    *,
    min_overlap: float = 0.0,
    cost_kw: Optional[dict] = None,
) -> Correspondence:
    """
    Common tail: drop pairs below the overlap floor, then record costs, overlaps
    and whoever is left over.

    `min_overlap` is applied HERE, once, for every policy — so selecting a policy
    and requiring coexistence are independent choices rather than a matrix of
    special cases.

    TWO INDEX SPACES, translated here on purpose. Policies work POSITIONALLY over
    the descriptor sequences, because that is what a cost matrix indexes. But a
    descriptor's `index` is its slot in the CALLER's track list, and
    `describe_tracks` skips empty tracks, so the two spaces diverge the moment one
    track has no points. Everything a caller sees — `pairs`, `unmatched_a`,
    `unmatched_b` — is therefore in `index` space, so `tracks[i]` is always the
    right lookup. This is the same class of bug as the mask-grid mismatch, and
    the same fix: convert at one boundary rather than assuming the spaces agree.
    """
    kw = dict(cost_kw or {})
    kept: List[Tuple[int, int]] = []
    costs: List[float] = []
    overlaps: List[float] = []
    for ia, ib in pairs:
        x, y = a[ia], b[ib]
        ov = overlap_fraction(x, y)
        if min_overlap > 0.0 and ov < min_overlap:
            continue
        c = pair_cost(x, y, **kw)
        # An infinite cost means the pair is not physically pairable — a zero or
        # negative frequency. The cost-based policies gate that out themselves;
        # `equal_rank` pairs by POSITION and would otherwise return it, so the
        # check belongs here, once, where every policy passes through.
        if not np.isfinite(c):
            continue
        kept.append((x.index, y.index))
        costs.append(c)
        overlaps.append(ov)

    used_a = {ia for ia, _ in kept}
    used_b = {ib for _, ib in kept}
    return Correspondence(
        pairs=kept,
        unmatched_a=[t.index for t in a if t.index not in used_a],
        unmatched_b=[t.index for t in b if t.index not in used_b],
        policy=policy,
        costs=costs,
        overlaps=overlaps,
    )


def nearest_log(
    a: Sequence[TrackDesc],
    b: Sequence[TrackDesc],
    *,
    max_rel_dist: float = 2.0,
    min_overlap: float = 0.0,
) -> Correspondence:
    """
    The shipped rule, preserved exactly: A's tracks in ascending frequency order
    each claim the nearest unused B track in log frequency, gated at
    `max_rel_dist` octaves.

    Kept selectable rather than replaced, because it is what every measurement
    before this module was taken against. Its weakness is order dependence — an
    early, quiet A track can consume the B partial a later, louder one needed.
    """
    order_a = sorted(range(len(a)), key=lambda i: (a[i].freq_hz, a[i].index))
    order_b = sorted(range(len(b)), key=lambda j: (b[j].freq_hz, b[j].index))
    used_b: set = set()
    pairs: List[Tuple[int, int]] = []

    for i in order_a:
        best_j = -1
        best = float('inf')
        for j in order_b:
            if j in used_b:
                continue
            d = interval_octaves(a[i], b[j])
            if d < best:
                best = d
                best_j = j
        if best_j >= 0 and best <= max_rel_dist:
            pairs.append((i, best_j))
            used_b.add(best_j)

    return _finish(pairs, a, b, 'nearest_log', min_overlap=min_overlap,
                   cost_kw={'overlap_weight': 0.0})


def equal_rank(
    a: Sequence[TrackDesc],
    b: Sequence[TrackDesc],
    *,
    min_overlap: float = 0.0,
) -> Correspondence:
    """
    Sort both sides by frequency and pair equal ranks: 1st<->1st, 2nd<->2nd.

    The fundamentals
    ALWAYS mate however wide the interval, which is precisely the case where
    nearest-log fails — with A at 220 and B at 880, nearest-log pairs A's
    fundamental with B's fundamental only if nothing closer is free, and often
    something is. Its vice is that it pairs by position, so unequal partial counts
    shift every rank above the mismatch.
    """
    order_a = sorted(range(len(a)), key=lambda i: (a[i].freq_hz, a[i].index))
    order_b = sorted(range(len(b)), key=lambda j: (b[j].freq_hz, b[j].index))
    pairs = list(zip(order_a, order_b))
    return _finish(pairs, a, b, 'equal_rank', min_overlap=min_overlap,
                   cost_kw={'overlap_weight': 0.0})


def harmonic_number_policy(
    a: Sequence[TrackDesc],
    b: Sequence[TrackDesc],
    *,
    tol_cents: float = 35.0,
    min_overlap: float = 0.0,
) -> Correspondence:
    """
    Pair by harmonic index against each side's OWN fundamental, so harmonic 3 of A
    mates with harmonic 3 of B whatever the interval between them.

    This is the musically correct pairing when both sources are harmonic and their
    f0s are known, and it is the only policy here that is invariant to the
    interval. It degrades to matching nothing when `voice_f0` is unset or the
    material is inharmonic — deliberately, since inventing a harmonic number for a
    waterphone partial would be worse than leaving it to crossfade.
    """
    by_h_a: Dict[int, int] = {}
    by_h_b: Dict[int, int] = {}
    for i, t in enumerate(a):
        h = harmonic_number(t.freq_hz, t.voice_f0, tol_cents=tol_cents)
        if h is not None and h not in by_h_a:
            by_h_a[h] = i
    for j, t in enumerate(b):
        h = harmonic_number(t.freq_hz, t.voice_f0, tol_cents=tol_cents)
        if h is not None and h not in by_h_b:
            by_h_b[h] = j
    pairs = [(by_h_a[h], by_h_b[h]) for h in sorted(set(by_h_a) & set(by_h_b))]
    return _finish(pairs, a, b, 'harmonic_number', min_overlap=min_overlap,
                   cost_kw={'overlap_weight': 0.0})


def hungarian(
    a: Sequence[TrackDesc],
    b: Sequence[TrackDesc],
    *,
    max_rel_dist: float = 2.0,
    overlap_weight: float = _DEFAULT_OVERLAP_WEIGHT,
    strength_weight: float = 0.0,
    min_overlap: float = 0.0,
    max_cost: float = float('inf'),
) -> Correspondence:
    """
    Global minimum-cost assignment over the full cost matrix.

    The point is that it is GLOBAL. Greedy nearest-log commits to each pair as it
    meets it, so one bad early choice cascades; the assignment considers every
    pairing at once and minimises total cost, which is what makes the temporal-
    overlap and strength terms actually bite. With overlap_weight > 0 a pair that
    never coexists costs a full octave, so the assignment will prefer almost any
    coexisting alternative.

    Falls back to `nearest_log` if scipy.optimize is unavailable, so this module
    never becomes a hard dependency for a shipped algorithm.
    """
    if not a or not b:
        return _finish([], a, b, 'hungarian', min_overlap=min_overlap)
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:
        out = nearest_log(a, b, max_rel_dist=max_rel_dist, min_overlap=min_overlap)
        out.policy = 'hungarian(fallback:nearest_log)'
        return out

    max_strength = max([t.strength for t in a] + [t.strength for t in b] + [1e-30])
    kw = dict(overlap_weight=overlap_weight, strength_weight=strength_weight,
              max_strength=max_strength)

    n, m = len(a), len(b)
    # A finite stand-in for "forbidden", because linear_sum_assignment rejects inf
    # on an infeasible matrix. Anything above the gate is dropped after the solve.
    big = 1e6
    cost = np.full((n, m), big, dtype=np.float64)
    for i in range(n):
        for j in range(m):
            if interval_octaves(a[i], b[j]) > max_rel_dist:
                continue
            c = pair_cost(a[i], b[j], **kw)
            if np.isfinite(c):
                # Coupled i*j tie-break, the determinism trick NMF already uses:
                # equal costs must resolve the same way on every run and on every
                # machine, or a morph is not reproducible.
                cost[i, j] = c + 1e-9 * (i * m + j)

    rows, cols = linear_sum_assignment(cost)
    pairs: List[Tuple[int, int]] = []
    for i, j in zip(rows, cols):
        c = float(cost[i, j])
        if c >= big or c > max_cost:
            continue
        pairs.append((int(i), int(j)))

    return _finish(pairs, a, b, 'hungarian', min_overlap=min_overlap, cost_kw=kw)


def consensus_ratio(
    a: Sequence[TrackDesc],
    b: Sequence[TrackDesc],
    *,
    max_rel_dist: float = 2.0,
    bins_per_octave: int = 48,
) -> Tuple[float, float]:
    """
    The single transposition that best explains the two partial sets.
    Returns (ratio_in_octaves, sharpness).

    WHY A CONSENSUS RATIO IS THE RIGHT ANCHOR. Two harmonic ladders with
    fundamentals f0a and f0b relate by ONE constant ratio: harmonic k sits at
    k*f0a and k*f0b, so log2(fb/fa) = log2(f0b/f0a) for every correctly paired
    rung, independent of k. A correct alignment therefore shows up as a SPIKE in
    the distribution of pairwise log-ratios — the true ratio occurs once per
    harmonic, while every wrong ratio occurs about once. So the mode of that
    distribution is the alignment, and finding it costs one pass.

    Weighted by min(strength) per candidate pair, so quiet spurious peaks cannot
    outvote the ladder.

    SHARPNESS IS AN ENRICHMENT FACTOR, not a 0..1 score, and getting there took
    two wrong answers worth recording.

    First attempt was the raw share of weight in the winning bin. That has a
    ceiling set by ladder length rather than by alignment quality — a perfect
    n-against-m ladder puts exactly min(n,m) of its candidate pairs at the true
    ratio, so the raw share maxes out near 1/max(n,m), i.e. 0.125 for two
    8-harmonic ladders. It reads like a 0..1 quality score and is not one; it made
    me write a threshold of 0.2 that a perfect unison could not reach.

    Second attempt divided by that ceiling. Measured, it saturated: 1.00 for the
    unison, the fifth, the octave AND for two unrelated noise bands and running
    water against bellbirds. A number that reports maximum confidence for material
    with no transposition in it is worse than no number.

    So: sharpness = (share of weight in the peak) / (share a UNIFORM spread would
    put there). That is well defined, has no ceiling, and says something precise —
    "the winning ratio holds N times the weight chance would give it". 1.0 means
    indistinguishable from no structure.
    """
    if not a or not b:
        return 0.0, 0.0
    lo, hi = -abs(max_rel_dist), abs(max_rel_dist)
    n_bins = max(1, int(round((hi - lo) * bins_per_octave)))
    hist = np.zeros(n_bins, dtype=np.float64)
    acc = np.zeros(n_bins, dtype=np.float64)
    total = 0.0
    n_cand = 0
    for x in a:
        for y in b:
            d = interval_octaves(x, y)
            if not np.isfinite(d) or d > max_rel_dist:
                continue
            signed = float(np.log2(y.freq_hz / x.freq_hz))
            w = min(x.strength, y.strength)
            k = int((signed - lo) / (hi - lo) * n_bins)
            k = int(np.clip(k, 0, n_bins - 1))
            hist[k] += w
            acc[k] += w * signed
            total += w
            n_cand += 1
    if total <= 0.0 or n_cand == 0:
        return 0.0, 0.0
    # Widen by one bin either side: the true ratio can straddle a bin edge, and a
    # split spike would otherwise lose to a wider spurious cluster.
    smooth = hist.copy()
    smooth[1:] += hist[:-1]
    smooth[:-1] += hist[1:]
    k = int(np.argmax(smooth))
    lo_k, hi_k = max(0, k - 1), min(n_bins - 1, k + 1)
    w_peak = float(np.sum(hist[lo_k:hi_k + 1]))
    if w_peak <= 0.0:
        return 0.0, 0.0
    # Weighted mean INSIDE the peak, so the returned ratio is continuous rather
    # than quantised to the histogram grid.
    ratio = float(np.sum(acc[lo_k:hi_k + 1]) / w_peak)
    # Enrichment over a uniform spread across the same number of bins. See the
    # docstring for the two scalings this replaced and why both were wrong.
    n_peak_bins = float(hi_k - lo_k + 1)
    uniform = n_peak_bins / float(n_bins)
    sharpness = (w_peak / total) / uniform if uniform > 0.0 else 0.0
    return ratio, float(max(sharpness, 0.0))


def monotone(
    a: Sequence[TrackDesc],
    b: Sequence[TrackDesc],
    *,
    max_rel_dist: float = 2.0,
    overlap_weight: float = _DEFAULT_OVERLAP_WEIGHT,
    skip_weight: float = 0.75,
    min_overlap: float = 0.0,
    ratio: Optional[float] = None,
) -> Correspondence:
    """
    Minimum total cost SUBJECT TO PRESERVING ORDER, by dynamic programming.

    `ratio` is the consensus transposition in octaves; when None the frequency
    term is plain distance, which is the objective the measurements condemn — see
    `consensus` below. Kept reachable so the comparison stays runnable.

    Both sides are sorted by frequency and aligned like two sequences: each step
    either pairs the current pair of partials, or skips one side's partial and
    leaves it unmatched. Skipping is what lets the counts differ — 9 A tracks
    against 17 B tracks forces 8 skips — while the order constraint stops the
    solver from ever crossing two partials over one another.

    THE SKIP COST IS WHERE STRENGTH BELONGS. `hungarian` takes strength as a bonus
    on matching, and at any weight large enough to matter it overrides correct
    frequency pairings; measured, it cost the octave fixture its fusion. Here the
    same preference is expressed as the cost of NOT matching a partial:

        skip_cost(t) = max_rel_dist + skip_weight * (t.strength / max_strength)

    The `max_rel_dist` base means any pair inside the gate is cheaper than
    skipping, so nothing is dropped that could have been matched — the gate keeps
    its exact meaning. The strength term then only decides WHICH of the forced
    skips happen, pushing them onto the partials nobody will miss. It cannot
    perturb a pairing that was already feasible, which is precisely the failure
    `hungarian+str` had.
    """
    if not a or not b:
        return _finish([], a, b, 'monotone', min_overlap=min_overlap)

    order_a = sorted(range(len(a)), key=lambda i: (a[i].freq_hz, a[i].index))
    order_b = sorted(range(len(b)), key=lambda j: (b[j].freq_hz, b[j].index))
    n, m = len(order_a), len(order_b)

    max_strength = max([t.strength for t in a] + [t.strength for t in b] + [1e-30])
    kw = dict(overlap_weight=overlap_weight, strength_weight=0.0,
              max_strength=max_strength, ratio=ratio)

    def skip_cost(t: TrackDesc) -> float:
        return max_rel_dist + skip_weight * (min(t.strength, max_strength)
                                             / max_strength)

    inf = float('inf')
    # D[i][j] = best cost having consumed i of A and j of B.
    D = [[inf] * (m + 1) for _ in range(n + 1)]
    # 0 = start, 1 = matched, 2 = skipped A, 3 = skipped B
    back = [[0] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            cur = D[i][j]
            if cur == inf:
                continue
            if i < n and j < m:
                x, y = a[order_a[i]], b[order_b[j]]
                c = pair_cost(x, y, **kw)
                if interval_octaves(x, y) > max_rel_dist or not np.isfinite(c):
                    c = inf
                if c != inf and cur + c < D[i + 1][j + 1]:
                    D[i + 1][j + 1] = cur + c
                    back[i + 1][j + 1] = 1
            if i < n:
                c = cur + skip_cost(a[order_a[i]])
                if c < D[i + 1][j]:
                    D[i + 1][j] = c
                    back[i + 1][j] = 2
            if j < m:
                c = cur + skip_cost(b[order_b[j]])
                if c < D[i][j + 1]:
                    D[i][j + 1] = c
                    back[i][j + 1] = 3

    pairs: List[Tuple[int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        step = back[i][j]
        if step == 1:
            pairs.append((order_a[i - 1], order_b[j - 1]))
            i -= 1
            j -= 1
        elif step == 2:
            i -= 1
        elif step == 3:
            j -= 1
        else:
            break
    pairs.reverse()
    return _finish(pairs, a, b, 'monotone', min_overlap=min_overlap, cost_kw=kw)


def consensus(
    a: Sequence[TrackDesc],
    b: Sequence[TrackDesc],
    *,
    max_rel_dist: float = 2.0,
    overlap_weight: float = _DEFAULT_OVERLAP_WEIGHT,
    skip_weight: float = 0.75,
    min_overlap: float = 0.0,
) -> Correspondence:
    """
    Order-preserving assignment against the consensus transposition. The default.

    Two steps: find the single ratio that best explains both partial sets
    (`consensus_ratio`), then run the monotone DP with cost = deviation from it.
    Order preservation stops crossings; the consensus anchor stops the solver
    preferring partials that do not move.

    MEASURED, why this and not the alternatives. Pair intervals in cents on the
    vibrato fixture, where the correct answer is a constant fourth:

        nearest_log   499  501  502  499  501     total 2502 cents
        monotone      499 -199   +2  +114  +184   total  998 cents

    The monotone alignment is genuinely cheaper under a minimum-distance
    objective, and it contains a partial that moves two cents. That is not a tuning
    problem, it is the objective being wrong: nothing is closer to a partial than
    itself. Against a consensus ratio the same alignment costs 4x more than the
    correct one, so the DP finds the ladder.

    This also explains why a greedy accident beat two globally optimal solvers on
    the synthetic ladders. Greedy nearest-log iterates A ascending and claims the
    nearest free B, which on a clean ladder happens to produce a consistent
    transposition. It was right for a reason it did not encode.

    The consensus is used UNCONDITIONALLY, with no sharpness threshold. There was
    one, and it is gone because it could not be justified: on noise-first material
    where there is genuinely no single transposition, anchoring to the best
    available ratio still beats anchoring to nothing, since a weak ratio penalises
    stationary pairs and plain distance rewards them. Measured on water against
    bellbirds, stationary pairs went 9 -> 0. `consensus_ratio` is public if a
    caller ever wants to gate on sharpness itself.
    """
    ratio, _sharpness = consensus_ratio(a, b, max_rel_dist=max_rel_dist)
    out = monotone(a, b, max_rel_dist=max_rel_dist,
                   overlap_weight=overlap_weight, skip_weight=skip_weight,
                   min_overlap=min_overlap, ratio=ratio)
    out.policy = 'consensus'
    return out


# ── Dispatch ──────────────────────────────────────────────────────────────────

def correspond(
    a: Sequence[TrackDesc],
    b: Sequence[TrackDesc],
    policy: str = 'consensus',
    **kw,
) -> Correspondence:
    """
    Dispatch to a named policy. Unknown names fall back to `nearest_log`, the
    historical behaviour — an unrecognised setting must not silently change how a
    render sounds in some third way.

    Keyword arguments a policy does not accept are dropped rather than raising, so
    one settings dict can be handed to any policy.
    """
    fns = {
        'nearest_log': nearest_log,
        'equal_rank': equal_rank,
        'harmonic_number': harmonic_number_policy,
        'hungarian': hungarian,
        'monotone': monotone,
        'consensus': consensus,
    }
    fn = fns.get(str(policy), nearest_log)
    import inspect
    allowed = set(inspect.signature(fn).parameters)
    return fn(a, b, **{k: v for k, v in kw.items() if k in allowed})


def describe_tracks(tracks) -> List[TrackDesc]:
    """
    Build descriptors from PartialTrack objects.

    Lives here rather than in partial.py so the two never disagree about what a
    descriptor means, and takes anything with the right attributes so tests can
    pass stubs.
    """
    out: List[TrackDesc] = []
    for i, t in enumerate(tracks):
        pts = getattr(t, 'points', None)
        if not pts:
            continue
        out.append(TrackDesc(
            index=i,
            freq_hz=float(t.median_freq),
            strength=float(sum(p.amp ** 2 for p in pts)),
            first_frame=int(pts[0].frame),
            last_frame=int(pts[-1].frame),
            voice_f0=float(getattr(t, 'voice_f0', 0.0) or 0.0),
        ))
    return out
