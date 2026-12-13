# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""One-to-one onset correspondence between a reference grid and an output.

WHY THIS EXISTS
-------------------------------------------------------
`RhythmFollowsAlignedEvents.test_morph_events_land_on_the_leader_grid`
scored rhythm with the FORWARD nearest-neighbour distance alone: for every
detected output onset, the distance to the closest reference onset. That
statistic is minimised by emitting FEWER events. One test substituted a
one-burst signal for a nineteen-burst reference and measured **28 reference
events against 2 output events with a forward mean error of 0.0 ms** — the
assertion passed while eighteen of nineteen events were missing.

A forward-plus-reverse average does not fix it either.
Two nearest-neighbour averages still never establish that each
reference event has its OWN partner. One output event sitting on top of a
cluster of reference events is "near" all of them.

WHAT THIS DOES
--------------
Greedy one-to-one matching inside a tolerance window. Every candidate pair
whose |ref - out| is within tolerance is considered, closest pair first, and
each reference event and each output event is consumed by at most one pair.
What is left over is named: reference events with no partner are `missed`
(deletion), output events with no partner are `extra` (duplication or
invention). Deleting events therefore drives `recall` down and duplicating
them drives `precision` down, so neither direction is free.

`coverage` is the single joint number: matched / max(n_ref, n_out). It is
bounded above by both precision and recall and reaches 1.0 only when the two
event lists are in exact one-to-one correspondence.

`mean_err_ms` describes the MATCHED pairs only, and is therefore meaningful
only alongside the counts — on its own it is the very statistic that rewarded missing events.

Greedy-closest-first is not guaranteed globally optimal the way Hungarian
assignment is, but it is deterministic, O(n log n) in the candidate count,
and exact whenever the tolerance is smaller than half the event spacing —
which is the regime any rhythm assertion should be pinned in anyway.

Units: `ref` and `out` are SAMPLE INDICES (what `engine.transients.
detect_onsets` returns); `tol_ms` and `mean_err_ms` are milliseconds.
"""
from __future__ import annotations

import numpy as np

__all__ = ['match_onsets']


def match_onsets(ref, out, sr: int, tol_ms: float) -> dict:
    """Match output onsets to reference onsets one-to-one within `tol_ms`.

    Parameters
    ----------
    ref : sequence of int
        Reference ("leader") onset positions, in samples. Need not be sorted.
    out : sequence of int
        Onset positions of the signal under test, in samples.
    sr : int
        Sample rate, Hz.
    tol_ms : float
        Half-width of the match window, milliseconds. A reference event and
        an output event may pair only if they are within this many ms.

    Returns
    -------
    dict with keys
        matched       int   number of one-to-one pairs formed
        missed        int   reference events left with no partner (deletion)
        extra         int   output events left with no partner (duplication)
        n_ref, n_out  int   input counts
        recall        float matched / n_ref      (1.0 when nothing is missing)
        precision     float matched / n_out      (1.0 when nothing is spurious)
        coverage      float matched / max(n_ref, n_out)  — joint one-to-one score
        mean_err_ms   float mean |ref - out| over MATCHED pairs (nan if none)
        max_err_ms    float worst matched-pair error (nan if none)
        matched_pairs list  [(ref_sample, out_sample), ...] sorted by ref
        missed_ref    list  unmatched reference samples, sorted
        extra_out     list  unmatched output samples, sorted

    Degenerate inputs: an empty `ref` gives recall 1.0 by convention (there
    was nothing to find) but coverage 0.0 whenever `out` is non-empty, so a
    caller gating on coverage is never handed a free pass. Likewise an empty
    `out` gives precision 1.0 and coverage 0.0.
    """
    r = np.sort(np.asarray(ref, dtype=np.float64).ravel())
    o = np.sort(np.asarray(out, dtype=np.float64).ravel())
    tol = float(tol_ms) * 1e-3 * float(sr)          # tolerance in samples

    n_ref, n_out = int(r.size), int(o.size)

    # Candidate pairs within tolerance, closest first. Ties break on the
    # reference index then the output index so the result is deterministic.
    cands = []
    for i in range(n_ref):
        # np.searchsorted keeps this from being O(n_ref * n_out) on long lists.
        lo = int(np.searchsorted(o, r[i] - tol, side='left'))
        hi = int(np.searchsorted(o, r[i] + tol, side='right'))
        for j in range(lo, hi):
            cands.append((abs(r[i] - o[j]), i, j))
    cands.sort()

    used_r = np.zeros(n_ref, dtype=bool)
    used_o = np.zeros(n_out, dtype=bool)
    pairs, errs = [], []
    for d, i, j in cands:
        if used_r[i] or used_o[j]:
            continue
        used_r[i] = used_o[j] = True
        pairs.append((int(r[i]), int(o[j])))
        errs.append(d / float(sr) * 1000.0)

    pairs.sort()
    matched = len(pairs)
    nan = float('nan')
    return {
        'matched': matched,
        'missed': n_ref - matched,
        'extra': n_out - matched,
        'n_ref': n_ref,
        'n_out': n_out,
        'recall': (matched / n_ref) if n_ref else 1.0,
        'precision': (matched / n_out) if n_out else 1.0,
        'coverage': (matched / max(n_ref, n_out)) if max(n_ref, n_out) else 1.0,
        'mean_err_ms': float(np.mean(errs)) if errs else nan,
        'max_err_ms': float(np.max(errs)) if errs else nan,
        'matched_pairs': pairs,
        'missed_ref': [int(v) for v in r[~used_r]],
        'extra_out': [int(v) for v in o[~used_o]],
    }
