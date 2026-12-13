# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
"""Named XY-pad automation paths for the 4-way morph.

Owner request 2026-08-13: "4way has none so youll need to add 4way preset
functions that scale with length of time."

2-way has `_MSEG_PRESETS` (one envelope, one axis). 4-way motion is TWO MSEG
envelopes — `engine.xy_envelopes.x` and `.y` — each mapping normalised render
time to one pad axis. A path preset is therefore a pair of envelopes, not a
curve, and this module is the only place that knows how to build one.

**They scale with render length by construction.** Both envelopes are in
NORMALISED time (x = 0..1 of the render), which is what `morph.py::_build_mseg`
consumes — it resamples to `n_fr` frames whatever the length is. So "rests at
centre for 5% of the render length" is literally 5% of the envelope, and a 3 s
and a 300 s render trace the same shape at different speeds. Nothing here reads
`state.length`, and nothing should: the moment a path is authored in seconds it
stops being a preset and becomes a recording.

CORNER CONVENTION — taken from `algorithms/base.py`, which documents it as the
convention `_leader_passes` and `stft.morph4` already share:

        a = (0, 0)   b = (1, 0)
        c = (0, 1)   d = (1, 1)

and the UI places A top-left, B top-right, C bottom-left, D bottom-right, so
pad-y = 0 is the TOP row. Read every path below with that picture in mind:
A→B is along the top edge, A→C is down the left edge.

⚠ Do not re-derive these coordinates anywhere else. `morph.py::corner_weights`
computes `a=(1-x)(1-y), b=x(1-y), c=(1-x)y, d=xy` from the same convention, and
`base.py::corner_weights_xy` computes it a second time for the true-4-way
engines; a further copy is how the pad and the render come to disagree, which is
this project's most-repeated defect.

⚠ The `CORNERS` literal below is a RESTATEMENT of that convention, not an
import — `base.py` exposes the weight function, not the coordinates. It is held
to the others by `tests/test_true_4way.py::test_corners_and_centre`, which reads
these very pairs and asserts `corner_weights_xy(*CORNERS[k])[k] == 1.0`. If you
move a coordinate here, that test fails; that is the only thing keeping the
three copies honest.
"""
from __future__ import annotations

CORNERS = {
    'a': (0.0, 0.0),
    'b': (1.0, 0.0),
    'c': (0.0, 1.0),
    'd': (1.0, 1.0),
}
CENTRE = (0.5, 0.5)

# `ui_routes._MSEG_MAX_SEGMENTS` is 64 and `_sanitize_mseg_segments` DOWNSAMPLES
# anything longer — endpoint-preserving, but it would still quietly reshape a
# spiral. Everything here stays under the cap on purpose; the guard test pins it
# so a future path cannot silently lose its middle.
MAX_POINTS = 64

# Fraction of each leg spent holding still on the corner it starts from.
_CORNER_DWELL = 0.10
# Path fractions treated as "the morph" — the middle of a leg, where both
# sources are actually mixed — and the share of the leg's travel time they get.
_MID_LO, _MID_HI = 0.40, 0.60
_MID_TIME = 0.44
# Owner: "rests at centre for 5% of the render length".
_CENTRE_REST = 0.05


def _lerp(p0, p1, f):
    return (p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f)


def _smoothstep(t):
    """Ease in and out. Zero velocity at both ends, which is what "start slow"
    and "ends slow" mean once you stop hand-waving."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _corner_walk(keys):
    """A straight-line walk through named corners, equal time per leg.

    Owner spec: "an equal amount of time to travel between each corner with a
    brief slow down of the automation movement in each corner and slower travel
    at 40-60 % between each (slowing down a bit for the main 'morph of the 2
    sounds)".

    Two hesitations per leg, and they mean different things. The corner dwell
    holds you on a PURE source. The 40-60 % stretch holds you in the BLEND —
    the point of a morph — so it gets 44 % of the leg's travel time for 20 % of
    its distance, roughly 3x slower than the run-in and run-out.
    """
    pts = [CORNERS[k] for k in keys]
    n_legs = len(pts) - 1
    leg = 1.0 / n_legs
    # Split the non-middle travel time either side of the slow stretch, in
    # proportion to the distance each covers, so the run-in and run-out are the
    # same speed as each other.
    run_in_d, run_out_d = _MID_LO, 1.0 - _MID_HI
    fast = 1.0 - _MID_TIME
    pre = fast * (run_in_d / (run_in_d + run_out_d))
    out = [(0.0,) + pts[0]]
    for i in range(n_legs):
        p0, p1 = pts[i], pts[i + 1]
        t0 = i * leg
        dwell = _CORNER_DWELL * leg
        travel = leg - dwell
        # End of the hold on p0. (The ARRIVAL at p0 was emitted by the previous
        # leg, or is the t=0 point — emitting a second key at the same time
        # would be deduped away by the sanitizer and the hold would vanish.)
        out.append((t0 + dwell,) + p0)
        for frac_t, frac_u in ((pre, _MID_LO),
                               (pre + _MID_TIME, _MID_HI),
                               (1.0, 1.0)):
            out.append((t0 + dwell + frac_t * travel,) + _lerp(p0, p1, frac_u))
    return out


def _square_perimeter(u):
    """Position on the A→B→D→C→A loop. `u` is in turns; 0.25 per edge.

    A→B→D→C is the owner's stated ordering, which on the pad is: across the
    top, down the right, back across the bottom, up the left. One turn returns
    to A.
    """
    ring = [CORNERS['a'], CORNERS['b'], CORNERS['d'], CORNERS['c'], CORNERS['a']]
    seg = (u % 1.0) * 4.0
    i = min(int(seg), 3)
    return _lerp(ring[i], ring[i + 1], seg - i)


def _spiral(loops, inward, n=52):
    """Square spiral between the corner ring and the centre.

    The angular part is the same A→B→D→C ordering as `_corner_walk`; the radial
    part slides the whole ring toward (or away from) the centre, so it is a
    spiral over the FOUR SOURCES rather than a circle — every lap passes each
    corner closer to (or further from) the four-way blend at the middle.

    `_smoothstep` on the travel phase gives "start slow ... slows down as it
    reaches the centre" for the inward form, and "starts slow, ends slow" for
    the outward one. The centre rest is a real hold, not an artefact of the
    easing: at the centre all four sources are equally weighted, and 5 % of the
    render sitting there is the only moment the pad can express that.
    """
    move = 1.0 - _CENTRE_REST
    out = []
    for i in range(n):
        frac = i / float(n - 1)
        t = frac * move if inward else _CENTRE_REST + frac * move
        u = _smoothstep(frac) * loops
        r = (1.0 - _smoothstep(frac)) if inward else _smoothstep(frac)
        px, py = _square_perimeter(u if inward else u)
        out.append((t,
                    CENTRE[0] + (px - CENTRE[0]) * r,
                    CENTRE[1] + (py - CENTRE[1]) * r))
    if inward:
        out.append((1.0, CENTRE[0], CENTRE[1]))          # the rest, at the end
    else:
        out.insert(0, (0.0, CENTRE[0], CENTRE[1]))       # ... and at the start
    return out


def _split(keys):
    """(t, x, y) triples → the two MSEG envelopes the engine actually reads.

    Tension is 0 everywhere: these are sampled paths, and a tension value on a
    sampled point would bend a segment that is already the answer. The 2-way
    presets use tension because they are 2-4 points describing a SHAPE; these
    describe a TRAJECTORY.
    """
    xs, ys, seen = [], [], set()
    for t, x, y in keys:
        t = round(max(0.0, min(1.0, t)), 6)
        if t in seen:            # the sanitizer would keep only the last
            continue
        seen.add(t)
        xs.append({'x': t, 'y': round(max(0.0, min(1.0, x)), 6), 'tension': 0.0})
        ys.append({'x': t, 'y': round(max(0.0, min(1.0, y)), 6), 'tension': 0.0})
    return {'x': xs, 'y': ys}


def _build():
    return {
        # Owner's four-corner tour.
        'abdc':          _split(_corner_walk('abdc')),
        # "Z shape. A B C D" — top-left, top-right, bottom-left, bottom-right.
        'z':             _split(_corner_walk('abcd')),
        # "upside down N shape A C B D" — down the left edge, diagonally up to
        # B, down the right edge.
        'n':             _split(_corner_walk('acbd')),
        'spiral_in':     _split(_spiral(1, inward=True)),
        'spiral_in_2':   _split(_spiral(2, inward=True)),
        'spiral_out':    _split(_spiral(1, inward=False)),
        'spiral_out_2':  _split(_spiral(2, inward=False)),
    }


XY_PATH_PRESETS = _build()

# Labels live in templates/morph.html beside the chips, following the
# .mseg-presets row it sits next to — a chip label is UI copy, not geometry.
# `tests/test_xy_path_presets_2026_08_13.py` asserts the two key sets match, so
# adding a path here without a chip (or the reverse) fails rather than shipping
# an unreachable preset. A second labels table in this module would be a third
# place for the pair to disagree.
