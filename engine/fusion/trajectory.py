# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Alpha-sweep driver and trajectory plotting.

TWO SWEEP MODES, and the distinction is the entire point of this module.

STATIC — N separate renders, each at a CONSTANT alpha. Gives one clean
    steady-state timbre measurement per alpha step, so the path through timbre
    space is well-conditioned. Detects: dyads, beating, endpoint opacity,
    whether the harmonic/noise balance actually travels, and wandering.

TRAVERSE — ONE render whose envelope ramps 0 -> 1, sliced into time windows.
    Detects everything a constant alpha structurally cannot: alpha-grid
    staircasing, amplitude zipper at frame edges, and envelope truncation.

The second mode exists because of a specific discovery. Every prior acceptance
test for the partial-morph work used a constant envelope
(`demo_partial_morph.py` line 106: `env = np.full(nf, alpha)`), and so does
`tools/audio_metrics_harness.py` in its flat mode. A morph that never moves
alpha cannot reveal a defect in how alpha moves — and three of the four original
defects in `partial.py` are exactly that. A static-only sweep would have
inherited the same blind spot in new clothes.

Truncation is the clearest example. WAVELET maps its morph envelope across a
zero-padded `pad_n` and returns only the first `out_n` samples, so it traverses
only `out_n/pad_n` of the envelope — at a 3 s render it stops at alpha ~= 0.50.
With a constant envelope that is invisible, because there is no envelope to
truncate. With a ramp it shows up as `progress ~= 0.5`.

Both modes measure against an EXTERNAL reference axis built from the sources
themselves, never from the render endpoints — see `metrics.trajectory_metrics`
for why that distinction decides whether truncation is detectable at all.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from engine.algorithms import REGISTRY
from engine.algorithms.base import AlgConfig
from engine.config import MIN_FRAMES, SR_TARGET

from .metrics import (
    RenderMetrics,
    TrajectoryVerdict,
    endpoint_transparency,
    measure_render,
    mfcc_path,
    pitch_candidates,
    trajectory_metrics,
)

# Analysis FFT for per-window timbre in traverse mode. Smaller than the render
# FFT on purpose: a traverse window is only length/n_steps long, and a 4096-point
# window would give too few frames for a stable median spectrum.
_WINDOW_N_FFT = 2048


# ── Results ──────────────────────────────────────────────────────────────────

@dataclass
class SweepResult:
    """Everything measured for one algorithm on one source pair."""
    algorithm: str
    mode: str                      # 'static' | 'traverse'
    alphas: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rows: List[RenderMetrics] = field(default_factory=list)
    trajectory: TrajectoryVerdict = field(default_factory=TrajectoryVerdict)
    # Real per-step projection onto the (A->B axis, perpendicular) plane —
    # measured, not reconstructed from the summary statistics.
    proj_progress: np.ndarray = field(default_factory=lambda: np.zeros(0))
    proj_deviation: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # Competing-pitch counts of the SOURCES themselves, needed to judge real
    # material — see `excess_pitches`.
    src_pitches_a: int = 0
    src_pitches_b: int = 0
    endpoint_a_db: float = float('nan')
    endpoint_b_db: float = float('nan')
    elapsed_s: float = 0.0
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def max_pitches(self) -> int:
        """Worst dyad reading anywhere in the interior of the sweep.

        Endpoints are excluded: at alpha=0 the output IS source A, so if A is
        itself a chord then 3 competing pitches is correct rather than a
        fusion failure. Only the interior says whether the morph fused.
        """
        interior = [r.n_competing for r, a in zip(self.rows, self.alphas)
                    if 0.02 < float(a) < 0.98]
        return max(interior) if interior else 0

    @property
    def peak_roughness(self) -> float:
        vals = [r.roughness for r in self.rows]
        return max(vals) if vals else 0.0

    @property
    def max_modes(self) -> int:
        """
        Worst spectral-lobe count in the sweep interior.

        The deciding number for noise-first material, where pitch count is
        meaningless. Endpoints excluded for the same reason as `max_pitches`:
        at alpha=0 the output IS A, so A's own lobe count is not a morph
        failure.
        """
        interior = [r.modes for r, a in zip(self.rows, self.alphas)
                    if 0.02 < float(a) < 0.98]
        return max(interior) if interior else 0

    @property
    def mid_pitches(self) -> int:
        """Competing-pitch count at the alpha step nearest 0.5."""
        if not self.rows:
            return 0
        return min(self.rows, key=lambda r: abs(r.alpha - 0.5)).n_competing

    @property
    def excess_pitches(self) -> int:
        """
        Objects the morph INVENTED: mid-sweep count minus the busier source's.

        `max_pitches` is the right measure for a synthetic monophonic pair, where
        the answer is 1. It is the WRONG measure for real material, and it gave me
        a confidently wrong reading: on bass clarinet (2 objects) against a
        bellbirds field recording (6), PARTIAL's interior maximum was 6, which
        looked like a total failure. At alpha=0.5 it was **1**. The interior
        maximum was counting alpha steps near the endpoints, where the output
        correctly reproduces a source that itself contains six objects — and
        penalising it for being faithful.

        Excess is the honest generalisation: negative means the morph produced
        FEWER distinct objects than the busier source, i.e. it fused; positive
        means it manufactured objects present in neither source, which is the real
        failure and is what SMS and TRANSPORT do on this material (+2 to +5).

        Zero when source counts were not measured (traverse mode).
        """
        ref = max(self.src_pitches_a, self.src_pitches_b)
        if ref <= 0:
            return 0
        return self.mid_pitches - ref

    def fused_error_cents(self, fused_hz: Optional[float]) -> Optional[float]:
        """
        How far the mid-sweep dominant pitch sits from the expected fused pitch,
        in cents. None when the pair has no analytic target.

        WHY THIS IS NEEDED ALONGSIDE `max_pitches`: a count of 1 can be earned by
        fusing, or gamed by simply emitting one source. Measured case — on the
        vibrato pair at FFT 16384, STFT reports 1 competing pitch, which looks
        like a win until you see it landed on 580.8 Hz where B is 587.33 and the
        geometric target is 508.3. It did not fuse; B just dominated. The
        same hazard applies to `modes` (GRANULAR reports 1 lobe on noise_bands by
        emitting B). Read the count WITH the landing frequency, always.
        """
        if not fused_hz or fused_hz <= 0 or not self.rows:
            return None
        mid = min(self.rows, key=lambda r: abs(r.alpha - 0.5))
        if mid.dominant_hz <= 0:
            return None
        return float(1200.0 * np.log2(mid.dominant_hz / fused_hz))

    @property
    def hnr_travel(self) -> float:
        """
        How far the harmonic/noise balance moved, endpoint to endpoint.

        Near zero on a tone-to-noise pair means the balance never travelled —
        the two were summed rather than morphed (tell 2).
        """
        if len(self.rows) < 2:
            return 0.0
        return abs(self.rows[-1].hnr - self.rows[0].hnr)

    def summary_row(self) -> dict:
        prog = self.trajectory.progress
        return {
            'algorithm': self.algorithm,
            'mode': self.mode,
            # NaN when the sources measure identically (unison control) — the
            # axis has no length, so "how far along it" has no answer.
            'progress': round(prog, 3) if np.isfinite(prog) else None,
            'straightness': round(self.trajectory.straightness, 3),
            'monotonicity': round(self.trajectory.monotonicity, 3),
            'backtrack': round(self.trajectory.backtrack, 3),
            'max_stall': round(self.trajectory.max_stall, 3),
            'max_pitches': self.max_pitches,
            'mid_pitches': self.mid_pitches,
            'src_pitches': [self.src_pitches_a, self.src_pitches_b],
            'excess_pitches': self.excess_pitches,
            'max_modes': self.max_modes,
            'hnr_travel': round(self.hnr_travel, 3),
            'peak_roughness': round(self.peak_roughness, 4),
            'endpoint_a_db': (round(self.endpoint_a_db, 2)
                              if np.isfinite(self.endpoint_a_db) else None),
            'endpoint_b_db': (round(self.endpoint_b_db, 2)
                              if np.isfinite(self.endpoint_b_db) else None),
            'elapsed_s': round(self.elapsed_s, 2),
            'error': self.error,
        }


# ── Render helpers ───────────────────────────────────────────────────────────

def frame_count(length: float, fft_size: int, overlap: int) -> int:
    """
    Envelope length the engine would use for this render.

    Mirrors `SpectralMorpher._build_env` exactly (`morph.py:1633`) so a swept
    render sees the same alpha grid the app would give it — including the
    consequence: at the default FFT 16384 / x4 this is 21
    frames for a 2 s render.
    """
    hop = fft_size // max(overlap, 1)
    return max(MIN_FRAMES, int(length * SR_TARGET / hop))


def run_algorithm(
    alg_key: str,
    a: np.ndarray,
    b: np.ndarray,
    env: np.ndarray,
    *,
    length: float,
    fft_size: int = 4096,
    overlap: int = 4,
    alg_params: Optional[dict] = None,
) -> tuple:
    """
    One render through one algorithm, bypassing the SpectralMorpher pipeline.

    Follows the established headless pattern (`tools/audio_metrics_harness.py`
    `run_alg`): construct a real AlgConfig, take the
    class from REGISTRY, call `.morph()`. Deliberately skips source prep,
    conform, ADSR and Stage 2 so what is measured is the ALGORITHM rather than
    the pipeline around it.

    Returns (output_f64, warnings).
    """
    warnings: List[str] = []
    cfg = AlgConfig(
        fft_size=fft_size,
        overlap=overlap,
        length=length,
        alg_params=dict(alg_params or {}),
        params={},
        warnings=warnings,
        cancel=None,
    )
    out = REGISTRY[alg_key](cfg).morph(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(env, dtype=np.float64),
    )
    return np.asarray(out, dtype=np.float64), warnings


def _slice_windows(x: np.ndarray, n_windows: int) -> List[np.ndarray]:
    """Equal, non-overlapping time slices for traverse-mode measurement."""
    n = len(x)
    edges = np.linspace(0, n, n_windows + 1).astype(int)
    return [x[s:e] for s, e in zip(edges[:-1], edges[1:]) if e > s]


# ── The sweeps ───────────────────────────────────────────────────────────────

def sweep_static(
    alg_key: str,
    a: np.ndarray,
    b: np.ndarray,
    *,
    steps: int = 11,
    length: float = 2.0,
    fft_size: int = 4096,
    overlap: int = 4,
    alg_params: Optional[dict] = None,
    sr: int = SR_TARGET,
) -> SweepResult:
    """
    `steps` renders at constant alpha from 0 to 1, measured individually.

    Endpoint transparency compares the alpha=0 render against source A and the
    alpha=1 render against source B — the first number in this codebase that
    says whether an algorithm's endpoints are actually its sources.
    """
    res = SweepResult(algorithm=alg_key, mode='static')
    alphas = np.linspace(0.0, 1.0, max(2, steps))
    res.alphas = alphas
    nf = frame_count(length, fft_size, overlap)
    # Source object counts, so `excess_pitches` can judge real polyphonic
    # material rather than assuming the answer is 1.
    res.src_pitches_a = pitch_candidates(np.asarray(a, dtype=np.float64), sr).n_competing
    res.src_pitches_b = pitch_candidates(np.asarray(b, dtype=np.float64), sr).n_competing
    t0 = time.perf_counter()

    renders: List[np.ndarray] = []
    try:
        for al in alphas:
            env = np.full(nf, float(al), dtype=np.float64)
            out, warns = run_algorithm(
                alg_key, a, b, env, length=length, fft_size=fft_size,
                overlap=overlap, alg_params=alg_params)
            renders.append(out)
            res.warnings.extend(w for w in warns if w not in res.warnings)
            res.rows.append(measure_render(out, sr, float(al)))
    except Exception as exc:                      # noqa: BLE001 — report, don't crash the sweep
        res.error = f'{type(exc).__name__}: {exc}'
        res.elapsed_s = time.perf_counter() - t0
        return res

    res.elapsed_s = time.perf_counter() - t0
    res.endpoint_a_db = endpoint_transparency(renders[0], a, sr)
    res.endpoint_b_db = endpoint_transparency(renders[-1], b, sr)

    # External reference axis from the SOURCES, so truncation is detectable.
    path = mfcc_path(renders, sr)
    refs = mfcc_path([a, b], sr)
    res.trajectory = trajectory_metrics(path, ref_a=refs[0], ref_b=refs[1])
    res.proj_progress, res.proj_deviation = project_path(path, refs[0], refs[1])
    return res


def sweep_traverse(
    alg_key: str,
    a: np.ndarray,
    b: np.ndarray,
    *,
    steps: int = 9,
    length: float = 3.0,
    fft_size: int = 4096,
    overlap: int = 4,
    alg_params: Optional[dict] = None,
    sr: int = SR_TARGET,
) -> SweepResult:
    """
    ONE render with a 0 -> 1 ramp envelope, sliced into `steps` time windows.

    This is the mode that can see a defect in how alpha MOVES. Default length is
    3 s rather than 2 s because the WAVELET truncation ratio is `out_n/pad_n`,
    which lands near 0.50 at 3 s and near 0.67 at 2 s — the longer render makes
    the failure unambiguous.

    Note the measurement asymmetry versus static mode: each window is only
    `length/steps` long, so its timbre estimate is noisier, and a window
    straddling an alpha region measures the average over it. Progress and stall
    are still meaningful; straightness is less precise here than in static mode.
    """
    res = SweepResult(algorithm=alg_key, mode='traverse')
    nf = frame_count(length, fft_size, overlap)
    t0 = time.perf_counter()

    try:
        env = np.linspace(0.0, 1.0, nf)
        out, warns = run_algorithm(
            alg_key, a, b, env, length=length, fft_size=fft_size,
            overlap=overlap, alg_params=alg_params)
        res.warnings.extend(w for w in warns if w not in res.warnings)
    except Exception as exc:                      # noqa: BLE001
        res.error = f'{type(exc).__name__}: {exc}'
        res.elapsed_s = time.perf_counter() - t0
        return res

    res.elapsed_s = time.perf_counter() - t0
    windows = _slice_windows(out, max(2, steps))
    # Window centres in alpha terms, for labelling the x axis.
    res.alphas = (np.arange(len(windows)) + 0.5) / len(windows)
    for al, w in zip(res.alphas, windows):
        res.rows.append(measure_render(w, sr, float(al)))

    path = mfcc_path(windows, sr, n_fft=_WINDOW_N_FFT)

    # Reference axis from the ALGORITHM'S OWN endpoint renders, sliced into the
    # same window length as the path points.
    #
    # An earlier version compared short traverse windows against the
    # full-length sources, which biased progress downward by ~30%: STFT read
    # 0.66-0.71 where it fully traverses and should read ~1.0. Two causes, both
    # from the length mismatch — a 333 ms window's MFCC is not comparable to a
    # 3 s source's, and window centres sit at alpha 0.055 and 0.945 rather than
    # 0 and 1, so ~11% of the axis is unreachable by construction.
    #
    # Using the algorithm's own alpha=0 and alpha=1 renders fixes both and asks
    # a sharper question: did the traverse cover the same span this algorithm's
    # own endpoints span? That is exactly what truncation breaks, and it stays
    # valid even for algorithms whose endpoints are not transparent (CQT,
    # NEURAL, GRANULAR, RESONATOR), where the sources are the wrong reference
    # anyway. Costs two extra renders per sweep.
    def _endpoint_ref(alpha_val: float) -> np.ndarray:
        e = np.full(nf, float(alpha_val), dtype=np.float64)
        o, _ = run_algorithm(alg_key, a, b, e, length=length,
                             fft_size=fft_size, overlap=overlap,
                             alg_params=alg_params)
        w = _slice_windows(o, max(2, steps))
        return np.mean(mfcc_path(w, sr, n_fft=_WINDOW_N_FFT), axis=0)

    try:
        ref_a, ref_b = _endpoint_ref(0.0), _endpoint_ref(1.0)
    except Exception as exc:                      # noqa: BLE001
        res.error = f'endpoint reference render failed: {type(exc).__name__}: {exc}'
        return res

    res.trajectory = trajectory_metrics(path, ref_a=ref_a, ref_b=ref_b)
    res.proj_progress, res.proj_deviation = project_path(path, ref_a, ref_b)
    return res


def sweep(
    alg_keys: Sequence[str],
    a: np.ndarray,
    b: np.ndarray,
    *,
    mode: str = 'static',
    **kw,
) -> List[SweepResult]:
    """Sweep several algorithms, isolating failures to their own result."""
    fn = sweep_traverse if mode == 'traverse' else sweep_static
    out: List[SweepResult] = []
    for key in alg_keys:
        if key not in REGISTRY:
            r = SweepResult(algorithm=key, mode=mode)
            r.error = f'not in REGISTRY (available: {", ".join(sorted(REGISTRY))})'
            out.append(r)
            continue
        out.append(fn(key, a, b, **kw))
    return out


# ── SVG plotting (no matplotlib — `pip install` is banned in this repo) ──────

_PALETTE = [
    '#2f6fd0', '#d94f3d', '#2e9c6b', '#b8792f', '#8256c4',
    '#c9457f', '#3f8fa8', '#7a8b2f', '#a05a2c', '#4d5566',
    '#1f9ab0', '#8f4f8f', '#5f7a2e', '#c06030', '#3a5fa8',
]

_CSS = """
:root { --bg:#ffffff; --ink:#1b1d21; --grid:#d9dde3; --muted:#6b7280; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#14161a; --ink:#e8eaee; --grid:#2c313a; --muted:#98a1af; }
}
.bg   { fill: var(--bg); }
.ink  { fill: var(--ink); }
.mut  { fill: var(--muted); }
.grid { stroke: var(--grid); stroke-width: 1; fill: none; }
.axis { stroke: var(--ink); stroke-width: 1.2; fill: none; }
text  { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
"""


class _Panel:
    """One plot panel: data-space -> pixel-space mapping plus SVG emission."""

    def __init__(self, x0, y0, w, h, *, xlim, ylim, title, ylabel=''):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.xlim, self.ylim = xlim, ylim
        self.title, self.ylabel = title, ylabel
        self.parts: List[str] = []

    def px(self, x):
        lo, hi = self.xlim
        return self.x0 + (float(x) - lo) / max(hi - lo, 1e-12) * self.w

    def py(self, y):
        lo, hi = self.ylim
        return self.y0 + self.h - (float(y) - lo) / max(hi - lo, 1e-12) * self.h

    def frame(self):
        p = [f'<rect x="{self.x0}" y="{self.y0}" width="{self.w}" '
             f'height="{self.h}" class="grid"/>']
        for f in (0.0, 0.25, 0.5, 0.75, 1.0):
            gx = self.x0 + f * self.w
            gy = self.y0 + f * self.h
            p.append(f'<line x1="{gx:.1f}" y1="{self.y0}" x2="{gx:.1f}" '
                     f'y2="{self.y0 + self.h}" class="grid"/>')
            p.append(f'<line x1="{self.x0}" y1="{gy:.1f}" '
                     f'x2="{self.x0 + self.w}" y2="{gy:.1f}" class="grid"/>')
        p.append(f'<text x="{self.x0}" y="{self.y0 - 8}" class="ink" '
                 f'font-size="12" font-weight="600">{_esc(self.title)}</text>')
        lo, hi = self.ylim
        p.append(f'<text x="{self.x0 - 6}" y="{self.y0 + 4}" class="mut" '
                 f'font-size="9" text-anchor="end">{hi:g}</text>')
        p.append(f'<text x="{self.x0 - 6}" y="{self.y0 + self.h}" class="mut" '
                 f'font-size="9" text-anchor="end">{lo:g}</text>')
        if self.ylabel:
            p.append(f'<text x="{self.x0}" y="{self.y0 + self.h + 24}" '
                     f'class="mut" font-size="9">{_esc(self.ylabel)}</text>')
        self.parts.extend(p)

    def polyline(self, xs, ys, colour, *, dash=None, width=1.8, dots=True):
        pts = ' '.join(f'{self.px(x):.1f},{self.py(y):.1f}' for x, y in zip(xs, ys))
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{colour}" '
            f'stroke-width="{width}" stroke-linejoin="round"{d}/>')
        if dots:
            for x, y in zip(xs, ys):
                self.parts.append(
                    f'<circle cx="{self.px(x):.1f}" cy="{self.py(y):.1f}" '
                    f'r="2.1" fill="{colour}"/>')

    def hline(self, y, colour, dash='4 3'):
        self.parts.append(
            f'<line x1="{self.x0}" y1="{self.py(y):.1f}" '
            f'x2="{self.x0 + self.w}" y2="{self.py(y):.1f}" stroke="{colour}" '
            f'stroke-width="1" stroke-dasharray="{dash}"/>')

    def svg(self):
        return '\n'.join(self.parts)


def _esc(s: str) -> str:
    return (str(s).replace('&', '&amp;').replace('<', '&lt;')
            .replace('>', '&gt;').replace('"', '&quot;'))


def render_svg(results: Sequence[SweepResult], *, title: str = 'Fusion sweep') -> str:
    """
    Five-panel comparison plot, one colour per algorithm.

    Panels, in the order that matters for judging a morph:

      1. TRAJECTORY — x is progress along the A->B axis, y is perpendicular
         deviation. A convincing morph is a flat line from 0 to 1 at y=0.
         Falling short of x=1 means it never arrived; excursion in y means it
         travelled through timbres that are neither source.
      2. PITCHES — competing pitch count. Anything above 1 in the interior is a
         dyad, i.e. tell (1) audible.
      3. ROUGHNESS — beating energy. Should not bulge at mid-alpha.
      4. HNR — harmonic/noise balance. Should travel monotonically A->B.
      5. DOMINANT Hz — with the geometric interpolation drawn as a reference,
         because that is what a fused ladder should track.
    """
    ok = [r for r in results if r.ok and r.rows]
    W, H = 980, 1180
    pad_l, pad_r, pad_t = 62, 24, 46
    pw = W - pad_l - pad_r
    ph = 180
    gap = 62

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}" role="img">',
        f'<style>{_CSS}</style>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        f'<text x="{pad_l}" y="24" class="ink" font-size="15" '
        f'font-weight="700">{_esc(title)}</text>',
    ]

    # Legend
    lx = pad_l
    for i, r in enumerate(ok):
        c = _PALETTE[i % len(_PALETTE)]
        parts.append(f'<rect x="{lx}" y="{34}" width="10" height="10" fill="{c}"/>')
        label = f'{r.algorithm} ({r.mode})'
        parts.append(f'<text x="{lx + 14}" y="{43}" class="ink" '
                     f'font-size="10">{_esc(label)}</text>')
        lx += 16 + 7 * len(label)

    y = pad_t + 28

    # Panel 1 — trajectory projection
    # Deviation is a norm, so it is never negative; scale to what was measured.
    max_dev = max((float(np.max(r.proj_deviation)) for r in ok
                   if len(r.proj_deviation)), default=0.0)
    p1 = _Panel(pad_l, y, pw, ph, xlim=(-0.05, 1.15), ylim=(0.0, max(0.5, max_dev * 1.15)),
                title='1. Trajectory — progress along A→B (x) vs off-axis deviation (y)',
                ylabel='flat line 0→1 at y=0 is ideal; short of x=1 means it never arrived')
    p1.frame()
    for i, r in enumerate(ok):
        c = _PALETTE[i % len(_PALETTE)]
        if len(r.proj_progress):
            p1.polyline(r.proj_progress, r.proj_deviation, c)
    parts.append(p1.svg())
    y += ph + gap

    # Panel 2 — pitch candidates
    max_p = max((max((row.n_competing for row in r.rows), default=1) for r in ok),
                default=1)
    p2 = _Panel(pad_l, y, pw, ph, xlim=(0, 1), ylim=(0, max(3, max_p + 1)),
                title='2. Competing pitch objects — 1 = fused, 2+ = a dyad (tell 1)',
                ylabel='alpha')
    p2.frame()
    p2.hline(1.0, '#2e9c6b')
    for i, r in enumerate(ok):
        c = _PALETTE[i % len(_PALETTE)]
        p2.polyline(r.alphas, [row.n_competing for row in r.rows], c)
    parts.append(p2.svg())
    y += ph + gap

    # Panel 3 — roughness
    max_r = max((r.peak_roughness for r in ok), default=0.1)
    p3 = _Panel(pad_l, y, pw, ph, xlim=(0, 1), ylim=(0, max(0.05, max_r * 1.15)),
                title='3. Roughness — 20–200 Hz beating energy (tells 1 and 3)',
                ylabel='alpha')
    p3.frame()
    for i, r in enumerate(ok):
        c = _PALETTE[i % len(_PALETTE)]
        p3.polyline(r.alphas, [row.roughness for row in r.rows], c)
    parts.append(p3.svg())
    y += ph + gap

    # Panel 4 — harmonic/noise ratio
    p4 = _Panel(pad_l, y, pw, ph, xlim=(0, 1), ylim=(0, 1),
                title='4. Harmonic/noise ratio — should travel A→B, not sit at the mean (tell 2)',
                ylabel='alpha')
    p4.frame()
    for i, r in enumerate(ok):
        c = _PALETTE[i % len(_PALETTE)]
        p4.polyline(r.alphas, [row.hnr for row in r.rows], c)
    parts.append(p4.svg())
    y += ph + gap

    # Panel 5 — dominant frequency
    all_hz = [row.dominant_hz for r in ok for row in r.rows if row.dominant_hz > 0]
    hz_hi = max(all_hz) * 1.1 if all_hz else 1000.0
    p5 = _Panel(pad_l, y, pw, ph, xlim=(0, 1), ylim=(0, hz_hi),
                title='5. Dominant pitch (Hz) — dashed = geometric interpolation of the endpoints',
                ylabel='alpha')
    p5.frame()
    for i, r in enumerate(ok):
        c = _PALETTE[i % len(_PALETTE)]
        hz = [row.dominant_hz for row in r.rows]
        p5.polyline(r.alphas, hz, c)
        if len(hz) >= 2 and hz[0] > 0 and hz[-1] > 0:
            ideal = [hz[0] * (hz[-1] / hz[0]) ** float(al) for al in r.alphas]
            p5.polyline(r.alphas, ideal, c, dash='3 3', width=1.0, dots=False)
    parts.append(p5.svg())

    parts.append('</svg>')
    return '\n'.join(parts)


def project_path(path: np.ndarray, ref_a: np.ndarray, ref_b: np.ndarray) -> tuple:
    """
    Project a feature path onto the (A->B axis, perpendicular) plane.

    Returns (progress, deviation), both normalised by the A->B distance:

      progress[i]  = how far along the A->B axis step i has travelled.
                     0 = at A, 1 = at B. This is the real per-step measurement,
                     not a reconstruction from summary statistics.
      deviation[i] = distance from the axis, i.e. how far off the direct route
                     the morph strayed at that step.

    Plotting one against the other is the single most legible view of a morph:
    ideal is a flat line from (0,0) to (1,0).
    """
    p = np.asarray(path, dtype=np.float64)
    if p.ndim != 2 or len(p) < 1:
        return np.zeros(0), np.zeros(0)
    axis = np.asarray(ref_b, dtype=np.float64) - np.asarray(ref_a, dtype=np.float64)
    axis_len = float(np.linalg.norm(axis))
    if axis_len < 1e-12:
        return np.zeros(len(p)), np.zeros(len(p))
    unit = axis / axis_len
    rel = p - p[0]
    prog = (rel @ unit) / axis_len
    perp = rel - np.outer(rel @ unit, unit)
    dev = np.linalg.norm(perp, axis=1) / axis_len
    return prog, dev
