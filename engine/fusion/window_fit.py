# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Pick each source's analysis window by measuring it, not by assuming one size.

WHY. A partial tracker's analysis window is a trade with no universal answer.
Long: fine frequency resolution, so closely-spaced partials separate — but a
frequency-modulated partial smears across bins inside the window, stops being a
local maximum, and the tracker loses it. Short: follows modulation, merges
neighbours. We capped the window at 2048 so the user's `fft_size` could
not set it, which was right as far as it went — but it still hands every source
the same window.

Measured, alpha=0 reconstruction of eight real sources at each candidate window,
as per-frame log-spectral distance in dB and per-band envelope correlation:

    source          512           1024          2048          4096
    clarinet    6.41/0.640    3.67/0.709   *2.93/0.806*   3.18/0.747
    stringplat  3.60/0.831    3.20/0.907   *3.01/0.937*   3.26/0.914
    twang       4.88/0.854    3.88/0.895   *3.42/0.888*   3.53/0.787
    waterphone  3.96/0.749    3.01/0.785   *2.90/0.789*   3.09/0.758
    tabla       3.50/0.898    2.98/0.898   *2.68/0.796*   3.11/0.478
    bellbirds   3.62/0.552   *2.58/0.719*   2.68/0.656    3.04/0.531
    water       5.39/0.764   *5.23/0.799*   5.84/0.688    7.10/0.418
    seven       2.37/0.826   *1.99/0.831*   1.98/0.817    2.16/0.750

Two things fall out. The default of 2048 is already right for most material, so
this is not a rewrite — and the sources it is WRONG for are exactly the chaotic
ones, where 1024 buys real ground: bellbirds envelope correlation 0.656 -> 0.719,
running water 0.688 -> 0.799. And 512 and 4096 never win for anything, so two
candidates capture the whole available gain.

HOW THE CHOICE IS MADE, and why not more cheaply. The obvious proxy is capture
ratio — how much spectral energy the sinusoidal model accounts for — computed
from analysis alone in about half a second. It agrees with the measured winner on
2 of 8 sources. That is the third proxy metric to fail this way (see also track
stability and the note in diagnose.py on capture ratio itself), and the pattern is
always the same: a statistic that describes the ANALYSIS is not a statement about
what the SYNTHESIS will sound like.

So the probe renders. It morphs a source with ITSELF at alpha=0, which is a pure
resynthesis test through the real code path, on a short excerpt, and keeps the
window with the lower per-frame log-spectral distance. On a 2 s excerpt that
agrees with the full-length answer on 8 of 8 sources at about 1.1 s per probe, so
the cost is bounded by the excerpt rather than by the render length — roughly 2 s
per source however long the piece is.

WHAT THIS OPTIMISES, AND WHAT IT DOES NOT. The probe scores RECONSTRUCTION at
alpha=0. That is not the same objective as TRACK CONTINUITY, which is what
governs whether partials glide at alpha=0.5, and the two can disagree. On deep
fast vibrato:

    window   probe LSD   track stability
      512      6.48          0.997
     1024      3.92          0.997
     2048      4.30          0.156
     4096      5.88          0.121

4096 beats 512 on reconstruction while tracking three times worse — the residual
covers for the broken tracks and the endpoint still measures well. A probe let
loose over a wide candidate set could therefore pick a window that reconstructs
endpoints nicely and morphs badly.

The candidate set is narrow for that reason, not by accident. Inside 1024/2048
the two objectives agree on every source measured (here the probe picks 1024,
which is also the stability winner), and the 2048 cap is the outer guard.
Widening DEFAULT_CANDIDATES without a track-continuity term in the score would
reintroduce exactly this failure.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from engine.config import SR_TARGET

# 512 and 4096 never won for any of the eight measured sources, so probing them
# doubles the cost for nothing — AND, per the note above, widening this without
# adding a track-continuity term to the score is actively unsafe.
DEFAULT_CANDIDATES: Tuple[int, ...] = (1024, 2048)
DEFAULT_EXCERPT_S = 2.0


def _excerpt(x: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    """
    Centre `seconds` of the signal.

    Centre rather than head: the opening of a recording is disproportionately
    likely to be an attack, a fade-in or silence, none of which represent the
    material the tracker spends most of the render on.
    """
    x = np.asarray(x, dtype=np.float64)
    n_want = int(max(0.25, seconds) * sr)
    if len(x) <= n_want:
        return x
    start = (len(x) - n_want) // 2
    return x[start:start + n_want]


def probe_track_fft(
    x: np.ndarray,
    sr: int = SR_TARGET,
    *,
    candidates: Sequence[int] = DEFAULT_CANDIDATES,
    excerpt_s: float = DEFAULT_EXCERPT_S,
    n_fft: int = 4096,
    overlap: int = 4,
    **synth_kw,
) -> dict:
    """
    Score each candidate window by self-resynthesis. Returns
    {'best': int, 'scores': {window: lsd_db}}.

    `synth_kw` is forwarded to the synthesiser so the probe runs under the SAME
    settings as the render it is choosing for. If the caller has changed the
    residual mode or the partial budget, the probe sees those too — otherwise it
    would be choosing a window for a different algorithm than the one that runs.
    """
    from engine.algorithms.partial import synthesize_morphed_partials
    from engine.fusion.metrics import temporal_fidelity

    seg = _excerpt(x, sr, excerpt_s)
    scores: dict = {}
    if len(seg) < 2048:
        return {'best': int(candidates[-1]), 'scores': scores}

    hop = max(1, n_fft // max(overlap, 1))
    nf = max(2, int(len(seg) / hop))
    env0 = np.zeros(nf, dtype=np.float64)

    for w in candidates:
        try:
            out = synthesize_morphed_partials(
                seg, seg, env0, sr=sr, n_fft=n_fft, overlap=overlap,
                track_fft=int(w), **synth_kw)
        except Exception:
            continue
        d = temporal_fidelity(np.asarray(out, dtype=np.float64), seg, sr)
        lsd = d['lsd_db']
        if np.isfinite(lsd):
            scores[int(w)] = float(lsd)

    if not scores:
        return {'best': int(candidates[-1]), 'scores': scores}
    # Ties go to the LARGER window: it has the finer frequency resolution, and
    # merging two partials is a worse failure than tracking one imperfectly.
    best = min(sorted(scores, reverse=True), key=lambda w: scores[w])
    return {'best': int(best), 'scores': scores}


def choose_track_fft(x: np.ndarray, sr: int = SR_TARGET, **kw) -> int:
    """`probe_track_fft`'s answer alone, for callers that want just the number."""
    return int(probe_track_fft(x, sr, **kw)['best'])


def choose_track_fft_for_pair(
    a: np.ndarray,
    b: np.ndarray,
    sr: int = SR_TARGET,
    **kw,
) -> int:
    """
    ONE window for the pair, chosen by the worse of the two sources' scores.

    WHY NOT ONE WINDOW EACH, which is what the measurement argues for and what
    was asked for. Because A and B currently share an analysis grid, and the
    residual lane depends on that: `mag_a` and `mag_b` are handed to
    `morph_residual` as two magnitude spectra to be transported into each other,
    which is only meaningful if bin k means the same frequency on both sides.
    Give the two sources different windows and they get different bin counts —
    whereupon `residual._align` truncates the longer to match, silently pairing
    bin k of a 513-bin spectrum with bin k of a 1025-bin one. That is a frequency
    misalignment wearing a length fix, and it is the same shape as the
    mask-grid bug and the correspondence index-space bug: two things that must
    agree, with agreement assumed rather than enforced.

    Doing it properly means separating the tracking STFT from the residual STFT
    so each can have its own window, which is a real change and wants its own
    measurement. Until then this picks one window for the pair.

    MINIMAX, not the mean: the score is the WORSE of the two sources under each
    candidate. A window that reconstructs a clarinet beautifully and destroys the
    bellbirds it is morphing into produces a bad morph, and averaging would hide
    that behind the good half.
    """
    pa = probe_track_fft(a, sr, **kw)
    pb = probe_track_fft(b, sr, **kw)
    shared = sorted(set(pa['scores']) & set(pb['scores']), reverse=True)
    if not shared:
        return int(pa['best'])
    return int(min(shared, key=lambda w: max(pa['scores'][w], pb['scores'][w])))
