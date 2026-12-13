# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""Lead-in / lead-out silence detection for auto-trim on load.

Owner 2026-08-13: auto-trim is **togglable, default OFF**, and it writes
`trim_start` / `trim_end` on the source card — it NEVER modifies the audio.
That is the whole design: the result is reversible, visible on the waveform,
undoable, and it rides the trim path that already exists rather than adding a
second way for a source to be shortened.

This module therefore returns two NORMALISED fractions and nothing else. It
does not know what a source is, does not import from `ui_state`, and has no
opinion about what the caller does with the answer.

WHY A GATE AND NOT A THRESHOLD
------------------------------
A single threshold eats exactly the material the owner asked to protect. Two
failure modes, both real on the owner's own library:

  • A soft attack — a bowed swell or a slow pad — crosses -50 dBFS somewhere in
    the MIDDLE of its rise. A one-threshold detector cuts there, so the render
    starts with the attack already half-open, which is audible as a click-free
    but unmistakably wrong entry.
  • A room tail decays THROUGH the threshold and keeps going. Cutting at the
    crossing truncates the reverb, which is the one part of a field recording a
    user is least likely to want shortened.

So this is a proper noise gate: a high threshold decides that signal has
STARTED, a lower release threshold decides it has STOPPED, and a hold keeps the
gate open across dips. Walking back from the first above-threshold window down
to the release floor recovers the soft attack; running the hold past the last
above-threshold window preserves the tail. The pad is the final safety margin
on top of both.

DEFAULTS
--------
-50 dBFS peak over a 20 ms window, per the spec. The release floor sits 15 dB
below it and the hold is 150 ms — both chosen so a decaying tail stays attached
to its note rather than being detected as a fresh silent region. Peak, not RMS:
a 20 ms window containing one quiet transient has a peak well above its RMS,
and losing the first tick of a hi-hat is the exact complaint this feature is
supposed to prevent.
"""
from __future__ import annotations

import numpy as np

# Spec: "threshold ~-50 dBFS over a 20 ms window".
THRESHOLD_DB = -50.0
WINDOW_MS = 20.0
# The gate's release floor, relative to THRESHOLD_DB. A tail that has fallen
# 15 dB below the open threshold is genuinely over.
HYSTERESIS_DB = 15.0
# Spec: "with a hold so a soft attack or a room tail is not eaten."
HOLD_MS = 150.0
# Spec: "leave 10-20 ms of pad either side".
PAD_MS = 15.0

# Never hand back a slice narrower than this. `_prep_stage1` already refuses a
# region under 100 samples and `ui_routes` clamps to a 1% minimum width; this is
# the same guarantee made at the source, so a pathological file cannot produce a
# trim that the downstream clamps then silently reinterpret.
MIN_WIDTH_FRAC = 0.02


def _window_peak_db(audio: np.ndarray, win: int) -> np.ndarray:
    """Peak level in dBFS for each non-overlapping `win`-sample window.

    The trailing partial window is kept, not dropped: on a short file it can be
    a meaningful fraction of the whole, and dropping it would make the detector
    blind to content in the last few milliseconds.
    """
    n = len(audio)
    if n == 0 or win <= 0:
        return np.zeros(0)
    n_full = n // win
    peaks = []
    if n_full:
        block = np.abs(audio[:n_full * win]).reshape(n_full, win)
        peaks.append(block.max(axis=1))
    if n % win:
        peaks.append(np.array([np.abs(audio[n_full * win:]).max()]))
    peak = np.concatenate(peaks) if peaks else np.zeros(0)
    # log10(0) is -inf, which is the correct answer here but noisy; floor it.
    return 20.0 * np.log10(np.maximum(peak, 1e-12))


def detect_silence_bounds(audio, sr,
                          threshold_db: float = THRESHOLD_DB,
                          window_ms: float = WINDOW_MS,
                          hysteresis_db: float = HYSTERESIS_DB,
                          hold_ms: float = HOLD_MS,
                          pad_ms: float = PAD_MS) -> tuple[float, float]:
    """Return `(trim_start, trim_end)` as fractions of `audio`, both in 0..1.

    Returns `(0.0, 1.0)` — meaning "do not trim" — for anything this cannot
    speak about: an empty or mono-less buffer, a non-positive sample rate, a
    file that never crosses the threshold at all (a wholly quiet source is a
    deliberate choice often enough that eating it would be worse than leaving
    it), or a detection that would leave less than `MIN_WIDTH_FRAC`.

    Never raises. The caller runs on the upload path, where a detector fault
    must cost the user an untrimmed source and nothing more.
    """
    try:
        a = np.asarray(audio, dtype=np.float64)
        if a.ndim > 1:
            # Same energy-preserving downmix as the render ingest (2026-08-18)
            # — trims must be detected on the mono the render will hear.
            from engine.downmix import downmix_mono
            a = downmix_mono(a)
        n = a.size
        sr = int(sr)
        if n == 0 or sr <= 0 or not np.all(np.isfinite(a[:1])):
            return (0.0, 1.0)

        win = max(1, int(round(sr * window_ms / 1000.0)))
        db = _window_peak_db(a, win)
        if db.size == 0:
            return (0.0, 1.0)

        loud = db >= threshold_db
        if not loud.any():
            # Nothing ever opens the gate. Silence-only file → leave it alone.
            return (0.0, 1.0)

        open_floor = threshold_db - hysteresis_db
        above_floor = db >= open_floor
        hold_win = max(1, int(round(hold_ms / window_ms)))

        first = int(np.argmax(loud))
        last = int(len(loud) - 1 - np.argmax(loud[::-1]))

        # Walk BACK from the first properly-loud window while the signal is
        # still above the release floor — this is the soft attack, below the
        # open threshold but plainly not silence.
        i = first
        while i > 0 and above_floor[i - 1]:
            i -= 1
        # Then keep `hold` more windows, so an attack that begins below even the
        # release floor is not clipped at its very foot.
        i = max(0, i - hold_win)

        # Mirror at the end: extend past the last loud window while still above
        # the floor, then hold — that span is the room tail.
        j = last
        while j < len(above_floor) - 1 and above_floor[j + 1]:
            j += 1
        j = min(len(db) - 1, j + hold_win)

        start_n = i * win
        end_n = min(n, (j + 1) * win)

        pad = int(round(sr * pad_ms / 1000.0))
        start_n = max(0, start_n - pad)
        end_n = min(n, end_n + pad)

        start = start_n / float(n)
        end = end_n / float(n)
        if not (0.0 <= start < end <= 1.0) or (end - start) < MIN_WIDTH_FRAC:
            return (0.0, 1.0)
        # Round to the same 6 dp `source_analysis` fingerprints trims at, so a
        # detected trim and a hand-dragged one compare equal when they are equal.
        return (round(start, 6), round(end, 6))
    except Exception:
        return (0.0, 1.0)


def is_meaningful(bounds: tuple[float, float], min_delta: float = 0.001) -> bool:
    """True when `bounds` actually differs from the full-file default.

    The upload path uses this to decide whether an auto-trim is worth an undo
    entry. A detector that returns (0.0, 1.0) on a file with no silence must not
    push a no-op onto the eight-deep undo stack, or a batch drop of already-tight
    files would flush every genuine action out of it.
    """
    try:
        start, end = float(bounds[0]), float(bounds[1])
    except (TypeError, ValueError, IndexError):
        return False
    return start > min_delta or end < (1.0 - min_delta)
