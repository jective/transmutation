# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
SPECTRAMORPHH — ADSR Envelope
Generates shaped amplitude envelopes with tension control on attack and release.
"""
import numpy as np


def generate_adsr(n_samples, sr, attack=0.0, decay=0.0, sustain=1.0, release=0.0,
                  attack_tension=0.0, release_tension=0.0):
    """
    Generate an ADSR amplitude envelope.

    Parameters
    ----------
    n_samples      : Total samples in the signal
    sr             : Sample rate
    attack         : Attack time (seconds)
    decay          : Decay time (seconds)
    sustain        : Sustain level [0, 1]
    release        : Release time (seconds)
    attack_tension : Curve shape [-1, 1]. +1 = convex/fast-start, -1 = concave/slow-start
    release_tension: Curve shape [-1, 1]. +1 = convex/fast-fall, -1 = concave/slow-fall

    Returns
    -------
    np.ndarray shape (n_samples,)
    """
    env = np.zeros(n_samples)
    sustain = float(np.clip(sustain, 0.0, 1.0))

    a_s = int(attack * sr)
    d_s = int(decay * sr)
    r_s = int(release * sr)
    if a_s == 0 and d_s == 0 and r_s == 0:
        return np.ones(n_samples)
    pos = 0

    # ── Attack ────────────────────────────────────────────────────────────
    if a_s > 0 and pos < n_samples:
        end = min(pos + a_s, n_samples)
        t = np.linspace(0.0, 1.0, end - pos)
        env[pos:end] = _tension(t, attack_tension)
        pos = end
    elif pos < n_samples:
        env[pos] = 1.0
        pos += 1

    # ── Decay ─────────────────────────────────────────────────────────────
    if d_s > 0 and pos < n_samples:
        end = min(pos + d_s, n_samples)
        t = np.linspace(0.0, 1.0, end - pos)
        env[pos:end] = 1.0 - (1.0 - sustain) * t
        pos = end

    # ── Sustain ───────────────────────────────────────────────────────────
    r_start = max(pos, n_samples - r_s)
    if pos < r_start:
        env[pos:r_start] = sustain
        pos = r_start

    # ── Release ───────────────────────────────────────────────────────────
    if r_s > 0 and pos < n_samples:
        end = min(pos + r_s, n_samples)
        t = np.linspace(0.0, 1.0, end - pos)
        env[pos:end] = sustain * (1.0 - _tension(t, release_tension))
        pos = end

    # ── Tail ──────────────────────────────────────────────────────────────
    if pos < n_samples:
        env[pos:] = 0.0

    return env


def _tension(t, tension):
    """Map linear ramp t ∈ [0,1] through a tension curve."""
    if abs(tension) < 1e-6:
        return t
    # tension > 0 → exponent < 1 → convex (shoots up fast, slows at top)
    # tension < 0 → exponent > 1 → concave (starts slow, accelerates)
    exponent = 2.0 ** (-tension * 2.0)   # maps [-1,1] → [4, 0.25]
    return t ** exponent


def apply_envelope(audio, envelope):
    """Multiply audio by envelope, resampling if lengths differ."""
    n = len(audio)
    if len(envelope) != n:
        envelope = np.interp(
            np.linspace(0, 1, n),
            np.linspace(0, 1, len(envelope)),
            envelope,
        )
    return audio * envelope
