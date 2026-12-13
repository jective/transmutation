# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Subharmonic generator — pitch tracking + sub-layer synthesis.

This is the DSP helper behind engine/effects.py::apply_subharmonic.
It does two jobs:

  1. estimate_f0_track — frame-wise fundamental tracking by autocorrelation,
     with a confidence gate, an energy gate (so silence stays silent), and
     median smoothing (so a single mis-tracked frame doesn't make the sub
     osc jump an octave). Returns per-sample f0 (Hz, 0 where unvoiced), a
     smooth voiced gate in [0,1], and a smooth amplitude envelope.

  2. synth_subharmonic — builds the added low layer in one of three modes:
       reinforce : a tracking band-pass resonator on the existing
                   fundamental (boosts the low end already present, in
                   phase, because it filters the real signal).
       synth     : a phase-continuous oscillator one octave below the
                   tracked fundamental — the classic sub-bass synth.
       both      : reinforce + synth.

Pitch-track method note (build-time decision): autocorrelation, not
yin/pyin. The workstation's only DSP deps are numpy/scipy (pyin lives in
librosa, which this generator does not require).
Autocorrelation with a normalised confidence measure is robust enough for
the sub-bass use-case — we only need the fundamental's octave, and the
median smoothing + energy gate cover the inharmonic/noisy frames where
autocorr is weakest (those frames simply read as unvoiced and contribute
no sub, which is the musically safe failure mode).
"""
import numpy as np
from scipy.signal import butter, lfilter

# Fundamental search range. 40 Hz floor (below low bass guitar/B0) up to
# 500 Hz (well above any musical fundamental we'd want to halve). Lags are
# derived from these at the actual sample rate.
F0_MIN = 40.0
F0_MAX = 500.0

# Per-frame gates. confidence = autocorr peak / zero-lag energy; below
# CONF_GATE the frame is treated as unvoiced (noisy/inharmonic). RMS_GATE
# is relative to the whole-signal peak RMS so quiet tails don't generate
# sub rumble.
CONF_GATE = 0.55
RMS_GATE  = 0.06


def estimate_f0_track(x, sr, frame=2048, hop=512,
                      amp_attack=0.020, amp_release=0.020):
    """Frame-wise f0 by autocorrelation.

    Returns (f0_samp, voiced_samp, amp_samp) each length len(x):
      f0_samp     per-sample fundamental in Hz (held across the frame;
                  0.0 where unvoiced)
      voiced_samp smoothed voiced gate in [0,1]
      amp_samp    smoothed amplitude envelope (asymmetric follower on |x|)

    amp_attack / amp_release (seconds) set how quickly the amplitude
    follower rises vs falls — i.e. how tightly the added sub layer tracks
    the dry signal's dynamics. Owner request (2026-06-03): expose the
    previously-hardcoded 20 ms symmetric ballistics as separate speed
    controls. Defaults reproduce the old 20/20 ms behaviour.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < frame:
        # Too short to track — single frame over the whole signal.
        frame = max(64, n)
        hop = frame

    lag_min = max(2, int(sr / F0_MAX))
    lag_max = min(frame - 1, int(sr / F0_MIN))

    starts = list(range(0, max(1, n - frame + 1), hop))
    if not starts:
        starts = [0]

    # Energy gate reference: peak frame RMS across the signal.
    frame_rms = []
    for st in starts:
        seg = x[st:st + frame]
        frame_rms.append(np.sqrt(np.mean(seg ** 2) + 1e-12))
    frame_rms = np.array(frame_rms)
    rms_ref = max(frame_rms.max(), 1e-9)

    f0_frames     = np.zeros(len(starts))
    voiced_frames = np.zeros(len(starts))
    win = np.hanning(frame)

    for fi, st in enumerate(starts):
        seg = x[st:st + frame]
        if len(seg) < frame:
            seg = np.concatenate([seg, np.zeros(frame - len(seg))])
        if frame_rms[fi] < RMS_GATE * rms_ref:
            continue                      # too quiet → unvoiced
        seg = seg * win
        # Autocorrelation via FFT (linear, zero-padded to avoid wrap).
        nfft = 1
        while nfft < 2 * frame:
            nfft *= 2
        spec = np.fft.rfft(seg, nfft)
        ac = np.fft.irfft(spec * np.conj(spec), nfft)[:frame]
        if ac[0] <= 0:
            continue
        search = ac[lag_min:lag_max + 1]
        if len(search) == 0:
            continue
        best = int(np.argmax(search)) + lag_min
        conf = ac[best] / ac[0]
        if conf < CONF_GATE:
            continue
        # Parabolic interpolation around the peak for sub-sample lag.
        if 0 < best < frame - 1:
            a, b, c = ac[best - 1], ac[best], ac[best + 1]
            denom = (a - 2 * b + c)
            shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
            lag = best + float(np.clip(shift, -1.0, 1.0))
        else:
            lag = best
        f0_frames[fi]     = sr / lag
        voiced_frames[fi] = 1.0

    # Median-smooth the f0 over voiced frames (window 5) to kill octave
    # jumps from the odd mis-tracked frame.
    f0_frames = _median_voiced(f0_frames, voiced_frames, win=5)

    # Expand frame values to per-sample (hold across the hop).
    f0_samp     = _frames_to_samples(f0_frames, starts, hop, n)
    voiced_raw  = _frames_to_samples(voiced_frames, starts, hop, n)

    # Smooth the voiced gate so the sub fades in/out instead of clicking.
    voiced_samp = _one_pole(voiced_raw, sr, tau=0.020)
    # Amplitude follower on the dry signal. Asymmetric ballistics: the
    # `attack` coefficient applies while the rectified input is rising,
    # `release` while it falls (owner-exposed speed controls; defaults
    # 20/20 ms reproduce the old symmetric one-pole).
    amp_samp    = _one_pole_ar(np.abs(x), sr, amp_attack, amp_release)
    return f0_samp, voiced_samp, amp_samp


def _median_voiced(f0, voiced, win=5):
    out = f0.copy()
    half = win // 2
    for i in range(len(f0)):
        if voiced[i] <= 0:
            continue
        lo, hi = max(0, i - half), min(len(f0), i + half + 1)
        seg = f0[lo:hi]
        vseg = voiced[lo:hi]
        vals = seg[vseg > 0]
        if len(vals):
            out[i] = float(np.median(vals))
    return out


def _frames_to_samples(frame_vals, starts, hop, n):
    out = np.zeros(n)
    for fi, st in enumerate(starts):
        end = st + hop if fi < len(starts) - 1 else n
        out[st:end] = frame_vals[fi]
    if starts and starts[0] > 0:
        out[:starts[0]] = frame_vals[0]
    return out


def _one_pole(x, sr, tau=0.02):
    """Causal one-pole smoother, time constant tau seconds."""
    a = float(np.exp(-1.0 / max(tau * sr, 1.0)))
    return lfilter([1.0 - a], [1.0, -a], x)


def _one_pole_ar(x, sr, attack=0.020, release=0.020):
    """Asymmetric (attack/release) one-pole envelope follower.

    Per sample: pick the attack coefficient when the rectified input is
    above the running envelope (rising), the release coefficient when it
    is below (falling). attack/release are time constants in seconds —
    smaller = faster tracking. This is the same ballistic follower the
    mod-matrix uses (engine/modmatrix.compute_envelope); kept local so
    the subharmonic helper has no import dependency on the mod engine.

    With attack == release this reduces to a symmetric smoother (the old
    behaviour, modulo a benign first-sample initial condition: the output
    is seeded with x[0] rather than the lfilter zero-state transient).
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    a_c = float(np.exp(-1.0 / max(attack  * sr, 1.0)))
    r_c = float(np.exp(-1.0 / max(release * sr, 1.0)))
    prev = x[0]
    out[0] = prev
    for i in range(1, n):
        c    = a_c if x[i] > prev else r_c
        prev = c * prev + (1.0 - c) * x[i]
        out[i] = prev
    return out


def synth_subharmonic(x, sr, mode='both', tone=0.3,
                      attack=0.020, release=0.020):
    """Build the sub layer (NOT including the dry signal).

    mode    : 'reinforce' | 'synth' | 'both'
    tone    : 0–1 brightness of the synth oscillator (low-pass cutoff)
    attack  : seconds — amplitude-follower rise speed (owner control)
    release : seconds — amplitude-follower fall speed (owner control)
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.zeros(0)

    f0, voiced, amp = estimate_f0_track(
        x, sr, amp_attack=attack, amp_release=release)

    sub = np.zeros(n)
    if mode in ('synth', 'both'):
        sub += _synth_osc(f0, voiced, amp, sr, tone)
    if mode in ('reinforce', 'both'):
        sub += _reinforce(x, f0, voiced, sr)
    return sub


def _synth_osc(f0, voiced, amp, sr, tone):
    """Phase-continuous oscillator one octave below f0, amplitude-followed."""
    n = len(f0)
    # Hold the last valid frequency through unvoiced gaps so phase stays
    # continuous; amplitude is gated to zero there anyway.
    f_sub = f0 / 2.0
    last = 0.0
    held = np.empty(n)
    for i in range(n):
        if f_sub[i] > 0:
            last = f_sub[i]
        held[i] = last
    phase = np.cumsum(2.0 * np.pi * held / sr)
    osc = np.sin(phase)
    # Low-pass the oscillator by tone (0 → ~120 Hz, 1 → ~1.2 kHz).
    fc = 120.0 + tone * (1200.0 - 120.0)
    fc = min(fc, sr * 0.45)
    b, a = butter(2, fc / (sr / 2.0), btype='low')
    osc = lfilter(b, a, osc)
    return osc * amp * voiced


def _reinforce(x, f0, voiced, sr, q=4.0):
    """Tracking band-pass resonator on the existing fundamental.

    Block-wise (256-sample) biquad band-pass whose centre follows f0, with
    continuous filter state so there's no per-block click. Output is gated
    by the voiced envelope.
    """
    n = len(x)
    bs = 256
    out = np.zeros(n)
    zi = None
    nyq = sr / 2.0
    for st in range(0, n, bs):
        seg = x[st:st + bs]
        if len(seg) == 0:
            break
        fc = float(np.median(f0[st:st + len(seg)]))
        if fc <= 0:
            # Unvoiced block: emit silence, keep state quiescent.
            zi = None
            continue
        fc = float(np.clip(fc, F0_MIN, nyq * 0.9))
        bw = fc / q
        lo = max(F0_MIN * 0.5, fc - bw / 2.0) / nyq
        hi = min(nyq * 0.95, fc + bw / 2.0) / nyq
        lo = float(np.clip(lo, 0.001, 0.98))
        hi = float(np.clip(hi, lo + 0.001, 0.99))
        b, a = butter(2, [lo, hi], btype='band')
        if zi is None or len(zi) != max(len(a), len(b)) - 1:
            zi = np.zeros(max(len(a), len(b)) - 1)
        filtered, zi = lfilter(b, a, seg, zi=zi)
        out[st:st + len(seg)] = filtered
    return out * voiced
