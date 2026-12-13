# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
SPECTRAMORPHH — Transient Detection & Preservation
Detects onset frames in sources A and B.
Builds a modified morph envelope that snaps toward source A near A-transients
and toward source B near B-transients, preserving attack character.
"""
import numpy as np


def detect_onsets(audio, sr, hop=512, n_fft=2048):
    """Salience-gated spectral-flux onset detector. Returns sorted sample
    indices.

    REBUILT 2026-08-18. The old function was
    librosa.onset_detect with an ABSOLUTE delta on a material-dependent
    envelope, falling back to a home-rolled detector when librosa was
    absent — and the two paths disagreed by 25 events on the same input.
    Measured: 25 onsets in 4 s of a pure 440 Hz sine, 20 in stationary
    white noise, a click at t=0 missed entirely, and every detection ~11 ms
    (one hop) late. Downstream, stft._if_morph discarded its accumulated
    phase several times a second on SUSTAINED material, transient_envelope
    yanked alpha at phantom events, and build_onset_warp fed phantom
    anchors to the DTW.

    Now ONE implementation, no librosa:
    * log-compressed superflux (per-bin max-filtered previous frame, so
      vibrato is not an onset);
    * MULTIPLICATIVE local-median threshold plus a global salience gate —
      a stationary signal's flux sits at its own median and can never
      fire (pinned: 0 onsets on a pure sine AND on stationary noise);
    * sample-level refinement of each detection to the local energy-rise
      point, so the reported index is the attack, not the frame grid
      (pinned: click-train timing error <= 3 ms, t=0 included).
    """
    x = np.asarray(audio, dtype=np.float64)
    if x.size < 2 * hop or not np.any(np.abs(x) > 1e-9):
        return np.array([], dtype=int)
    from numpy.fft import rfft
    from scipy.signal import get_window
    win = get_window('hann', n_fft, fftbins=True)
    # Front-pad a full window of silence so an attack at t=0 has an
    # all-silence predecessor frame to flux against — the old detector
    # missed a click at sample 0 outright. Frame i then covers original
    # samples [i*hop - n_fft, i*hop): its END is at i*hop.
    xp = np.pad(x, (n_fft, hop))
    n_frames = 1 + (len(xp) - n_fft) // hop
    if n_frames < 3:
        return np.array([], dtype=int)
    nbins = n_fft // 2 + 1
    mags = np.empty((n_frames, nbins))
    for i in range(n_frames):
        s = i * hop
        mags[i] = np.abs(rfft(xp[s:s + n_fft] * win))
    peak = float(np.max(mags))
    if peak <= 1e-12:
        return np.array([], dtype=int)
    L = np.log1p(1000.0 * mags / peak)
    # Superflux: positive difference against the per-bin MAX of the
    # previous frame's 3-bin neighbourhood.
    prev = np.maximum(np.maximum(L[:-1, :-2], L[:-1, 1:-1]), L[:-1, 2:])
    d = np.maximum(L[1:, 1:-1] - prev, 0.0)
    flux = np.concatenate([[0.0], d.sum(axis=1)])
    fmax = float(np.max(flux))
    if fmax <= 1e-9:
        return np.array([], dtype=int)
    from scipy.ndimage import median_filter
    med_win = max(3, int(round(0.25 * sr / hop)) | 1)
    med = median_filter(flux, size=med_win, mode='nearest')
    thresh = 1.5 * med + 0.07 * fmax + 1e-12
    min_gap = max(1, int(round(0.05 * sr / hop)))

    cand = []
    last = -min_gap
    for i in range(1, n_frames - 1):
        if (flux[i] > thresh[i] and flux[i] >= flux[i - 1]
                and flux[i] >= flux[i + 1] and (i - last) >= min_gap):
            cand.append(i)
            last = i

    if not cand:
        return np.array([], dtype=int)

    # Sample-level refinement: the flux frame only brackets the attack
    # (its window covers the n_fft samples BEFORE its end); take the
    # steepest rise of a short energy envelope inside that span.
    env_w = 64
    kernel = np.ones(env_w) / env_w
    onsets = []
    for i in cand:
        end = i * hop             # end-of-window position, original coords
        s0 = max(0, end - n_fft - env_w)
        s1 = min(len(x), end + hop)
        if s1 - s0 < 2 * env_w:
            onsets.append(max(0, min(end, len(x) - 1)))
            continue
        seg = np.convolve(x[s0:s1] ** 2, kernel, mode='same')
        rise = np.diff(seg)
        onsets.append(s0 + int(np.argmax(rise)))
    onsets = sorted(set(onsets))
    # Re-apply the gap on the refined positions.
    gap = int(round(0.05 * sr))
    out = []
    for s in onsets:
        if not out or s - out[-1] >= gap:
            out.append(s)
    return np.array(out, dtype=int)


def transient_envelope(base_env, audio_a, audio_b, sr, n_frames,
                        strength=0.7, protection_ms=40, enabled=True, out_duration=10.0,
                        report=None):
    """
    Modify morph envelope to preserve transient character.

    Near A transients → pull alpha toward 0.0 (stay on source A)
    Near B transients → pull alpha toward 1.0 (stay on source B)
    Smoothly blends back to base_env away from transients.

    Parameters
    ----------
    base_env       : np.ndarray shape (n_frames,)  morph alpha values [0,1]
    audio_a/b      : source audio at SR_TARGET
    sr             : sample rate
    n_frames       : total frame count
    strength       : how hard to snap (0=none, 1=full snap)
    protection_ms  : half-width of protection window in milliseconds
    report         : optional dict — populated with onset counts so the caller
                     (engine) can surface "Transient Aware: no onsets found"
                     warnings instead of silently degrading to a no-op.
    """
    if not enabled or strength < 0.01:
        if report is not None:
            report['skipped'] = True
        return base_env

    env = base_env.copy()
    total_samples = max(len(audio_a), len(audio_b))
    # Both sources empty →
    # nothing to snap to, return the envelope as-is.
    if total_samples == 0:
        if report is not None:
            report['skipped'] = True
        return env
    # With grid matching,
    # sources play 1:1 on the render timeline — an
    # onset at sample s happens at render sample s, full stop. The old
    # mapping (s/src_len · n_frames) stretched time proportionally:
    # for a source shorter than the render it snapped the envelope at
    # k× the true time (in silence) and left the actual attack
    # unprotected. Map through the render grid instead: out_duration
    # (previously accepted but unused) gives the render length, so
    # samples-per-frame = out_n / n_frames, and onsets past the end of
    # the render window are simply out of the picture.
    out_n = max(1, int(round(float(out_duration) * sr)))
    spf   = out_n / max(n_frames, 1)          # render samples per env frame
    prot_frames = max(1, int(protection_ms * 0.001 * sr / spf))

    def apply_snap(onset_samples, target_alpha, src_len):
        if src_len == 0: return
        for s in onset_samples:
            if s >= out_n:
                continue                      # onset beyond the render window
            fi = int(s / spf)
            start = max(0, fi - 2)
            end   = min(n_frames, fi + prot_frames)

            for i in range(start, end):
                dist      = max(0, i - fi)
                proximity = max(0.0, 1.0 - dist / max(prot_frames, 1))

                if target_alpha == 1.0:
                    relevance = base_env[i]          # grows as morph → B
                else:
                    relevance = 1.0 - base_env[i]    # shrinks as morph → B

                weight = strength * proximity * relevance
                env[i] = env[i] * (1.0 - weight) + target_alpha * weight

    onsets_a = detect_onsets(audio_a, sr)
    onsets_b = detect_onsets(audio_b, sr)
    apply_snap(onsets_a, 0.0, len(audio_a))
    apply_snap(onsets_b, 1.0, len(audio_b))

    if report is not None:
        report['onsets_a'] = int(len(onsets_a))
        report['onsets_b'] = int(len(onsets_b))

    return np.clip(env, 0.0, 1.0)
