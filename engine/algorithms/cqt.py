# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Log-Frequency CQT Morph (experimental)

The Constant-Q Transform spaces its frequency bins GEOMETRICALLY (a constant
number per octave), so they follow musical pitch (semitones/octaves) instead
of the linear Hz grid of the STFT. Morphing magnitudes on that log-frequency
grid aligns the harmonic peaks of A and B by pitch, so pitch slides and chord
crossfades stay "in tune" rather than smearing across linear bins. This is the
ONE engine here that morphs in a pitch-coherent domain; every other algorithm
(STFT/SIN/SMS/FMT/TRN/VOC/ERB) is linear-frequency.

────────────────────────────────────────────────────────────────────────────
WHY THIS IMPLEMENTATION
────────────────────────────────────────────────────────────────────────────
Offline rendering allows higher latency in exchange for quality. Four risks
shape the implementation:

  Risk 1 — librosa.icqt reconstruction is approximate/lossy and colours even
    an identity round-trip.  → We do NOT use icqt. We morph MAGNITUDE in CQT
    space (phase discarded) and reconstruct with librosa.griffinlim_cqt, an
    iterative magnitude-only reconstruction. Latency-irrelevant means we can
    afford many iterations for cleaner phase.
  Risk 2 — CQT phase does not interpolate coherently; naive phase blending
    cancels.  → Sidestepped entirely: there is NO phase interpolation. Phase
    is *reconstructed* from the morphed magnitude by Griffin-Lim, which is
    coherent by construction.
  Risk 3 — no in-domain STFT blending.  → Accepted: this is an AUDIO-DOMAIN
    algorithm (not in STFT_DOMAIN); the mixer weighted-summed it in the
    audio domain, exactly like HPSS. (Moot since 2026-08-01 — that mixer
    was removed; CQT was unregistered 2026-07-31 and this file is kept for
    the honest rebuild, bin migration on the log grid.)
  Risk 4 — output sizing mismatch.  → trim_pad to out_n.

Magnitude morph is LINEAR (matching the STFT family's linear magnitude
interpolation in base.frame_interp), not log-domain. Log-domain (as ERB uses)
is a reasonable alternative for comparison.

Time/warp mapping: A and B CQT spectrograms are resampled column-wise onto a
common output frame grid; the morph envelope `env` (already transient-shaped
upstream when Transient-Aware is on) drives the per-frame alpha, and `warp_fn`
(onset alignment) warps B's column index — the same philosophy as
base.frame_interp / build_onset_warp, applied to CQT columns.

KNOWN CHARACTERISTICS (for ear review):
  • ENDPOINTS ARE RESYNTHESIZED, NOT SOURCE-FAITHFUL. At alpha=0 / alpha=1 the
    output is a Griffin-Lim resynthesis of A's / B's CQT MAGNITUDE — it
    preserves pitch and spectral content (FFT peak matches the source
    fundamental) but is NOT waveform-faithful: sample-wise correlation to the
    source can be low or even phase-inverted. This is inherent to the
    magnitude-only path, not a bug. Do not expect alpha=0 to ≈ source A.
  • Content above the CQT's top frequency (fmin·2^octaves) is not represented
    and is absent from the reconstruction — an inherent CQT band limit.
  • Transients soften relative to the source (a corollary of the above —
    GL invents phase that has no knowledge of the original attack transients).
  • n_iter defaults to 256 and hop to 256 (buzz fix 2026-06-01 — see _GL_ITERS
    / _HOP). At the old 64/512 the reconstruction was under-converged and left
    audible ~86 Hz amplitude-modulation buzz; 256/256 cuts identity AM ~18.5×.
    n_iter is overridable via the `cqt_iters` alg param ([16,1024]).
  • Determinism: random_state=0 is passed to griffinlim_cqt, so a given
    input+config renders reproducibly (needed for preset recall / regression).

Exposed parameters (UI code CQT → engine keys cqt_*):
  cqt_bins_per_octave (12–36): pitch resolution. 12 = semitone, 24 = quarter-
      tone, 36 = sixth-tone. Higher = finer harmonic alignment.
  cqt_octaves (4–9): number of octaves above fmin (C1≈32.7 Hz) to analyse.
      Higher = more high-frequency content captured (top = 32.7·2^octaves Hz).
"""
import threading
import warnings

import numpy as np

# Import order matters: engine.config pins NUMBA_CACHE_DIR in os.environ, and
# numba (pulled in by `import librosa`) reads that env var at import time, so
# engine.config / .base MUST be imported before librosa.
from .base import (MorphAlgorithm, energy_match, trim_pad,
                   check_cancel, RenderAborted, split_warp)
from engine.config import SR_TARGET

import librosa  # noqa: E402  — after engine.config sets NUMBA_CACHE_DIR

# Griffin-Lim iterations. Default raised 64 → 256 (buzz fix 2026-06-01):
# at 64 the reconstruction is under-converged, leaving heavy low-frequency
# amplitude modulation (audible buzz). Overridable via the `cqt_iters` alg
# param (clamped [16, 1024]) — it is exposed in the
# UI with a "128+ = minutes" descriptor. Latency is irrelevant for this tool.
_GL_ITERS = 256
# CQT hop. Reduced 512 → 256 (buzz fix): more reconstruction overlap pushes
# the residual hop-rate AM up from SR/512≈86 Hz to SR/256≈172 Hz and ~5×
# quieter. 256 = 2^8 is also the MINIMUM hop that still supports the full
# octave range (librosa CQT requires hop divisible by 2^(octaves-1); at the
# max octaves=9 that is 2^8=256). Combined with iters=256 this cuts identity
# AM ~18.5× (2.49 → 0.13).
_HOP = 256


class CQTMorph(MorphAlgorithm):
    """Pitch-coherent morph in the log-frequency CQT domain (Griffin-Lim resynth)."""

    @staticmethod
    def _resample_cols(spec: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Linear-interpolate the columns of a (bins, frames) spectrogram at
        fractional frame positions `idx` → (bins, len(idx))."""
        f = spec.shape[1]
        if f == 0:
            return np.zeros((spec.shape[0], len(idx)), dtype=spec.dtype)
        if f == 1:
            return np.repeat(spec, len(idx), axis=1)
        src = np.arange(f)
        out = np.empty((spec.shape[0], len(idx)), dtype=np.float64)
        for k in range(spec.shape[0]):
            out[k] = np.interp(idx, src, spec[k])
        return out

    def morph(self, a: np.ndarray, b: np.ndarray, env: np.ndarray,
              warp_fn=None) -> np.ndarray:
        out_n = self.out_n
        sr = SR_TARGET

        # ── Parameters (clamped to safe ranges) ───────────────────────
        bpo = int(self.alg_params.get('cqt_bins_per_octave', 24))
        bpo = max(12, min(36, bpo))
        # fmin·2^octaves must stay below Nyquist AND hop (512=2^9) requires
        # octaves <= 9. Clamp to [4, 9].
        octaves = int(self.alg_params.get('cqt_octaves', 8))
        octaves = max(4, min(9, octaves))
        n_bins = bpo * octaves
        fmin = librosa.note_to_hz('C1')

        # Griffin-Lim iterations (default 256; see _GL_ITERS). Overridable so
        # the UI lever / tests can tune it; clamped to a sane range.
        iters = int(self.alg_params.get('cqt_iters', _GL_ITERS))
        iters = max(16, min(1024, iters))

        a64 = np.ascontiguousarray(a, dtype=np.float32)
        b64 = np.ascontiguousarray(b, dtype=np.float32)

        # Cancellation + progress. Pre-fix CQT had no
        # check_cancel anywhere, so ABORT did nothing until the (256-default,
        # up-to-1024-iter "minutes") Griffin-Lim finished and the bar sat
        # frozen. We now poll the token at the analysis boundaries and run GL
        # itself in a polled daemon thread so a mid-GL abort returns within
        # ~0.2 s (the orphaned GL completes in the background and is discarded —
        # the same "in-flight work can't be killed" contract ola() uses for its
        # worker frames). GL is NOT chunked: librosa.griffinlim_cqt exposes no
        # resume-from-estimate hook and uses cross-iteration momentum, so
        # splitting it would diverge from the random_state=0 deterministic
        # render the design relies on.
        _setp = getattr(self.cfg.cancel, 'set_progress', None) if self.cfg.cancel else None

        # librosa emits "n_fft too large for input signal" warnings on the
        # upper octaves for short clips; harmless for the morph. Keep render
        # logs clean.
        check_cancel(self.cfg.cancel)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=UserWarning)

            # 1. Analyse → magnitude CQT spectrograms (bins × frames).
            C_a = np.abs(librosa.cqt(a64, sr=sr, hop_length=_HOP, fmin=fmin,
                                     n_bins=n_bins, bins_per_octave=bpo)).astype(np.float64)
            check_cancel(self.cfg.cancel)
            if _setp is not None:
                _setp(0.15, 'cqt')
            C_b = np.abs(librosa.cqt(b64, sr=sr, hop_length=_HOP, fmin=fmin,
                                     n_bins=n_bins, bins_per_octave=bpo)).astype(np.float64)
            check_cancel(self.cfg.cancel)
            if _setp is not None:
                _setp(0.35, 'cqt')

            F_a, F_b = C_a.shape[1], C_b.shape[1]
            # Output frame count must match what librosa.cqt produces for an
            # out_n-sample signal (1 + out_n//hop with the default centred
            # CQT) — griffinlim_cqt(length=out_n) round-trips through that
            # frame count, and a mismatch raises a broadcast error in its
            # momentum update. Deriving F_out this way keeps the morphed
            # spectrogram consistent with the length=out_n reconstruction.
            F_out = max(2, 1 + out_n // _HOP)

            # 2. Build the common output grid. t in [0,1] across F_out frames.
            # Side-aware onset-align warp (leader select).
            wa, wb = split_warp(warp_fn)
            t_grid = np.linspace(0.0, 1.0, F_out)
            if wa is not None:
                idx_a = np.array([wa(float(tt)) for tt in t_grid]) * (F_a - 1)
            else:
                idx_a = t_grid * (F_a - 1)
            if wb is not None:
                idx_b = np.array([wb(float(tt)) for tt in t_grid]) * (F_b - 1)
            else:
                idx_b = t_grid * (F_b - 1)

            # Per-frame morph alpha from env (already transient-shaped upstream).
            nf = len(env)
            if nf > 1:
                alpha = np.interp(t_grid, np.linspace(0.0, 1.0, nf),
                                  np.asarray(env, dtype=np.float64))
            else:
                alpha = np.full(F_out, float(env[0]) if nf else 0.0)

            # 3. Resample A/B onto the grid and LINEAR-morph magnitudes.
            A_rs = self._resample_cols(C_a, idx_a)
            B_rs = self._resample_cols(C_b, idx_b)
            C_morph = (1.0 - alpha)[None, :] * A_rs + alpha[None, :] * B_rs
            C_morph = np.maximum(C_morph, 0.0)

        # 4. Reconstruct coherent phase from the morphed magnitude (cancellable).
        #    random_state=0 makes Griffin-Lim's random phase init reproducible
        #    (preset recall / review comparisons / regression diffing all need a
        #    fixed render for a fixed input+config). length=out_n sizes the
        #    reconstruction intentionally instead of reconstruct-then-trim.
        check_cancel(self.cfg.cancel)
        if _setp is not None:
            _setp(0.5, 'cqt')
        y = self._griffinlim_cancellable(
            C_morph.astype(np.float32), iters, sr, fmin, bpo, out_n)

        # 5. Defensive size guard (length=out_n should already match) + energy
        #    match to the morph-weighted input RMS.
        out = trim_pad(np.asarray(y, dtype=np.float64), out_n)
        return energy_match(out, a, b, env,
                            warnings=self.cfg.warnings, alg_name='CQT')

    def _griffinlim_cancellable(self, C_morph, iters, sr, fmin, bpo, out_n):
        """Run librosa.griffinlim_cqt in a daemon worker, polling the cancel
        token so a mid-reconstruction ABORT returns within ~0.2 s.

        GL is a single atomic librosa call (no public resume hook + momentum
        state make chunking unsafe for the deterministic random_state=0 render),
        so we can't stop it early — but we can stop WAITING on it. On abort we
        raise RenderAborted and let the worker finish and discard its result;
        the thread is a daemon so it never blocks process shutdown. With no
        cancel token the worker still runs but we simply join it to completion
        (one blocking GL call, no early return)."""
        box = {}

        def _run():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', category=UserWarning)
                    box['y'] = librosa.griffinlim_cqt(
                        C_morph, n_iter=iters, sr=sr, hop_length=_HOP,
                        fmin=fmin, bins_per_octave=bpo, length=out_n,
                        random_state=0)
            except BaseException as e:   # noqa: BLE001 — re-raised on join
                box['err'] = e

        cancel = self.cfg.cancel
        t = threading.Thread(target=_run, name='cqt-griffinlim', daemon=True)
        t.start()
        while t.is_alive():
            if cancel is not None and cancel.is_set():
                raise RenderAborted()
            t.join(timeout=0.2)
        if 'err' in box:
            raise box['err']
        return box['y']
