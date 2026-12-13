# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
VAE Training Data Capture  v1.0

Passively records mel-spectrogram data from every render when enabled.
Enable by setting the environment variable before starting the server:

    set TRANSMUTATION_CAPTURE=1   (Windows)
    export TRANSMUTATION_CAPTURE=1  (Unix)

Each render writes one .npz file to training_data/:
    mel_a, mel_b, mel_c, mel_d  — log1p mel spectrograms of each source present
    mel_out                     — log1p mel spectrogram of morphed output
    env                         — morph alpha envelope (float32 array)
    sr                          — sample rate scalar

Mel spectrograms use n_mels=128, n_fft=2048, hop=512 — fixed regardless of
render settings so all training samples share the same feature shape.
"""
import os
import tempfile
import time
import uuid
import numpy as np
from pathlib import Path

CAPTURE_DIR = Path(__file__).parent.parent / 'training_data'
_ENABLED    = os.environ.get('TRANSMUTATION_CAPTURE', '0') == '1'

_N_FFT  = 2048
_HOP    = 512
_N_MELS = 128


def is_enabled() -> bool:
    return _ENABLED


def save(sources: dict, morphed: np.ndarray, env: np.ndarray, sr: int) -> None:
    """
    sources : {key: np.ndarray}  — pre-processed float64 source audio
    morphed : np.ndarray         — morphed output audio
    env     : np.ndarray         — morph alpha envelope
    sr      : int                — sample rate
    """
    if not _ENABLED:
        return
    try:
        import librosa
        CAPTURE_DIR.mkdir(exist_ok=True)

        data = {
            'env': env.astype(np.float32),
            'sr':  np.array(sr, dtype=np.int32),
        }

        for key, audio in sources.items():
            S   = np.abs(librosa.stft(audio.astype(np.float32),
                                      n_fft=_N_FFT, hop_length=_HOP))
            mel = librosa.feature.melspectrogram(S=S**2, sr=sr, n_mels=_N_MELS)
            data[f'mel_{key}'] = np.log1p(mel).astype(np.float32)

        S_out   = np.abs(librosa.stft(morphed.astype(np.float32),
                                      n_fft=_N_FFT, hop_length=_HOP))
        mel_out = librosa.feature.melspectrogram(S=S_out**2, sr=sr, n_mels=_N_MELS)
        data['mel_out'] = np.log1p(mel_out).astype(np.float32)

        stamp = time.strftime('%Y%m%d-%H%M%S')
        path = CAPTURE_DIR / f'render_{stamp}_{uuid.uuid4().hex[:12]}.npz'
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                    dir=CAPTURE_DIR,
                    prefix=f'.{path.stem}.',
                    suffix='.tmp',
                    delete=False) as tmp:
                tmp_path = Path(tmp.name)
                np.savez_compressed(tmp, **data)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
        print(f'[VAE] captured → {path.name}  '
              f'({", ".join(f"mel_{k}" for k in sources.keys())}, mel_out)')

    except Exception as exc:
        print(f'[VAE] capture failed: {exc}')
