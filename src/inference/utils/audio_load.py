# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""Load audio for inference without pulling in YOLO / PyTorch."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
import soundfile as sf


def load_audio_signal(
    audio_path: str,
    on_fallback: Optional[Callable[[Exception], None]] = None,
) -> Tuple[np.ndarray, int]:
    """
    Load an audio file as mono float32.

    Tries soundfile first, then librosa. Raises Exception if both fail.
    ``on_fallback``, if given, is called with soundfile's error before librosa is tried.
    """
    try:
        # (frames, channels) for multi-channel files
        audio, sr = sf.read(audio_path, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
    except Exception as sf_error:
        if on_fallback is not None:
            on_fallback(sf_error)
        try:
            import librosa

            # librosa returns (channels, frames); let it average the channels
            audio, sr = librosa.load(audio_path, sr=None, mono=True, dtype=np.float32)
        except Exception as librosa_error:
            raise Exception(
                f"Failed to load audio file with both methods:\n"
                f"  - soundfile: {sf_error}\n"
                f"  - librosa: {librosa_error}\n"
                f"File may be corrupted or in an unsupported format.\n"
                f"Try re-encoding: ffmpeg -i {audio_path} -c:a flac output.flac"
            )

    return audio, sr
