# SPDX-FileCopyrightText: 2026 Felipe Marquezini
# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""Loading audio as mono float32, with soundfile and with the librosa fallback."""

import numpy as np
import pytest
import soundfile as sf

from inference.utils import audio_load

SR = 22050


@pytest.fixture
def stereo_wav(tmp_path):
    """Two seconds of two different tones, one per channel."""
    t = np.arange(2 * SR) / SR
    left = np.sin(2 * np.pi * 440 * t)
    right = 0.5 * np.sin(2 * np.pi * 880 * t)
    path = tmp_path / 'stereo.wav'
    sf.write(path, np.stack([left, right], axis=1).astype(np.float32), SR)
    return str(path), ((left + right) / 2).astype(np.float32)


def test_soundfile_downmixes_stereo(stereo_wav):
    path, expected = stereo_wav
    audio, sr = audio_load.load_audio_signal(path)
    assert sr == SR and audio.dtype == np.float32
    np.testing.assert_allclose(audio, expected, atol=1e-4)


def test_librosa_fallback_downmixes_stereo(stereo_wav, monkeypatch):
    path, expected = stereo_wav

    def unsupported(*args, **kwargs):
        raise RuntimeError('format not supported')

    monkeypatch.setattr(audio_load.sf, 'read', unsupported)
    audio, sr = audio_load.load_audio_signal(path)
    assert sr == SR and audio.dtype == np.float32
    np.testing.assert_allclose(audio, expected, atol=1e-4)


def test_on_fallback_gets_the_soundfile_error(stereo_wav, monkeypatch):
    path, _ = stereo_wav
    error = RuntimeError('format not supported')

    def unsupported(*args, **kwargs):
        raise error

    monkeypatch.setattr(audio_load.sf, 'read', unsupported)
    seen = []
    audio_load.load_audio_signal(path, on_fallback=seen.append)
    assert seen == [error]


def test_on_fallback_not_called_when_soundfile_works(stereo_wav):
    path, _ = stereo_wav
    seen = []
    audio_load.load_audio_signal(path, on_fallback=seen.append)
    assert seen == []
