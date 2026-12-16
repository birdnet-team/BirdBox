# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""The network's images computed in memory (clip_images) equal the PNG files matplotlib draws."""

import numpy as np
import pytest
from PIL import Image

from inference.utils import clip_images, log_floor
from inference.utils.spectrogram_render import render_spectrogram_image


def png_pixels(features, path):
    settings = log_floor.get_spectrogram_settings()
    render_spectrogram_image(features, str(path), sr=settings["sr"], hop_length=settings["hop_length"],
                             colormap="inferno", vmin=0.0, vmax=100.0)
    return np.asarray(Image.open(path).convert("RGB"))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_image_equals_the_png(tmp_path, seed):
    rng = np.random.default_rng(seed)
    # Log-floor features of a window: mostly 0..100, some below and above the colour range
    features = rng.normal(40.0, 30.0, size=(256, 252)).astype(np.float32)
    features[:, :5] = np.linspace(-20.0, 140.0, 256, dtype=np.float32)[:, None]
    assert np.array_equal(clip_images.clip_image(features), png_pixels(features, tmp_path / "clip.png"))


def test_colour_steps_quantize_as_matplotlib(tmp_path):
    # Values right at and next to the colour steps (k / 2.56), where float rounding matters
    steps = np.arange(256, dtype=np.float32) / np.float32(2.56)
    values = np.concatenate([steps, np.nextafter(steps, np.float32(-1)), np.nextafter(steps, np.float32(200)),
                             np.float32([0.0, 100.0, -0.001, 100.001, 99.999])])
    features = np.resize(values, (256, 252)).astype(np.float32)
    assert np.array_equal(clip_images.clip_image(features), png_pixels(features, tmp_path / "steps.png"))


def test_network_input_layout():
    images = [np.full((256, 256, 3), 255, np.uint8), np.zeros((256, 256, 3), np.uint8)]
    x = clip_images.network_input(images)
    assert x.shape == (2, 3, 256, 256) and x.dtype == np.float32
    assert x[0].min() == 1.0 and x[1].max() == 0.0


def test_low_band_at_the_bottom():
    levels = np.zeros((256, 252), np.uint8)
    levels[0, :] = 255           # the lowest mel band
    image = clip_images.levels_to_image(levels)
    table = clip_images.colormap_table_u8()
    assert (image[-1] == table[255]).all() and (image[0] == table[0]).all()
