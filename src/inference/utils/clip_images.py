# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
The network's input images, computed in memory from log-floor features.

The models were trained on 256x256 PNG images that matplotlib draws from the features
(``spectrogram_render.render_spectrogram_image``: ``librosa.display.specshow`` with the
inferno colormap, 0 to 100). This module computes the same pixels without matplotlib's
figure: about 0.6 ms per window instead of about 39 ms, and no files.

1. **Colormap levels** (``colormap_levels``): each feature value is normalized to
   [0, 1] and quantized into the colormap's 256 entries the way matplotlib does it, in
   float32: ``int(value / 100 * 256)``, below 0 the lowest entry, from 256 on the highest.
   Workers send these levels (one byte per value) to the parent.
2. **Image** (``levels_to_image``): the levels index the colormap's 8-bit RGB table
   (rounded, as matplotlib's Agg renderer writes the PNG), the low mel band goes to the
   bottom, and the 252 frames of a window are stretched to 256 columns by nearest
   neighbour, as the figure's rasterization picks the frame under each pixel centre.
3. **Network input** (``network_input``): uint8 RGB divided by 255 in float32, as the
   former YOLO pipeline of BirdBox 2.2.2 read the PNG files, as (N, 3, 256, 256).

``onnx_export.BirdDetectionGraph.render`` computes the same images inside the ONNX graph.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np

COLORMAP = "inferno"
COLORMAP_LEVELS = 256
VMIN = 0.0
VMAX = 100.0
IMAGE_SIZE = 256


@lru_cache(maxsize=None)
def colormap_table_u8(name: str = COLORMAP) -> np.ndarray:
    """The colormap's 8-bit RGB table (256, 3), as the Agg renderer writes it (rounded)."""
    import matplotlib

    table = np.asarray(matplotlib.colormaps[name](np.arange(COLORMAP_LEVELS)))[:, :3]
    return np.round(table * 255.0).astype(np.uint8)


@lru_cache(maxsize=None)
def nearest_column_index(source_width: int, target_width: int = IMAGE_SIZE) -> np.ndarray:
    """Source column of each output pixel column for a nearest-neighbour stretch (pixel centres)."""
    centers = (np.arange(target_width, dtype=np.float64) + 0.5) * source_width / target_width
    return np.floor(centers).astype(np.int64)


def colormap_levels(features: np.ndarray, vmin: float = VMIN, vmax: float = VMAX) -> np.ndarray:
    """Colormap index (uint8) of every feature value, as matplotlib's Normalize and Colormap compute it."""
    x = np.array(features, dtype=np.float32, copy=True)
    x -= np.float32(vmin)
    x /= np.float32(vmax - vmin)
    x *= np.float32(COLORMAP_LEVELS)
    x[x == COLORMAP_LEVELS] = COLORMAP_LEVELS - 1
    levels = np.clip(np.nan_to_num(x, nan=0.0), -1.0, float(COLORMAP_LEVELS)).astype(np.int64)
    return np.clip(levels, 0, COLORMAP_LEVELS - 1).astype(np.uint8)


def levels_to_image(levels: np.ndarray, colormap: str = COLORMAP) -> np.ndarray:
    """RGB image (256, 256, 3) uint8 of one window's colormap levels (n_mels, frames)."""
    columns = nearest_column_index(levels.shape[1], IMAGE_SIZE)
    picked = levels[::-1, :][:, columns]
    if picked.shape[0] != IMAGE_SIZE:
        rows = nearest_column_index(picked.shape[0], IMAGE_SIZE)
        picked = picked[rows, :]
    return colormap_table_u8(colormap)[picked]


def network_input(images_u8: Iterable[np.ndarray]) -> np.ndarray:
    """float32 (N, 3, 256, 256) in [0, 1] from RGB uint8 images (256, 256, 3)."""
    batch = np.stack(list(images_u8))
    return np.ascontiguousarray(batch.transpose(0, 3, 1, 2)).astype(np.float32) / np.float32(255.0)


def clip_image(features: np.ndarray) -> np.ndarray:
    """RGB image (256, 256, 3) uint8 of one window's log-floor features."""
    return levels_to_image(colormap_levels(features))
