#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Export a trained YOLO bird detection model to a self-contained ONNX graph.

The exported graph takes raw audio samples and returns merged detections.
Everything that ``src/inference/detect_birds.py`` does around the network is
part of the graph: log-floor feature extraction, spectrogram image rendering, clip
windowing, non-maximum suppression, pixel to time/frequency mapping, and song
reconstruction. A consumer therefore only needs an ONNX runtime, no librosa,
matplotlib, or Ultralytics.

The Ultralytics exporter is deliberately not used here. It only converts the
network itself and leaves pre- and postprocessing to the caller.

Graph interface
---------------
Input  ``audio``       float32, shape ``(num_samples,)``
                       Mono waveform, 32000 Hz, range [-1, 1]. The waveform is
                       right-padded with silence until the last 3 s clip on the
                       1.5 s grid is complete. Detections that fall only in
                       that silence are removed.
Input  ``conf``        float32, shape ``(1,)``
                       Confidence threshold. Required. Suggested default 0.15
                       for Just-Bird, 0.21 for Birds-With-Labels (also stored in
                       ONNX metadata as ``default_conf``).
Input  ``song_gap``    float32, shape ``(1,)``
                       Required. Song-merge graphs: max gap in seconds between
                       detections to merge into the same song, suggested 0.1.
                       Window-fusion graphs (call-level default): the phrase gap,
                       0 keeps call-level boxes, above 0 joins same-band boxes
                       closer than that into phrase boxes. The suggestion is
                       stored in ONNX metadata as ``default_song_gap``, the
                       merge as ``merge_method``.
Output ``detections``  float32, shape ``(num_detections, 8)`` with columns
                       ``[time_start, time_end, freq_low_hz, freq_high_hz,
                       avg_confidence, max_confidence, detections_merged,
                       class_id]``.
Output ``labels``      float32, shape ``(num_detections, 6)``. Models with a
                       bird class (Birds-With-Labels) only: the top three
                       species ids of each detection, then their scores, -1 and
                       0 where there is none. ``class_id`` is the first of them
                       when its score reaches 0.25 (metadata
                       ``default_label_conf``), else the bird class, as in
                       ``detect_birds.py``.

Times are seconds from the start of the input audio. Frequencies are Hz.
Rows are merged segments, matching the default ``detect_birds.py`` merge
path for the model's species mapping (window fusion for
Just-Bird and Birds-With-Labels, song reconstruction for other models).

Reimplemented dependencies
--------------------------
ONNX cannot express librosa, scipy, or matplotlib calls, so the pieces used by
the detection pipeline are reimplemented here with numpy (constants baked into
the graph) and torch (graph operations):

* flattop analysis window (``scipy.signal.get_window``)
* STFT, as a DFT in two stages of matrix products (``librosa.stft``, see
  ``two_stage_dft``)
* HTK mel filterbank (``librosa.filters.mel``)
* the log-floor features (dB minus each band's 20th-percentile noise floor),
  with the percentile taken from a sort (``numpy.percentile``, linear)
* colormap lookup and figure rasterization (``librosa.display.specshow``)
* NMS and box decoding (``ultralytics`` postprocessing)
* song reconstruction and window fusion (``merge_detections`` in ``detect_birds.py``)

The rendered spectrogram images are bit-identical to the PNG files the reference
pipeline writes, up to float32 rounding of the noise floor near colour steps.

Known deviations from detect_birds.py
-------------------------------------
* No resampling. The graph expects 32000 Hz audio, because a fixed graph cannot
  express an arbitrary sample rate conversion. Resample before feeding audio in.
* Each clip's noise floor is taken over the 60 s up to the clip's end (the
  rolling floor), on one frame grid for the whole file, matching
  ``log_floor.compute_features_for_inference``. The graph walks the file in 60 s
  segments inside an ONNX ``Loop``, so peak memory stays near one segment's
  spectrogram (with the 60 s before it) plus that segment's clips. The model also
  holds two streaming graphs as ONNX functions (``birdbox.stream``), which the
  browser demo runs a few seconds of audio at a time.
* With the deprecated segment floor (``BIRDBOX_FLOOR_WINDOW=segment``) the floor
  is taken per 60 s segment instead, and the first 100 frames are repeated in
  front of each segment (a warm-up kept from the training pipeline, they enter
  the floor percentile). The reference repeats ``frames // 4`` when that is smaller, which
  only happens for inputs below roughly 4.3 s.
* ``--max-det`` limits detections per class and clip, not per clip. The
  Ultralytics pre-NMS cap of 30000 boxes is not applied. Both only matter at
  very low confidence thresholds.

Usage:
    python src/inference/onnx_export.py
    python src/inference/onnx_export.py --pt-model models/Birds-With-Labels_fp32.pt --precision fp16
    python src/inference/onnx_export.py --precision fp32 --output-path build/bird.onnx
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    import onnx

# Installed (pip install birdbox), this module is part of the package `birdbox` and uses
# package imports. Run from the repository or imported with src/ on sys.path, it puts
# src/ on sys.path for the top-level imports, as before.
_IN_BIRDBOX_PACKAGE = (__package__ or "").split(".")[0] == "birdbox"
if _IN_BIRDBOX_PACKAGE:
    from .. import config
else:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config

try:
    from .utils import bird_labels
except ImportError:
    from utils import bird_labels

DEFAULT_PT_MODEL = "models/Just-Bird_fp32.pt"
DEFAULT_OUTPUT_TEMPLATE = "private_models/{model_name}_{precision}.onnx"
DEFAULT_OPSET = 17  # operation set version

# --------------------------------------------------------------------------- #
# Pipeline constants
#
# These mirror src/inference/utils/log_floor.get_spectrogram_settings()
# and src/config.py. Keep them in sync with the training settings.
# --------------------------------------------------------------------------- #

SAMPLE_RATE = 32000
N_FFT = 2048
WIN_LENGTH = 2048
HOP_LENGTH = 375
N_MELS = 256
FMIN = 50
FMAX = 15000

FLOOR_PERCENTILE = 20.0   # noise floor: this percentile of each band over the segment
FLOOR_LO_DB = -3.0        # dB above the floor at the lowest colour (VMIN)
FLOOR_HI_DB = 45.0        # dB above the floor at the highest colour (VMAX)
FLOOR_MIN_POWER = 1e-10   # power floor before the log
LEFT_PAD_SECONDS = 0.5
WARMUP_FRAMES = 100  # frames repeated in front of each segment (in the floor percentile)
SEGMENT_SECONDS = float(config.FEATURE_SEGMENT_SECONDS)  # 60
# Context padding around each feature segment (log_floor.compute_features_for_inference).
SEGMENT_CONTEXT_SECONDS = 2.0
SEGMENT_SAMPLES = int(SEGMENT_SECONDS * SAMPLE_RATE)
# Rolling floor (config.FLOOR_WINDOW_SECONDS, 60 s; BIRDBOX_FLOOR_WINDOW overrides it): each
# clip's floor over this many seconds up to the clip's end, as log_floor.rolling_floor.
# None is the deprecated floor per 60 s segment (BIRDBOX_FLOOR_WINDOW=segment)
FLOOR_WINDOW_SECONDS = config.FLOOR_WINDOW_SECONDS
# Frame m of the rolling floor's grid starts at sample m * HOP_LENGTH + FRAME_ORIGIN, where the
# segment code's frames fall in the first segment (log_floor.FRAME_ORIGIN)
FRAME_ORIGIN = (int(LEFT_PAD_SECONDS * SAMPLE_RATE) // HOP_LENGTH) * HOP_LENGTH - int(LEFT_PAD_SECONDS * SAMPLE_RATE)
CONTEXT_SAMPLES = int(SEGMENT_CONTEXT_SECONDS * SAMPLE_RATE)

# detect_birds.py maps audio to the range [-2**31, 2**31[ before the STFT.
AUDIO_SCALE = float(2 ** 31)

CLIP_LENGTH_SECONDS = float(config.CLIP_LENGTH)          # 3
CLIP_HOP_SECONDS = CLIP_LENGTH_SECONDS / 2               # 1.5
CLIP_FRAMES = 252                                        # frames per 3 s clip
CLIP_HOP_FRAMES = int(CLIP_HOP_SECONDS * SAMPLE_RATE) // HOP_LENGTH  # 128

IMAGE_SIZE = config.HEIGHT_AND_WIDTH_IN_PIXELS           # 256
COLORMAP = "inferno"
COLORMAP_LEVELS = 256
VMIN = 0.0
VMAX = 100.0

# Frequency range of the spectrogram images (detect_birds.BirdCallDetector).
MAX_FREQ = 15000
MIN_FREQ = 50

# The suggested conf comes from detect_birds.resolve_conf (0.15 for Just-Bird,
# 0.21 for Birds-With-Labels).
DEFAULT_NMS_IOU = 0.7
DEFAULT_SONG_GAP = 0.1
# Fusion graphs: the song_gap input is the phrase gap (0 = off); its default
# comes from detect_birds.resolve_phrase_gap (0.05 s for Just-Bird, 0 otherwise).
DEFAULT_MAX_DET = 300

# Window fusion (detect_birds.fuse_window_detections). Keep in sync with the
# FUSION_* constants there.
FUSION_WBF_IOU = 0.4
FUSION_JOIN_GAP = -0.05
FUSION_JOIN_FREQ_IOU = 0.8
FUSION_NESTED_RATIO = 0.8

PRECISION_CHOICES = ("fp32", "fp16", "native")
TORCH_DTYPE_FOR_PRECISION = {"fp32": torch.float32, "fp16": torch.float16}

MIN_AUDIO_SECONDS = CLIP_LENGTH_SECONDS
MIN_CLIP_SAMPLES = int(round(CLIP_LENGTH_SECONDS * SAMPLE_RATE))
CLIP_HOP_SAMPLES = int(round(CLIP_HOP_SECONDS * SAMPLE_RATE))
TRACE_SECONDS = 6.0  # waveform length used while tracing the graph

REPO_ROOT = Path(__file__).resolve().parents[2]


def default_verify_audio(root: Path = REPO_ROOT) -> Optional[Path]:
    """tests/test.wav of a repository checkout, or None in the installed package,
    which has no test recording (there, root is site-packages)."""
    path = root / "tests" / "test.wav"
    return path if path.is_file() else None


DEFAULT_VERIFY_AUDIO = default_verify_audio()

# Merged-song output layout (matches reconstruct_songs fields).
SONG_COLUMNS = 8
SONG_COL_TIME_START = 0
SONG_COL_TIME_END = 1
SONG_COL_FREQ_LOW = 2
SONG_COL_FREQ_HIGH = 3
SONG_COL_AVG_CONF = 4
SONG_COL_MAX_CONF = 5
SONG_COL_MERGED = 6
SONG_COL_CLASS = 7

# Raw per-clip detection layout before song reconstruction.
RAW_COL_CLIP = 0
RAW_COL_TIME_START = 1
RAW_COL_TIME_END = 2
RAW_COL_FREQ_LOW = 3
RAW_COL_FREQ_HIGH = 4
RAW_COL_CONF = 5
RAW_COL_CLASS = 6
RAW_COL_CLIP_START = 7   # absolute start of the detection's clip (window fusion)
RAW_COL_FILE_END = 8     # end of the file's last clip (window fusion)
RAW_COLUMNS = 9
# Bird-class graphs: the boxes around a kept box whose species scores it takes (species_labels).
LABEL_POOL_ANCHORS = 64

# The DFT in two stages: sample DFT_N2 n1 + n2 of a frame, bin k1 + DFT_N1 k2 (N_FFT = DFT_N1 DFT_N2)
DFT_N1, DFT_N2 = 32, 64
# The mel bands in groups: each group only multiplies the bins its bands reach
MEL_GROUPS = (0, 96, 160, 208, N_MELS)


def _pad_to_clip_length(samples: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Right-pad with silence until the last clip window is complete.

    Clip starts sit on a 1.5 s grid. A 5.8 s file becomes 6.0 s so the window
    from 3.0 s to 6.0 s can be scored. The pad length uses tensor ops, not a
    Python branch. Export traces a 6 s example, and a branch taken on that
    example would be erased from the graph.

    Returns the padded waveform and the original duration in seconds.
    The appended silence is one clip long, which covers the longest gap
    (just under 3 s for a very short file, just under 1.5 s otherwise).
    """
    num_samples = samples.shape[0]
    content_end = samples.new_zeros(()).float() + (num_samples / float(SAMPLE_RATE))
    num_samples_t = samples.new_zeros(()).long() + num_samples
    min_samples_t = num_samples_t.new_zeros(()).long() + MIN_CLIP_SAMPLES
    extra = torch.clamp(num_samples_t - min_samples_t, min=0)
    steps = torch.div(extra + (CLIP_HOP_SAMPLES - 1), CLIP_HOP_SAMPLES, rounding_mode="floor")
    target = min_samples_t + steps * CLIP_HOP_SAMPLES
    silence = samples.new_zeros((MIN_CLIP_SAMPLES,))
    extended = torch.cat([samples, silence], dim=0)
    return extended[:target], content_end


def _limit_raw_to_content(
    raw: torch.Tensor,
    content_end: torch.Tensor,
    file_duration: torch.Tensor,
) -> torch.Tensor:
    """Drop detections that start in the silence pad and trim the rest.

    ``file_duration`` is the analyzed length, including silence. Files that
    already end on a clip boundary are returned unchanged.
    """
    content = content_end.reshape(())
    analyzed = file_duration.reshape(())
    was_padded = analyzed > (content + (0.5 / float(SAMPLE_RATE)))
    far = content.new_tensor(1.0e6)
    limit = torch.where(was_padded, content, far)
    ends = torch.minimum(raw[:, RAW_COL_TIME_END], limit)
    starts = raw[:, RAW_COL_TIME_START]
    keep_short = ((starts < limit) & (ends > starts)).to(dtype=raw.dtype)
    # Unpadded files keep every row. Where on bool is not implemented in ORT.
    padded_f = was_padded.to(dtype=raw.dtype)
    keep = keep_short * padded_f + (1.0 - padded_f)
    limited = raw.clone()
    limited[:, RAW_COL_TIME_END] = ends
    return limited[keep > 0.5]


# --------------------------------------------------------------------------- #
# Reimplemented librosa / scipy / matplotlib helpers (numpy, export time only)
# --------------------------------------------------------------------------- #

def hz_to_mel_htk(frequency: np.ndarray) -> np.ndarray:
    """Convert Hz to mel on the HTK scale (librosa.hz_to_mel with htk=True)."""
    return 2595.0 * np.log10(1.0 + np.asarray(frequency, dtype=np.float64) / 700.0)


def mel_to_hz_htk(mel: np.ndarray) -> np.ndarray:
    """Convert mel to Hz on the HTK scale (librosa.mel_to_hz with htk=True)."""
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def flattop_window(length: int) -> np.ndarray:
    """
    Build the periodic flattop window used by the STFT.

    Equivalent to ``scipy.signal.get_window("flattop", length, fftbins=True)``,
    which librosa calls internally. The periodic variant is a symmetric window
    of ``length + 1`` points with the last sample dropped.
    """
    coefficients = (0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368)
    angle = np.linspace(-np.pi, np.pi, length + 1)
    window = np.zeros(length + 1, dtype=np.float64)
    for order, coefficient in enumerate(coefficients):
        window += coefficient * np.cos(order * angle)
    return window[:-1]


# SPDX-SnippetBegin
# SPDX-SnippetCopyrightText: 2013-2023 librosa development team
# SPDX-License-Identifier: ISC
# Adapted from librosa.filters.mel (librosa 0.11.0). The full ISC license text
# is reproduced in NOTICE.md.
def mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    """
    Build the HTK mel filterbank with Slaney normalization.

    Equivalent to ``librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels,
    fmin=fmin, fmax=fmax, htk=True)``.

    Returns:
        Filterbank of shape ``(n_mels, 1 + n_fft // 2)``
    """
    n_bins = 1 + n_fft // 2
    fft_frequencies = np.linspace(0, sr / 2.0, n_bins, dtype=np.float64)

    mel_edges = mel_to_hz_htk(
        np.linspace(hz_to_mel_htk(fmin), hz_to_mel_htk(fmax), n_mels + 2)
    )
    edge_widths = np.diff(mel_edges)
    ramps = np.subtract.outer(mel_edges, fft_frequencies)

    weights = np.zeros((n_mels, n_bins), dtype=np.float64)
    for band in range(n_mels):
        lower = -ramps[band] / edge_widths[band]
        upper = ramps[band + 2] / edge_widths[band + 1]
        weights[band] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney normalization: equal area per band.
    enorm = 2.0 / (mel_edges[2 : n_mels + 2] - mel_edges[:n_mels])
    weights *= enorm[:, np.newaxis]

    return weights
# SPDX-SnippetEnd


def two_stage_dft(window: np.ndarray, n_bins: int) -> Dict[str, np.ndarray]:
    """
    Constants of a windowed DFT in two stages (Cooley-Tukey), for
    BirdDetectionGraph.power_spectrogram. With ``n = N2 n1 + n2`` and
    ``k = k1 + N1 k2``, the DFT of N = N1 N2 samples is a DFT over n1, a phase per
    ``(k1, n2)``, and a DFT over n2. The frames are real, so ``k1 = 0 .. N1 / 2`` is
    enough: bin k with a larger k1 has the power of bin ``N - k``.

    MatMul with constant matrices is used instead of an ONNX STFT node because MatMul
    is supported by every runtime and execution provider, while the signal operators
    of opset 17 are frequently missing (WebGL, WebGPU, trimmed WASM builds).
    """
    n_fft, n1, n2 = len(window), DFT_N1, DFT_N2
    if n1 * n2 != n_fft:
        raise ValueError(f"{n1} x {n2} is not the FFT size {n_fft}")
    half = n1 // 2 + 1
    turn = 2.0 * np.pi
    stage1 = turn * (np.outer(np.arange(n1), np.arange(half)) % n1) / n1
    twiddle = turn * np.outer(np.arange(half), np.arange(n2)) / n_fft
    stage2 = turn * (np.outer(np.arange(n2), np.arange(n2)) % n2) / n2
    cos2, sin2 = np.cos(stage2), np.sin(stage2)
    samples = (np.arange(n1)[:, np.newaxis] * n2 + np.arange(n2)).T.reshape(-1)     # (n2, n1) order
    bins = np.arange(n_bins)
    mirrored = np.where(bins % n1 < half, bins, n_fft - bins)
    return {
        "dft_samples": samples.astype(np.int32),
        "dft_window": window[samples],
        "dft_stage1": np.concatenate([np.cos(stage1), -np.sin(stage1)], axis=1),    # (n1, 2 half)
        "dft_cos": np.cos(twiddle),                                                 # (half, n2)
        "dft_sin": np.sin(twiddle),
        "dft_stage2": np.block([[cos2, -sin2], [sin2, cos2]]),                      # (2 n2, 2 n2)
        "dft_bins": ((mirrored % n1) * n2 + mirrored // n1).astype(np.int64),
    }


def colormap_lookup_table(name: str = COLORMAP) -> np.ndarray:
    """
    Return the 8-bit RGB lookup table of a matplotlib colormap, scaled to [0, 1].

    ``librosa.display.specshow`` rasterizes feature values through this table, and
    Ultralytics then divides the resulting image by 255. Indexing the colormap
    with integers returns its entries directly, without going through a
    normalization step.

    The Agg renderer rounds colors to 8 bit, unlike ``bytes=True``, which
    truncates. Rounding here keeps the table bit-identical to the PNG files the
    reference pipeline writes.

    Returns:
        Table of shape ``(256, 3)``
    """
    import matplotlib

    colormap = matplotlib.colormaps[name]
    table = np.asarray(colormap(np.arange(COLORMAP_LEVELS)))[:, :3]
    return np.round(table * 255.0) / 255.0


def nearest_column_index(source_width: int, target_width: int) -> np.ndarray:
    """
    Map output pixel columns to source columns for a nearest-neighbour resize.

    ``pcolormesh`` draws one hard-edged quad per feature frame with antialiasing
    disabled, so rasterizing 252 frames into a 256 pixel wide figure picks the
    frame that covers each pixel center.
    """
    centers = (np.arange(target_width, dtype=np.float64) + 0.5) * source_width / target_width
    return np.floor(centers).astype(np.int64)


# --------------------------------------------------------------------------- #
# Non-maximum suppression
# --------------------------------------------------------------------------- #

class _NonMaxSuppression(torch.autograd.Function):
    """
    ONNX ``NonMaxSuppression`` with an eager fallback used while tracing.

    The ONNX operator suppresses per batch entry and per class in one call,
    which is exactly what the Ultralytics postprocessing does with its class
    offset trick. Boxes stay in ``xywh``, so ``center_point_box=1``.
    """

    @staticmethod
    def forward(ctx, boxes, scores, max_output_per_class, iou_threshold, score_threshold):
        from torchvision.ops import nms

        limit = int(max_output_per_class.item())
        iou = float(iou_threshold.item())
        minimum_score = float(score_threshold.item())

        half_size = boxes[..., 2:] / 2.0
        corners = torch.cat([boxes[..., :2] - half_size, boxes[..., :2] + half_size], dim=-1)

        selected = []
        for batch in range(boxes.shape[0]):
            for class_id in range(scores.shape[1]):
                class_scores = scores[batch, class_id]
                candidates = (class_scores > minimum_score).nonzero().flatten()
                if candidates.numel() == 0:
                    continue
                kept = nms(
                    corners[batch].index_select(0, candidates),
                    class_scores.index_select(0, candidates),
                    iou,
                )[:limit]
                for box_index in candidates.index_select(0, kept).tolist():
                    selected.append([batch, class_id, box_index])

        return torch.tensor(selected, dtype=torch.int64, device=boxes.device).reshape(-1, 3)

    @staticmethod
    def symbolic(g, boxes, scores, max_output_per_class, iou_threshold, score_threshold):
        return g.op(
            "NonMaxSuppression",
            boxes,
            scores,
            max_output_per_class,
            iou_threshold,
            score_threshold,
            center_point_box_i=1,
        )


# --------------------------------------------------------------------------- #
# Song reconstruction
# --------------------------------------------------------------------------- #

@torch.jit.script
def reconstruct_songs_tensor(raw: torch.Tensor, song_gap: torch.Tensor) -> torch.Tensor:
    """
    Merge temporally adjacent detections into songs.

    Matches ``reconstruct_songs`` in ``detect_birds.py`` for a single file:
    group by class, sort by start time, extend a song while the gap to the
    current song end stays within ``song_gap``, then sort the result by start
    time.

    State updates use ``torch.where`` on a packed vector. Plain Python
    ``if``/``else`` assignments on scalar carries miscompile under the
    TorchScript ONNX Loop lowering and corrupt running confidence sums.

    Args:
        raw: Raw detections ``(N, >= 7)`` with columns
            ``[clip_index, time_start, time_end, freq_low, freq_high, score, class]``
            (the raw layout's clip start and file end columns are ignored here).
        song_gap: Shape ``(1,)`` max gap in seconds.

    Returns:
        Songs ``(M, 8)`` with columns
        ``[time_start, time_end, freq_low, freq_high, avg_conf, max_conf,
        detections_merged, class_id]``.
    """
    empty = torch.zeros((0, 8), dtype=raw.dtype, device=raw.device)
    if raw.size(0) == 0:
        return empty

    gap = song_gap.reshape(-1)[0].to(dtype=raw.dtype)
    one = torch.ones((), dtype=raw.dtype, device=raw.device)

    # Sort by class, then by start time. 1e6 seconds is far beyond any clip.
    # The key is float64: in float32, class * 1e6 leaves about 0.1 s of time
    # resolution, and PyTorch and ORT break the resulting ties differently.
    sort_key = raw[:, 6].to(torch.float64) * 1.0e6 + raw[:, 1].to(torch.float64)
    order = torch.argsort(sort_key)
    dets = raw.index_select(0, order)

    songs = torch.zeros((dets.size(0), 8), dtype=raw.dtype, device=raw.device)
    written = 0
    # Packed state: start, end, flo, fhi, sum, max, n, cls
    state = torch.stack(
        (
            dets[0, 1],
            dets[0, 2],
            dets[0, 3],
            dets[0, 4],
            dets[0, 5],
            dets[0, 5],
            one,
            dets[0, 6],
        )
    )

    for i in range(1, dets.size(0)):
        t0 = dets[i, 1]
        t1 = dets[i, 2]
        flo = dets[i, 3]
        fhi = dets[i, 4]
        score = dets[i, 5]
        cls = dets[i, 6]
        merge = (cls == state[7]) & ((t0 - state[1]) <= gap)
        if torch.logical_not(merge):
            songs[written, 0] = state[0]
            songs[written, 1] = state[1]
            songs[written, 2] = state[2]
            songs[written, 3] = state[3]
            songs[written, 4] = state[4]
            songs[written, 5] = state[5]
            songs[written, 6] = state[6]
            songs[written, 7] = state[7]
            written = written + 1
        merged_state = torch.stack(
            (
                state[0],
                torch.maximum(state[1], t1),
                torch.minimum(state[2], flo),
                torch.maximum(state[3], fhi),
                state[4] + score,
                torch.maximum(state[5], score),
                state[6] + one,
                state[7],
            )
        )
        fresh_state = torch.stack((t0, t1, flo, fhi, score, score, one, cls))
        state = torch.where(merge, merged_state, fresh_state)

    songs[written, 0] = state[0]
    songs[written, 1] = state[1]
    songs[written, 2] = state[2]
    songs[written, 3] = state[3]
    songs[written, 4] = state[4]
    songs[written, 5] = state[5]
    songs[written, 6] = state[6]
    songs[written, 7] = state[7]
    written = written + 1

    songs = songs[:written]
    avg = songs[:, 4] / songs[:, 6]
    songs = torch.stack(
        (
            songs[:, 0],
            songs[:, 1],
            songs[:, 2],
            songs[:, 3],
            avg,
            songs[:, 5],
            songs[:, 6],
            songs[:, 7],
        ),
        dim=1,
    )
    return songs.index_select(0, torch.argsort(songs[:, 0]))


@torch.jit.script
def _frequency_iou_tensor(low_a, high_a, low_b, high_b):
    """1D IoU of two frequency intervals. Zero when they do not overlap."""
    intersection = torch.minimum(high_a, high_b) - torch.maximum(low_a, low_b)
    no_overlap = intersection <= 0
    union = (high_a - low_a) + (high_b - low_b) - torch.clamp(intersection, min=0)
    iou = intersection / torch.clamp(union, min=1e-12)
    return torch.where(no_overlap | (union <= 0), torch.zeros_like(iou), iou)


@torch.jit.script
def reconstruct_songs_tensor_freq(
    raw: torch.Tensor,
    song_gap: torch.Tensor,
    freq_iou: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Just-Bird song merge. Same columns as ``reconstruct_songs_tensor``.

    A detection joins an open song only when the time gap is within
    ``song_gap`` and the frequency IoU is at least ``freq_iou``. Several songs
    of one class can stay open, so stacked calls remain separate boxes.

    ``weights`` is the number of raw detections each row stands for (window
    fusion rows); it weights the average confidence and the merged count, as
    ``_extend_song`` in ``detect_birds.py`` does. None counts every row once.
    """
    empty = torch.zeros((0, 8), dtype=raw.dtype, device=raw.device)
    if raw.size(0) == 0:
        return empty

    gap = song_gap.reshape(-1)[0].to(dtype=raw.dtype)
    min_iou = freq_iou.reshape(-1)[0].to(dtype=raw.dtype)
    neg = torch.tensor(-1.0, dtype=raw.dtype, device=raw.device)

    # float64 key, see reconstruct_songs_tensor.
    sort_key = raw[:, 6].to(torch.float64) * 1.0e6 + raw[:, 1].to(torch.float64)
    order = torch.argsort(sort_key)
    dets = raw.index_select(0, order)
    if weights is None:
        row_weights = torch.ones((raw.size(0),), dtype=raw.dtype, device=raw.device)
    else:
        row_weights = weights.to(dtype=raw.dtype).index_select(0, order)

    n = int(dets.size(0))
    songs = torch.zeros((n, 8), dtype=raw.dtype, device=raw.device)
    active = torch.zeros((n, 8), dtype=raw.dtype, device=raw.device)
    written = 0
    n_active = 0

    for i in range(n):
        t0 = dets[i, 1]
        t1 = dets[i, 2]
        flo = dets[i, 3]
        fhi = dets[i, 4]
        score = dets[i, 5]
        cls = dets[i, 6]
        w = row_weights[i]

        best_j = -1
        best_s = neg
        kept = 0
        for j in range(n_active):
            song_end = active[j, 1]
            song_cls = active[j, 7]
            drop = ((t0 - song_end) > gap) | (song_cls != cls)
            if bool(drop):
                songs[written] = active[j]
                written = written + 1
            else:
                score_iou = _frequency_iou_tensor(active[j, 2], active[j, 3], flo, fhi)
                active[kept] = active[j]
                if bool((score_iou >= min_iou) & (score_iou > best_s)):
                    best_j = kept
                    best_s = score_iou
                kept = kept + 1
        n_active = kept

        if best_j < 0:
            active[n_active, 0] = t0
            active[n_active, 1] = t1
            active[n_active, 2] = flo
            active[n_active, 3] = fhi
            active[n_active, 4] = score * w
            active[n_active, 5] = score
            active[n_active, 6] = w
            active[n_active, 7] = cls
            n_active = n_active + 1
        else:
            active[best_j, 1] = torch.maximum(active[best_j, 1], t1)
            active[best_j, 2] = torch.minimum(active[best_j, 2], flo)
            active[best_j, 3] = torch.maximum(active[best_j, 3], fhi)
            active[best_j, 4] = active[best_j, 4] + score * w
            active[best_j, 5] = torch.maximum(active[best_j, 5], score)
            active[best_j, 6] = active[best_j, 6] + w

    for j in range(n_active):
        songs[written] = active[j]
        written = written + 1

    songs = songs[:written]
    avg = songs[:, 4] / songs[:, 6]
    songs = torch.stack(
        (
            songs[:, 0],
            songs[:, 1],
            songs[:, 2],
            songs[:, 3],
            avg,
            songs[:, 5],
            songs[:, 6],
            songs[:, 7],
        ),
        dim=1,
    )
    return songs.index_select(0, torch.argsort(songs[:, 0]))


@torch.jit.script
def link_songs_tensor(
    raw: torch.Tensor,
    song_gap: torch.Tensor,
    freq_iou: float,
    weights: torch.Tensor,
) -> torch.Tensor:
    """
    Link join of window fusion (``_link_songs`` in ``detect_birds.py``).

    Two boxes of one class are linked when their time gap is at most
    ``song_gap`` (negative: they overlap by at least that much) and their
    frequency IoU is at least ``freq_iou``; every connected group becomes one
    box. This repeats on the grouped boxes until no group joins another.

    Each row keeps a label, the smallest row index of its group, so every
    tensor keeps its size inside the loops. A group's box is the bounding box
    of its rows. Components come from propagating the smallest label among
    linked groups, with pointer jumping, until it is stable.

    ``weights`` is the number of raw detections behind each row; it weights
    the average confidence and the merged count. Columns as
    ``reconstruct_songs_tensor``; groups in order of their first row (by
    class, then start time), then sorted by start time.
    """
    empty = torch.zeros((0, 8), dtype=raw.dtype, device=raw.device)
    n = int(raw.size(0))
    if n == 0:
        return empty

    gap = song_gap.reshape(-1)[0].to(dtype=raw.dtype)
    # float64 key, see reconstruct_songs_tensor.
    sort_key = raw[:, 6].to(torch.float64) * 1.0e6 + raw[:, 1].to(torch.float64)
    order = torch.argsort(sort_key)
    dets = raw.index_select(0, order)
    w = weights.to(dtype=raw.dtype).index_select(0, order)
    t0 = dets[:, 1]
    t1 = dets[:, 2]
    f0 = dets[:, 3]
    f1 = dets[:, 4]
    score = dets[:, 5]
    cls = dets[:, 6]
    index = torch.arange(n, device=raw.device)
    far = torch.full((n, n), 1.0e9, dtype=raw.dtype, device=raw.device)
    no_label = torch.full((n, n), n, dtype=torch.long, device=raw.device)
    self_link = index.unsqueeze(0) == index.unsqueeze(1)

    label = index
    changed = True
    while changed:
        # member[g, i]: row i belongs to the group whose label is g
        member = label.unsqueeze(0) == index.unsqueeze(1)
        valid = member.to(dtype=raw.dtype).sum(1) > 0.5
        g0 = torch.where(member, t0.unsqueeze(0), far).amin(1)
        g1 = torch.where(member, t1.unsqueeze(0), -far).amax(1)
        h0 = torch.where(member, f0.unsqueeze(0), far).amin(1)
        h1 = torch.where(member, f1.unsqueeze(0), -far).amax(1)
        tgap = torch.maximum(g0.unsqueeze(1), g0.unsqueeze(0)) - torch.minimum(g1.unsqueeze(1), g1.unsqueeze(0))
        fiou = _frequency_iou_tensor(h0.unsqueeze(1), h1.unsqueeze(1), h0.unsqueeze(0), h1.unsqueeze(0))
        link = (
            valid.unsqueeze(1) & valid.unsqueeze(0)
            & (cls.unsqueeze(1) == cls.unsqueeze(0))
            & (tgap <= gap) & (fiou >= freq_iou)
        ) | self_link
        root = index
        spreading = True
        while spreading:
            nxt = torch.where(link, root.unsqueeze(0), no_label).amin(1)
            nxt = nxt.index_select(0, nxt)
            spreading = bool((nxt != root).any())
            root = nxt
        relabelled = root.index_select(0, label)
        changed = bool((relabelled != label).any())
        label = relabelled

    member = label.unsqueeze(0) == index.unsqueeze(1)
    mask = member.to(dtype=raw.dtype)
    valid = mask.sum(1) > 0.5
    count = (mask * w.unsqueeze(0)).sum(1)
    songs = torch.stack(
        (
            torch.where(member, t0.unsqueeze(0), far).amin(1),
            torch.where(member, t1.unsqueeze(0), -far).amax(1),
            torch.where(member, f0.unsqueeze(0), far).amin(1),
            torch.where(member, f1.unsqueeze(0), -far).amax(1),
            (mask * (score * w).unsqueeze(0)).sum(1) / torch.clamp(count, min=1.0e-12),
            torch.where(member, score.unsqueeze(0), -far).amax(1),
            count,
            cls,
        ),
        dim=1,
    )
    songs = songs[valid]
    return songs.index_select(0, torch.argsort(songs[:, 0]))


@torch.jit.script
def fuse_windows_tensor(
    raw: torch.Tensor,
    clip_length: float,
    wbf_iou: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Window ownership and weighted box fusion (``fuse_window_detections`` in
    ``detect_birds.py`` before its final join).

    Keeps a box only from the clip whose middle half holds its centre (the
    first clip also owns the file start, the last the end). Then, per class
    and from the most confident box down, every not yet used box with 2D IoU
    >= ``wbf_iou`` to the head is averaged into it, weighted by confidence.

    Masks are float 0/1 tensors: ORT has no Where on bool.

    Returns:
        Fused rows in the raw layout (first 7 columns) and the number of raw
        detections behind each row.
    """
    empty = torch.zeros((0, 7), dtype=raw.dtype, device=raw.device)
    no_counts = torch.zeros((0,), dtype=raw.dtype, device=raw.device)
    if raw.size(0) == 0:
        return empty, no_counts

    quarter = clip_length / 4.0
    clip_start = raw[:, 7]
    clip_end = clip_start + clip_length
    file_end = raw[:, 8]
    centre = (raw[:, 1] + raw[:, 2]) * 0.5
    far = torch.full_like(centre, 1.0e9)
    lo = torch.where(clip_start > 1.0e-6, clip_start + quarter, -far)
    hi = torch.where(clip_end < file_end - 1.0e-3, clip_end - quarter, far)
    owned = ((centre >= lo) & (centre < hi)).to(dtype=raw.dtype)
    dets = raw[owned > 0.5]
    n = int(dets.size(0))
    if n == 0:
        return empty, no_counts

    order = torch.argsort(dets[:, 5], descending=True)
    dets = dets.index_select(0, order)
    t0 = dets[:, 1]
    t1 = dets[:, 2]
    f0 = dets[:, 3]
    f1 = dets[:, 4]
    conf = dets[:, 5]
    cls = dets[:, 6]
    area = (t1 - t0) * (f1 - f0)
    index = torch.arange(n, device=raw.device)
    zero = torch.zeros_like(conf)

    used = torch.zeros_like(conf)
    fused = torch.zeros((n, 7), dtype=raw.dtype, device=raw.device)
    counts = torch.zeros((n,), dtype=raw.dtype, device=raw.device)
    written = 0
    for i in range(n):
        if bool(used[i] < 0.5):
            t_inter = torch.clamp(torch.minimum(t1[i], t1) - torch.maximum(t0[i], t0), min=0.0)
            f_inter = torch.clamp(torch.minimum(f1[i], f1) - torch.maximum(f0[i], f0), min=0.0)
            inter = t_inter * f_inter
            union = area[i] + area - inter
            iou = torch.where(union > 0, inter / torch.clamp(union, min=1.0e-12), zero)
            members = (
                (1.0 - used)
                * (iou >= wbf_iou).to(dtype=raw.dtype)
                * (cls == cls[i]).to(dtype=raw.dtype)
            )
            members = torch.maximum(members, (index == i).to(dtype=raw.dtype))
            used = torch.maximum(used, members)
            weight = members * conf
            total = weight.sum()
            weight = torch.where(total > 0, weight, members)
            total = weight.sum()
            fused[written, 0] = dets[i, 0]
            fused[written, 1] = (weight * t0).sum() / total
            fused[written, 2] = (weight * t1).sum() / total
            fused[written, 3] = (weight * f0).sum() / total
            fused[written, 4] = (weight * f1).sum() / total
            fused[written, 5] = conf[i]
            fused[written, 6] = cls[i]
            counts[written] = members.sum()
            written = written + 1
    return fused[:written], counts[:written]


@torch.jit.script
def nested_keep_tensor(fused: torch.Tensor, ratio: float) -> torch.Tensor:
    """
    Keep mask (float 0/1) for the fused rows of ``fuse_windows_tensor``: 0 for
    a row that lies at least ``ratio`` of its area inside a larger row of the
    same class (``_drop_nested`` in ``detect_birds.py``). Of two rows of equal
    area, the one with the lower confidence, then the later one, counts as the
    inner row. Runs before the join, so a dropped row cannot reshape a joined
    box.
    """
    n = int(fused.size(0))
    keep = torch.ones((n,), dtype=fused.dtype, device=fused.device)
    if n < 2:
        return keep
    t0 = fused[:, 1]
    t1 = fused[:, 2]
    f0 = fused[:, 3]
    f1 = fused[:, 4]
    conf = fused[:, 5]
    cls = fused[:, 6]
    area = (t1 - t0) * (f1 - f0)
    index = torch.arange(n, device=fused.device)
    for i in range(n):
        inter = (
            torch.clamp(torch.minimum(t1[i], t1) - torch.maximum(t0[i], t0), min=0.0)
            * torch.clamp(torch.minimum(f1[i], f1) - torch.maximum(f0[i], f0), min=0.0)
        )
        larger = (area > area[i]) | (
            (area == area[i]) & ((conf > conf[i]) | ((conf == conf[i]) & (index < i)))
        )
        inside = (
            (inter >= ratio * area[i]).to(dtype=fused.dtype)
            * larger.to(dtype=fused.dtype)
            * (cls == cls[i]).to(dtype=fused.dtype)
            * (index != i).to(dtype=fused.dtype)
        )
        keep[i] = 1.0 - torch.clamp(inside.sum(), max=1.0)
    return keep


def merge_raw_songs(
    raw: torch.Tensor,
    song_gap: torch.Tensor,
    freq_iou_threshold: float,
    merge_method: str = "reconstruct",
) -> torch.Tensor:
    """
    Window fusion, the time-only merge, or the Just-Bird frequency gate.

    ``merge_method`` and ``freq_iou_threshold`` are Python values so ONNX
    tracing keeps a single branch. Fusion drops boxes that lie at least 80%
    inside a larger box of the same class, then joins: ``song_gap`` is the
    phrase gap; above 0 it links boxes closer than that many seconds; 0 or
    below keeps call-level boxes and links only boxes that overlap by 0.05 s.
    Both require frequency IoU >= 0.8 (``link_songs_tensor``).
    """
    gap = song_gap.to(dtype=torch.float32)
    if merge_method == "fusion":
        fused, counts = fuse_windows_tensor(raw, CLIP_LENGTH_SECONDS, FUSION_WBF_IOU)
        keep = nested_keep_tensor(fused, FUSION_NESTED_RATIO) > 0.5
        phrase = gap.reshape(-1)[:1]
        is_phrase = phrase > 0
        join_gap = torch.where(is_phrase, phrase, torch.full_like(phrase, FUSION_JOIN_GAP))
        return link_songs_tensor(fused[keep], join_gap, FUSION_JOIN_FREQ_IOU, counts[keep])
    if freq_iou_threshold < 0:
        return reconstruct_songs_tensor(raw, gap)
    return reconstruct_songs_tensor_freq(
        raw,
        gap,
        torch.tensor([freq_iou_threshold], dtype=torch.float32, device=raw.device),
    )


@torch.jit.script
def name_songs_tensor(
    songs: torch.Tensor,
    raw: torch.Tensor,
    labels: torch.Tensor,
    top_k: int,
    bird_id: int,
    label_conf: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Name merged bird boxes (``bird_labels.merge_and_label`` after its merge).

    Each song takes, per species, the highest score among the raw rows whose
    centre lies inside it. Its class becomes the best species when that score
    reaches ``label_conf``, and stays ``bird_id`` otherwise.

    Args:
        songs: Merged rows, the 8 output columns.
        raw: Raw rows the songs were merged from.
        labels: Per raw row its ``top_k`` species ids, then their scores.

    Returns:
        The songs with their classes, and per song its ``top_k`` species ids,
        then their scores (-1 and 0 where there is none).
    """
    n = int(songs.size(0))
    named = torch.zeros((n, 2 * top_k), dtype=songs.dtype, device=songs.device)
    time = (raw[:, 1] + raw[:, 2]) * 0.5
    freq = (raw[:, 3] + raw[:, 4]) * 0.5
    ids = labels[:, :top_k].reshape(-1)
    for i in range(n):
        inside = (
            (time >= songs[i, 0]) & (time <= songs[i, 1])
            & (freq >= songs[i, 2]) & (freq <= songs[i, 3])
        )
        scores = labels[:, top_k:]
        scores = torch.where(inside.unsqueeze(1), scores, torch.full_like(scores, -1.0)).reshape(-1)
        for j in range(top_k):
            best = scores.argmax(dim=0, keepdim=True)
            score = scores.index_select(0, best)
            species = torch.where(score >= 0.0, ids.index_select(0, best), torch.full_like(score, -1.0))
            named[i, j] = species[0]
            named[i, top_k + j] = torch.clamp(score, min=0.0)[0]
            scores = torch.where(ids == species, torch.full_like(scores, -1.0), scores)
    is_named = (named[:, top_k] >= label_conf) & (named[:, 0] >= 0.0)
    class_id = torch.where(is_named, named[:, 0], torch.full_like(named[:, 0], float(bird_id)))
    return torch.cat([songs[:, :7], class_id.unsqueeze(1)], dim=1), named


# --------------------------------------------------------------------------- #
# The graph
# --------------------------------------------------------------------------- #

class BirdDetectionGraph(nn.Module):
    """
    Audio in, merged songs out.

    Wraps a fused Ultralytics detection model with the feature extraction of
    ``src/inference/utils/log_floor.py`` (log-floor), the box decoding of
    ``src/inference/detect_birds.py``, and song reconstruction.

    Feature extraction always runs in float32. The audio is scaled to
    ``[-2**31, 2**31[`` before the STFT, and squared magnitudes reach 1e25,
    far beyond the float16 range. Only the network and its input image use the
    export precision.

    ``conf`` and ``song_gap`` are required graph inputs so callers can tune
    them without re-exporting. NMS IoU stays baked in at export time.
    """

    def __init__(
        self,
        detection_model: nn.Module,
        num_classes: int,
        num_anchors: int,
        image_size: int,
        network_dtype: torch.dtype = torch.float32,
        nms_iou_threshold: float = DEFAULT_NMS_IOU,
        max_detections: int = DEFAULT_MAX_DET,
        freq_iou_threshold: float = -1.0,
        merge_method: str = "reconstruct",
        bird_id: Optional[int] = None,
        label_pool: float = bird_labels.DEFAULT_POOL_IOU,
    ):
        super().__init__()

        self.network = detection_model
        self.num_classes = num_classes
        # Python values, fixed at export. A model with a bird class finds boxes by the
        # bird score alone and adds the top label_k species of each (see bird_labels.py).
        self.bird_id = bird_id
        self.label_k = 0 if bird_id is None else min(bird_labels.TOP_K, bird_id)
        # Columns of detection_rows
        self.row_columns = RAW_COLUMNS + 2 * self.label_k
        self.label_pool = float(label_pool)
        # Python float. Negative keeps the time-only merger in the traced graph.
        self.freq_iou_threshold = float(freq_iou_threshold)
        # Python string: "fusion" or "reconstruct", fixed at export.
        self.merge_method = merge_method
        self.num_anchors = num_anchors
        self.image_size = image_size
        self.network_dtype = network_dtype

        mel_basis = mel_filterbank()
        # Bands above FMAX carry zero weight, so the DFT can stop early.
        self.num_bins = int(np.max(np.nonzero(mel_basis.sum(axis=0))[0])) + 1
        mel_basis = mel_basis[:, : self.num_bins]

        self.left_pad_samples = int(LEFT_PAD_SECONDS * SAMPLE_RATE)
        self.trim_frames = WARMUP_FRAMES + self.left_pad_samples // HOP_LENGTH

        # Frequency axis of the spectrogram images, see
        # BirdCallDetector.pixels_to_hz.
        self.min_mel = float(hz_to_mel_htk(MIN_FREQ))
        self.mel_range = float(hz_to_mel_htk(MAX_FREQ)) - self.min_mel

        for name, value in two_stage_dft(flattop_window(WIN_LENGTH), self.num_bins).items():
            value = torch.from_numpy(np.ascontiguousarray(value))
            self.register_buffer(name, value if name in ("dft_samples", "dft_bins") else value.float())
        self.mel_spans = []
        for group, (start, stop) in enumerate(zip(MEL_GROUPS, MEL_GROUPS[1:])):
            used = np.nonzero(mel_basis[start:stop].sum(axis=0))[0]
            low, high = int(used.min()), int(used.max()) + 1
            self.mel_spans.append((low, high))
            weights = np.ascontiguousarray(mel_basis[start:stop, low:high].T)
            self.register_buffer(f"mel_basis{group}", torch.from_numpy(weights).float())
        self.register_buffer("color_table", torch.from_numpy(colormap_lookup_table()).float())
        self.register_buffer(
            "column_index",
            torch.from_numpy(nearest_column_index(CLIP_FRAMES, IMAGE_SIZE)),
        )
        self.register_buffer("frame_index", torch.arange(CLIP_FRAMES, dtype=torch.int64))
        if FLOOR_WINDOW_SECONDS:
            width = (int(round(FLOOR_WINDOW_SECONDS * SAMPLE_RATE)) - N_FFT) // HOP_LENGTH + 1
            self.register_buffer("floor_steps", torch.arange(width, dtype=torch.int64))
        self.register_buffer("max_detections", torch.tensor([max_detections], dtype=torch.int64))
        self.register_buffer("nms_iou_threshold", torch.tensor([nms_iou_threshold], dtype=torch.float32))
        if bird_id is not None:
            only_bird = torch.zeros((1, num_classes, 1), dtype=torch.float32)
            only_bird[0, bird_id, 0] = 1.0
            self.register_buffer("only_bird", only_bird)

    # -- feature extraction ------------------------------------------------- #

    def power_spectrogram(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Windowed power spectrogram (frames, bins) of the scaled waveform. Every product
        has the frames as rows and a constant matrix on the right, and so have the mel
        bands: in ONNX Runtime a frame then has the same bits whichever frames it is
        computed with, so the boxes do not depend on how the audio is cut into pieces.
        """
        half = DFT_N1 // 2 + 1
        frames = torch.div(audio.shape[0] - N_FFT, HOP_LENGTH, rounding_mode="floor") + 1
        index = torch.arange(frames, dtype=torch.int32).unsqueeze(1) * HOP_LENGTH + self.dft_samples
        framed = audio.index_select(0, index.reshape(-1)).reshape(-1, N_FFT) * self.dft_window
        first = torch.matmul(framed.reshape(-1, DFT_N1), self.dft_stage1)
        first = first.reshape(-1, DFT_N2, 2 * half).transpose(1, 2)
        real, imaginary = first[:, :half], first[:, half:]
        turned = torch.cat(
            [real * self.dft_cos + imaginary * self.dft_sin, imaginary * self.dft_cos - real * self.dft_sin], dim=2
        )
        second = torch.matmul(turned.reshape(-1, 2 * DFT_N2), self.dft_stage2)
        power = second[:, :DFT_N2] * second[:, :DFT_N2] + second[:, DFT_N2:] * second[:, DFT_N2:]
        return power.reshape(-1, half * DFT_N2).index_select(1, self.dft_bins)

    def mel_frames(self, audio: torch.Tensor) -> torch.Tensor:
        """Mel power (frames, n_mels) of the scaled waveform."""
        power = self.power_spectrogram(audio)
        bands = [
            torch.matmul(power[:, low:high], getattr(self, f"mel_basis{group}"))
            for group, (low, high) in enumerate(self.mel_spans)
        ]
        return torch.cat(bands, dim=1)

    def log_floor(self, mel_spectrogram: torch.Tensor) -> torch.Tensor:
        """
        Log power minus each band's noise floor, on the 0..100 image scale.

        The floor is the ``FLOOR_PERCENTILE`` of each band over the segment,
        interpolated linearly between sorted values as ``numpy.percentile``
        does. Frames of digital silence (the padding after the file end) are
        sorted to the end and left out; a segment of pure silence uses all
        frames, as ``log_floor.log_floor`` does.
        """
        warmup = mel_spectrogram[:, :, :WARMUP_FRAMES]
        looped = torch.cat([warmup, mel_spectrogram], dim=2)
        db = 10.0 * torch.log10(torch.clamp(looped, min=FLOOR_MIN_POWER))

        frames = looped.shape[2]
        sound = looped.sum(dim=1, keepdim=True) > 0
        num_sound = sound.to(torch.int64).sum()
        all_silent = num_sound == 0
        sound = sound | all_silent
        count = torch.where(all_silent, num_sound.new_zeros(()) + frames, num_sound)

        keyed = torch.where(sound, db, torch.full_like(db, 1e30))
        ordered, _ = torch.sort(keyed, dim=2)
        position = (count - 1).to(torch.float32) * (FLOOR_PERCENTILE / 100.0)
        below = torch.floor(position)
        fraction = position - below
        below = below.to(torch.int64)
        above = torch.minimum(below + 1, count - 1)
        low_value = torch.index_select(ordered, 2, below.reshape(1))
        high_value = torch.index_select(ordered, 2, above.reshape(1))
        floor = low_value + (high_value - low_value) * fraction

        features = (db - floor - FLOOR_LO_DB) * (100.0 / (FLOOR_HI_DB - FLOOR_LO_DB))
        return features[:, :, self.trim_frames :]

    def history_db(self, history: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        dB mel frames (n_mels, frames) of a stretch of audio that starts on the file's
        frame grid, and which frames hold sound (rolling floor).
        """
        mel = self.mel_frames(history.reshape(-1).to(torch.float32) * AUDIO_SCALE)
        db = 10.0 * torch.log10(torch.clamp(mel, min=FLOOR_MIN_POWER))
        return db.transpose(0, 1), mel.sum(dim=1) > 0

    def rolling_clips(
        self, db: torch.Tensor, first_frame: torch.Tensor, clip_times: torch.Tensor
    ) -> torch.Tensor:
        """
        Clips (clips, n_mels, CLIP_FRAMES) on the image scale, before their floor: clip c
        of the file is frames 128 c to 128 c + 251 of the file's frame grid, whatever
        segment it falls in (log_floor._rolling_segment_clips).
        """
        window_index = torch.round(clip_times / CLIP_HOP_SECONDS).to(torch.int64)
        first = window_index * CLIP_HOP_FRAMES - first_frame      # clip c begins with frame 128 c
        index = torch.clamp((first.reshape(-1, 1) + self.frame_index).reshape(-1), min=0, max=db.shape[1] - 1)
        clips = torch.index_select(db, 1, index).reshape(N_MELS, -1, CLIP_FRAMES).permute(1, 0, 2)
        return (clips - FLOOR_LO_DB) * (100.0 / (FLOOR_HI_DB - FLOOR_LO_DB))

    def rolling_floor(
        self,
        db: torch.Tensor,
        sound: torch.Tensor,
        first_frame: torch.Tensor,
        clip_times: torch.Tensor,
    ) -> torch.Tensor:
        """
        Each clip's noise floor on the image scale, (clips, n_mels, 1): the floor
        percentile of each band over the frames in the FLOOR_WINDOW_SECONDS before
        the clip's end (log_floor.rolling_floor). db and sound come from
        history_db, starting at grid frame first_frame. The graph takes it after the
        clip selection, so a chunk of the browser demo only pays for its own clips.
        """
        frames = db.shape[1]
        window = int(round(FLOOR_WINDOW_SECONDS * SAMPLE_RATE))
        width = (window - N_FFT) // HOP_LENGTH + 1      # frames in a full window
        k = int(np.floor((width - 1) * FLOOR_PERCENTILE / 100.0)) + 2   # highest rank needed, plus one

        end = torch.round(clip_times / CLIP_HOP_SECONDS).to(torch.int64) * CLIP_HOP_SAMPLES + MIN_CLIP_SAMPLES
        # frame m covers [m HOP_LENGTH + FRAME_ORIGIN, ... + N_FFT); indices from first_frame
        hi = torch.div(end - N_FFT - FRAME_ORIGIN, HOP_LENGTH, rounding_mode="floor") + 1 - first_frame
        lo = -torch.div(-(end - window - FRAME_ORIGIN), HOP_LENGTH, rounding_mode="floor") - first_frame
        lo = torch.clamp(lo, min=0)
        index = lo.reshape(-1, 1) + self.floor_steps
        inside = (index < hi.reshape(-1, 1)) & (index < frames)
        index = torch.clamp(index, max=frames - 1)
        take = sound[index] & inside                      # (clips, width)
        count = take.to(torch.int64).sum(dim=1)
        # A window of pure silence uses all its frames, as log_floor does
        silent = count == 0
        take = take | (silent.reshape(-1, 1) & inside)
        count = torch.where(silent, inside.to(torch.int64).sum(dim=1), count)

        # (n_mels, clips, width); left-out frames sort last (a scalar fill, so no
        # constant of this size ends up in the exported file)
        values = db[:, index.reshape(-1)].reshape(N_MELS, -1, width)
        keyed = torch.where(take.unsqueeze(0), values, values.new_tensor(1e30))
        position = (count - 1).to(torch.float32) * (FLOOR_PERCENTILE / 100.0)
        below = torch.floor(position)
        fraction = (position - below).reshape(1, -1, 1)
        below = below.to(torch.int64)
        above = torch.minimum(below + 1, count - 1)
        ordered, _ = torch.topk(keyed, k, dim=2, largest=False, sorted=True)
        low_value = torch.gather(ordered, 2, below.reshape(1, -1, 1).expand(N_MELS, -1, 1))
        high_value = torch.gather(ordered, 2, above.reshape(1, -1, 1).expand(N_MELS, -1, 1))
        floor = (low_value + (high_value - low_value) * fraction).permute(1, 0, 2)
        return floor * (100.0 / (FLOOR_HI_DB - FLOOR_LO_DB))

    def extract_clips(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Cut log-floor features into overlapping 3 s clips on the global grid.

        Returns clips ``(N, n_mels, CLIP_FRAMES)`` and their absolute start
        times in seconds ``(N,)``. Trailing frames that cannot fill a clip are
        dropped, matching ``log_floor.compute_features_for_inference``.
        """
        num_clips = (features.shape[2] - CLIP_FRAMES) // CLIP_HOP_FRAMES + 1
        starts = torch.arange(num_clips, device=features.device) * CLIP_HOP_FRAMES
        index = (starts.reshape(-1, 1) + self.frame_index).reshape(-1)

        gathered = torch.index_select(features[0], 1, index)
        clips = gathered.reshape(N_MELS, -1, CLIP_FRAMES).permute(1, 0, 2)
        clip_times = starts.to(torch.float32) * (float(HOP_LENGTH) / float(SAMPLE_RATE))
        return clips, clip_times

    def segment_clip_times(
        self, seg_t0: torch.Tensor, seg_t1: torch.Tensor, file_duration: torch.Tensor
    ) -> torch.Tensor:
        """Start times of the clips on the global 1.5 s grid that start in ``[seg_t0, seg_t1)``."""
        # ~3.4 h at 1.5 s hop. Long enough for Raven hour files with headroom.
        max_clip_slots = 8192
        device = seg_t0.device

        max_start = file_duration - CLIP_LENGTH_SECONDS
        num_global = torch.floor(torch.clamp(max_start, min=0.0) / CLIP_HOP_SECONDS).to(
            torch.int64
        ) + 1
        num_global = torch.clamp(num_global, min=0, max=max_clip_slots)

        clip_times = (
            torch.arange(max_clip_slots, device=device, dtype=torch.float32)
            * CLIP_HOP_SECONDS
        )
        slot = torch.arange(max_clip_slots, device=device)
        in_segment = (
            (clip_times >= seg_t0)
            & (clip_times < seg_t1)
            & (clip_times <= max_start)
            & (slot < num_global)
        )
        return clip_times[in_segment]

    def extract_segment_clips(
        self,
        features: torch.Tensor,
        padded_start_time: torch.Tensor,
        seg_t0: torch.Tensor,
        seg_t1: torch.Tensor,
        file_duration: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Gather clips whose global start times fall in ``[seg_t0, seg_t1)``.

        Frame offsets use truncating division toward zero, matching the
        ``int(...)`` conversion in ``log_floor``. A fixed clip-slot grid
        is masked to the live duration so ONNX keeps the length dynamic.
        """
        clip_times = self.segment_clip_times(seg_t0, seg_t1, file_duration)
        frames = torch.div(
            (clip_times - padded_start_time) * float(SAMPLE_RATE),
            float(HOP_LENGTH),
            rounding_mode="trunc",
        ).to(torch.int64)
        valid = (frames >= 0) & (frames + CLIP_FRAMES <= features.shape[2])
        frames = frames[valid]
        clip_times = clip_times[valid]
        # When nothing is valid, build an empty gather that still type-checks.
        index = (frames.reshape(-1, 1) + self.frame_index).reshape(-1)
        gathered = torch.index_select(features[0], 1, index)
        clips = gathered.reshape(N_MELS, -1, CLIP_FRAMES).permute(1, 0, 2)
        return clips, clip_times

    def features_from_segment_audio(self, segment: torch.Tensor) -> torch.Tensor:
        """STFT + mel + log-floor for one context-padded audio slice."""
        waveform = segment.reshape(-1).to(torch.float32) * AUDIO_SCALE
        waveform = torch.cat([waveform[: self.left_pad_samples], waveform], dim=0)
        return self.log_floor(self.mel_frames(waveform).transpose(0, 1).unsqueeze(0))

    def rolling_history(self, samples, seg_start, seg_end, num_samples):
        """
        The rolling floor's spectrogram audio of a segment, and the grid frame it starts
        with: from the first frame of the first clip's floor window to the context after
        the segment. Before the file start come the samples the segment code's left pad
        puts there (log_floor._iter_segment_jobs). Works on Python ints
        (detect_segment) and on scalar tensors (the ONNX body).
        """
        window = int(round(FLOOR_WINDOW_SECONDS * SAMPLE_RATE))
        pad = int(LEFT_PAD_SECONDS * SAMPLE_RATE)
        need = seg_start + MIN_CLIP_SAMPLES - window - FRAME_ORIGIN
        if isinstance(seg_start, int):
            first = max(0, -(-need // HOP_LENGTH))
            end = min(seg_end + CONTEXT_SAMPLES, num_samples)
            first_t = samples.new_tensor(first, dtype=torch.int64)
        else:
            first = torch.clamp(-torch.div(-need, HOP_LENGTH, rounding_mode="floor"), min=0)
            end = torch.minimum(seg_end + CONTEXT_SAMPLES, num_samples)
            first_t = first
        start = first * HOP_LENGTH + FRAME_ORIGIN            # -FRAME_ORIGIN samples early at most
        # The pad's last -FRAME_ORIGIN samples, used only when the history starts before the file
        pre = samples[pad + FRAME_ORIGIN : pad]
        if isinstance(start, int):
            piece = torch.cat([pre, samples[max(start, 0) : end]], dim=0)[min(start - FRAME_ORIGIN, -FRAME_ORIGIN):]
        else:
            body = samples[torch.clamp(start, min=0) : end]
            piece = torch.cat([pre, body], dim=0)[torch.clamp(start - FRAME_ORIGIN, max=-FRAME_ORIGIN):]
        return first_t, piece

    def detect_segment(
        self,
        samples: torch.Tensor,
        seg_start_sample: int,
        seg_end_sample: int,
        file_duration: float,
        conf: torch.Tensor,
    ) -> torch.Tensor:
        """
        Run the features, YOLO, and NMS for one minute-style segment.

        Matches the per-segment path of
        ``log_floor.compute_features_for_inference``: optional 2 s of context
        on each side, an independent noise floor, and clips assigned by global
        start time.
        """
        num_samples = int(samples.shape[0])
        seg_t0 = samples.new_tensor(seg_start_sample / float(SAMPLE_RATE))
        seg_t1 = samples.new_tensor(seg_end_sample / float(SAMPLE_RATE))
        duration = samples.new_tensor(file_duration)
        if FLOOR_WINDOW_SECONDS:
            first_frame, history = self.rolling_history(samples, seg_start_sample, seg_end_sample, num_samples)
            db, sound = self.history_db(history)
            clip_times = self.segment_clip_times(seg_t0, seg_t1, duration)
            if clip_times.shape[0] == 0:
                return samples.new_zeros((0, self.row_columns))
            clips = self.rolling_clips(db, first_frame, clip_times)
            clips = clips - self.rolling_floor(db, sound, first_frame, clip_times)
        else:
            padded_start = max(0, seg_start_sample - CONTEXT_SAMPLES)
            padded_end = min(num_samples, seg_end_sample + CONTEXT_SAMPLES)
            segment = samples[padded_start:padded_end]

            if segment.numel() < 2 * N_FFT:
                return samples.new_zeros((0, self.row_columns))

            features = self.features_from_segment_audio(segment)
            padded_start_time = samples.new_tensor(padded_start / float(SAMPLE_RATE))
            clips, clip_times = self.extract_segment_clips(
                features, padded_start_time, seg_t0, seg_t1, duration
            )
            if clips.shape[0] == 0:
                return samples.new_zeros((0, self.row_columns))

        images = self.render(clips)
        predictions = self.network(images.to(self.network_dtype)).to(torch.float32)
        return self.detection_rows(predictions, conf, clip_times, duration)

    def detect_segment_tensor(
        self,
        samples: torch.Tensor,
        segment_index: torch.Tensor,
        conf: torch.Tensor,
    ) -> torch.Tensor:
        """
        Tensor-index variant used by the ONNX segment body.

        ``segment_index`` is a scalar int64. Empty segments still run one dummy
        clip through the network so the exported graph never hits a 0-batch
        Reshape inside YOLO, then discards those rows.
        """
        samples = samples.reshape(-1).to(torch.float32)
        samples, content_end = _pad_to_clip_length(samples)
        num_samples = samples.shape[0]
        file_duration = samples.new_zeros(()).float() + (
            num_samples / float(SAMPLE_RATE)
        )

        seg_start = segment_index.to(torch.int64).reshape(()) * int(SEGMENT_SAMPLES)
        num_samples_t = samples.new_zeros(()).long() + num_samples
        seg_end = torch.minimum(seg_start + int(SEGMENT_SAMPLES), num_samples_t)
        padded_start = torch.clamp(seg_start - int(CONTEXT_SAMPLES), min=0)
        padded_end = torch.minimum(seg_end + int(CONTEXT_SAMPLES), num_samples_t)

        seg_t0 = seg_start.to(torch.float32) / float(SAMPLE_RATE)
        seg_t1 = seg_end.to(torch.float32) / float(SAMPLE_RATE)
        if FLOOR_WINDOW_SECONDS:
            first_frame, history = self.rolling_history(samples, seg_start, seg_end, num_samples_t)
            db, sound = self.history_db(history)
            clip_times = self.segment_clip_times(seg_t0, seg_t1, file_duration)
            clips = self.rolling_clips(db, first_frame, clip_times)
            like = db
        else:
            segment = samples[padded_start:padded_end]
            if segment.numel() < 2 * N_FFT:
                # Keep a tiny valid slice so export does not see a dead branch.
                segment = samples.new_zeros((2 * N_FFT,))

            features = self.features_from_segment_audio(segment)
            padded_start_time = padded_start.to(torch.float32) / float(SAMPLE_RATE)
            clips, clip_times = self.extract_segment_clips(
                features, padded_start_time, seg_t0, seg_t1, file_duration
            )
            like = features
        n_real = clips.shape[0]
        dummy_clip = like.new_zeros((1, N_MELS, CLIP_FRAMES))
        dummy_time = like.new_zeros((1,))
        safe_clips = torch.cat([clips, dummy_clip], dim=0)
        safe_times = torch.cat([clip_times, dummy_time], dim=0)
        # max(n_real, 1) without a Python max that constant-folds at export.
        one = like.new_ones((), dtype=torch.int64)
        n_safe = torch.maximum(like.new_zeros(()).long() + n_real, one)
        # The browser demo cuts the graph at this selection (onnx-graph.js)
        take = torch.arange(n_safe, device=like.device)
        safe_clips = safe_clips.index_select(0, take)
        safe_times = safe_times.index_select(0, take)
        if FLOOR_WINDOW_SECONDS:
            # After the cut: a chunk of the demo pays only for the floors of its own clips
            safe_clips = safe_clips - self.rolling_floor(db, sound, first_frame, safe_times)

        images = self.render(safe_clips)
        predictions = self.network(images.to(self.network_dtype)).to(torch.float32)
        raw = self.detection_rows(predictions, conf, safe_times, file_duration)

        # Keep every detection when the segment had real clips. Drop all rows
        # for empty segments (the one dummy clip is only there for YOLO shape).
        n_real_t = like.new_zeros(()).long() + n_real
        keep = torch.arange(raw.shape[0], device=raw.device) >= 0
        keep = keep & (n_real_t > 0)
        return _limit_raw_to_content(raw[keep], content_end, file_duration)

    # -- image rendering ---------------------------------------------------- #

    def render(self, clips: torch.Tensor) -> torch.Tensor:
        """
        Turn feature clips into the RGB images the network was trained on.

        Reproduces the matplotlib figure of
        ``BirdCallDetector.create_spectrogram_image``: values are normalized to
        [VMIN, VMAX], quantized into the colormap, drawn with the low mel band
        at the bottom, and rasterized into a square image.
        """
        normalized = (clips - VMIN) / (VMAX - VMIN)
        level = torch.clamp(
            torch.floor(normalized * COLORMAP_LEVELS), 0.0, COLORMAP_LEVELS - 1
        ).to(torch.int64)

        image = self.color_table[level]            # (clips, mels, frames, 3)
        image = image.permute(0, 3, 1, 2)          # (clips, 3, mels, frames)
        image = torch.flip(image, dims=[2])        # mel band 0 at the bottom
        image = torch.index_select(image, 3, self.column_index)

        if self.image_size != IMAGE_SIZE:
            image = F.interpolate(
                image,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return image

    # -- postprocessing ----------------------------------------------------- #

    def detection_rows(
        self,
        predictions: torch.Tensor,
        conf: torch.Tensor,
        clip_times: torch.Tensor,
        file_duration: torch.Tensor,
    ) -> torch.Tensor:
        """Raw rows (RAW_COLUMNS), in a model with a bird class with their species_labels behind them."""
        if self.bird_id is None:
            return self.postprocess(predictions, conf, clip_times, file_duration)
        return torch.cat(self.postprocess(predictions, conf, clip_times, file_duration, with_labels=True), dim=1)

    def postprocess(
        self,
        predictions: torch.Tensor,
        conf: torch.Tensor,
        clip_times: torch.Tensor,
        file_duration: torch.Tensor,
        with_labels: bool = False,
    ):
        """
        Suppress overlapping boxes and convert pixels to seconds and Hz.

        A model with a bird class (``bird_id``) competes on the bird score alone,
        so every row is of class bird. ``with_labels`` then also returns each
        row's top species and their scores (``species_labels``).

        Mirrors ``ultralytics.utils.ops.non_max_suppression`` with
        ``multi_label=False``: only the strongest class of a box competes, and
        suppression runs per class. Absolute clip start times come from
        ``clip_times``. Frequency mapping matches
        ``BirdCallDetector.pixels_to_hz``.

        Args:
            predictions: Network output ``(clips, 4 + num_classes, anchors)``.
            conf: Confidence threshold, shape ``(1,)``.
            clip_times: Absolute clip start times in seconds, shape ``(clips,)``.
            file_duration: End of the file's last clip in seconds (scalar),
                stored per row for window fusion.
        """
        boxes = predictions[:, :4, :].permute(0, 2, 1)
        scores = predictions[:, 4:, :]

        if self.bird_id is not None:
            scores = scores * self.only_bird
        else:
            strongest = scores.amax(dim=1, keepdim=True)
            scores = torch.where(scores >= strongest, scores, torch.zeros_like(scores))

        score_threshold = conf.reshape(-1)[:1].to(dtype=torch.float32)
        selected = _NonMaxSuppression.apply(
            boxes,
            scores,
            self.max_detections,
            self.nms_iou_threshold,
            score_threshold,
        )
        clip_index = selected[:, 0]
        class_id = selected[:, 1]
        box_index = selected[:, 2]

        flat_boxes = boxes.reshape(-1, 4)
        box = flat_boxes.index_select(0, clip_index * self.num_anchors + box_index)
        confidence = scores.reshape(-1).index_select(
            0,
            (clip_index * self.num_classes + class_id) * self.num_anchors + box_index,
        )

        # Undo the letterbox scale, then clip to the image, as scale_boxes does.
        gain = self.image_size / IMAGE_SIZE
        center_x = box[:, 0] / gain
        center_y = box[:, 1] / gain
        half_width = box[:, 2] / (2.0 * gain)
        half_height = box[:, 3] / (2.0 * gain)

        x1 = torch.clamp(center_x - half_width, 0.0, IMAGE_SIZE)
        x2 = torch.clamp(center_x + half_width, 0.0, IMAGE_SIZE)
        y1 = torch.clamp(center_y - half_height, 0.0, IMAGE_SIZE)
        y2 = torch.clamp(center_y + half_height, 0.0, IMAGE_SIZE)

        clip_start = clip_times.index_select(0, clip_index)
        time_start = clip_start + x1 / IMAGE_SIZE * CLIP_LENGTH_SECONDS
        time_end = clip_start + x2 / IMAGE_SIZE * CLIP_LENGTH_SECONDS

        # y1 is the top of the box and therefore the high frequency.
        freq_high = self.pixels_to_hz(y1)
        freq_low = self.pixels_to_hz(y2)

        raw = torch.stack(
            [
                clip_index.to(torch.float32),
                time_start,
                time_end,
                freq_low,
                freq_high,
                confidence,
                class_id.to(torch.float32),
                clip_start,
                torch.zeros_like(clip_start) + file_duration.reshape(()).to(torch.float32),
            ],
            dim=1,
        )
        if not with_labels:
            return raw
        return raw, self.species_labels(predictions, boxes, score_threshold, clip_index, box_index)

    def species_labels(
        self,
        predictions: torch.Tensor,
        boxes: torch.Tensor,
        score_threshold: torch.Tensor,
        clip_index: torch.Tensor,
        box_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Top species of each kept bird box, as ``bird_labels.bird_label_nms``.

        Per species, the maximum score over the boxes of the same clip above the
        confidence that overlap the kept box at IoU >= ``label_pool`` (its own
        anchor among them). Only the LABEL_POOL_ANCHORS boxes that overlap it most
        are looked at, so the graph never holds a (rows, anchors, species) tensor.
        ``label_pool`` 0 takes the kept box's own anchor.

        Returns ``(rows, 2 * k)``: k species ids (as float32), then their scores.
        """
        bird = self.bird_id
        k = self.label_k
        species = predictions[:, 4:4 + bird, :].permute(0, 2, 1).reshape(-1, bird)
        # One dummy row (anchor 0 of clip 0), dropped at the end: ONNX Runtime Web fails on
        # a TopK of zero rows, a chunk without boxes
        rows_out = clip_index.shape[0]
        clip_index = torch.cat([clip_index, clip_index.new_zeros((1,))])
        box_index = torch.cat([box_index, box_index.new_zeros((1,))])
        if self.label_pool > 0:
            centre = boxes[..., :2]
            half = boxes[..., 2:4] / 2.0
            corners = torch.cat([centre - half, centre + half], dim=-1)      # (clips, anchors, 4)
            clip_corners = corners.index_select(0, clip_index)                 # (rows, anchors, 4)
            flat = corners.reshape(-1, 4)
            kept = flat.index_select(0, clip_index * self.num_anchors + box_index).unsqueeze(1)
            lo = torch.maximum(kept[..., :2], clip_corners[..., :2])
            hi = torch.minimum(kept[..., 2:], clip_corners[..., 2:])
            inter = torch.clamp(hi - lo, min=0.0).prod(-1)
            area = lambda c: (c[..., 2] - c[..., 0]) * (c[..., 3] - c[..., 1])  # noqa: E731
            iou = inter / (area(kept) + area(clip_corners) - inter + 1e-9)
            bird_score = predictions[:, 4 + bird, :].index_select(0, clip_index)
            near = (iou >= self.label_pool) & (bird_score > score_threshold)
            take = min(LABEL_POOL_ANCHORS, self.num_anchors)
            rank, anchor = torch.topk(torch.where(near, iou, -torch.ones_like(iou)), take, dim=1)
            rows = (clip_index.unsqueeze(1) * self.num_anchors + anchor).reshape(-1)
            scores = species.index_select(0, rows).reshape(-1, take, bird)
            scores = torch.where((rank >= 0).unsqueeze(-1), scores, torch.zeros_like(scores)).amax(1)
        else:
            scores = species.index_select(0, clip_index * self.num_anchors + box_index)
        top, ids = torch.topk(scores, k, dim=1)
        return torch.cat([ids.to(torch.float32), top], dim=1)[:rows_out]

    def pixels_to_hz(self, y_pixel: torch.Tensor) -> torch.Tensor:
        """Convert image rows to Hz, inverting the mel mapping used for labels."""
        mel = (1.0 - y_pixel / IMAGE_SIZE) * self.mel_range + self.min_mel
        hz = 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)
        return torch.round(torch.clamp(hz, MIN_FREQ, MAX_FREQ))

    def detect_all_segments(
        self,
        audio: torch.Tensor,
        conf: torch.Tensor,
    ) -> torch.Tensor:
        """Walk the file in 60 s feature segments and concatenate raw detections."""
        samples = audio.reshape(-1).to(torch.float32)
        num_samples = int(samples.shape[0])
        empty = samples.new_zeros((0, self.row_columns))
        if num_samples <= 0:
            return empty

        samples, content_end = _pad_to_clip_length(samples)
        num_samples = int(samples.shape[0])
        file_duration = num_samples / float(SAMPLE_RATE)

        parts = []
        seg_start = 0
        while seg_start < num_samples:
            seg_end = min(seg_start + SEGMENT_SAMPLES, num_samples)
            part = self.detect_segment(samples, seg_start, seg_end, file_duration, conf)
            if part.shape[0] > 0:
                parts.append(part)
            seg_start = seg_end

        if not parts:
            return empty
        analyzed = content_end.new_tensor(file_duration)
        return _limit_raw_to_content(torch.cat(parts, dim=0), content_end, analyzed)

    def detect_continuous(
        self,
        audio: torch.Tensor,
        conf: torch.Tensor,
    ) -> torch.Tensor:
        """Single-pass features over the whole waveform (debug / comparison helper)."""
        samples = audio.reshape(-1).to(torch.float32)
        samples, content_end = _pad_to_clip_length(samples)
        features = self.features_from_segment_audio(samples)
        clips, clip_times = self.extract_clips(features)
        if clips.shape[0] == 0:
            return samples.new_zeros((0, RAW_COLUMNS))
        images = self.render(clips)
        predictions = self.network(images.to(self.network_dtype)).to(torch.float32)
        analyzed = samples.new_zeros(()).float() + (samples.shape[0] / float(SAMPLE_RATE))
        raw = self.postprocess(predictions, conf, clip_times, analyzed)
        return _limit_raw_to_content(raw, content_end, analyzed)

    # -- graph -------------------------------------------------------------- #

    def forward(
        self,
        audio: torch.Tensor,
        conf: torch.Tensor,
        song_gap: torch.Tensor,
    ):
        """
        Run the full detection pipeline. Returns the detections, and for a model
        with a bird class also their labels.

        Walks 60 s feature segments (matching ``detect_birds.py``), then merges
        songs. The ONNX exporter builds the same walk as an ONNX ``Loop``.
        """
        rows = self.detect_all_segments(audio, conf)
        if self.bird_id is None:
            return merge_raw_songs(rows, song_gap, self.freq_iou_threshold, self.merge_method)
        _, detections, labels = NamedSongReconstructor(self)(rows[:, :RAW_COLUMNS], rows[:, RAW_COLUMNS:], song_gap)
        return detections, labels


class SegmentBody(nn.Module):
    """
    One 60 s segment (features + YOLO + NMS).

    Kept as a standalone module for experiments with ONNX Loop wrapping and for
    hosts that prefer to drive the 60 s walk themselves.
    """

    def __init__(self, core: BirdDetectionGraph):
        super().__init__()
        self.core = core

    def forward(
        self,
        audio: torch.Tensor,
        segment_index: torch.Tensor,
        conf: torch.Tensor,
    ) -> torch.Tensor:
        return self.core.detect_segment_tensor(audio, segment_index, conf)


class StreamSpectrogram(nn.Module):
    """
    Rolling floor, streaming: audio that starts on the frame grid (sample m * HOP_LENGTH +
    FRAME_ORIGIN) -> its dB mel frames (n_mels, frames) and which frames hold sound. A
    browser or app keeps these frames and adds new ones as audio arrives.
    """

    def __init__(self, core: BirdDetectionGraph):
        super().__init__()
        self.core = core

    def forward(self, audio: torch.Tensor):
        return self.core.history_db(audio.reshape(-1))


class StreamDetect(nn.Module):
    """
    Rolling floor, streaming: frames of StreamSpectrogram from grid frame first_frame on,
    and the start times of some windows -> their raw rows (RAW_COLUMNS), the rows the
    segment graph gives for these windows, with the file end (column 8) 0 and the clip
    index (column 0) counted in this call. The frames must cover each window's floor
    window and its 252 frames. A bird-class graph also returns labels, row by row
    (BirdDetectionGraph.species_labels).
    """

    def __init__(self, core: BirdDetectionGraph):
        super().__init__()
        self.core = core

    def forward(self, db, sound, first_frame, times, conf):
        core = self.core
        first_frame = first_frame.reshape(())
        clips = core.rolling_clips(db, first_frame, times)
        clips = clips - core.rolling_floor(db, sound, first_frame, times)
        images = core.render(clips)
        predictions = core.network(images.to(core.network_dtype)).to(torch.float32)
        return core.postprocess(predictions, conf, times, times.new_zeros(()), with_labels=core.bird_id is not None)


class SongReconstructor(nn.Module):
    """Thin wrapper so song merging can be exported on its own."""

    def __init__(self, freq_iou_threshold: float = -1.0, merge_method: str = "reconstruct"):
        super().__init__()
        self.freq_iou_threshold = float(freq_iou_threshold)
        self.merge_method = merge_method

    def forward(self, raw: torch.Tensor, song_gap: torch.Tensor) -> torch.Tensor:
        return merge_raw_songs(raw, song_gap, self.freq_iou_threshold, self.merge_method)


class NamedSongReconstructor(nn.Module):
    """
    SongReconstructor for a model with a bird class: the merge, then the species of each
    merged box. Returns the merged boxes before naming (all of class bird, what the demo's
    JavaScript merge is compared with), the named ones, and their labels.
    """

    def __init__(self, core: BirdDetectionGraph):
        super().__init__()
        self.freq_iou_threshold = core.freq_iou_threshold
        self.merge_method = core.merge_method
        self.label_k = core.label_k
        self.bird_id = core.bird_id

    def forward(self, raw: torch.Tensor, raw_labels: torch.Tensor, song_gap: torch.Tensor):
        merged = merge_raw_songs(raw, song_gap, self.freq_iou_threshold, self.merge_method)
        detections, labels = name_songs_tensor(
            merged, raw, raw_labels, self.label_k, self.bird_id, bird_labels.DEFAULT_LABEL_CONF
        )
        return merged, detections, labels


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #

def load_detection_model(pt_model: str) -> Tuple[nn.Module, int, Dict[int, str], torch.dtype]:
    """
    Load a YOLO checkpoint and prepare its network for export.

    Fusing Conv and BatchNorm and switching the detection head into export mode
    is what Ultralytics does before any conversion, so the graph matches what
    ``.pt`` inference computes.

    Returns:
        network: Fused detection model in eval mode
        image_size: Training image size stored in the checkpoint
        names: Class index to name mapping of the checkpoint
        dtype: Precision the checkpoint weights are stored in
    """
    from ultralytics import YOLO
    from ultralytics.nn.modules.head import Detect

    yolo = YOLO(pt_model)
    image_size = int(yolo.overrides.get("imgsz", IMAGE_SIZE))
    names = dict(yolo.model.names)
    dtype = next(yolo.model.parameters()).dtype

    network = deepcopy(yolo.model).float().eval()
    network = network.fuse()
    for module in network.modules():
        if isinstance(module, Detect):
            module.export = True
            module.dynamic = False
            module.format = "onnx"
    for parameter in network.parameters():
        parameter.requires_grad = False

    return network, image_size, names, dtype


def resolve_precision(precision: str, checkpoint_dtype: torch.dtype) -> Tuple[str, torch.dtype]:
    """
    Resolve the requested precision to a label and a torch dtype.

    ``native`` keeps whatever the checkpoint holds, so exports stay lossless by
    default.
    """
    if precision != "native":
        return precision, TORCH_DTYPE_FOR_PRECISION[precision]

    label = "fp16" if checkpoint_dtype == torch.float16 else "fp32"
    return label, TORCH_DTYPE_FOR_PRECISION[label]


def probe_network(network: nn.Module, image_size: int) -> Tuple[int, int]:
    """Run one dummy image through the network to read its output layout."""
    with torch.no_grad():
        predictions = network(torch.zeros(1, 3, image_size, image_size))
    if isinstance(predictions, (list, tuple)):
        predictions = predictions[0]
    return int(predictions.shape[1]) - 4, int(predictions.shape[2])


def species_names(pt_model: str, species_mapping: Optional[str], fallback: Dict[int, str]) -> Tuple[Optional[str], Dict[int, str]]:
    """
    Resolve the species mapping that turns class indices into eBird codes.

    Checkpoints only store placeholder class names, so the graph metadata uses
    the mapping from ``src/config.py`` whenever it can be determined.
    """
    if species_mapping is None:
        try:
            species_mapping = config.get_species_mapping_for_model(pt_model)
        except ValueError:
            return None, fallback

    return species_mapping, config.get_species_mapping(species_mapping)["id_to_ebird"]


def graph_metadata(
    pt_model: str,
    precision: str,
    species_mapping: Optional[str],
    names: Dict[int, str],
    default_conf: float,
    nms_iou_threshold: float,
    default_song_gap: float,
    max_detections: int,
    freq_iou_threshold: float = -1.0,
    merge_method: str = "reconstruct",
    bird_id: Optional[int] = None,
    label_pool: float = 0.0,
) -> Dict[str, str]:
    """Describe the graph interface for consumers that only have the .onnx file."""
    if merge_method == "fusion":
        song_gap_doc = (
            f"song_gap: float32 (1,), required. Window fusion graph: the phrase gap. "
            f"0 keeps call-level boxes; above 0 joins same-band boxes closer than "
            f"this many seconds into one phrase box. Suggested default {default_song_gap}"
        )
    else:
        song_gap_doc = (
            f"song_gap: float32 (1,), required, suggested default "
            f"{default_song_gap} seconds"
        )
    return {
        "source_model": Path(pt_model).name,
        "precision": precision,
        "species_mapping": species_mapping or "unknown",
        "names": json.dumps({int(index): name for index, name in names.items()}),
        "sample_rate": str(SAMPLE_RATE),
        "channels": "1",
        "min_audio_seconds": "0",
        "frontend": (
            f"log-floor: dB minus each mel band's {FLOOR_PERCENTILE:g}th percentile over "
            + (f"the {FLOOR_WINDOW_SECONDS:g} s up to each clip's end (rolling)" if FLOOR_WINDOW_SECONDS
               else f"{SEGMENT_SECONDS:g} s")
            + f", {FLOOR_LO_DB:g}..{FLOOR_HI_DB:g} dB to the colour range"
        ),
        **({"floor_window_seconds": str(FLOOR_WINDOW_SECONDS),
            "stream_functions": f"{STREAM_DOMAIN}: stream_spectrogram, stream_detect", "frame_origin": str(FRAME_ORIGIN)}
           if FLOOR_WINDOW_SECONDS else {}),
        "pcen_segment_seconds": str(SEGMENT_SECONDS),
        "clip_length_seconds": str(CLIP_LENGTH_SECONDS),
        "clip_hop_seconds": str(CLIP_HOP_SECONDS),
        "default_conf": str(default_conf),
        "default_song_gap": str(default_song_gap),
        "merge_method": merge_method,
        **({
            "bird_class_id": str(bird_id),
            "default_label_conf": str(bird_labels.DEFAULT_LABEL_CONF),
            "label_pool_iou": str(label_pool),
            "labels": (
                f"Bird class {bird_id}: boxes are found by the bird score. Output labels: float32 "
                f"(num_detections, {2 * bird_labels.TOP_K}), per detection its top {bird_labels.TOP_K} species "
                f"ids, then their scores (-1 and 0 where there is none). class_id is the top species when its "
                f"score reaches default_label_conf, else {bird_id}. stream_detect returns labels "
                f"(num_raw, {2 * bird_labels.TOP_K}) the same way per raw row, and raw rows of class {bird_id}."
            ),
        } if bird_id is not None else {}),
        "nms_iou_threshold": str(nms_iou_threshold),
        "max_detections_per_class": str(max_detections),
        **(
            {"freq_iou_threshold": str(freq_iou_threshold)}
            if freq_iou_threshold >= 0 and merge_method != "fusion" else {}
        ),
        "input_audio": (
            "audio: float32 (num_samples,), mono, [-1, 1]. "
            "Silence is added so the last 3 s clip on the 1.5 s grid is complete."
        ),
        "input_conf": (
            f"conf: float32 (1,), required, suggested default {default_conf}"
        ),
        "input_song_gap": song_gap_doc,
        "output": (
            "detections: float32 (num_detections, 8) "
            "[time_start, time_end, freq_low_hz, freq_high_hz, "
            "avg_confidence, max_confidence, detections_merged, class_id]"
        ),
    }


def write_metadata(output_path: Path, metadata: Dict[str, str]) -> None:
    """Attach the metadata to the ONNX file as string properties."""
    import onnx

    model = onnx.load(str(output_path))
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save(model, str(output_path))


def export_onnx(
    graph: BirdDetectionGraph,
    output_path: Path,
    opset: int,
    dummy_seconds: float,
    default_conf: float,
    default_song_gap: float,
    dummy_audio: Optional[torch.Tensor] = None,
) -> None:
    """
    Export audio -> songs with a 60 s feature segment Loop.

    The segment body (features + YOLO + NMS) and song reconstructor are exported
    with the TorchScript ONNX path, then composed into one ORT-loadable model.
    ``conf`` and ``song_gap`` stay required graph inputs so browser, Raven, and
    desktop hosts all tune them the same way. Suggested defaults are written to
    ONNX metadata only.
    """
    import tempfile

    if dummy_audio is None:
        dummy_audio = torch.zeros(int(dummy_seconds * SAMPLE_RATE), dtype=torch.float32)
    else:
        dummy_audio = dummy_audio.reshape(-1).to(dtype=torch.float32)

    dummy_conf = torch.tensor([default_conf], dtype=torch.float32)
    dummy_song_gap = torch.tensor([default_song_gap], dtype=torch.float32)
    dummy_index = torch.zeros((), dtype=torch.int64)

    with torch.no_grad():
        for _ in range(2):
            graph(dummy_audio, dummy_conf, dummy_song_gap)

    body = SegmentBody(graph).eval()
    labelled = graph.bird_id is not None
    if labelled:
        recon = NamedSongReconstructor(graph).eval()
    else:
        recon = SongReconstructor(graph.freq_iou_threshold, graph.merge_method).eval()

    export_kwargs = dict(opset_version=opset, do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        body_path = tmp_dir / "segment_body.onnx"
        recon_path = tmp_dir / "recon.onnx"

        with torch.no_grad():
            torch.onnx.export(
                body,
                (dummy_audio, dummy_index, dummy_conf),
                str(body_path),
                input_names=["audio", "segment_index", "conf"],
                output_names=["raw"],
                dynamic_axes={
                    "audio": {0: "num_samples"},
                    "raw": {0: "num_raw"},
                },
                **export_kwargs,
            )
            raw_example = body(dummy_audio, dummy_index, dummy_conf)
            if raw_example.shape[0] == 0:
                raw_example = torch.zeros((1, graph.row_columns), dtype=torch.float32)
            recon_inputs = {"raw": raw_example[:, :RAW_COLUMNS]}
            recon_outputs = ["detections"]
            if labelled:
                recon_inputs["raw_labels"] = raw_example[:, RAW_COLUMNS:]
                recon_outputs = ["merged", "detections", "labels"]
            torch.onnx.export(
                recon,
                (*recon_inputs.values(), dummy_song_gap),
                str(recon_path),
                input_names=[*recon_inputs, "song_gap"],
                output_names=recon_outputs,
                dynamic_axes={
                    **{name: {0: "num_raw"} for name in recon_inputs},
                    **{name: {0: "num_detections"} for name in recon_outputs},
                },
                **export_kwargs,
            )

        stream_paths = None
        if FLOOR_WINDOW_SECONDS:
            stream_paths = export_stream_graphs(graph, tmp_dir, export_kwargs)
        compose_segment_loop_onnx(body_path, recon_path, output_path, opset, stream_paths, graph.row_columns)


STREAM_DOMAIN = "birdbox.stream"


def export_stream_graphs(graph: BirdDetectionGraph, tmp_dir: Path, export_kwargs) -> Dict[str, Path]:
    """Export StreamSpectrogram and StreamDetect on their own, for compose_segment_loop_onnx."""
    spectrogram, detect = tmp_dir / "stream_spectrogram.onnx", tmp_dir / "stream_detect.onnx"
    audio = torch.zeros(int(4 * SAMPLE_RATE), dtype=torch.float32)
    frames = (audio.numel() - N_FFT) // HOP_LENGTH + 1
    db = torch.full((N_MELS, frames), -50.0)
    sound = torch.ones((frames,), dtype=torch.bool)
    first = torch.zeros((), dtype=torch.int64)
    times = torch.tensor([0.0], dtype=torch.float32)
    conf = torch.tensor([0.15], dtype=torch.float32)
    detector = StreamDetect(graph).eval()
    with torch.no_grad():
        # The YOLO head caches its anchors for the input shape it last saw: with this shape
        # seen, they export as constants, as in the segment body (no float16 Range)
        for _ in range(2):
            detector(db, sound, first, times, conf)
        torch.onnx.export(
            StreamSpectrogram(graph).eval(), (audio,), str(spectrogram),
            input_names=["audio"], output_names=["db", "sound"],
            dynamic_axes={"audio": {0: "num_samples"}, "db": {1: "frames"}, "sound": {0: "frames"}},
            **export_kwargs,
        )
        labelled = graph.bird_id is not None
        torch.onnx.export(
            detector, (db, sound, first, times, conf), str(detect),
            input_names=["db", "sound", "first_frame", "times", "conf"],
            output_names=["raw", "labels"] if labelled else ["raw"],
            dynamic_axes={"db": {1: "frames"}, "sound": {0: "frames"}, "times": {0: "windows"}, "raw": {0: "num_raw"},
                          **({"labels": {0: "num_raw"}} if labelled else {})},
            **export_kwargs,
        )
    return {"spectrogram": spectrogram, "detect": detect}


def stream_function(path: Path, name: str, body_initializers: Dict[str, "onnx.TensorProto"]):
    """
    One streaming graph as an ONNX function of the model: weights it shares with the
    segment Loop body become function inputs named as there (the demo takes them from
    the body), other constants Constant nodes. Nothing in the model calls it: hosts build
    a model from it (chunked-graph.js).
    """
    import copy
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(path))
    graph = model.graph
    for node in graph.node:
        if any(a.HasField("g") or len(a.graphs) for a in node.attribute):
            raise RuntimeError(f"{name}: node {node.op_type} has a subgraph")
    shared, constants, rename = [], [], {}
    for tensor in graph.initializer:
        target = "b_" + tensor.name
        same = target in body_initializers and np.array_equal(
            numpy_helper.to_array(body_initializers[target]), numpy_helper.to_array(tensor)
        ) and body_initializers[target].data_type == tensor.data_type
        if same:
            rename[tensor.name] = target
            shared.append(target)
        else:
            constants.append(helper.make_node("Constant", [], [tensor.name], value=tensor))
    nodes = []
    for node in graph.node:
        node = copy.deepcopy(node)
        node.input[:] = [rename.get(x, x) for x in node.input]
        nodes.append(node)
    initializer_names = {t.name for t in graph.initializer}
    inputs = [v.name for v in graph.input if v.name not in initializer_names]
    return helper.make_function(
        STREAM_DOMAIN, name, inputs + shared, [v.name for v in graph.output],
        constants + nodes, opset_imports=list(model.opset_import),
    )


def compose_segment_loop_onnx(
    body_path: Path,
    recon_path: Path,
    output_path: Path,
    opset: int,
    stream_paths: Optional[Dict[str, Path]] = None,
    row_columns: int = RAW_COLUMNS,
) -> None:
    """
    Build ``audio, conf, song_gap -> detections`` with an ONNX Loop of segments.

    The segments' rows have ``row_columns`` columns. Beyond RAW_COLUMNS are the species
    labels of a model with a bird class, which get an output ``labels`` after the merge.

    Loop-carried state is ``(acc, audio, conf)``. ``audio`` and ``conf`` pass
    through unchanged each iteration. That matches the ONNX Loop signature.
    Passing them as non-carried extras previously made ORT abort on load.
    """
    import copy

    import onnx
    from onnx import TensorProto, helper, numpy_helper

    body_model = onnx.load(str(body_path))
    recon_model = onnx.load(str(recon_path))

    def map_name(name: str, prefix: str, keep_map: Dict[str, str]) -> str:
        if not name:
            return name
        if name in keep_map:
            return keep_map[name]
        return prefix + name

    def rename_graph_values(graph, prefix: str, keep_map: Dict[str, str]) -> None:
        def rename_node(node) -> None:
            node.input[:] = [map_name(n, prefix, keep_map) for n in node.input]
            node.output[:] = [map_name(n, prefix, keep_map) for n in node.output]
            for attr in node.attribute:
                if attr.HasField("g"):
                    rename_graph_values(attr.g, prefix, keep_map)

        for node in graph.node:
            rename_node(node)
        for tensor in graph.initializer:
            tensor.name = map_name(tensor.name, prefix, keep_map)
        for value in list(graph.value_info) + list(graph.input) + list(graph.output):
            value.name = map_name(value.name, prefix, keep_map)

    def replace_name(graph, old: str, new: str) -> None:
        for node in graph.node:
            node.input[:] = [new if x == old else x for x in node.input]
            node.output[:] = [new if x == old else x for x in node.output]
            for attr in node.attribute:
                if attr.HasField("g"):
                    replace_name(attr.g, old, new)
        for tensor in graph.initializer:
            if tensor.name == old:
                tensor.name = new
        for value in list(graph.value_info) + list(graph.input) + list(graph.output):
            if value.name == old:
                value.name = new

    body_graph = copy.deepcopy(body_model.graph)
    rename_graph_values(
        body_graph,
        "b_",
        {
            "audio": "audio_in",
            "segment_index": "segment_index",
            "conf": "conf_in",
            "raw": "raw",
        },
    )

    loop_nodes = [
        helper.make_node("Identity", ["iter"], ["segment_index"]),
        *list(body_graph.node),
        helper.make_node("Concat", ["acc_in", "raw"], ["acc_out"], axis=0),
        helper.make_node("Identity", ["audio_in"], ["audio_out"]),
        helper.make_node("Identity", ["conf_in"], ["conf_out"]),
        helper.make_node("Identity", ["cond_in"], ["cond_out"]),
    ]
    loop_body = helper.make_graph(
        loop_nodes,
        "segment_loop_body",
        [
            helper.make_tensor_value_info("iter", TensorProto.INT64, []),
            helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
            helper.make_tensor_value_info(
                "acc_in", TensorProto.FLOAT, ["acc_rows", row_columns]
            ),
            helper.make_tensor_value_info(
                "audio_in", TensorProto.FLOAT, ["num_samples"]
            ),
            helper.make_tensor_value_info("conf_in", TensorProto.FLOAT, [1]),
        ],
        [
            helper.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
            helper.make_tensor_value_info(
                "acc_out", TensorProto.FLOAT, ["acc_rows_out", row_columns]
            ),
            helper.make_tensor_value_info(
                "audio_out", TensorProto.FLOAT, ["num_samples"]
            ),
            helper.make_tensor_value_info("conf_out", TensorProto.FLOAT, [1]),
        ],
        list(body_graph.initializer),
    )

    recon_graph = copy.deepcopy(recon_model.graph)
    rename_graph_values(
        recon_graph, "r_",
        {name: name for name in ("song_gap", "merged", "detections", "labels")},
    )
    replace_name(recon_graph, "r_raw", "raw_all")
    replace_name(recon_graph, "r_raw_labels", "labels_all")
    label_columns = row_columns - RAW_COLUMNS

    initializers = list(recon_graph.initializer) + [
        numpy_helper.from_array(np.array(True), "true_const"),
        numpy_helper.from_array(
            np.zeros((0, row_columns), dtype=np.float32), "acc_empty"
        ),
        numpy_helper.from_array(np.array(SEGMENT_SAMPLES, dtype=np.int64), "seg_samples"),
        numpy_helper.from_array(
            np.array(SEGMENT_SAMPLES - 1, dtype=np.int64), "seg_minus_1"
        ),
        numpy_helper.from_array(np.array(0, dtype=np.int64), "zero_i"),
    ]
    split_rows = []
    if label_columns:
        initializers.append(
            numpy_helper.from_array(np.array([RAW_COLUMNS, label_columns], dtype=np.int64), "row_split")
        )
        split_rows = [helper.make_node("Split", ["rows_all", "row_split"], ["raw_all", "labels_all"], axis=1)]

    parent_nodes = [
        helper.make_node("Shape", ["audio"], ["audio_shape"]),
        helper.make_node("Gather", ["audio_shape", "zero_i"], ["num_samples"], axis=0),
        helper.make_node("Add", ["num_samples", "seg_minus_1"], ["num_plus"]),
        helper.make_node("Div", ["num_plus", "seg_samples"], ["trip_count"]),
        helper.make_node(
            "Loop",
            ["trip_count", "true_const", "acc_empty", "audio", "conf"],
            ["rows_all" if label_columns else "raw_all", "audio_final", "conf_final"],
            body=loop_body,
        ),
        *split_rows,
        *list(recon_graph.node),
    ]

    parent = helper.make_graph(
        parent_nodes,
        "birdbox_segmented",
        [
            helper.make_tensor_value_info(
                "audio", TensorProto.FLOAT, ["num_samples"]
            ),
            helper.make_tensor_value_info("conf", TensorProto.FLOAT, [1]),
            helper.make_tensor_value_info("song_gap", TensorProto.FLOAT, [1]),
        ],
        [
            helper.make_tensor_value_info(
                "detections", TensorProto.FLOAT, ["num_detections", SONG_COLUMNS]
            ),
            *([helper.make_tensor_value_info("labels", TensorProto.FLOAT, ["num_detections", label_columns])]
              if label_columns else []),
        ],
        initializers,
    )

    functions = []
    if stream_paths:
        body_initializers = {t.name: t for t in body_graph.initializer}
        functions = [stream_function(path, f"stream_{name}", body_initializers) for name, path in stream_paths.items()]
    model = helper.make_model(
        parent,
        opset_imports=[helper.make_opsetid("", opset)] + ([helper.make_opsetid(STREAM_DOMAIN, 1)] if functions else []),
        producer_name="birdbox.onnx_export",
        functions=functions,
    )
    model.ir_version = min(body_model.ir_version, recon_model.ir_version, 9)
    onnx.checker.check_model(model)
    onnx.save(model, str(output_path))


def load_verification_audio(
    audio_path: str,
    max_seconds: Optional[float] = None,
) -> torch.Tensor:
    """
    Load mono audio for tracing and the verification pass.

    The graph has no resampler, so the file has to be recorded at the training
    sample rate. Pass ``max_seconds`` to truncate. Omit it to keep the whole
    file.
    """
    try:
        import soundfile as sf
    except ImportError:
        raise SystemExit(
            "Error: verification audio needs soundfile. Install it with "
            "'pip install soundfile' or pass --no-verify."
        )

    path = Path(audio_path)
    if not path.exists():
        raise SystemExit(f"Error: verification audio not found: {path}")

    audio, sr = sf.read(str(path), dtype="float32")
    if sr != SAMPLE_RATE:
        raise SystemExit(
            f"Error: verification audio must be {SAMPLE_RATE} Hz, got {sr} Hz. "
            "Resample the file first."
        )
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if max_seconds is not None:
        audio = audio[: int(max_seconds * SAMPLE_RATE)]
    return torch.from_numpy(np.ascontiguousarray(audio))


def verify_onnx(
    graph: BirdDetectionGraph,
    output_path: Path,
    default_conf: float,
    default_song_gap: float,
    audio_path: str,
) -> None:
    """
    Compare the exported graph against PyTorch on the same audio.

    This checks that the conversion preserved the computation and that every
    operator is supported by ONNX Runtime. It does not check parity with
    ``detect_birds.py``; ``tests/onnx_graph_parity.py`` does.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("ONNX Runtime not installed, skipping verification.")
        return

    audio = load_verification_audio(audio_path)
    source = f"{audio.numel() / SAMPLE_RATE:.1f}s of {Path(audio_path).name}"

    conf = torch.tensor([default_conf], dtype=torch.float32)
    song_gap = torch.tensor([default_song_gap], dtype=torch.float32)

    with torch.no_grad():
        expected = graph(audio, conf, song_gap)
    expected, *expected_labels = [t.numpy() for t in expected] if isinstance(expected, tuple) else [expected.numpy()]

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    actual, *actual_labels = session.run(
        None,
        {
            "audio": audio.numpy(),
            "conf": conf.numpy(),
            "song_gap": song_gap.numpy(),
        },
    )

    print(f"Verification on {source}:")
    print(f"  PyTorch detections:      {expected.shape[0]}")
    print(f"  ONNX Runtime detections: {actual.shape[0]}")

    if expected.shape != actual.shape:
        print("  WARNING: detection counts differ between PyTorch and ONNX Runtime.")
        return

    if expected.shape[0] == 0:
        print("  No detections in this audio, only graph execution was checked.")
        return

    deviation = float(np.abs(expected - actual).max())
    print(f"  Max absolute difference: {deviation:.6g}")
    # Rounded Hz columns can differ by 1 at float boundaries.
    freq_diff = float(np.abs(expected[:, 2:4] - actual[:, 2:4]).max())
    non_freq_cols = [0, 1, 4, 5, 6, 7]
    non_freq = float(np.abs(expected[:, non_freq_cols] - actual[:, non_freq_cols]).max())
    if non_freq > 1e-2 or freq_diff > 1.0 + 1e-6:
        print("  WARNING: outputs differ more than expected.")
    elif expected_labels and float(np.abs(expected_labels[0] - actual_labels[0]).max()) > 1e-2:
        print("  WARNING: labels differ more than expected.")
    elif freq_diff > 0:
        print(
            f"  (Frequency columns differ by at most {freq_diff:g} Hz after rounding.)"
        )


def build_output_path(output_path: Optional[str], pt_model: str, precision: str) -> Path:
    """Fill in the default output template when no path was given."""
    if output_path is not None:
        return Path(output_path)

    # Released .pt files carry their weight data type (Just-Bird_fp32.pt). Drop it,
    # so the export is named after the export precision only (Just-Bird_fp16.onnx).
    model_name = re.sub(r"_(fp32|fp16|int8)$", "", Path(pt_model).stem)
    return Path(
        DEFAULT_OUTPUT_TEMPLATE.format(
            model_name=model_name,
            precision=precision,
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Export a YOLO bird detection model to ONNX with audio "
            "preprocessing, NMS, and song reconstruction included."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default: models/Just-Bird_fp32.pt -> private_models/Just-Bird_fp32.onnx
  python src/inference/onnx_export.py

  # Half precision network, for browser and mobile runtimes
  python src/inference/onnx_export.py --pt-model models/Birds-With-Labels_fp32.pt --precision fp16

  # Explicit output path
  python src/inference/onnx_export.py --output-path build/just-bird.onnx

  # Suggested conf / song_gap defaults stored in ONNX metadata
  python src/inference/onnx_export.py --conf 0.25 --song-gap 0.2
        """,
    )

    parser.add_argument(
        "--pt-model",
        type=str,
        default=DEFAULT_PT_MODEL,
        help=f"Path to the trained .pt model to convert (default: {DEFAULT_PT_MODEL})",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help=(
            "Path of the .onnx file to write "
            f"(default: {DEFAULT_OUTPUT_TEMPLATE})"
        ),
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=list(PRECISION_CHOICES),
        default="native",
        help=(
            "Numeric precision of the network weights. native keeps the dtype "
            "of the .pt file (default: native). Feature extraction always runs "
            "in fp32."
        ),
    )
    parser.add_argument(
        "--species-mapping",
        type=str,
        default=None,
        choices=sorted(config.SPECIES_MAPPING.keys()),
        help=(
            "Species mapping to store in the graph metadata "
            "(default: derived from the model filename)"
        ),
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help=(
            "Suggested confidence threshold stored in ONNX metadata "
            "(default: 0.15 for Just-Bird, 0.21 for Birds-With-Labels). Hosts must "
            "pass a conf tensor on every run. This value is the usual starting point."
        ),
    )
    parser.add_argument(
        "--song-gap",
        type=float,
        default=None,
        help=(
            "Suggested song_gap stored in ONNX metadata. Hosts must pass a song_gap "
            "tensor on every run. With the song merge it is the merge gap in seconds "
            f"(default: {DEFAULT_SONG_GAP}); with window fusion it is the phrase gap "
            "(default: 0.05 for Just-Bird and Birds-With-Labels, 0 = call-level boxes for other models)."
        ),
    )
    parser.add_argument(
        "--merge",
        choices=["auto", "fusion", "reconstruct"],
        default="auto",
        help=(
            "Merge baked into the graph. fusion: window ownership + weighted box "
            "fusion (tighter boxes). reconstruct: song merge. auto (default): "
            "fusion for Just-Bird and Birds-With-Labels, reconstruct otherwise, as in "
            "detect_birds.py."
        ),
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=DEFAULT_NMS_IOU,
        help=f"NMS IoU threshold baked into the graph (default: {DEFAULT_NMS_IOU})",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=DEFAULT_MAX_DET,
        help=(
            "Maximum detections per class and clip "
            f"(default: {DEFAULT_MAX_DET})"
        ),
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET,
        help=f"ONNX opset version (default: {DEFAULT_OPSET})",
    )
    parser.add_argument(
        "--verify-audio",
        type=str,
        default=str(DEFAULT_VERIFY_AUDIO) if DEFAULT_VERIFY_AUDIO else None,
        help=(
            f"Audio file ({SAMPLE_RATE} Hz) for tracing and the verification "
            f"pass (default: {DEFAULT_VERIFY_AUDIO or 'none in the installed package, so the export is not verified'})"
        ),
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip the ONNX Runtime check that compares the export against PyTorch",
    )

    args = parser.parse_args()

    if not Path(args.pt_model).exists():
        print(f"Error: Model file not found: {args.pt_model}", file=sys.stderr)
        sys.exit(1)

    if not FLOOR_WINDOW_SECONDS:
        print(f"Warning: {config.SEGMENT_FLOOR_DEPRECATION}", file=sys.stderr)
    print(f"Loading model: {args.pt_model}")
    network, image_size, checkpoint_names, source_dtype = load_detection_model(args.pt_model)
    num_classes, num_anchors = probe_network(network, image_size)
    mapping_name, names = species_names(args.pt_model, args.species_mapping, checkpoint_names)
    bird_id = bird_labels.bird_class_id(checkpoint_names)
    if bird_id is not None and num_classes == len(names) + 1:
        names = {**names, bird_id: bird_labels.BIRD_CLASS_NAME}
    else:
        bird_id = None

    precision, network_dtype = resolve_precision(args.precision, source_dtype)
    output_path = build_output_path(args.output_path, args.pt_model, precision)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if network_dtype == torch.float16:
        network = network.half()

    try:
        from .detect_birds import (
            resolve_conf, resolve_freq_iou_threshold, resolve_merge_method, resolve_phrase_gap,
        )
    except ImportError:
        from detect_birds import (
            resolve_conf, resolve_freq_iou_threshold, resolve_merge_method, resolve_phrase_gap,
        )

    args.conf = resolve_conf(mapping_name, args.conf)

    resolved_freq_iou = resolve_freq_iou_threshold(mapping_name, None)
    merge_method = resolve_merge_method(mapping_name, args.merge)
    if args.song_gap is None:
        args.song_gap = (resolve_phrase_gap(mapping_name, merge_method, None)
                         if merge_method == "fusion" else DEFAULT_SONG_GAP)
    graph = BirdDetectionGraph(
        detection_model=network,
        num_classes=num_classes,
        num_anchors=num_anchors,
        image_size=image_size,
        network_dtype=network_dtype,
        nms_iou_threshold=args.nms_iou,
        max_detections=args.max_det,
        freq_iou_threshold=-1.0 if resolved_freq_iou is None else resolved_freq_iou,
        merge_method=merge_method,
        bird_id=bird_id,
    ).eval()

    print(f"Species mapping: {mapping_name or 'unknown (using checkpoint names)'}")
    print(f"Classes: {num_classes}")
    print(f"Network input: {image_size}x{image_size}, precision {precision}")
    print(f"Default conf (tunable): {args.conf}")
    print(f"Merge (baked in): {merge_method}")
    print("Noise floor (baked in): " + (f"rolling, {FLOOR_WINDOW_SECONDS:g} s up to each clip's end" if FLOOR_WINDOW_SECONDS else "per 60 s segment (deprecated)"))
    if merge_method == "fusion":
        print(f"Default song_gap = phrase gap (tunable, 0 = off): {args.song_gap}s")
    else:
        print(f"Default song_gap (tunable): {args.song_gap}s")
        if graph.freq_iou_threshold >= 0:
            print(f"Frequency IoU gate (Just-Bird, baked in): {graph.freq_iou_threshold}")
    print(f"NMS IoU threshold (baked in): {args.nms_iou}")
    print(f"Max detections per class and clip: {args.max_det}")

    print(f"\nExporting to: {output_path}")
    trace_audio = None
    if args.verify_audio is None:
        # Installed package: there is no tests/test.wav to verify with.
        if not args.no_verify:
            print(
                "NOTE: no verification audio, so the export is not compared with PyTorch.\n"
                f"      Pass --verify-audio with a {SAMPLE_RATE} Hz recording to verify it."
            )
            args.no_verify = True
        print("Tracing with silence.")
    else:
        try:
            trace_audio = load_verification_audio(args.verify_audio, TRACE_SECONDS)
        except SystemExit as exc:
            if not args.no_verify:
                print(exc, file=sys.stderr)
                sys.exit(1)
            print(exc)
            print("Tracing with silence instead.")

    export_onnx(
        graph,
        output_path,
        args.opset,
        dummy_seconds=TRACE_SECONDS,
        default_conf=args.conf,
        default_song_gap=args.song_gap,
        dummy_audio=trace_audio,
    )

    write_metadata(
        output_path,
        graph_metadata(
            args.pt_model,
            precision,
            mapping_name,
            names,
            args.conf,
            args.nms_iou,
            args.song_gap,
            args.max_det,
            freq_iou_threshold=graph.freq_iou_threshold,
            merge_method=merge_method,
            bird_id=bird_id,
            label_pool=graph.label_pool,
        ),
    )

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {output_path} ({size_mb:.1f} MB)\n")

    if not args.no_verify:
        verify_onnx(
            graph,
            output_path,
            default_conf=args.conf,
            default_song_gap=args.song_gap,
            audio_path=args.verify_audio,
        )

    print(
        "\nGraph interface:\n"
        f"  audio      float32 ({SAMPLE_RATE} Hz mono, shape (num_samples,)). "
        f"Silence is added so the last {MIN_AUDIO_SECONDS:g}s clip is complete.\n"
        f"  conf       float32 (1,), required, suggested default {args.conf}\n"
        f"  song_gap   float32 (1,), required, suggested default {args.song_gap}s"
        f"{' (phrase gap, 0 = off)' if merge_method == 'fusion' else ''}\n"
        "  detections float32 (num_detections, 8): time_start, time_end, "
        "freq_low_hz, freq_high_hz, avg_confidence, max_confidence, "
        "detections_merged, class_id"
        + ("" if bird_id is None else
           f"\n  labels     float32 (num_detections, {2 * graph.label_k}): top {graph.label_k} species ids, "
           "then their scores")
    )


if __name__ == "__main__":
    main()
