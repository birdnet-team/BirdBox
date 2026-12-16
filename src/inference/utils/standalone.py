# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Run BirdBox's standalone ONNX graph: audio in, merged detections out.

The graph (``onnx_export.py``, the release asset ``<model>_standalone_fp16.onnx`` and the
Demo's model) holds the whole pipeline: spectrogram, network, NMS and the merge of the
windows. It takes mono 32 kHz audio in [-1, 1] and the inputs ``conf`` (confidence
threshold) and ``song_gap`` (the phrase gap for a window-fusion graph), and returns
``detections`` (num_detections, 8): time_start, time_end, freq_low_hz, freq_high_hz,
avg_confidence, max_confidence, detections_merged, class_id.

``detect_birds.py`` runs it like the other formats; the Python path with a network file
gives the same detections up to float rounding. The graph has no raw (unmerged) output,
so ``--no-merge`` needs a network file.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np

try:
    from .model_loading import _import_onnxruntime, _parse_metadata, _preload_ort_dlls, onnxruntime_cuda_available
except ImportError:
    from utils.model_loading import _import_onnxruntime, _parse_metadata, _preload_ort_dlls, onnxruntime_cuda_available

SAMPLE_RATE = 32000
DETECTION_COLUMNS = ("time_start", "time_end", "freq_low_hz", "freq_high_hz",
                     "avg_confidence", "max_confidence", "detections_merged", "class_id")


class StandaloneGraph:
    """A standalone graph in ONNX Runtime. ``graph(audio_32k, conf, song_gap)`` -> (num_detections, 8)."""

    model_format = "standalone"

    def __init__(self, path: str, device: Optional[str] = None, threads: Optional[int] = None):
        ort = _import_onnxruntime()
        _preload_ort_dlls()
        if device is None:
            device = "cuda" if onnxruntime_cuda_available() else "cpu"
        self.device = device
        self.path = str(path)
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda"
                     else ["CPUExecutionProvider"])
        self.session = ort.InferenceSession(self.path, options, providers=providers)
        self.metadata = _parse_metadata(self.session.get_modelmeta().custom_metadata_map)
        if isinstance(self.metadata.get("names"), str):
            self.metadata["names"] = json.loads(self.metadata["names"])
        self.max_batch = None

    @property
    def names(self) -> Dict[int, str]:
        return {int(k): str(v) for k, v in (self.metadata.get("names") or {}).items()}

    @property
    def merge_method(self) -> str:
        return str(self.metadata.get("merge_method", "fusion"))

    def __call__(self, audio: np.ndarray, conf: float, song_gap: float) -> np.ndarray:
        return self.session.run(["detections"], {
            "audio": np.ascontiguousarray(audio, dtype=np.float32),
            "conf": np.array([conf], dtype=np.float32),
            "song_gap": np.array([song_gap], dtype=np.float32),
        })[0]


def resample_to_graph_rate(audio: np.ndarray, sr: int) -> np.ndarray:
    """Mono float32 audio at the graph's 32 kHz (librosa's resampler, as detect_birds.py)."""
    if sr == SAMPLE_RATE:
        return np.ascontiguousarray(audio, dtype=np.float32)
    import librosa

    return librosa.resample(np.asarray(audio, dtype=np.float32), orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)


def rows_to_detections(rows: np.ndarray, names: Dict[int, str]) -> List[Dict]:
    """Merged detection dicts (the fields of detect_birds.merge_detections) from the graph's rows."""
    detections = []
    for t0, t1, flo, fhi, avg, top, merged, cls in rows.astype(np.float64):
        class_id = int(round(cls))
        detections.append({
            "species": names.get(class_id, f"unknown_{class_id}"),
            "species_id": class_id,
            "time_start": float(t0),
            "time_end": float(t1),
            "avg_confidence": float(avg),
            "max_confidence": float(top),
            "detections_merged": int(round(merged)),
            "freq_low_hz": float(flo),
            "freq_high_hz": float(fhi),
        })
    return sorted(detections, key=lambda d: d["time_start"])
