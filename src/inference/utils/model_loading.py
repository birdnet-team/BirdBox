# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Load BirdBox's networks (.pt2, .onnx, .tflite, and .pt up to PyTorch 2.15) and turn their output into boxes.

Every network takes the clip images as float32 (N, 3, 256, 256), RGB in [0, 1]
(``clip_images.network_input``), and returns (N, 4 + C, Q): for each of Q candidate
boxes its centre x, centre y, width and height in pixels of the 256x256 image, then the
C class scores (the layout of a YOLO detection head). Just-Bird-N is a
DEIM-D-FINE network with Q = 300 queries in this layout.

- ``.pt2``: a ``torch.export`` program (``torch.export.load``), on the GPU when PyTorch has
  CUDA. BirdBox's PyTorch format since PyTorch 2.16 removed TorchScript (#127).
- ``.pt``: TorchScript (``torch.jit.load``), the PyTorch format of BirdBox 2.3.0; loads only with
  PyTorch 2.15 or older.
- ``.onnx``: the network alone (input ``images``), with ONNX Runtime. The standalone
  graph (inputs ``audio``, ``conf``, ``song_gap``: audio in, detections out) is told
  apart by its inputs (``is_standalone_onnx``) and runs in ``standalone.py``.
- ``.tflite``: LiteRT (``ai-edge-litert``), on the CPU.

``decode_predictions`` applies the confidence threshold and the non-maximum suppression
inside each clip: per box only its strongest class competes, a box needs a score above
the threshold, and of two boxes of one class that overlap at IoU above ``iou`` the
weaker is dropped, at most ``max_det`` boxes per class. This is what the ONNX graph's
NonMaxSuppression computes (``onnx_export.BirdDetectionGraph.postprocess``).

No network code is imported: the files hold the whole computation.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Installed with pip, the runtimes come with the extras of the package `birdbox`;
# in the repository, install.py installs them.
_IN_BIRDBOX_PACKAGE = (__package__ or "").split(".")[0] == "birdbox"

STANDALONE_INPUTS = {"audio", "conf", "song_gap"}
DEFAULT_MAX_DET = 300


def install_hint(model_format: str) -> str:
    if _IN_BIRDBOX_PACKAGE:
        return f'pip install "birdbox[{model_format}]"'
    return f"python install.py --model-format {model_format}"


def is_onnx_model(model_path: str) -> bool:
    return Path(model_path).suffix.lower() == ".onnx"


def is_tflite_model(model_path: str) -> bool:
    return Path(model_path).suffix.lower() == ".tflite"


def is_torchscript_model(model_path: str) -> bool:
    return Path(model_path).suffix.lower() == ".pt"


def is_exported_program_model(model_path: str) -> bool:
    return Path(model_path).suffix.lower() == ".pt2"


def _preload_ort_dlls() -> None:
    """
    Load bundled CUDA libraries from pip packages (nvidia-cublas-cu12, etc.).
    onnxruntime-gpu 1.19+ ships CUDA runtime libs as pip extras that land in
    site-packages/nvidia/*/lib/. Without preloading, libcublasLt.so.12 and
    friends are not on LD_LIBRARY_PATH and the CUDA provider fails to load.
    """
    try:
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
    except Exception:
        pass


def _import_onnxruntime():
    try:
        import onnxruntime as ort

        ort.get_available_providers()
        return ort
    except Exception as exc:
        raise RuntimeError(
            f"ONNX Runtime is not installed or cannot be loaded ({exc}).\n"
            f"Run: {install_hint('onnx')}"
        ) from None


def onnxruntime_cuda_available() -> bool:
    """
    True only when CUDAExecutionProvider works end to end.

    get_available_providers() lists CUDA even when its libraries (libcublasLt.so.12,
    libcudart.so.13, ...) fail to load; ONNX Runtime then falls back to the CPU
    silently. A real session with the CUDA provider shows the true state.
    """
    try:
        import onnxruntime as ort

        _preload_ort_dlls()
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return False
        import onnx
        from onnx import TensorProto, helper

        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1])
        graph = helper.make_graph([helper.make_node("Identity", ["X"], ["Y"])], "cuda_probe", [x], [y])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
        session = ort.InferenceSession(model.SerializeToString(),
                                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        return "CUDAExecutionProvider" in session.get_providers()
    except Exception:
        return False


def onnx_input_names(model_path: str) -> List[str]:
    """Input names of an ONNX file (ONNX Runtime reads them without running anything)."""
    ort = _import_onnxruntime()
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return [i.name for i in session.get_inputs()]


def is_standalone_onnx(model_path: str) -> bool:
    """True for BirdBox's standalone graph: audio, conf and song_gap in, detections out."""
    return is_onnx_model(model_path) and STANDALONE_INPUTS.issubset(onnx_input_names(model_path))


def _parse_metadata(raw: Dict[str, str]) -> Dict:
    """Metadata values as written by the export (JSON where they are JSON)."""
    meta = {}
    for key, value in raw.items():
        try:
            meta[key] = json.loads(value)
        except (TypeError, ValueError):
            meta[key] = value
    return meta


class Network:
    """
    A loaded network: ``network(images)`` -> (N, 4 + C, Q) float32.

    Attributes: ``path``, ``model_format`` ('pt' for .pt2 and .pt, 'onnx' or 'tflite'), ``device``
    ('cuda' or 'cpu'), ``metadata`` (the export's metadata: model, names, default_conf,
    ...), ``max_batch`` (None for any batch size), ``names`` (class index -> name).
    """

    model_format = ""

    def __init__(self, path: str):
        self.path = str(path)
        self.device = "cpu"
        self.metadata: Dict = {}
        self.max_batch: Optional[int] = None
        self._lock = threading.Lock()

    @property
    def names(self) -> Dict[int, str]:
        names = self.metadata.get("names") or {}
        return {int(k): str(v) for k, v in names.items()}

    def __call__(self, images: np.ndarray) -> np.ndarray:
        images = np.ascontiguousarray(images, dtype=np.float32)
        step = self.max_batch or len(images)
        if len(images) == 0:
            return np.zeros((0, 4 + max(len(self.names), 1), 0), dtype=np.float32)
        with self._lock:
            parts = [self._run(images[i:i + step]) for i in range(0, len(images), step)]
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    def _run(self, images: np.ndarray) -> np.ndarray:
        raise NotImplementedError


def load_exported_program(path: str, extra_files: Optional[Dict[str, str]] = None):
    """``torch.export.load`` of a ``.pt2``, without PyTorch's warnings about the file's format.

    The ``.pt2`` is saved with PyTorch 2.7, the oldest version BirdBox supports. PyTorch 2.8
    changed the archive format and reads the 2.7 one through its fallback for older files, after
    logging a failed attempt with a traceback and a deprecation note on every load. 2.7 cannot read
    the newer format. The fallback works up to 2.16.0, the newest version BirdBox allows (#127).
    A file that cannot be read still raises an error.
    """
    import logging

    import torch

    log = logging.getLogger("torch.export")
    level = log.level
    log.setLevel(logging.ERROR)
    try:
        return torch.export.load(path, extra_files=extra_files)
    finally:
        log.setLevel(level)


class ExportedProgramNetwork(Network):
    """A ``torch.export`` program (.pt2): the network as ATen operations, no model code needed."""

    model_format = "pt"

    def __init__(self, path: str, device: Optional[str] = None):
        super().__init__(path)
        import torch

        self._torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        extra = {"birdbox.json": ""}
        program = load_exported_program(self.path, extra)
        if device != "cpu":
            # The program is saved for the CPU; the pass moves its weights and constants
            from torch.export.passes import move_to_device_pass

            program = move_to_device_pass(program, device)
        self.module = program.module()
        if extra["birdbox.json"]:
            self.metadata = json.loads(extra["birdbox.json"])

    def _run(self, images: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            out = self.module(torch.from_numpy(images).to(self.device))
        return out.float().cpu().numpy()


class TorchScriptNetwork(Network):
    model_format = "pt"

    def __init__(self, path: str, device: Optional[str] = None):
        super().__init__(path)
        import torch

        self._torch = torch
        if not hasattr(torch.jit, "load"):
            pt2 = Path(self.path).with_suffix(".pt2").name
            raise RuntimeError(
                f"PyTorch {torch.__version__} cannot load {self.path}: PyTorch 2.16 removed TorchScript, the "
                f"format of BirdBox 2.3.0's .pt files. Use the model's .pt2 file ({pt2}; BirdBox downloads it "
                "with --model Just-Bird-N), or PyTorch 2.15 or older for the .pt file. YOLO .pt files of "
                "BirdBox 2.2.2 and earlier need `pip install birdbox==2.2.2`."
            )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        extra = {"birdbox.json": ""}
        self.module = torch.jit.load(self.path, map_location=device, _extra_files=extra)
        self.module.eval()
        if extra["birdbox.json"]:
            self.metadata = json.loads(extra["birdbox.json"])

    def _run(self, images: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            out = self.module(torch.from_numpy(images).to(self.device))
        return out.float().cpu().numpy()


class OnnxNetwork(Network):
    model_format = "onnx"

    def __init__(self, path: str, device: Optional[str] = None, threads: Optional[int] = None):
        super().__init__(path)
        ort = _import_onnxruntime()
        _preload_ort_dlls()
        if device is None:
            device = "cuda" if onnxruntime_cuda_available() else "cpu"
        self.device = device
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda"
                     else ["CPUExecutionProvider"])
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(self.path, options, providers=providers)
        inputs = self.session.get_inputs()
        if STANDALONE_INPUTS.issubset({i.name for i in inputs}):
            raise ValueError(f"{self.path} is a standalone graph (audio in, detections out); "
                             "load it with standalone.StandaloneGraph")
        self.input_name = inputs[0].name
        batch = inputs[0].shape[0]
        self.max_batch = batch if isinstance(batch, int) and batch > 0 else None
        self.metadata = _parse_metadata(self.session.get_modelmeta().custom_metadata_map)

    def _run(self, images: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: images})[0].astype(np.float32, copy=False)


class TFLiteNetwork(Network):
    """A .tflite network. Inputs and outputs in channels-last layout are transposed here."""

    model_format = "tflite"

    def __init__(self, path: str, threads: Optional[int] = None):
        super().__init__(path)
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            raise RuntimeError(f"LiteRT is not installed. Run: {install_hint('tflite')}") from None
        self.interpreter = Interpreter(model_path=self.path, num_threads=threads)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.channels_last = int(self.input["shape"][-1]) == 3
        # One clip per call: the exported graph has a fixed batch of 1
        self.max_batch = int(self.input["shape"][0]) if int(self.input["shape"][0]) > 0 else 1
        self._allocated_batch = self.max_batch
        self.metadata = _tflite_metadata(self.path)

    def _resize(self, batch: int) -> None:
        if batch != self._allocated_batch:
            shape = list(self.input["shape"])
            shape[0] = batch
            self.interpreter.resize_tensor_input(self.input["index"], shape)
            self.interpreter.allocate_tensors()
            self.input = self.interpreter.get_input_details()[0]
            self.output = self.interpreter.get_output_details()[0]
            self._allocated_batch = batch

    def _run(self, images: np.ndarray) -> np.ndarray:
        self._resize(len(images))
        x = images.transpose(0, 2, 3, 1) if self.channels_last else images
        self.interpreter.set_tensor(self.input["index"], np.ascontiguousarray(x, dtype=np.float32))
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self.output["index"]).astype(np.float32, copy=False)
        # (N, Q, 4 + C) when the converter kept the queries first; the classes are the short axis
        if out.ndim == 3 and out.shape[1] > out.shape[2]:
            out = out.transpose(0, 2, 1)
        return out


def _tflite_metadata(path: str) -> Dict:
    """Metadata of a BirdBox .tflite file: a JSON file `birdbox.json` packed next to the model in the
    flatbuffer's associated files (zip), if any; else empty."""
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            return json.loads(archive.read("birdbox.json"))
    except Exception:
        return {}


def load_network(model_path: str, device: Optional[str] = None, threads: Optional[int] = None) -> Network:
    """Load a .pt2, .pt, .onnx (network) or .tflite network."""
    path = Path(model_path)
    if is_exported_program_model(path):
        return ExportedProgramNetwork(str(path), device)
    if is_torchscript_model(path):
        try:
            return TorchScriptNetwork(str(path), device)
        except RuntimeError as exc:
            if "constants.pkl" in str(exc) or "PytorchStreamReader" in str(exc) or "archive" in str(exc).lower():
                raise RuntimeError(
                    f"{path} is not a TorchScript file. BirdBox 2.3.0 and later run the DEIM-D-FINE models "
                    "(Just-Bird-N); YOLO checkpoints of BirdBox 2.2.2 and earlier need "
                    "`pip install birdbox==2.2.2`."
                ) from exc
            raise
    if is_onnx_model(path):
        return OnnxNetwork(str(path), device, threads)
    if is_tflite_model(path):
        return TFLiteNetwork(str(path), threads)
    raise ValueError(f"Unknown model format: {path.suffix} (expected .pt2, .pt, .onnx or .tflite)")


def decode_predictions(
    predictions: np.ndarray,
    conf: float,
    iou: float = 0.7,
    max_det: int = DEFAULT_MAX_DET,
    image_size: int = 256,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Boxes per clip from network output (N, 4 + C, Q): a list of (boxes xyxy in pixels, scores,
    class ids), boxes clipped to the image, sorted by descending score per class.
    """
    results = []
    for pred in predictions:
        boxes = pred[:4].T.astype(np.float32)               # (Q, 4) cx cy w h
        scores = pred[4:].astype(np.float32)                # (C, Q)
        strongest = scores.max(axis=0, keepdims=True)
        scores = np.where(scores >= strongest, scores, np.float32(0.0))
        half = boxes[:, 2:] / np.float32(2.0)
        corners = np.concatenate([boxes[:, :2] - half, boxes[:, :2] + half], axis=1)
        kept_boxes, kept_scores, kept_classes = [], [], []
        for class_id in range(scores.shape[0]):
            candidates = np.nonzero(scores[class_id] > conf)[0]
            if candidates.size == 0:
                continue
            keep = _nms(corners[candidates], scores[class_id, candidates], iou)[:max_det]
            index = candidates[keep]
            kept_boxes.append(corners[index])
            kept_scores.append(scores[class_id, index])
            kept_classes.append(np.full(index.size, class_id, dtype=np.int64))
        if kept_boxes:
            b = np.clip(np.concatenate(kept_boxes), 0.0, float(image_size))
            results.append((b, np.concatenate(kept_scores), np.concatenate(kept_classes)))
        else:
            results.append((np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)))
    return results


def _nms(corners: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression: indices kept, by descending score (ties: lower index first)."""
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = (corners[:, k].astype(np.float32) for k in range(4))
    areas = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0.0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0.0, None)
        inter = w * h
        union = areas[i] + areas[rest] - inter
        overlap = np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)
        order = rest[overlap <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)
