# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Helpers for loading YOLO models across .pt, .onnx, .tflite, and .engine formats.

Ultralytics requests onnxruntime-gpu whenever PyTorch CUDA is available, even if
only CPU onnxruntime is installed. That triggers AutoUpdate and can replace a
working CPU package with a broken GPU wheel (missing libcudart.so.13).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ultralytics import YOLO

# Installed with pip, the runtimes come with the extras of the package `birdbox`;
# in the repository, install.py installs them.
_IN_BIRDBOX_PACKAGE = (__package__ or "").split(".")[0] == "birdbox"


def _install_hint(model_format: str) -> str:
    if _IN_BIRDBOX_PACKAGE:
        return f'pip install "birdbox[{model_format}]"'
    return f"python install.py --model-format {model_format}"


def is_onnx_model(model_path: str) -> bool:
    return Path(model_path).suffix.lower() == ".onnx"


def onnx_static_batch(model_path: str) -> Optional[int]:
    """
    Fixed batch size of an ONNX model's input, or None for a dynamic batch.

    Ultralytics exports ONNX with a fixed batch of 1 unless dynamic=True. Feeding such
    a model a larger batch fails for every file, so callers must not batch beyond it.
    If the file cannot be read, 1 is returned (safe for every model).
    """
    try:
        import onnx

        dim = onnx.load(model_path, load_external_data=False).graph.input[0].type.tensor_type.shape.dim[0]
    except Exception:
        return 1
    return dim.dim_value if dim.HasField("dim_value") and dim.dim_value > 0 else None


def is_tflite_model(model_path: str) -> bool:
    return Path(model_path).suffix.lower() == ".tflite"


def is_engine_model(model_path: str) -> bool:
    return Path(model_path).suffix.lower() == ".engine"


def tensorrt_import_ok() -> bool:
    try:
        import tensorrt  # noqa: F401
        return True
    except ImportError:
        return False


def disable_yolo_autoinstall() -> None:
    os.environ["YOLO_AUTOINSTALL"] = "false"


def litert_import_ok() -> bool:
    try:
        import ai_edge_litert  # noqa: F401
        return True
    except ImportError:
        return False


def onnxruntime_import_ok() -> bool:
    try:
        import onnxruntime as ort

        ort.get_available_providers()
        return True
    except Exception:
        return False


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


def onnxruntime_cuda_available() -> bool:
    """
    Return True only when CUDAExecutionProvider actually works end-to-end.

    get_available_providers() lists CUDA even when the underlying library
    (libcublasLt.so.12, libcudart.so.13, …) fails to load, which causes
    Ultralytics to set up IO binding for CUDA and then crash on a CPU session.
    Creating a real InferenceSession with CUDAExecutionProvider exposes the
    true state: ORT silently falls back to CPU when the provider cannot load,
    so we verify the active providers on the session rather than the global list.
    """
    try:
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper

        _preload_ort_dlls()

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return False

        # Build a minimal single-node ONNX model to test the CUDA provider.
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1])
        node = helper.make_node("Identity", ["X"], ["Y"])
        graph = helper.make_graph([node], "cuda_probe", [X], [Y])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
        model_bytes = model.SerializeToString()

        sess = ort.InferenceSession(
            model_bytes,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        return "CUDAExecutionProvider" in sess.get_providers()
    except Exception:
        return False


def prepare_yolo_for_model(model_path: str) -> Optional[str]:
    """
    Prepare the environment for a YOLO model and return an optional device override.

    Returns:
        None to use Ultralytics defaults (.pt / .engine, or a format with a working runtime).
        "cpu" to force CPU inference when GPU ORT is unavailable for .onnx models.
    """
    if is_engine_model(model_path):
        if not tensorrt_import_ok():
            raise RuntimeError(
                "TensorRT is not installed in the current environment.\n"
                f"Run: {_install_hint('engine')}\n"
                "Note: .engine inference requires an NVIDIA GPU and will not run on "
                "CPU-only or macOS systems."
            )
        return None

    if is_tflite_model(model_path):
        # Prevent Ultralytics from auto-installing TensorFlow.
        # TFLite inference requires ai-edge-litert (ultralytics>=8.4.84).
        disable_yolo_autoinstall()
        if not litert_import_ok():
            raise RuntimeError(
                f"LiteRT is not installed. Run: {_install_hint('tflite')}\n"
                "This installs ai-edge-litert and ultralytics>=8.4.84, which are both "
                "required for .tflite inference."
            )
        return None

    if not is_onnx_model(model_path):
        return None

    disable_yolo_autoinstall()

    if not onnxruntime_import_ok():
        raise RuntimeError(
            "ONNX Runtime is not installed or cannot be loaded.\n"
            f"Run: {_install_hint('onnx')}"
        )

    _preload_ort_dlls()

    if onnxruntime_cuda_available():
        return None

    print(
        "ONNX model: GPU ONNX Runtime unavailable. Using CPU for .onnx inference "
        "(.pt models still use GPU via PyTorch)."
    )
    return "cpu"


def load_yolo(model_path: str) -> YOLO:
    """Load a YOLO model. ONNX and TFLite exports get task=detect to avoid Ultralytics warnings.

    Ultralytics (and with it PyTorch) is imported here, not with the module, so the
    evaluation tools and the unit tests can import detect_birds without it.
    """
    from ultralytics import YOLO

    kwargs = {"task": "detect"} if (is_onnx_model(model_path) or is_tflite_model(model_path)) else {}
    return YOLO(model_path, **kwargs)


def yolo_predict_kwargs(device: Optional[str], **kwargs):
    """Build keyword arguments for YOLO predict, including an optional device override."""
    if device:
        kwargs["device"] = device
    return kwargs
