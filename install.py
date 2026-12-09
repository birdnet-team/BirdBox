# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
BirdBox dependency bootstrap script.

Resolves platform-specific ML runtime wheels automatically, based on available
compute hardware and the chosen model format.

Without this script, setup would usually be:
    pip install -r requirements.txt

This script works for both venv and conda environments.
Activate the environment before running it.

Examples:
    python install.py                                    # .pt model, auto-detect GPU
    python install.py --model-format onnx                # .onnx, auto-detect GPU for ORT
    python install.py --model-format tflite              # .tflite, LiteRT CPU runtime
    python install.py --model-format engine              # .engine, NVIDIA only
    python install.py --model-format onnx --mode cuda    # force CUDA for ORT
    python install.py --mode cpu                         # force CPU for all runtimes
    python install.py --mode cuda --blackwell            # Blackwell GPU, nvidia-smi not on PATH
"""

import argparse
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

PYTHON_VERSION = (3, 12)

TORCH_VERSION = "2.5.1"
TORCHVISION_VERSION = "0.20.1"
PYTORCH_CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
PYTORCH_CUDA_INDEX_URL = "https://download.pytorch.org/whl/cu118"
# onnx and engine installs use cu121 wheels: tensorrt-cu12 and the CUDA 12
# onnxruntime-gpu candidate load CUDA 12 libraries, which CUDA 12 PyTorch then
# shares instead of shipping a second CUDA 11.8 copy. The CUDA 13 candidate
# brings its own libraries. cu121 needs NVIDIA driver 525 or newer.
PYTORCH_CUDA12_INDEX_URL = "https://download.pytorch.org/whl/cu121"

# NVIDIA Blackwell GPUs (compute capability 10.0 and higher: B100/B200, RTX 50
# series) have no kernels in PyTorch 2.5.1. PyTorch 2.7 added them, in the
# builds for CUDA 12.8 and newer. On these GPUs every CUDA PyTorch install
# (pt, onnx, engine) uses this build instead. It is a CUDA 12 build, so for onnx
# and engine it shares the CUDA 12 libraries as cu121 does. CUDA 12.8 needs
# driver 570 or newer.
BLACKWELL_MIN_COMPUTE_CAP = (10, 0)
TORCH_BLACKWELL_VERSION = "2.7.1"
TORCHVISION_BLACKWELL_VERSION = "0.22.1"
PYTORCH_CUDA128_INDEX_URL = "https://download.pytorch.org/whl/cu128"
BLACKWELL_MIN_DRIVER_CUDA = (12, 8)
BLACKWELL_MIN_DRIVER = "570"

# These two version constants drive the GPU candidate negotiation logic below.
# If you update onnx.txt, keep ONNXRUNTIME_VERSION in sync.
ONNXRUNTIME_VERSION = "1.27.0"
ONNXRUNTIME_GPU_CUDA12_VERSION = "1.26.0"
# Tried in order on NVIDIA setups (--mode cuda, or auto with a GPU detected).
ONNXRUNTIME_GPU_CANDIDATES = [
    ("CUDA 13", f"onnxruntime-gpu[cuda,cudnn]=={ONNXRUNTIME_VERSION}"),
    ("CUDA 12", f"onnxruntime-gpu[cuda,cudnn]=={ONNXRUNTIME_GPU_CUDA12_VERSION}"),
]

PROJECT_DIR = Path(__file__).resolve().parent
REQUIREMENTS_FILE = PROJECT_DIR / "requirements.txt"
REQUIREMENTS_DIR = PROJECT_DIR / "model_format_requirements"


# -----------------------------
# Helpers
# -----------------------------

def run(cmd):
    print(f"\n>>> {' '.join(cmd)}\n")
    subprocess.check_call(cmd)


def pip_install(*args):
    run([sys.executable, "-m", "pip", "install", *args])


def pip_uninstall(*packages):
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", *packages],
        check=False,
    )


def pip_dry_run(*args):
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--dry-run", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode != 0:
        print(result.stdout)
    return result.returncode == 0


def load_format_packages(format_name):
    """
    Parse the inference requirement file for a model format.
    Returns a list of pip-installable package specs (comments and blank lines skipped).
    """
    path = REQUIREMENTS_DIR / f"{format_name}.txt"
    packages = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                packages.append(line)
    return packages


def pip_install_format(format_name):
    """Install all packages listed in the format's inference requirement file."""
    packages = load_format_packages(format_name)
    if packages:
        pip_install(*packages)


def has_nvidia_gpu():
    """Detect an NVIDIA GPU via nvidia-smi. Works on Linux/Windows with drivers."""
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False


def gpu_compute_capabilities():
    """
    Compute capability of each NVIDIA GPU, as (major, minor) tuples.
    Empty when nvidia-smi is missing, fails, or cannot report it (older
    drivers print [N/A] or do not know the compute_cap field).
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError:
        return []
    if result.returncode != 0:
        return []
    caps = []
    for line in result.stdout.splitlines():
        match = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", line)
        if match:
            caps.append((int(match.group(1)), int(match.group(2))))
    return caps


def driver_cuda_version():
    """
    Highest CUDA version the NVIDIA driver supports, as (major, minor), read from
    the "CUDA Version: 12.8" field in the header of plain nvidia-smi.
    None when nvidia-smi is missing, fails, or prints no CUDA version.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", result.stdout)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def is_macos():
    return platform.system() == "Darwin"


def should_use_cuda(mode):
    """
    Resolve whether CUDA-specific wheels should be installed.
    mode: cpu | cuda | auto
    """
    if mode == "cpu":
        return False
    if mode == "cuda":
        return True
    if is_macos():
        return False
    return has_nvidia_gpu()


def require_python_312():
    if sys.version_info[:2] != PYTHON_VERSION:
        expected = f"{PYTHON_VERSION[0]}.{PYTHON_VERSION[1]}"
        current = (
            f"{sys.version_info.major}.{sys.version_info.minor}"
            f".{sys.version_info.micro}"
        )
        raise SystemExit(
            f"Unsupported Python version: {current}. "
            f"This project requires Python {expected}.x."
        )


def require_supported_platform(mode):
    """Fail early with a clear message where the pinned wheels do not exist."""
    if not is_macos():
        return
    if platform.machine() != "arm64":
        raise SystemExit(
            "ERROR: macOS on x86_64 (Intel, or an x86_64 Python under Rosetta) "
            "is not supported.\n"
            f"       PyTorch {TORCH_VERSION} and onnxruntime {ONNXRUNTIME_VERSION} "
            "publish macOS wheels for Apple Silicon (arm64) only."
        )
    if mode == "cuda":
        raise SystemExit(
            "ERROR: --mode cuda is not available on macOS (no CUDA wheels).\n"
            "       Use --mode auto or --mode cpu."
        )


def require_valid_blackwell_option(mode, blackwell):
    """--blackwell selects a CUDA build, so it cannot go with CPU-only installs."""
    if not blackwell:
        return
    if mode == "cpu":
        raise SystemExit(
            "ERROR: --blackwell installs CUDA PyTorch and cannot be used with "
            "--mode cpu."
        )
    if is_macos():
        raise SystemExit(
            "ERROR: --blackwell is not available on macOS (no CUDA wheels)."
        )


# -----------------------------
# PyTorch installer
# -----------------------------

def cuda_torch_build(index_url, blackwell=False):
    """
    Choose the CUDA PyTorch build: (torch version, torchvision version, index URL).

    Returns the pinned versions and index_url, unless a GPU has compute
    capability 10.0 or higher (Blackwell) or blackwell is True (--blackwell).
    PyTorch 2.5.1 cannot run on Blackwell GPUs, so they get the CUDA 12.8 build
    of PyTorch 2.7.1. That build needs a driver for CUDA 12.8; with an older
    driver the install stops with an error.

    If nvidia-smi is missing or fails and blackwell is False, the pinned
    versions are installed with a warning that names --blackwell.
    """
    if blackwell:
        reason = "--blackwell given"
        cause = "The GPU is treated as a Blackwell GPU"
    else:
        caps = gpu_compute_capabilities()
        if not caps:
            # Warn only when nvidia-smi itself is missing or fails (e.g. --mode
            # cuda without nvidia-smi on the PATH). If it runs but cannot report
            # the compute capability, the driver predates Blackwell support
            # (570), so the GPU is not a Blackwell GPU.
            if has_nvidia_gpu():
                return TORCH_VERSION, TORCHVISION_VERSION, index_url
            print(
                "WARNING: Could not read the GPU's compute capability. "
                f"Installing PyTorch {TORCH_VERSION}.\n"
                "         RTX 50 series and other Blackwell GPUs (compute capability "
                "10.0 or higher)\n"
                f"         need PyTorch {TORCH_BLACKWELL_VERSION} for CUDA 12.8. "
                "For those, run install.py with --blackwell."
            )
            return TORCH_VERSION, TORCHVISION_VERSION, index_url
        cap = max(caps)
        if cap < BLACKWELL_MIN_COMPUTE_CAP:
            return TORCH_VERSION, TORCHVISION_VERSION, index_url
        reason = f"Blackwell GPU detected (compute capability {cap[0]}.{cap[1]})"
        cause = f"PyTorch {TORCH_VERSION} cannot run on it"

    driver_cuda = driver_cuda_version()
    if driver_cuda is not None and driver_cuda < BLACKWELL_MIN_DRIVER_CUDA:
        raise SystemExit(
            f"ERROR: {reason}: this needs PyTorch {TORCH_BLACKWELL_VERSION} for "
            "CUDA 12.8,\n"
            f"       and your NVIDIA driver supports CUDA {driver_cuda[0]}.{driver_cuda[1]} "
            "only.\n"
            f"       Update the NVIDIA driver to version {BLACKWELL_MIN_DRIVER} or "
            "newer, then run install.py again.\n"
            "       Or pass --mode cpu to install CPU packages."
        )

    print(
        f"NOTE: {reason}.\n"
        f"      {cause}, so this machine gets "
        f"PyTorch {TORCH_BLACKWELL_VERSION} (CUDA 12.8) instead of {TORCH_VERSION}.\n"
        f"      The models and the metrics in the docs were made with PyTorch "
        f"{TORCH_VERSION},\n"
        "      so results can differ slightly."
    )
    if driver_cuda is None:
        print(
            "WARNING: Could not read the CUDA version of the NVIDIA driver.\n"
            f"         PyTorch {TORCH_BLACKWELL_VERSION} for CUDA 12.8 needs "
            f"driver {BLACKWELL_MIN_DRIVER} or newer."
        )
    return TORCH_BLACKWELL_VERSION, TORCHVISION_BLACKWELL_VERSION, PYTORCH_CUDA128_INDEX_URL


def install_cuda_torch(message, index_url, blackwell=False):
    """Install CUDA PyTorch. message gets the CUDA label (e.g. cu121) as {label}."""
    torch_version, torchvision_version, index_url = cuda_torch_build(index_url, blackwell)
    cuda_label = index_url.rstrip("/").split("/")[-1]
    print(message.format(label=cuda_label))
    pip_install(
        f"torch=={torch_version}",
        f"torchvision=={torchvision_version}",
        "--index-url", index_url,
    )


def install_torch(mode, prefer_gpu=True, cuda_index_url=None, blackwell=False):
    """
    Install PyTorch and torchvision for the selected compute mode.

    prefer_gpu controls whether NVIDIA systems get CUDA wheels.
    Set prefer_gpu=False for formats that never run on the GPU (tflite),
    so PyTorch only runs the CPU-side pre/post-processing.

    cuda_index_url overrides PYTORCH_CUDA_INDEX_URL for callers that need
    a specific CUDA toolkit version (cu121 for the onnx and engine installs).
    Blackwell GPUs get the cu128 build in either case (see cuda_torch_build),
    and so does every CUDA install with blackwell=True (--blackwell).
    """
    index_url = cuda_index_url or PYTORCH_CUDA_INDEX_URL

    if mode == "cpu":
        print("Forcing CPU PyTorch install.")
        pip_install(
            f"torch=={TORCH_VERSION}",
            f"torchvision=={TORCHVISION_VERSION}",
            "--index-url", PYTORCH_CPU_INDEX_URL,
        )
        return

    if mode == "cuda":
        install_cuda_torch("Forcing CUDA PyTorch install ({label}).", index_url, blackwell)
        return

    # AUTO mode
    if is_macos():
        print("Detected macOS -> installing CPU PyTorch.")
        pip_install(
            f"torch=={TORCH_VERSION}",
            f"torchvision=={TORCHVISION_VERSION}",
        )
        return

    if prefer_gpu and has_nvidia_gpu():
        install_cuda_torch(
            "Detected NVIDIA GPU -> installing CUDA PyTorch ({label}).",
            index_url,
            blackwell,
        )
        return

    if blackwell:
        # Auto mode installs CPU PyTorch here, so --blackwell changes nothing.
        if prefer_gpu:
            print(
                "NOTE: --blackwell has no effect: no NVIDIA GPU detected.\n"
                "      To install CUDA PyTorch anyway, pass --mode cuda --blackwell."
            )
        else:
            print(
                "NOTE: --blackwell has no effect: this model format runs on the "
                "CPU only."
            )

    if not prefer_gpu and has_nvidia_gpu():
        print(
            "NVIDIA GPU detected, but this model format runs on the CPU only.\n"
            "Installing CPU PyTorch to avoid unused CUDA libraries."
        )

    print("Installing CPU PyTorch.")
    pip_install(
        f"torch=={TORCH_VERSION}",
        f"torchvision=={TORCHVISION_VERSION}",
        "--index-url", PYTORCH_CPU_INDEX_URL,
    )


# -----------------------------
# ONNX Runtime installer
# -----------------------------

# Run in a fresh interpreter: once onnxruntime is imported, this process would
# keep the first wheel's module, so a later candidate could not be checked.
# Needs the onnx package, which requirements.txt installs before this runs.
_ORT_GPU_PROBE = """
import onnxruntime as ort
from onnx import TensorProto, helper

if hasattr(ort, "preload_dlls"):
    ort.preload_dlls()
if "CUDAExecutionProvider" not in ort.get_available_providers():
    raise SystemExit("CUDAExecutionProvider not in available providers")

X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1])
Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1])
node = helper.make_node("Identity", ["X"], ["Y"])
graph = helper.make_graph([node], "cuda_probe", [X], [Y])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
sess = ort.InferenceSession(
    model.SerializeToString(),
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
if "CUDAExecutionProvider" not in sess.get_providers():
    raise SystemExit("session fell back to CPUExecutionProvider")
"""


def verify_onnxruntime_gpu():
    """
    Return True only when CUDAExecutionProvider actually works end-to-end.

    get_available_providers() lists CUDA even when the underlying library
    fails to load. A real InferenceSession test is the only reliable check:
    ORT silently falls back to CPUExecutionProvider on failure, so we inspect
    the active providers on the session instead of the global list.
    """
    # ORT prints its EP error banner to stdout; the probe's own reason (or a
    # traceback) goes to stderr, so the last stderr line is the useful one.
    result = subprocess.run(
        [sys.executable, "-c", _ORT_GPU_PROBE],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        print(f"ONNX Runtime GPU verification failed: {lines[-1] if lines else 'unknown error'}")
        return False
    return True


def installed_distributions():
    """Names of the distributions installed in this environment (normalized)."""
    result = subprocess.run(
        [sys.executable, "-m", "pip", "list", "--format=json"],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return {pkg["name"].lower().replace("_", "-") for pkg in json.loads(result.stdout)}


def install_onnxruntime_cpu():
    packages = load_format_packages("onnx")
    print(f"Installing ONNX Runtime CPU ({', '.join(packages)}).")
    pip_uninstall("onnxruntime-gpu")
    pip_install(*packages)


def try_install_onnxruntime_gpu():
    """
    Try each GPU wheel candidate until CUDAExecutionProvider is available.

    A failed candidate is removed together with the CUDA libraries its extras
    pulled in. Libraries that were already present (e.g. shared with CUDA
    PyTorch) are kept.
    """
    for label, package in ONNXRUNTIME_GPU_CANDIDATES:
        if not pip_dry_run(package):
            print(f"Skipping ONNX Runtime GPU ({label}): pip extras not available.")
            continue

        before = installed_distributions()
        try:
            print(
                f"Installing ONNX Runtime GPU with bundled {label} libraries "
                f"({package})."
            )
            pip_install(package)
            if verify_onnxruntime_gpu():
                return True

            print(
                f"WARNING: ONNX Runtime GPU ({label}) installed but "
                "CUDAExecutionProvider is unavailable."
            )
        except subprocess.CalledProcessError:
            print(f"WARNING: ONNX Runtime GPU ({label}) install failed.")

        added = installed_distributions() - before
        pip_uninstall(*sorted(added | {"onnxruntime-gpu", "onnxruntime"}))

    return False


def install_onnxruntime(mode):
    """
    Install the ONNX Runtime wheel matching the selected compute mode.
    NVIDIA setups attempt GPU wheels first, then fall back to CPU.
    """
    if not should_use_cuda(mode):
        install_onnxruntime_cpu()
        return

    if try_install_onnxruntime_gpu():
        return

    print(
        "WARNING: ONNX Runtime GPU is not usable on this system.\n"
        "         Falling back to CPU onnxruntime.\n"
        "         .onnx models will run on CPU only."
    )
    install_onnxruntime_cpu()


# -----------------------------
# Base project requirements
# -----------------------------

def install_requirements():
    print("Installing project dependencies from requirements.txt.")
    pip_install("-r", str(REQUIREMENTS_FILE))


# -----------------------------
# Per-format install routines
# -----------------------------

def install_for_pt(mode, blackwell=False):
    """
    Native PyTorch .pt inference.
    GPU compute is handled directly by PyTorch/CUDA.
    """
    print("Setting up runtime for .pt model format.")
    install_torch(mode, prefer_gpu=True, blackwell=blackwell)


def install_for_onnx(mode, blackwell=False):
    """
    ONNX Runtime .onnx inference (network-only Ultralytics export).
    Ultralytics only requests CUDAExecutionProvider when torch.cuda.is_available(),
    so onnxruntime-gpu needs CUDA PyTorch next to it. cu121 wheels share the
    CUDA 12 libraries with the CUDA 12 onnxruntime-gpu candidate (cu128 on
    Blackwell GPUs, also CUDA 12). onnxruntime itself is installed
    after requirements.txt (see main), because its GPU check needs onnx.
    """
    print("Setting up runtime for .onnx model format.")
    install_torch(
        mode,
        prefer_gpu=True,
        cuda_index_url=PYTORCH_CUDA12_INDEX_URL,
        blackwell=blackwell,
    )


def install_for_tflite(mode, blackwell=False):
    """
    LiteRT .tflite inference.
    TFLite models run on CPU; CUDA is not involved.
    """
    print("Setting up runtime for .tflite model format.")
    install_torch(mode, prefer_gpu=False, blackwell=blackwell)
    pip_install_format("tflite")


def install_for_engine(mode, blackwell=False):
    """
    TensorRT .engine inference. Requires an NVIDIA GPU.
    .engine files are compiled for a specific GPU and cannot run without one.
    PyTorch is installed from the cu121 index (cu128 on Blackwell GPUs) to
    align with tensorrt-cu12, which requires a CUDA 12.x driver.
    """
    if not should_use_cuda(mode):
        raise SystemExit(
            "ERROR: --model-format engine requires an NVIDIA GPU and CUDA.\n"
            "       TensorRT .engine files are compiled for a specific GPU.\n"
            "       Run on an NVIDIA machine, or pass --mode cuda to override."
        )
    print("Setting up runtime for TensorRT .engine model format.")
    install_torch(
        mode,
        prefer_gpu=True,
        cuda_index_url=PYTORCH_CUDA12_INDEX_URL,
        blackwell=blackwell,
    )
    pip_install_format("engine")


FORMAT_INSTALLERS = {
    "pt":     install_for_pt,
    "onnx":   install_for_onnx,
    "tflite": install_for_tflite,
    "engine": install_for_engine,
}

# Formats that also get ONNX Runtime, installed after requirements.txt.
FORMATS_WITH_ONNXRUNTIME = {"onnx", "engine"}


# -----------------------------
# Environment info
# -----------------------------

def print_env_info(model_format, mode):
    nvidia = has_nvidia_gpu()
    print("\n==============================")
    print("BirdBox installation starting")
    print("==============================")
    print(f"OS:           {platform.system()} {platform.release()}")
    print(f"Python:       {sys.version.split()[0]}")
    print(f"Model format: {model_format}")
    print(f"Mode:         {mode}")
    print(f"NVIDIA GPU:   {'yes' if nvidia else 'no'}")
    print("==============================\n")


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser(
        description="BirdBox environment installer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
model formats and inference runtimes installed:
  pt      PyTorch (.pt)      GPU-aware PyTorch (CUDA when available)
  onnx    ONNX Runtime (.onnx)   GPU-aware PyTorch (CUDA 12) + GPU-aware onnxruntime
  tflite  LiteRT (.tflite)   CPU PyTorch + ai-edge-litert
  engine  TensorRT (.engine) CUDA 12 PyTorch + tensorrt-cu12 + onnxruntime-gpu  [NVIDIA only]
        """,
    )

    parser.add_argument(
        "--mode",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help=(
            "Compute mode: auto-detect GPU (default), force CPU, or force CUDA. "
            "Affects which PyTorch and ONNX Runtime wheels are installed."
        ),
    )
    parser.add_argument(
        "--model-format",
        choices=list(FORMAT_INSTALLERS.keys()),
        default="pt",
        metavar="FORMAT",
        help=(
            "Model format to install the inference runtime for. "
            f"Choices: {', '.join(FORMAT_INSTALLERS.keys())}. "
            "Default: pt."
        ),
    )

    parser.add_argument(
        "--blackwell",
        action="store_true",
        help=(
            f"Install PyTorch {TORCH_BLACKWELL_VERSION} for CUDA 12.8 instead of "
            f"{TORCH_VERSION}, without reading the GPU's compute capability. "
            "For Blackwell GPUs (RTX 50 series, B100, B200) when nvidia-smi "
            "is missing or fails. Needs NVIDIA driver 570 or newer. "
            "Not with --mode cpu."
        ),
    )

    args = parser.parse_args()

    print_env_info(args.model_format, args.mode)
    require_python_312()
    require_supported_platform(args.mode)
    require_valid_blackwell_option(args.mode, args.blackwell)

    pip_install("--upgrade", "pip")

    # Order matters: PyTorch first, so requirements.txt (ultralytics) does not
    # pull a default torch wheel from PyPI. ONNX Runtime last, because its GPU
    # check needs onnx from requirements.txt.
    FORMAT_INSTALLERS[args.model_format](args.mode, blackwell=args.blackwell)

    install_requirements()

    if args.model_format in FORMATS_WITH_ONNXRUNTIME:
        install_onnxruntime(args.mode)

    print("\n===================================")
    print(f"BirdBox installation complete  (format: {args.model_format})")
    print("===================================\n")


if __name__ == "__main__":
    main()
