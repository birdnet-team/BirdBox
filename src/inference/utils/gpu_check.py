# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Say why detection runs on the CPU when an NVIDIA GPU is present.

PyTorch from PyPI is built for one CUDA version. With an older NVIDIA driver,
or with a CPU-only PyTorch build, torch.cuda.is_available() is False and
Ultralytics runs on the CPU, with no more than a PyTorch warning. This module
reads the driver from nvidia-smi and prints what to install instead. It changes
nothing in the environment.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import Optional, Tuple

DOCS_URL = "https://birdnet-team.github.io/BirdBox/installation/#gpu-and-nvidia-driver"

# The PyTorch versions of birdbox[repro]. Their CUDA 12.4 build runs on NVIDIA
# drivers for CUDA 12.0 or newer (525 or newer), the CUDA 11.8 build on drivers
# for CUDA 11.
_REPRO_TORCH = "2.5.1"
_REPRO_TORCHVISION = "0.20.1"

_reported = False


def nvidia_driver() -> Optional[Tuple[str, Optional[Tuple[int, int]]]]:
    """Return (driver version, highest CUDA version the driver supports), or None without an NVIDIA GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=10, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    driver = re.search(r"Driver Version:\s*([\d.]+)", out)
    if not driver:
        return None
    cuda = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    return driver.group(1), (int(cuda.group(1)), int(cuda.group(2))) if cuda else None


def _cuda_hidden() -> bool:
    """True when the user hid the GPUs on purpose (CUDA_VISIBLE_DEVICES empty or -1)."""
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    return value is not None and value.strip() in ("", "-1")


def _install_command(driver_cuda: Tuple[int, int]) -> Optional[str]:
    if driver_cuda >= (12, 0):
        tag = "cu124"
    elif driver_cuda >= (11, 0):
        tag = "cu118"
    else:
        return None
    return (
        f"pip install torch=={_REPRO_TORCH}+{tag} torchvision=={_REPRO_TORCHVISION}+{tag} "
        f"--index-url https://download.pytorch.org/whl/{tag}"
    )


def gpu_unused_message() -> Optional[str]:
    """The message to show when an NVIDIA GPU is present but PyTorch cannot use it, else None."""
    if _cuda_hidden():
        return None
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():
        return None
    info = nvidia_driver()
    if info is None:
        return None
    driver, driver_cuda = info

    build = torch.version.cuda
    lines = [
        f"BirdBox: an NVIDIA GPU is present, but PyTorch {torch.__version__} cannot use it, "
        "so detection runs on the CPU."
    ]
    supports = f"supports CUDA up to {driver_cuda[0]}.{driver_cuda[1]}" if driver_cuda else "is installed"
    if build is None:
        lines.append(f"  NVIDIA driver {driver} {supports}; this PyTorch is a CPU-only build.")
    else:
        lines.append(f"  NVIDIA driver {driver} {supports}; this PyTorch is built for CUDA {build}.")

    command = _install_command(driver_cuda) if driver_cuda else None
    build_major = int(build.split(".")[0]) if build else None
    if build_major is not None and driver_cuda and build_major <= driver_cuda[0]:
        # The build should run with this driver: something else is wrong.
        lines.append(
            "  This build should work with the driver. Check that the GPU is visible "
            "(nvidia-smi) and that PyTorch is installed completely."
        )
    elif command:
        if build_major is not None:
            lines.append("  To use the GPU, update the NVIDIA driver, or install a PyTorch build for this driver:")
        else:
            lines.append("  To use the GPU, install a PyTorch build with CUDA:")
        lines.append(f"    {command}")
        lines.append(f"  (PyTorch {_REPRO_TORCH} is the version of birdbox[repro].)")
    else:
        lines.append("  To use the GPU, update the NVIDIA driver.")
    lines.append(f"  More: {DOCS_URL}")
    lines.append("  To use the CPU without this message, set CUDA_VISIBLE_DEVICES to an empty value.")
    return "\n".join(lines)


def report_unused_gpu() -> None:
    """Print gpu_unused_message() to stderr, once per process."""
    global _reported
    if _reported:
        return
    _reported = True
    message = gpu_unused_message()
    if message:
        print(message, file=sys.stderr, flush=True)
