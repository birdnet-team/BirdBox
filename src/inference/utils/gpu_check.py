# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Say why a present NVIDIA GPU is not used, or cannot be used, and what to install.

1. PyTorch from PyPI is built for one CUDA version. With an older NVIDIA driver,
   or with a CPU-only PyTorch build, torch.cuda.is_available() is False and
   Ultralytics runs on the CPU, with no more than a PyTorch warning.
2. A PyTorch build has kernels for some GPU generations only. The builds for
   CUDA 12.6 and older (birdbox[repro] on Linux gets the CUDA 12.6 build) have
   none for Blackwell GPUs (RTX 50 series): CUDA is available, but the first
   GPU operation fails with "no kernel image is available for execution on
   the device".

This module reads the driver from nvidia-smi and the GPUs from PyTorch, and
prints what to install instead. It changes nothing in the environment.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import List, Optional, Tuple

DOCS_URL = "https://birdnet-team.github.io/BirdBox/installation/#gpu-and-nvidia-driver"

# The PyTorch versions of birdbox[repro] and install.py. Their CUDA 12.6 build
# runs on NVIDIA drivers for CUDA 12.0 or newer (525 or newer), the CUDA 11.8
# build on drivers for CUDA 11, the CUDA 12.8 build (for Blackwell GPUs) on
# drivers for CUDA 12.8 or newer (570 or newer).
_REPRO_TORCH = "2.7.1"
_REPRO_TORCHVISION = "0.22.1"

# Blackwell GPUs (RTX 50 series, compute capability 10.0 and 12.0) need
# PyTorch 2.7 or newer built for CUDA 12.8 or newer; the builds for older CUDA
# versions have no kernels for them.
_BLACKWELL_CAPABILITY = 10.0
_BLACKWELL_MIN_CUDA = (12, 8)

_reported = False


def _nvidia_smi(*args: str) -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", *args], capture_output=True, text=True, timeout=10, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def nvidia_driver() -> Optional[Tuple[str, Optional[Tuple[int, int]], List[float]]]:
    """Return (driver version, highest CUDA version the driver supports, compute
    capabilities of the GPUs), or None without an NVIDIA GPU."""
    out = _nvidia_smi()
    driver = re.search(r"Driver Version:\s*([\d.]+)", out)
    if not driver:
        return None
    cuda = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    capabilities = []
    for line in _nvidia_smi("--query-gpu=compute_cap", "--format=csv,noheader").splitlines():
        try:
            capabilities.append(float(line.strip()))
        except ValueError:
            pass  # older drivers do not know compute_cap
    driver_cuda = (int(cuda.group(1)), int(cuda.group(2))) if cuda else None
    return driver.group(1), driver_cuda, capabilities


def _cuda_hidden() -> bool:
    """True when the user hid the GPUs on purpose (CUDA_VISIBLE_DEVICES empty or -1)."""
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    return value is not None and value.strip() in ("", "-1")


def _install_command(driver_cuda: Tuple[int, int], blackwell: bool) -> Optional[str]:
    if blackwell:
        if driver_cuda < _BLACKWELL_MIN_CUDA:
            return None
        # The CUDA 12.8 build of the birdbox[repro] versions, as install.py
        # installs it. The exact pin replaces any installed build.
        tag = "cu128"
    elif driver_cuda >= (12, 0):
        tag = "cu126"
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
    driver, driver_cuda, capabilities = info
    blackwell = any(c >= _BLACKWELL_CAPABILITY for c in capabilities)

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

    command = _install_command(driver_cuda, blackwell) if driver_cuda else None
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
        if blackwell:
            lines.append(
                "  (This GPU needs a PyTorch build for CUDA 12.8 or newer. "
                f"PyTorch {_REPRO_TORCH} is the version of birdbox[repro].)"
            )
        else:
            lines.append(f"  (PyTorch {_REPRO_TORCH} is the version of birdbox[repro].)")
    elif blackwell:
        lines.append(
            "  This GPU needs PyTorch 2.7 or newer for CUDA 12.8 or newer, and with it "
            "an NVIDIA driver for CUDA 12.8 or newer (570 or newer). Update the NVIDIA driver."
        )
    else:
        lines.append("  To use the GPU, update the NVIDIA driver.")
    lines.append(f"  More: {DOCS_URL}")
    lines.append("  To use the CPU without this message, set CUDA_VISIBLE_DEVICES to an empty value.")
    return "\n".join(lines)


def _arch_version(arch: str) -> Optional[int]:
    """'sm_86' -> 86, 'sm_120' -> 120, 'sm_90a' -> 90, 'compute_90' -> 90."""
    digits = re.findall(r"\d+", arch.split("_", 1)[-1])
    return int(digits[0]) if digits else None


def _build_supports(arch_list: List[str], capability: Tuple[int, int]) -> bool:
    """Whether a PyTorch build with these architectures has kernels for a GPU.

    As PyTorch's own check (torch.cuda._check_cubins): GPU code runs on GPUs of
    the same major generation, so sm_80 covers 8.6. PTX (compute_XY) is compiled
    for newer GPUs on the fly, so it covers every GPU at least that new.
    """
    if not arch_list:
        return True  # unknown: say nothing
    major, minor = capability
    for arch in arch_list:
        version = _arch_version(arch)
        if version is None:
            continue
        if arch.startswith("sm_") and version // 10 == major:
            return True
        if arch.startswith("compute_") and version <= major * 10 + minor:
            return True
    return False


def gpu_unsupported_message() -> Optional[str]:
    """The message to show when PyTorch sees an NVIDIA GPU but has no kernels for it, else None."""
    if _cuda_hidden():
        return None
    try:
        import torch
    except ImportError:
        return None
    if torch.version.cuda is None or not torch.cuda.is_available():
        return None  # no CUDA build, or CUDA unavailable: gpu_unused_message()
    arch_list = list(torch.cuda.get_arch_list())
    unsupported = []
    for index in range(torch.cuda.device_count()):
        capability = tuple(torch.cuda.get_device_capability(index))
        if not _build_supports(arch_list, capability):
            unsupported.append((torch.cuda.get_device_name(index), capability))
    if not unsupported:
        return None

    name, (major, minor) = unsupported[0]
    newest = max((v for v in map(_arch_version, arch_list) if v is not None), default=0)
    lines = [
        f"BirdBox: PyTorch {torch.__version__} has no GPU code for {name} "
        f"(compute capability {major}.{minor}); it supports {' '.join(arch_list)}.",
        '  Detection on this GPU will fail with "no kernel image is available for execution on the device".',
    ]
    blackwell = 10 <= major <= 12 and major * 10 + minor > newest
    if not blackwell:
        lines.append(
            "  To use this GPU, install a PyTorch build that supports it: "
            "https://pytorch.org/get-started/locally/"
        )
    else:
        # A Blackwell GPU and a build without it: PyTorch 2.7+ for CUDA 12.8+.
        info = nvidia_driver()
        driver_cuda = info[1] if info else None
        command = _install_command(driver_cuda or _BLACKWELL_MIN_CUDA, blackwell=True)
        if command is None:
            lines.append(
                f"  NVIDIA driver {info[0]} supports CUDA up to {driver_cuda[0]}.{driver_cuda[1]}. "
                "This GPU needs PyTorch 2.7 or newer for CUDA 12.8 or newer, and with it "
                "an NVIDIA driver for CUDA 12.8 or newer (570 or newer). Update the NVIDIA driver."
            )
        else:
            lines.append("  To use this GPU, install a PyTorch build that supports it:")
            lines.append(f"    {command}")
            lines.append(
                f"  (PyTorch {_REPRO_TORCH} is the version of birdbox[repro]; "
                "its builds for CUDA 12.6 and older cannot use this GPU.)"
            )
    lines.append(f"  More: {DOCS_URL}")
    lines.append("  To use the CPU instead, set CUDA_VISIBLE_DEVICES to an empty value.")
    return "\n".join(lines)


def report_gpu_problems() -> None:
    """Print gpu_unused_message() or gpu_unsupported_message() to stderr, once per process."""
    global _reported
    if _reported:
        return
    _reported = True
    message = gpu_unused_message() or gpu_unsupported_message()
    if message:
        print(message, file=sys.stderr, flush=True)
