# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""The message that says why a present NVIDIA GPU is not used (nvidia-smi and PyTorch mocked)."""

import subprocess
import sys
import types

import pytest

from inference.utils import gpu_check

SMI_HEADER = (
    "| NVIDIA-SMI 535.183.01             Driver Version: 535.183.01   CUDA Version: {cuda}     |\n"
)


@pytest.fixture
def setup(monkeypatch):
    """setup(cuda_available, torch_cuda, driver_cuda, capability): fake torch and nvidia-smi."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def apply(cuda_available=False, torch_cuda="13.0", driver_cuda="12.2", capability="8.6"):
        torch = types.SimpleNamespace(
            __version__="2.15.0",
            cuda=types.SimpleNamespace(is_available=lambda: cuda_available),
            version=types.SimpleNamespace(cuda=torch_cuda),
        )
        monkeypatch.setitem(sys.modules, "torch", torch)

        def run(cmd, **kwargs):
            if driver_cuda is None:
                raise FileNotFoundError("nvidia-smi")
            if "--query-gpu=compute_cap" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{capability}\n")
            return subprocess.CompletedProcess(cmd, 0, stdout=SMI_HEADER.format(cuda=driver_cuda))

        monkeypatch.setattr(gpu_check.subprocess, "run", run)

    return apply


def test_driver_parsed(setup):
    setup(driver_cuda="12.2")
    assert gpu_check.nvidia_driver() == ("535.183.01", (12, 2), [8.6])


def test_no_message_without_nvidia_gpu(setup):
    setup(driver_cuda=None)
    assert gpu_check.gpu_unused_message() is None


def test_no_message_when_cuda_works(setup):
    setup(cuda_available=True)
    assert gpu_check.gpu_unused_message() is None


def test_no_message_when_gpus_hidden(setup, monkeypatch):
    setup()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert gpu_check.gpu_unused_message() is None


def test_driver_too_old_for_build(setup):
    setup(torch_cuda="13.0", driver_cuda="12.2")
    message = gpu_check.gpu_unused_message()
    assert "built for CUDA 13.0" in message
    assert "supports CUDA up to 12.2" in message
    assert "torch==2.5.1+cu124 torchvision==0.20.1+cu124" in message
    assert "download.pytorch.org/whl/cu124" in message


def test_cuda_11_driver_gets_cu118(setup):
    setup(torch_cuda="12.4", driver_cuda="11.4")
    assert "torch==2.5.1+cu118" in gpu_check.gpu_unused_message()


def test_driver_older_than_cuda_11(setup):
    setup(torch_cuda="12.4", driver_cuda="10.2")
    message = gpu_check.gpu_unused_message()
    assert "update the NVIDIA driver" in message
    assert "pip install" not in message


def test_cpu_only_build(setup):
    setup(torch_cuda=None, driver_cuda="12.2")
    message = gpu_check.gpu_unused_message()
    assert "CPU-only build" in message
    assert "torch==2.5.1+cu124" in message


def test_build_that_fits_the_driver(setup):
    setup(torch_cuda="12.9", driver_cuda="12.2")
    message = gpu_check.gpu_unused_message()
    assert "should work with the driver" in message
    assert "pip install" not in message


def test_blackwell_gets_a_cuda_12_8_build(setup):
    """RTX 50 series: PyTorch 2.5.1 has no kernels for it, so not the repro command."""
    setup(torch_cuda="13.0", driver_cuda="12.8", capability="12.0")
    message = gpu_check.gpu_unused_message()
    assert "2.5.1+" not in message
    assert "pip uninstall -y torch torchvision" in message
    assert "download.pytorch.org/whl/cu128" in message


def test_blackwell_with_cpu_only_build(setup):
    setup(torch_cuda=None, driver_cuda="13.0", capability="12.0")
    message = gpu_check.gpu_unused_message()
    assert "CPU-only build" in message
    assert "download.pytorch.org/whl/cu128" in message


def test_blackwell_with_driver_older_than_cuda_12_8(setup):
    setup(torch_cuda="13.0", driver_cuda="12.4", capability="12.0")
    message = gpu_check.gpu_unused_message()
    assert "Update the NVIDIA driver" in message
    assert "pip install" not in message


def test_unknown_compute_capability(setup):
    """Drivers without compute_cap: treated as not Blackwell."""
    setup(torch_cuda="13.0", driver_cuda="12.2", capability="[N/A]")
    assert "torch==2.5.1+cu124" in gpu_check.gpu_unused_message()
