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
    assert "torch==2.7.1+cu126 torchvision==0.22.1+cu126" in message
    assert "download.pytorch.org/whl/cu126" in message


def test_cuda_11_driver_gets_cu118(setup):
    setup(torch_cuda="12.4", driver_cuda="11.4")
    assert "torch==2.7.1+cu118" in gpu_check.gpu_unused_message()


def test_driver_older_than_cuda_11(setup):
    setup(torch_cuda="12.4", driver_cuda="10.2")
    message = gpu_check.gpu_unused_message()
    assert "update the NVIDIA driver" in message
    assert "pip install" not in message


def test_cpu_only_build(setup):
    setup(torch_cuda=None, driver_cuda="12.2")
    message = gpu_check.gpu_unused_message()
    assert "CPU-only build" in message
    assert "torch==2.7.1+cu126" in message


def test_build_that_fits_the_driver(setup):
    setup(torch_cuda="12.9", driver_cuda="12.2")
    message = gpu_check.gpu_unused_message()
    assert "should work with the driver" in message
    assert "pip install" not in message


def test_blackwell_gets_a_cuda_12_8_build(setup):
    """RTX 50 series: the cu126 build has no kernels for it, so the cu128 build of the repro versions."""
    setup(torch_cuda="13.0", driver_cuda="12.8", capability="12.0")
    message = gpu_check.gpu_unused_message()
    assert "cu126" not in message
    assert "torch==2.7.1+cu128 torchvision==0.22.1+cu128" in message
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
    assert "torch==2.7.1+cu126" in gpu_check.gpu_unused_message()


# --- CUDA available, but the PyTorch build has no kernels for the GPU ---

ARCH_2_5_1 = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]  # 2.5.1+cu124, 2.7.1+cu118
ARCH_2_11 = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]  # 2.11.0+cu128


@pytest.fixture
def cuda_setup(monkeypatch):
    """cuda_setup(arch_list, capability, driver_cuda): fake CUDA PyTorch with one GPU, and nvidia-smi."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def apply(arch_list, capability, driver_cuda="12.8", name="NVIDIA GeForce RTX 5090"):
        torch = types.SimpleNamespace(
            __version__="2.5.1+cu124",
            version=types.SimpleNamespace(cuda="12.4"),
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_arch_list=lambda: arch_list,
                device_count=lambda: 1,
                get_device_capability=lambda index: capability,
                get_device_name=lambda index: name,
            ),
        )
        monkeypatch.setitem(sys.modules, "torch", torch)

        def run(cmd, **kwargs):
            if "--query-gpu=compute_cap" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{capability[0]}.{capability[1]}\n")
            return subprocess.CompletedProcess(cmd, 0, stdout=SMI_HEADER.format(cuda=driver_cuda))

        monkeypatch.setattr(gpu_check.subprocess, "run", run)

    return apply


@pytest.mark.parametrize("arch, version", [("sm_86", 86), ("sm_120", 120), ("sm_90a", 90), ("compute_90", 90)])
def test_arch_version(arch, version):
    assert gpu_check._arch_version(arch) == version


def test_supported_gpu_no_message(cuda_setup):
    cuda_setup(ARCH_2_5_1, (8, 6), name="NVIDIA GeForce RTX 3080 Ti")
    assert gpu_check.gpu_unsupported_message() is None


def test_same_major_generation_is_supported(cuda_setup):
    """sm_80 code runs on 8.9 (as in PyTorch's own check)."""
    cuda_setup(["sm_80"], (8, 9))
    assert gpu_check.gpu_unsupported_message() is None


def test_ptx_covers_newer_gpus(cuda_setup):
    cuda_setup(["sm_80", "compute_90"], (12, 0))
    assert gpu_check.gpu_unsupported_message() is None


def test_rtx_50_with_repro_pytorch(cuda_setup):
    cuda_setup(ARCH_2_5_1, (12, 0), driver_cuda="12.8")
    message = gpu_check.gpu_unsupported_message()
    assert "has no GPU code for NVIDIA GeForce RTX 5090 (compute capability 12.0)" in message
    assert "no kernel image is available" in message
    assert "torch==2.7.1+cu128 torchvision==0.22.1+cu128" in message
    assert "download.pytorch.org/whl/cu128" in message
    assert "its builds for CUDA 12.6 and older cannot use this GPU" in message


def test_b200_with_repro_pytorch(cuda_setup):
    cuda_setup(ARCH_2_5_1, (10, 0), name="NVIDIA B200")
    assert "download.pytorch.org/whl/cu128" in gpu_check.gpu_unsupported_message()


def test_rtx_50_with_driver_older_than_cuda_12_8(cuda_setup):
    cuda_setup(ARCH_2_5_1, (12, 0), driver_cuda="12.4")
    message = gpu_check.gpu_unsupported_message()
    assert "Update the NVIDIA driver" in message
    assert "pip install" not in message


def test_rtx_50_with_cu128_pytorch(cuda_setup):
    cuda_setup(ARCH_2_11, (12, 0))
    assert gpu_check.gpu_unsupported_message() is None


def test_gpu_too_old_for_the_build(cuda_setup):
    cuda_setup(ARCH_2_11, (6, 1), name="NVIDIA GeForce GTX 1080")
    message = gpu_check.gpu_unsupported_message()
    assert "compute capability 6.1" in message
    assert "pytorch.org/get-started" in message
    assert "cu128" not in message


def test_unsupported_check_off_when_gpus_hidden(cuda_setup, monkeypatch):
    cuda_setup(ARCH_2_5_1, (12, 0))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert gpu_check.gpu_unsupported_message() is None


def test_report_prints_once(cuda_setup, monkeypatch, capsys):
    cuda_setup(ARCH_2_5_1, (12, 0))
    monkeypatch.setattr(gpu_check, "_reported", False)
    gpu_check.report_gpu_problems()
    gpu_check.report_gpu_problems()
    err = capsys.readouterr().err
    assert err.count("BirdBox: PyTorch") == 1
