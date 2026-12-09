# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Tests for the PyTorch build that install.py picks. nvidia-smi and pip are mocked:
nothing is installed and no GPU is used.
"""

import importlib.util
import subprocess
from pathlib import Path

import pytest

INSTALL_PY = Path(__file__).resolve().parents[2] / "install.py"

CU118 = "https://download.pytorch.org/whl/cu118"
CU121 = "https://download.pytorch.org/whl/cu121"
CU128 = "https://download.pytorch.org/whl/cu128"
CPU = "https://download.pytorch.org/whl/cpu"

TORCH_251 = ["torch==2.5.1", "torchvision==0.20.1"]
TORCH_271 = ["torch==2.7.1", "torchvision==0.22.1"]


def smi_header(driver, cuda):
    return (
        "+-----------------------------------------------------------------------------+\n"
        f"| NVIDIA-SMI {driver}    Driver Version: {driver}    CUDA Version: {cuda}     |\n"
        "|-------------------------------+----------------------+----------------------+\n"
    )


class FakeNvidiaSmi:
    """
    Stands in for subprocess.run. Answers nvidia-smi calls only.

    compute_cap: stdout of the compute_cap query, or None for an older driver
    that does not know the field (non-zero exit).
    header: stdout of plain nvidia-smi.
    present: False when nvidia-smi is not installed.
    """

    def __init__(self, compute_cap=None, header="", present=True):
        self.compute_cap = compute_cap
        self.header = header
        self.present = present

    def __call__(self, cmd, **kwargs):
        assert cmd[0] == "nvidia-smi", f"unexpected subprocess.run: {cmd}"
        if not self.present:
            raise FileNotFoundError("nvidia-smi")
        if "--query-gpu=compute_cap" in cmd:
            if self.compute_cap is None:
                return subprocess.CompletedProcess(
                    cmd, 2, stdout="", stderr='Field "compute_cap" is not a valid field to query.'
                )
            return subprocess.CompletedProcess(cmd, 0, stdout=self.compute_cap, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout=self.header, stderr="")


@pytest.fixture
def install(monkeypatch):
    """install.py as a module, on Linux, with pip calls recorded instead of run."""
    spec = importlib.util.spec_from_file_location("birdbox_install", INSTALL_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.pip_calls = []

    def fake_check_call(cmd):
        assert cmd[1:4] == ["-m", "pip", "install"], f"unexpected check_call: {cmd}"
        module.pip_calls.append(cmd[4:])

    monkeypatch.setattr(module.subprocess, "check_call", fake_check_call)
    monkeypatch.setattr(module, "is_macos", lambda: False)
    return module


def use_smi(monkeypatch, install, **kwargs):
    monkeypatch.setattr(install.subprocess, "run", FakeNvidiaSmi(**kwargs))


def torch_call(install):
    """The single pip call that installed torch."""
    calls = [c for c in install.pip_calls if any(a.startswith("torch==") for a in c)]
    assert len(calls) == 1, install.pip_calls
    return calls[0]


AMPERE = dict(compute_cap="8.6\n", header=smi_header("535.183.01", "12.2"))
BLACKWELL = dict(compute_cap="12.0\n", header=smi_header("570.86.15", "12.8"))
BLACKWELL_OLD_DRIVER = dict(compute_cap="12.0\n", header=smi_header("550.54.15", "12.4"))


# -----------------------------
# Non-Blackwell NVIDIA GPU: unchanged
# -----------------------------

@pytest.mark.parametrize("fmt, mode, index, message", [
    ("pt", "auto", CU118, "Detected NVIDIA GPU -> installing CUDA PyTorch (cu118)."),
    ("pt", "cuda", CU118, "Forcing CUDA PyTorch install (cu118)."),
    ("onnx", "auto", CU121, "Detected NVIDIA GPU -> installing CUDA PyTorch (cu121)."),
    ("onnx", "cuda", CU121, "Forcing CUDA PyTorch install (cu121)."),
    ("engine", "auto", CU121, "Detected NVIDIA GPU -> installing CUDA PyTorch (cu121)."),
])
def test_non_blackwell_gpu_unchanged(install, monkeypatch, capsys, fmt, mode, index, message):
    use_smi(monkeypatch, install, **AMPERE)
    install.FORMAT_INSTALLERS[fmt](mode)

    assert torch_call(install) == [*TORCH_251, "--index-url", index]
    out = capsys.readouterr().out
    assert message in out
    assert "Blackwell" not in out
    assert "2.7.1" not in out


def test_non_blackwell_multi_gpu_unchanged(install, monkeypatch):
    use_smi(monkeypatch, install, compute_cap="8.6\n8.9\n9.0\n", header=AMPERE["header"])
    install.install_for_pt("auto")
    assert torch_call(install) == [*TORCH_251, "--index-url", CU118]


# -----------------------------
# Blackwell GPU, driver for CUDA 12.8: cu128 build
# -----------------------------

@pytest.mark.parametrize("fmt, mode, message", [
    ("pt", "auto", "Detected NVIDIA GPU -> installing CUDA PyTorch (cu128)."),
    ("pt", "cuda", "Forcing CUDA PyTorch install (cu128)."),
    ("onnx", "auto", "Detected NVIDIA GPU -> installing CUDA PyTorch (cu128)."),
    ("onnx", "cuda", "Forcing CUDA PyTorch install (cu128)."),
    ("engine", "auto", "Detected NVIDIA GPU -> installing CUDA PyTorch (cu128)."),
    ("engine", "cuda", "Forcing CUDA PyTorch install (cu128)."),
])
def test_blackwell_gets_cu128(install, monkeypatch, capsys, fmt, mode, message):
    use_smi(monkeypatch, install, **BLACKWELL)
    install.FORMAT_INSTALLERS[fmt](mode)

    assert torch_call(install) == [*TORCH_271, "--index-url", CU128]
    out = capsys.readouterr().out
    assert message in out
    assert "Blackwell GPU detected (compute capability 12.0)" in out
    assert "this machine gets PyTorch 2.7.1 (CUDA 12.8) instead" in out
    assert "made with PyTorch 2.5.1" in out


def test_engine_on_blackwell_still_installs_tensorrt(install, monkeypatch):
    use_smi(monkeypatch, install, **BLACKWELL)
    install.install_for_engine("auto")
    assert install.pip_calls[-1] == install.load_format_packages("engine")


@pytest.mark.parametrize("caps", ["10.0\n", "8.6\n12.0\n", "12.0\n8.6\n", " 12.0 \n"])
def test_blackwell_detected_among_gpus(install, monkeypatch, caps):
    use_smi(monkeypatch, install, compute_cap=caps, header=BLACKWELL["header"])
    install.install_for_pt("auto")
    assert torch_call(install) == [*TORCH_271, "--index-url", CU128]


def test_blackwell_newer_driver(install, monkeypatch):
    use_smi(monkeypatch, install, compute_cap="12.0\n", header=smi_header("580.65.06", "13.0"))
    install.install_for_pt("auto")
    assert torch_call(install) == [*TORCH_271, "--index-url", CU128]


def test_blackwell_driver_cuda_version_unreadable(install, monkeypatch, capsys):
    use_smi(monkeypatch, install, compute_cap="12.0\n", header="no version here\n")
    install.install_for_pt("auto")
    assert torch_call(install) == [*TORCH_271, "--index-url", CU128]
    assert "Could not read the CUDA version" in capsys.readouterr().out


# -----------------------------
# Blackwell GPU, older driver: stop
# -----------------------------

@pytest.mark.parametrize("fmt, mode", [
    ("pt", "auto"), ("pt", "cuda"), ("onnx", "auto"), ("engine", "auto"),
])
def test_blackwell_old_driver_stops(install, monkeypatch, fmt, mode):
    use_smi(monkeypatch, install, **BLACKWELL_OLD_DRIVER)
    with pytest.raises(SystemExit) as exc:
        install.FORMAT_INSTALLERS[fmt](mode)

    message = str(exc.value)
    assert message.startswith("ERROR:")
    assert "compute capability 12.0" in message
    assert "supports CUDA 12.4 only" in message
    assert "570 or newer" in message
    assert not any(a.startswith("torch==") for c in install.pip_calls for a in c)


# -----------------------------
# No GPU
# -----------------------------

def test_no_gpu_installs_cpu_torch(install, monkeypatch, capsys):
    use_smi(monkeypatch, install, present=False)
    install.install_for_pt("auto")
    assert torch_call(install) == [*TORCH_251, "--index-url", CPU]
    assert "Installing CPU PyTorch." in capsys.readouterr().out


def test_no_nvidia_smi_mode_cuda_unchanged(install, monkeypatch, capsys):
    use_smi(monkeypatch, install, present=False)
    install.install_for_onnx("cuda")
    assert torch_call(install) == [*TORCH_251, "--index-url", CU121]
    assert "Blackwell" not in capsys.readouterr().out


def test_macos_unchanged(install, monkeypatch):
    use_smi(monkeypatch, install, present=False)
    monkeypatch.setattr(install, "is_macos", lambda: True)
    install.install_for_pt("auto")
    assert torch_call(install) == TORCH_251


# -----------------------------
# compute_cap unavailable: treated as not Blackwell
# -----------------------------

@pytest.mark.parametrize("caps", [None, "[N/A]\n", "", "[N/A]\n[N/A]\n"])
@pytest.mark.parametrize("fmt, index", [("pt", CU118), ("onnx", CU121)])
def test_compute_cap_unavailable_unchanged(install, monkeypatch, capsys, caps, fmt, index):
    use_smi(monkeypatch, install, compute_cap=caps, header=AMPERE["header"])
    install.FORMAT_INSTALLERS[fmt]("auto")
    assert torch_call(install) == [*TORCH_251, "--index-url", index]
    assert "Blackwell" not in capsys.readouterr().out


def test_gpu_compute_capabilities_parsing(install, monkeypatch):
    use_smi(monkeypatch, install, compute_cap="8.6\n[N/A]\n12.0\n")
    assert install.gpu_compute_capabilities() == [(8, 6), (12, 0)]
    use_smi(monkeypatch, install, compute_cap=None)
    assert install.gpu_compute_capabilities() == []
    use_smi(monkeypatch, install, present=False)
    assert install.gpu_compute_capabilities() == []


def test_driver_cuda_version_parsing(install, monkeypatch):
    use_smi(monkeypatch, install, header=smi_header("570.86.15", "12.8"))
    assert install.driver_cuda_version() == (12, 8)
    use_smi(monkeypatch, install, header=smi_header("580.65.06", "13.0"))
    assert install.driver_cuda_version() == (13, 0)
    use_smi(monkeypatch, install, present=False)
    assert install.driver_cuda_version() is None


# -----------------------------
# CPU-only paths: unchanged, also on Blackwell
# -----------------------------

@pytest.mark.parametrize("smi", [AMPERE, BLACKWELL, BLACKWELL_OLD_DRIVER])
@pytest.mark.parametrize("fmt", ["pt", "onnx", "tflite"])
def test_mode_cpu_unchanged(install, monkeypatch, capsys, smi, fmt):
    use_smi(monkeypatch, install, **smi)
    install.FORMAT_INSTALLERS[fmt]("cpu")
    assert torch_call(install) == [*TORCH_251, "--index-url", CPU]
    out = capsys.readouterr().out
    assert "Forcing CPU PyTorch install." in out
    assert "Blackwell" not in out


@pytest.mark.parametrize("smi", [BLACKWELL, BLACKWELL_OLD_DRIVER])
def test_tflite_auto_on_blackwell_gets_cpu_torch(install, monkeypatch, capsys, smi):
    use_smi(monkeypatch, install, **smi)
    install.install_for_tflite("auto")
    assert torch_call(install) == [*TORCH_251, "--index-url", CPU]
    assert "Blackwell" not in capsys.readouterr().out


def test_tflite_mode_cuda_on_blackwell_gets_cu128(install, monkeypatch):
    # --mode cuda installs CUDA PyTorch for tflite too; on Blackwell that is cu128.
    use_smi(monkeypatch, install, **BLACKWELL)
    install.install_for_tflite("cuda")
    assert torch_call(install) == [*TORCH_271, "--index-url", CU128]
