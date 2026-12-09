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
CU126 = "https://download.pytorch.org/whl/cu126"
CU128 = "https://download.pytorch.org/whl/cu128"
CPU = "https://download.pytorch.org/whl/cpu"

# One PyTorch version everywhere; Blackwell GPUs differ only in the index (cu128).
PINS = ["torch==2.7.1", "torchvision==0.22.1"]

CAP_WARNING = "Could not read the GPU's compute capability. Installing the {label} build of PyTorch."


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
    fails: True when nvidia-smi is installed but every call fails (no driver).
    """

    def __init__(self, compute_cap=None, header="", present=True, fails=False):
        self.compute_cap = compute_cap
        self.header = header
        self.present = present
        self.fails = fails

    def __call__(self, cmd, **kwargs):
        assert cmd[0] == "nvidia-smi", f"unexpected subprocess.run: {cmd}"
        if not self.present:
            raise FileNotFoundError("nvidia-smi")
        if self.fails:
            return subprocess.CompletedProcess(
                cmd, 9, stdout="",
                stderr="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.",
            )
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
    ("onnx", "auto", CU126, "Detected NVIDIA GPU -> installing CUDA PyTorch (cu126)."),
    ("onnx", "cuda", CU126, "Forcing CUDA PyTorch install (cu126)."),
    ("engine", "auto", CU126, "Detected NVIDIA GPU -> installing CUDA PyTorch (cu126)."),
])
def test_non_blackwell_gpu_unchanged(install, monkeypatch, capsys, fmt, mode, index, message):
    use_smi(monkeypatch, install, **AMPERE)
    install.FORMAT_INSTALLERS[fmt](mode)

    assert torch_call(install) == [*PINS, "--index-url", index]
    out = capsys.readouterr().out
    assert message in out
    assert "Blackwell" not in out
    assert "cu128" not in out
    assert "WARNING" not in out


def test_non_blackwell_multi_gpu_unchanged(install, monkeypatch):
    use_smi(monkeypatch, install, compute_cap="8.6\n8.9\n9.0\n", header=AMPERE["header"])
    install.install_for_pt("auto")
    assert torch_call(install) == [*PINS, "--index-url", CU118]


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

    assert torch_call(install) == [*PINS, "--index-url", CU128]
    out = capsys.readouterr().out
    assert message in out
    assert "Blackwell GPU detected (compute capability 12.0)" in out
    assert "this machine gets the cu128 build of PyTorch 2.7.1 instead" in out
    assert "can change detection results very slightly" in out


def test_engine_on_blackwell_still_installs_tensorrt(install, monkeypatch):
    use_smi(monkeypatch, install, **BLACKWELL)
    install.install_for_engine("auto")
    assert install.pip_calls[-1] == install.load_format_packages("engine")


@pytest.mark.parametrize("caps", ["10.0\n", "8.6\n12.0\n", "12.0\n8.6\n", " 12.0 \n"])
def test_blackwell_detected_among_gpus(install, monkeypatch, caps):
    use_smi(monkeypatch, install, compute_cap=caps, header=BLACKWELL["header"])
    install.install_for_pt("auto")
    assert torch_call(install) == [*PINS, "--index-url", CU128]


def test_blackwell_newer_driver(install, monkeypatch):
    use_smi(monkeypatch, install, compute_cap="12.0\n", header=smi_header("580.65.06", "13.0"))
    install.install_for_pt("auto")
    assert torch_call(install) == [*PINS, "--index-url", CU128]


def test_blackwell_driver_cuda_version_unreadable(install, monkeypatch, capsys):
    use_smi(monkeypatch, install, compute_cap="12.0\n", header="no version here\n")
    install.install_for_pt("auto")
    assert torch_call(install) == [*PINS, "--index-url", CU128]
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
    assert torch_call(install) == [*PINS, "--index-url", CPU]
    assert "Installing CPU PyTorch." in capsys.readouterr().out


@pytest.mark.parametrize("fmt, index", [("pt", CU118), ("onnx", CU126), ("engine", CU126)])
def test_no_nvidia_smi_mode_cuda_warns(install, monkeypatch, capsys, fmt, index):
    # Example: Windows PC with an RTX 5090 and nvidia-smi not on the PATH.
    use_smi(monkeypatch, install, present=False)
    install.FORMAT_INSTALLERS[fmt]("cuda")
    assert torch_call(install) == [*PINS, "--index-url", index]
    out = capsys.readouterr().out
    assert CAP_WARNING.format(label=index.rsplit("/", 1)[-1]) in out
    assert "run install.py with --blackwell" in out


def test_no_nvidia_smi_auto_no_warning(install, monkeypatch, capsys):
    # Auto mode without nvidia-smi finds no GPU and installs CPU PyTorch: no warning.
    use_smi(monkeypatch, install, present=False)
    install.install_for_onnx("auto")
    assert torch_call(install) == [*PINS, "--index-url", CPU]
    out = capsys.readouterr().out
    assert "WARNING" not in out
    assert "Blackwell" not in out


def test_macos_unchanged(install, monkeypatch):
    use_smi(monkeypatch, install, present=False)
    monkeypatch.setattr(install, "is_macos", lambda: True)
    install.install_for_pt("auto")
    assert torch_call(install) == PINS


# -----------------------------
# compute_cap unavailable
# -----------------------------

@pytest.mark.parametrize("caps", [None, "[N/A]\n", "", "[N/A]\n[N/A]\n"])
@pytest.mark.parametrize("fmt, mode, index", [
    ("pt", "auto", CU118), ("pt", "cuda", CU118), ("onnx", "auto", CU126),
    ("engine", "cuda", CU126),
])
def test_compute_cap_unreadable_old_driver_unchanged(
    install, monkeypatch, capsys, caps, fmt, mode, index
):
    # nvidia-smi runs but cannot report the compute capability: a driver older
    # than Blackwell support, so the usual build and no warning.
    use_smi(monkeypatch, install, compute_cap=caps, header=AMPERE["header"])
    install.FORMAT_INSTALLERS[fmt](mode)
    assert torch_call(install) == [*PINS, "--index-url", index]
    out = capsys.readouterr().out
    assert "WARNING" not in out
    assert "Blackwell" not in out


@pytest.mark.parametrize("fmt, index", [("pt", CU118), ("onnx", CU126), ("engine", CU126)])
def test_nvidia_smi_failing_mode_cuda_warns(install, monkeypatch, capsys, fmt, index):
    use_smi(monkeypatch, install, fails=True)
    install.FORMAT_INSTALLERS[fmt]("cuda")
    assert torch_call(install) == [*PINS, "--index-url", index]
    out = capsys.readouterr().out
    assert CAP_WARNING.format(label=index.rsplit("/", 1)[-1]) in out
    assert "run install.py with --blackwell" in out


def test_nvidia_smi_failing_auto_no_warning(install, monkeypatch, capsys):
    # Auto mode with a failing nvidia-smi finds no GPU and installs CPU PyTorch.
    use_smi(monkeypatch, install, fails=True)
    install.install_for_pt("auto")
    assert torch_call(install) == [*PINS, "--index-url", CPU]
    assert "WARNING" not in capsys.readouterr().out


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
    assert torch_call(install) == [*PINS, "--index-url", CPU]
    out = capsys.readouterr().out
    assert "Forcing CPU PyTorch install." in out
    assert "Blackwell" not in out


@pytest.mark.parametrize("smi", [BLACKWELL, BLACKWELL_OLD_DRIVER])
def test_tflite_auto_on_blackwell_gets_cpu_torch(install, monkeypatch, capsys, smi):
    use_smi(monkeypatch, install, **smi)
    install.install_for_tflite("auto")
    assert torch_call(install) == [*PINS, "--index-url", CPU]
    assert "Blackwell" not in capsys.readouterr().out


def test_tflite_mode_cuda_on_blackwell_gets_cu128(install, monkeypatch):
    # --mode cuda installs CUDA PyTorch for tflite too; on Blackwell that is cu128.
    use_smi(monkeypatch, install, **BLACKWELL)
    install.install_for_tflite("cuda")
    assert torch_call(install) == [*PINS, "--index-url", CU128]


# -----------------------------
# --blackwell
# -----------------------------

@pytest.mark.parametrize("fmt", ["pt", "onnx", "engine"])
@pytest.mark.parametrize("mode", ["auto", "cuda"])
@pytest.mark.parametrize("smi", [
    BLACKWELL,
    # compute capability 8.6: the flag skips the compute capability check
    dict(compute_cap="8.6\n", header=smi_header("570.86.15", "12.8")),
    dict(compute_cap="[N/A]\n", header=smi_header("570.86.15", "12.8")),
])
def test_blackwell_flag_gets_cu128(install, monkeypatch, capsys, fmt, mode, smi):
    use_smi(monkeypatch, install, **smi)
    install.FORMAT_INSTALLERS[fmt](mode, blackwell=True)
    assert torch_call(install) == [*PINS, "--index-url", CU128]
    out = capsys.readouterr().out
    assert "--blackwell given" in out
    assert "can change detection results very slightly" in out
    assert "compute capability. Installing" not in out


@pytest.mark.parametrize("fmt", ["pt", "onnx", "engine"])
def test_blackwell_flag_without_nvidia_smi(install, monkeypatch, capsys, fmt):
    # The case from the review: --mode cuda --blackwell, nvidia-smi not on the PATH.
    use_smi(monkeypatch, install, present=False)
    install.FORMAT_INSTALLERS[fmt]("cuda", blackwell=True)
    assert torch_call(install) == [*PINS, "--index-url", CU128]
    out = capsys.readouterr().out
    assert "Could not read the CUDA version of the NVIDIA driver" in out
    assert "compute capability. Installing" not in out


@pytest.mark.parametrize("fmt, mode", [("pt", "auto"), ("pt", "cuda"), ("engine", "cuda")])
def test_blackwell_flag_old_driver_stops(install, monkeypatch, fmt, mode):
    use_smi(monkeypatch, install, compute_cap="[N/A]\n", header=smi_header("550.54.15", "12.4"))
    with pytest.raises(SystemExit) as exc:
        install.FORMAT_INSTALLERS[fmt](mode, blackwell=True)
    message = str(exc.value)
    assert message.startswith("ERROR: --blackwell given")
    assert "supports CUDA 12.4 only" in message
    assert "570 or newer" in message
    assert install.pip_calls == []


def test_blackwell_flag_with_mode_cpu_is_error(install):
    with pytest.raises(SystemExit) as exc:
        install.require_valid_blackwell_option("cpu", True)
    assert "--mode cpu" in str(exc.value)


def test_blackwell_flag_on_macos_is_error(install, monkeypatch):
    monkeypatch.setattr(install, "is_macos", lambda: True)
    with pytest.raises(SystemExit):
        install.require_valid_blackwell_option("auto", True)


@pytest.mark.parametrize("mode", ["auto", "cuda"])
def test_blackwell_flag_valid_options(install, mode):
    install.require_valid_blackwell_option(mode, True)
    install.require_valid_blackwell_option("cpu", False)


def test_main_blackwell_with_mode_cpu_stops_before_pip(install, monkeypatch):
    use_smi(monkeypatch, install, **AMPERE)
    monkeypatch.setattr(install, "require_python_312", lambda: None)
    monkeypatch.setattr(install.sys, "argv", ["install.py", "--mode", "cpu", "--blackwell"])
    with pytest.raises(SystemExit) as exc:
        install.main()
    assert "--blackwell" in str(exc.value)
    assert install.pip_calls == []


def test_blackwell_flag_auto_without_gpu_installs_cpu(install, monkeypatch, capsys):
    use_smi(monkeypatch, install, present=False)
    install.install_for_pt("auto", blackwell=True)
    assert torch_call(install) == [*PINS, "--index-url", CPU]
    assert "pass --mode cuda --blackwell" in capsys.readouterr().out


def test_blackwell_flag_tflite_auto_installs_cpu(install, monkeypatch):
    use_smi(monkeypatch, install, **BLACKWELL)
    install.install_for_tflite("auto", blackwell=True)
    assert torch_call(install) == [*PINS, "--index-url", CPU]
