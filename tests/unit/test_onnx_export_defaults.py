# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""The default verification audio of onnx_export.py: tests/test.wav in a checkout, none when installed."""

import pytest


@pytest.fixture
def onnx_export():
    torch = pytest.importorskip("torch")  # CI runs the unit tests without PyTorch
    if not hasattr(torch.jit, "script"):
        pytest.skip("onnx_export.py needs TorchScript, which PyTorch 2.16 removed (#127)")
    from inference import onnx_export
    return onnx_export


def test_checkout_has_test_wav(onnx_export):
    assert onnx_export.DEFAULT_VERIFY_AUDIO == onnx_export.REPO_ROOT / "tests" / "test.wav"


def test_installed_package_has_no_default(onnx_export, tmp_path):
    # Installed, REPO_ROOT is site-packages, which has no tests/test.wav.
    assert onnx_export.default_verify_audio(tmp_path) is None


def test_found_when_present(onnx_export, tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test.wav").write_bytes(b"")
    assert onnx_export.default_verify_audio(tmp_path) == tmp_path / "tests" / "test.wav"
