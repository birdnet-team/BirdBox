# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""Model names: Just-Bird-N with a format and precision, found locally or downloaded and checked."""

import hashlib

import pytest

import config
from inference.utils import model_assets


@pytest.mark.parametrize("model, fmt, precision, name", [
    ("Just-Bird-N", "pt", None, "Just-Bird-N_fp32.pt2"),
    ("Just-Bird-N", "onnx", None, "Just-Bird-N_fp16.onnx"),
    ("Just-Bird-N", "tflite", "fp16", "Just-Bird-N_fp16.tflite"),
    ("Just-Bird-N", "standalone", None, "Just-Bird-N_standalone_fp16.onnx"),
])
def test_asset_names(model, fmt, precision, name):
    assert config.model_asset_name(model, fmt, precision) == name


@pytest.mark.parametrize("model, fmt, precision", [
    ("Just-Bird", "pt", None), ("Just-Bird-N", "engine", None), ("Just-Bird-N", "pt", "fp16"),
    ("Just-Bird-N", "onnx", "int8"), ("Just-Bird-N", "tflite", "int8"), ("Just-Bird-S", "pt", None),
])
def test_assets_that_are_not_released(model, fmt, precision):
    with pytest.raises(ValueError):
        config.model_asset_name(model, fmt, precision)


@pytest.mark.parametrize("path, model", [
    ("models/Just-Bird-N_fp32.pt2", "Just-Bird-N"), ("models/Just-Bird-N_fp32.pt", "Just-Bird-N"),
    ("/x/Just-Bird-N_standalone_fp16.onnx", "Just-Bird-N"),
    ("models/Just-Bird-S_fp32.pt", None),  # Just-Bird-S is not released (2.3.0)
    ("Just-Bird_fp32.pt", None), ("my_model.onnx", None),
])
def test_model_name_from_the_file_name(path, model):
    assert config.model_name_from_path(path) == model


def test_every_model_has_a_default_threshold():
    assert config.DEFAULT_MODEL in config.MODELS
    for settings in config.MODELS.values():
        assert 0 < settings["conf"] < 1 and settings["species_mapping"] in config.SPECIES_MAPPING


def test_a_path_is_kept(tmp_path):
    model = tmp_path / "anything.onnx"
    model.write_bytes(b"x")
    assert model_assets.resolve_model(str(model)) == str(model)


def test_local_models_folder_first(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "Just-Bird-N_fp16.onnx").write_bytes(b"x")
    assert model_assets.resolve_model("Just-Bird-N", "onnx") == "models/Just-Bird-N_fp16.onnx"


def fake_release(monkeypatch, files):
    """_download serves `files` (name -> bytes) and a SHA256SUMS.txt of them (or of `sums`)."""
    def download(url, target, verbose=True):
        name = url.rsplit("/", 1)[1]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(files[name])
    monkeypatch.setattr(model_assets, "_download", download)


def test_download_into_the_cache_and_check(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BIRDBOX_MODEL_DIR", str(tmp_path / "cache"))
    data = b"model bytes"
    sums = f"{hashlib.sha256(data).hexdigest()}  Just-Bird-N_fp32.pt2\n".encode()
    fake_release(monkeypatch, {"Just-Bird-N_fp32.pt2": data, "SHA256SUMS.txt": sums})
    path = model_assets.resolve_model("Just-Bird-N", verbose=False)
    assert path.endswith(f"v{model_assets.__version__}/Just-Bird-N_fp32.pt2")
    assert open(path, "rb").read() == data
    # The second time from the cache, without download
    monkeypatch.setattr(model_assets, "_download", lambda *a, **k: pytest.fail("downloaded again"))
    assert model_assets.resolve_model("Just-Bird-N", verbose=False) == path


def test_wrong_checksum_deletes_the_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BIRDBOX_MODEL_DIR", str(tmp_path / "cache"))
    sums = f"{'0' * 64}  Just-Bird-N_fp16.onnx\n".encode()
    fake_release(monkeypatch, {"Just-Bird-N_fp16.onnx": b"tampered", "SHA256SUMS.txt": sums})
    with pytest.raises(RuntimeError, match="does not match"):
        model_assets.resolve_model("Just-Bird-N", "onnx", verbose=False)
    assert not list((tmp_path / "cache").rglob("Just-Bird-N_fp16.onnx"))


def test_unknown_name_says_what_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="Just-Bird-N"):
        model_assets.resolve_model("Just-Bird-X")
