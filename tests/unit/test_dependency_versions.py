# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
The library versions named in several files agree (CONTRIBUTING.md, "Library versions").
Only the files are read: nothing is installed or imported.
"""

import re
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
EXTRAS = PROJECT["optional-dependencies"]

# The libraries that make the detections: plain installs stay within the tested versions
TESTED_RANGE = ["torch", "torchvision", "ultralytics", "opencv-python", "librosa", "matplotlib"]


def by_name(requirements):
    parsed = [Requirement(line) for line in requirements]
    return {requirement.name: requirement.specifier for requirement in parsed}


def pinned(specifier):
    """The version of an exact pin (==)."""
    (only,) = specifier
    assert only.operator == "=="
    return only.version


def requirements_file(name):
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    lines = [line.split("#")[0].strip() for line in lines]
    return by_name(line for line in lines if line)


def constant(path, name):
    text = (ROOT / path).read_text(encoding="utf-8")
    return re.search(rf'^{name} = "(.+)"', text, re.MULTILINE).group(1)


DEPENDENCIES = by_name(PROJECT["dependencies"])
REPRO = {name: pinned(specifier) for name, specifier in by_name(EXTRAS["repro"]).items()}


def has_bounds(specifier):
    operators = {part.operator for part in specifier}
    return ">=" in operators and "<" in operators


@pytest.mark.parametrize("name", TESTED_RANGE)
def test_libraries_that_make_the_detections_have_a_tested_range(name):
    assert has_bounds(DEPENDENCIES[name])


@pytest.mark.parametrize("extra, name", [
    ("onnx", "onnxruntime"), ("export", "onnxruntime"), ("tflite", "ai-edge-litert"),
])
def test_model_format_runtimes_have_a_tested_range(extra, name):
    assert has_bounds(by_name(EXTRAS[extra])[name])


def test_repro_pins_every_dependency_inside_its_range():
    assert set(DEPENDENCIES) <= set(REPRO)
    for name, specifier in DEPENDENCIES.items():
        assert specifier.contains(REPRO[name]), f"{name}: {REPRO[name]} is not in {specifier}"


@pytest.mark.parametrize("name", TESTED_RANGE)
def test_tested_range_starts_at_the_repro_version(name):
    (lowest,) = [part.version for part in DEPENDENCIES[name] if part.operator == ">="]
    assert Version(REPRO[name]).release[:2] == Version(lowest).release[:2]


def test_repro_matches_the_repository_install():
    pins = {name: pinned(specifier) for name, specifier in requirements_file("requirements.txt").items()}
    pins["torch"] = constant("install.py", "TORCH_VERSION")
    pins["torchvision"] = constant("install.py", "TORCHVISION_VERSION")
    assert REPRO == {name: pins.get(name) for name in REPRO}


def test_gpu_message_names_the_repro_pytorch():
    path = "src/inference/utils/gpu_check.py"
    assert constant(path, "_REPRO_TORCH") == REPRO["torch"]
    assert constant(path, "_REPRO_TORCHVISION") == REPRO["torchvision"]


@pytest.mark.parametrize("path", [".github/workflows/publish.yml", "docs/installation.md"])
def test_install_commands_name_the_repro_pytorch(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    for name in ("torch", "torchvision"):
        versions = set(re.findall(rf"\b{name}==([0-9.]+)", text))
        assert versions == {REPRO[name]}


@pytest.mark.parametrize("extra, name, path", [
    ("onnx", "onnxruntime", "model_format_requirements/onnx.txt"),
    ("export", "onnxruntime", "model_format_requirements/onnx.txt"),
    ("tflite", "ai-edge-litert", "model_format_requirements/tflite.txt"),
    ("onnx", "onnx", "requirements.txt"),
    ("export", "onnxslim", "requirements.txt"),
])
def test_extras_accept_the_versions_of_the_repository_install(extra, name, path):
    assert by_name(EXTRAS[extra])[name].contains(pinned(requirements_file(path)[name]))
