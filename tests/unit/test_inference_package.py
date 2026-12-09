# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""The inference package imports its public names on first use."""

import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"


def run(*args):
    env = dict(os.environ, PYTHONPATH=str(SRC))
    return subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True)


def test_public_names_load_on_first_use():
    code = (
        "import sys, inference\n"
        "assert 'inference.detect_birds' not in sys.modules\n"
        "from inference import BirdCallDetector, merge_detections, reconstruct_songs, log_floor\n"
        "assert 'inference.detect_birds' in sys.modules\n"
        "assert BirdCallDetector.__module__ == 'inference.detect_birds'\n"
        "assert set(inference.__all__) <= set(dir(inference))\n"
    )
    result = run("-c", code)
    assert result.returncode == 0, result.stderr


def test_unknown_name_raises_attribute_error():
    result = run("-c", "import inference; inference.no_such_name")
    assert "AttributeError" in result.stderr


def test_run_as_module_without_runtime_warning():
    # As `python -m birdbox.inference.detect_birds` in the installed package.
    result = run("-W", "error::RuntimeWarning", "-m", "inference.detect_birds", "--help")
    assert result.returncode == 0, result.stderr
    assert "RuntimeWarning" not in result.stderr
