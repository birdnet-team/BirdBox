# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""The format parity test's command line builds and knows the two suites."""
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "model_format_parity.py"


def _module():
    spec = importlib.util.spec_from_file_location("model_format_parity", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parser_builds_and_takes_a_suite():
    m = _module()
    args = m.build_parser().parse_args(["--suite", "s"])
    assert args.suite == "s" and args.models_dir is None
    assert [s["title"] for s in m.DEFAULT_SUITES] == ["Just-Bird-N", "Just-Bird-S"]
