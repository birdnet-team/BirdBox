# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""The notice about newer library versions before a release (PyPI is mocked)."""

import importlib.util
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version

SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "check_newer_versions.py"
spec = importlib.util.spec_from_file_location("check_newer_versions", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def file(yanked=False, python=">=3.9"):
    return {"yanked": yanked, "requires_python": python}


def test_only_libraries_with_an_upper_bound_are_checked():
    project = {
        "dependencies": ["numpy>=2.0", "torch>=2.7,<2.16"],
        "optional-dependencies": {"onnx": ["onnxruntime>=1.27,<1.33"], "repro": ["torch==2.7.1"]},
    }
    assert check.limited_libraries(project) == {
        "torch": SpecifierSet(">=2.7,<2.16"), "onnxruntime": SpecifierSet(">=1.27,<1.33"),
    }


def test_versions_that_pip_would_not_install_are_left_out():
    releases = {
        "1.0": [file()], "1.1": [file(yanked=True)], "1.2rc1": [file()], "1.3": [],
        "1.4": [file(python=">=3.13")], "1.5": [file(python=None)], "not-a-version": [file()],
    }
    assert check.stable_versions(releases, "3.12.1") == [Version("1.0"), Version("1.5")]


@pytest.mark.parametrize("versions, expected", [
    (["8.4.84", "8.4.231"], None),
    (["8.4.84", "8.4.231", "8.4.233"], ("8.4.231", "8.4.233")),
    (["8.4.100", "8.4.84"], None),
])
def test_newer_version(versions, expected):
    found = check.newer_version(SpecifierSet(">=8.4.84,<8.4.232"), [Version(v) for v in versions])
    assert found == (expected and tuple(Version(v) for v in expected))


def test_main_writes_the_notice_and_the_summary(monkeypatch, capsys, tmp_path):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(check, "limited_libraries", lambda project: {"torch": SpecifierSet("<2.16")})
    monkeypatch.setattr(check, "fetch_releases", lambda name: {"2.15.0": [file()], "2.16.0": [file()]})
    check.main()
    assert "::notice::torch: BirdBox allows up to 2.15.0, newest is 2.16.0" in capsys.readouterr().out
    assert "| torch | 2.15.0 | 2.16.0 |" in summary.read_text()


def test_a_failed_download_is_no_error(monkeypatch, capsys):
    def offline(name):
        raise OSError("offline")

    monkeypatch.setattr(check, "fetch_releases", offline)
    check.main()
    assert "Could not look up torch" in capsys.readouterr().out
