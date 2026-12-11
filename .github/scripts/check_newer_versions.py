#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
List the libraries with a newer version on PyPI than pyproject.toml allows.

The publish workflow runs it, so that a release is the moment to decide whether to raise a
range (CONTRIBUTING.md, "Library versions"). It only informs: a newer version or a failed
download is not an error.

    python .github/scripts/check_newer_versions.py
"""

import json
import os
import sys
import tomllib
import urllib.request
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[2]


def limited_libraries(project):
    """{name: version range} of the dependencies and extras that have an upper bound (<)."""
    lines = list(project["dependencies"])
    for extra in project["optional-dependencies"].values():
        lines += extra
    requirements = [Requirement(line) for line in lines]
    return {
        requirement.name: requirement.specifier for requirement in requirements
        if any(part.operator == "<" for part in requirement.specifier)
    }


def fetch_releases(name):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=30) as response:
        return json.load(response)["releases"]


def stable_versions(releases, python):
    """The final, not yanked versions that have a file for this Python version."""
    versions = []
    for text, files in releases.items():
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        usable = any(
            not file["yanked"] and SpecifierSet(file["requires_python"] or "").contains(python)
            for file in files
        )
        if usable and not version.is_prerelease:
            versions.append(version)
    return versions


def newer_version(specifier, versions):
    """(newest allowed, newest) if the newest version is above the range, else None."""
    newest = max(versions)
    allowed = [version for version in versions if specifier.contains(version)]
    if not allowed or newest <= max(allowed):
        return None
    return max(allowed), newest


def main():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    python = ".".join(str(part) for part in sys.version_info[:3])
    rows = []
    for name, specifier in limited_libraries(project).items():
        try:
            found = newer_version(specifier, stable_versions(fetch_releases(name), python))
        except Exception as error:
            print(f"::warning::Could not look up {name} on PyPI: {error}")
            continue
        if found:
            allowed, newest = found
            rows.append(f"| {name} | {allowed} | {newest} |")
            # GitHub shows ::notice:: lines on the page of the workflow run
            print(f"::notice::{name}: BirdBox allows up to {allowed}, newest is {newest}")
    if not rows:
        print("No newer versions above the ranges in pyproject.toml.")
    elif summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as file:
            file.write(
                "### Newer library versions\n\n"
                "Above the ranges in `pyproject.toml`. How to raise one: `CONTRIBUTING.md`, "
                '"Library versions".\n\n'
                "| Library | Allowed up to | Newest |\n| :--- | :--- | :--- |\n"
                + "\n".join(rows) + "\n"
            )


if __name__ == "__main__":
    main()
