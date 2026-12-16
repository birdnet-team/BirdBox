# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Find a model by name: ``Just-Bird-S`` or ``Just-Bird-N`` with a format and a precision.

``resolve_model("Just-Bird-S", "onnx", "fp16")`` returns the path of
``Just-Bird-S_fp16.onnx``. The file is looked up, in this order:

1. ``models/`` in the current folder (where the pipeline scripts keep the models);
2. the model cache: ``$BIRDBOX_MODEL_DIR``, else ``$XDG_CACHE_HOME/birdbox/models``
   (``~/.cache/birdbox/models``), one folder per BirdBox version;
3. a download from the GitHub release of the installed BirdBox version
   (``https://github.com/birdnet-team/BirdBox/releases/download/v<version>/``) into the
   cache. The file's SHA-256 must match the release's ``SHA256SUMS.txt``, or it is
   deleted and the run stops.

A path to an existing file is returned as it is, so ``--model path/to/file`` keeps
working. ``$BIRDBOX_MODEL_URL`` replaces the release URL (a mirror, or a test server).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, Optional

_IN_BIRDBOX_PACKAGE = (__package__ or "").split(".")[0] == "birdbox"
if _IN_BIRDBOX_PACKAGE:
    from ... import __version__, config
else:
    import re

    import config

    # Run from the repository: src/__init__.py holds the version (not importable as a module here)
    __version__ = re.search(r'__version__ = "([^"]+)"',
                            (Path(__file__).resolve().parents[2] / "__init__.py").read_text()).group(1)

RELEASE_URL = "https://github.com/birdnet-team/BirdBox/releases/download/v{version}/"
CHECKSUMS = "SHA256SUMS.txt"


def release_url(version: str = __version__) -> str:
    base = os.environ.get("BIRDBOX_MODEL_URL") or RELEASE_URL.format(version=version)
    return base if base.endswith("/") else base + "/"


def cache_dir(version: str = __version__) -> Path:
    root = os.environ.get("BIRDBOX_MODEL_DIR")
    if root:
        return Path(root).expanduser() / f"v{version}"
    xdg = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(xdg) / "birdbox" / "models" / f"v{version}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_checksums(text: str) -> Dict[str, str]:
    """`sha256sum` output (``<hex>  <file>``) as file -> hex."""
    sums = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            sums[parts[1].lstrip("*")] = parts[0].lower()
    return sums


def _download(url: str, target: Path, verbose: bool = True) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=target.name + ".", suffix=".part", dir=target.parent)
    os.close(fd)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": f"birdbox/{__version__}"})
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if verbose and total:
                    print(f"\r  {done / 1e6:.1f} of {total / 1e6:.1f} MB", end="", file=sys.stderr, flush=True)
        if verbose and total:
            print(file=sys.stderr)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _checksums(directory: Path, verbose: bool) -> Dict[str, str]:
    path = directory / CHECKSUMS
    if not path.is_file():
        _download(release_url() + CHECKSUMS, path, verbose=False)
    return parse_checksums(path.read_text())


def resolve_model(
    model: Optional[str] = None,
    model_format: Optional[str] = None,
    precision: Optional[str] = None,
    verbose: bool = True,
) -> str:
    """Path of a model file: an existing path as it is, a model name from models/, the cache or the release."""
    model = model or config.DEFAULT_MODEL
    if Path(model).expanduser().is_file():
        return str(Path(model).expanduser())
    if model not in config.MODELS:
        raise FileNotFoundError(
            f"Model not found: {model}. Pass a model file, or one of BirdBox's models: "
            f"{', '.join(config.MODELS)}."
        )
    name = config.model_asset_name(model, model_format or config.DEFAULT_FORMAT, precision)
    local = Path("models") / name
    if local.is_file():
        return str(local)
    directory = cache_dir()
    cached = directory / name
    if cached.is_file():
        return str(cached)
    url = release_url() + name
    if verbose:
        print(f"Downloading {name} from {url}", file=sys.stderr)
    try:
        sums = _checksums(directory, verbose)
        if name not in sums:
            raise RuntimeError(f"{name} is not listed in {CHECKSUMS} of {release_url()}")
        _download(url, cached, verbose)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download {name} ({exc}).\n"
            f"Download it from the release page of BirdBox {__version__} and pass its path to --model, "
            "or put it into ./models/."
        ) from None
    actual = sha256(cached)
    if actual != sums[name]:
        cached.unlink()
        raise RuntimeError(f"{name}: SHA-256 {actual} does not match {CHECKSUMS} ({sums[name]}); file deleted.")
    if verbose:
        print(f"Saved to {cached} (SHA-256 checked)", file=sys.stderr)
    return str(cached)


def copy_model(model: str, model_format: str, precision: Optional[str], target_dir: str) -> str:
    """Copy (or download and copy) a model into target_dir; returns the new path."""
    source = Path(resolve_model(model, model_format, precision))
    target = Path(target_dir) / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return str(target)
