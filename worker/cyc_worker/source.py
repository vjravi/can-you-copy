"""Model code that is not on a package index: fetched from GitHub at a pinned commit."""

from __future__ import annotations

import io
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from .protocol import WorkerError, stage


def use(repo: str, commit: str, subdir: str = "") -> Path:
    """Make `repo` at `commit` importable, downloading it the first time."""
    cache = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "cyc-code"
    name = f"{repo.split('/')[1]}-{commit}"
    target = cache / name
    if not target.is_dir():
        stage("downloading", 0.0, f"Downloading code from {repo}")
        url = f"https://github.com/{repo}/archive/{commit}.zip"
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read()
        except OSError as exc:
            raise WorkerError("download", f"Could not download code from {repo}: {exc}") from exc
        partial = cache / f"{name}.partial"
        shutil.rmtree(partial, ignore_errors=True)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(partial)  # zipfile drops absolute and ".." paths
        (partial / name).rename(target)
        shutil.rmtree(partial)
    sys.path.insert(0, str(target / subdir))
    return target / subdir
