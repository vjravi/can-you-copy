"""Fetch a model snapshot from Hugging Face, with progress events."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable, Iterable
from fnmatch import fnmatch
from glob import escape
from pathlib import Path, PurePosixPath

from .protocol import WorkerError, stage

# Formats no adapter reads. A model's `files` list replaces this.
SKIP = ["*.msgpack", "*.h5", "*.ot", "*.tflite", "*.gguf", "*.onnx_data", "onnx/*", "openvino/*"]
# Second copies of the weights. Skipped when there are other safetensors, even if a
# pattern in `files` matches them; a file that `files` names exactly is kept.
COPIES = ["*fp32*", "consolidated*"]
PICKLE_COPIES = ["*.bin", "*.nemo", "*.ckpt", "*.pt"]


def drop_copies(names: list[str], listed: Iterable[str] = ()) -> list[str]:
    """`names` without the weight files that repeat the safetensors."""

    def matches(name: str, patterns: list[str]) -> bool:
        return any(fnmatch(PurePosixPath(name).name, p) for p in patterns)

    if not any(n.endswith(".safetensors") and not matches(n, COPIES) for n in names):
        return names
    return [n for n in names if n in listed or not matches(n, COPIES + PICKLE_COPIES)]


def wanted_files(files: Iterable[str], allow: list[str] | None) -> list[str]:
    """The files of a repository to download, given the model's `files` list."""
    wanted = [
        n
        for n in files
        if (any(fnmatch(n, p) for p in allow) if allow else not any(fnmatch(n, p) for p in SKIP))
    ]
    return drop_copies(wanted, allow or ())


waited_s = 0.0  # time spent in fetch(), so that load times can leave it out


def fetch(model: dict) -> str:
    """Return the local snapshot directory for request["model"]."""
    global waited_s
    started = time.perf_counter()
    try:
        return _fetch(model)
    finally:
        waited_s += time.perf_counter() - started


def _fetch(model: dict) -> str:
    from huggingface_hub import HfApi, constants, snapshot_download

    repo, revision = model["id"], model.get("revision")
    allow = model.get("files") or None
    marker = _marker(repo, revision, allow)
    if marker.is_file() and Path(marker.read_text()).is_dir():
        return marker.read_text()

    try:
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    except Exception as exc:
        if "offline" in str(exc).lower():
            raise WorkerError(
                "download", "The model is not downloaded and we are offline."
            ) from exc
        raise
    files = {f.rfilename: f.size or 0 for f in info.siblings}
    wanted = wanted_files(files, allow)
    total = sum(files[f] for f in wanted)

    cache = Path(constants.HF_HUB_CACHE)
    before = _size(cache)
    finished = threading.Event()
    stage("downloading", 0.0, f"Downloading {repo} ({total / 1e9:.1f} GB)")
    watcher = threading.Thread(
        target=report_progress,
        args=(lambda: _size(cache) - before, total, repo, finished),
        daemon=True,
    )
    watcher.start()
    try:
        path = snapshot_download(
            repo, revision=info.sha, allow_patterns=[escape(f) for f in wanted]
        )
    finally:
        finished.set()
        watcher.join()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(path)
    stage("downloading", 1.0, f"Downloaded {repo}")
    return path


def report_progress(
    size: Callable[[], int], total: int, repo: str, finished: threading.Event, every: float = 1.0
) -> None:
    """Emit progress only when bytes arrived, so that a stalled download stays silent."""
    seen = 0
    while not finished.wait(every):
        got = size()
        if got > seen:
            seen = got
            done = got / total if total else 0.0
            stage("downloading", min(done, 0.99), f"Downloading {repo}")


def _size(folder: Path) -> int:
    """Bytes of real files; the cache layout differs between hub versions."""
    total = 0
    for path in folder.rglob("*"):
        try:
            if not path.is_symlink() and path.is_file():
                total += path.stat().st_size
        except OSError:  # renamed while we looked
            pass
    return total


def _marker(repo: str, revision: str | None, allow: list[str] | None) -> Path:
    """Remembers a finished download, so a cached model needs no network at all."""
    from huggingface_hub import constants

    key = hashlib.sha256(json.dumps([repo, revision, allow]).encode()).hexdigest()[:16]
    return Path(constants.HF_HUB_CACHE) / "cyc-complete" / key
