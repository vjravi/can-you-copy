"""Fetch a model snapshot from Hugging Face, with progress events."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from .protocol import WorkerError, stage

# Formats no adapter reads. A model's `files` list replaces this.
SKIP = ["*.msgpack", "*.h5", "*.ot", "*.tflite", "*.gguf", "*.onnx_data", "onnx/*", "openvino/*"]
# Skipped only when the repo also has safetensors.
SKIP_WITH_SAFETENSORS = ["*.bin", "*.nemo", "*.ckpt", "*.pt", "*fp32*"]


def fetch(model: dict) -> str:
    """Return the local snapshot directory for request["model"]."""
    from huggingface_hub import HfApi, constants, snapshot_download
    from huggingface_hub.utils import filter_repo_objects

    repo, revision = model["id"], model.get("revision")
    allow = model.get("files") or None
    marker = _marker(repo, revision, allow)
    if marker.is_file() and Path(marker.read_text()).is_dir():
        return marker.read_text()

    ignore = None if allow else list(SKIP)
    try:
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    except Exception as exc:
        if "offline" in str(exc).lower():
            raise WorkerError(
                "download", "The model is not downloaded and we are offline."
            ) from exc
        raise
    files = {f.rfilename: f.size or 0 for f in info.siblings}
    if ignore is not None and any(f.endswith(".safetensors") for f in files):
        ignore += SKIP_WITH_SAFETENSORS
    wanted = list(filter_repo_objects(files, allow_patterns=allow, ignore_patterns=ignore))
    total = sum(files[f] for f in wanted)

    cache = Path(constants.HF_HUB_CACHE)
    before = _size(cache)
    finished = threading.Event()

    def watch() -> None:
        while not finished.wait(1.0):
            done = (_size(cache) - before) / total if total else 0.0
            stage("downloading", min(done, 0.99), f"Downloading {repo}")

    stage("downloading", 0.0, f"Downloading {repo} ({total / 1e9:.1f} GB)")
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        path = snapshot_download(
            repo, revision=info.sha, allow_patterns=allow, ignore_patterns=ignore
        )
    finally:
        finished.set()
        watcher.join()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(path)
    stage("downloading", 1.0, f"Downloaded {repo}")
    return path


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
