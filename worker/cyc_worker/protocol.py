"""Events, errors and result files shared by all adapters. Standard library only."""

from __future__ import annotations

import json
import resource
import sys
from pathlib import Path

ERROR_KINDS = ("memory", "download", "access", "unsupported", "crash")
STAGES = ("downloading", "loading", "running")


class WorkerError(Exception):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def emit(event: dict) -> None:
    print(json.dumps(event, ensure_ascii=False), flush=True)


def stage(name: str, progress: float, message: str) -> None:
    progress = round(min(max(progress, 0.0), 1.0), 3)
    emit({"event": "stage", "stage": name, "progress": progress, "message": message})


def peak_memory_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":  # Linux reports KiB, macOS bytes
        peak *= 1024
    return round(peak / 1e9, 3)


def write_result(out_dir: str, result: dict) -> Path:
    path = Path(out_dir) / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return path


def classify(exc: BaseException) -> tuple[str, str]:
    """Map an exception to one of the documented error kinds and a readable message."""
    text = str(exc).strip() or type(exc).__name__
    low = text.lower()
    names = {c.__name__ for c in type(exc).__mro__}
    if isinstance(exc, WorkerError):
        return exc.kind, text
    if (
        isinstance(exc, MemoryError)
        or "OutOfMemoryError" in names
        or "out of memory" in low
        or "can't allocate memory" in low
        or "cannot allocate memory" in low
    ):
        return "memory", "Not enough memory to run this model. Try a smaller model."
    if "GatedRepoError" in names or "401 client error" in low or "403 client error" in low:
        return "access", (
            "Hugging Face refused access. Accept the model's terms on its page and set HF_TOKEN."
        )
    if names & {
        "HfHubHTTPError",
        "RepositoryNotFoundError",
        "RevisionNotFoundError",
        "LocalEntryNotFoundError",
        "ConnectionError",
        "ConnectError",
        "ReadTimeout",
        "ConnectTimeout",
    }:
        return "download", f"Download failed: {text[:300]}"
    if "no space left on device" in low:
        return "download", "Download failed: the disk is full."
    return "crash", f"{type(exc).__name__}: {text[:500]}"
