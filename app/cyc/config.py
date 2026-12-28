"""Settings from environment variables."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

LANGUAGES = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
}


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    web_dir: Path
    worker_dir: Path
    sentences_dir: Path
    allowed_hosts: tuple[str, ...]
    accel: str
    threads: int
    fake_models: bool
    hf_token: str | None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"


def _cpu_count() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _accel(wanted: str | None) -> str:
    """Return "cpu" or "cuda": what was asked for, else the GPU if this container has one."""
    if wanted in ("cpu", "cuda"):
        return wanted
    try:
        found = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return "cpu"
    return "cuda" if found.returncode == 0 and "GPU" in found.stdout else "cpu"


def load() -> Settings:
    env = os.environ
    hosts = env.get("CYC_ALLOWED_HOSTS") or "localhost,127.0.0.1,[::1]"
    return Settings(
        data_dir=Path(env.get("CYC_DATA") or "/data").resolve(),
        web_dir=Path(env.get("CYC_WEB_DIR") or REPO / "web").resolve(),
        worker_dir=Path(env.get("CYC_WORKER_DIR") or REPO / "worker").resolve(),
        sentences_dir=Path(env.get("CYC_SENTENCES_DIR") or REPO / "sentences").resolve(),
        allowed_hosts=tuple(h.strip().lower() for h in hosts.split(",") if h.strip()),
        accel=_accel(env.get("CYC_ACCEL")),
        threads=int(env.get("CYC_THREADS") or 0) or _cpu_count(),
        fake_models=env.get("CYC_FAKE_MODELS") == "1",
        hf_token=env.get("HF_TOKEN") or None,
    )
