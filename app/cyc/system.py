"""What the machine (or container) offers."""

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import psutil

from cyc import __version__
from cyc.config import LANGUAGES, Settings

GB = 1e9
_CGROUP = Path("/sys/fs/cgroup")
# The host's driver shows up here even in a container that was not given the GPU.
_NVIDIA_DRIVER = Path("/proc/driver/nvidia/version")


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):  # "max" means no limit
        return None


def _cache(path: Path, prefix: str) -> int:
    """File cache the kernel drops on demand, which counts as used but is free to take."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return 0
    keys = (f"{prefix}active_file", f"{prefix}inactive_file")
    return sum(int(v) for k, _, v in (x.partition(" ") for x in lines) if k in keys)


def memory_gb() -> tuple[float, float]:
    """Total and available memory, respecting a container limit."""
    vm = psutil.virtual_memory()
    total, available = vm.total, vm.available
    for limit_file, usage_file, stat_file, prefix in (
        ("memory.max", "memory.current", "memory.stat", ""),
        (
            "memory/memory.limit_in_bytes",
            "memory/memory.usage_in_bytes",
            "memory/memory.stat",
            "total_",
        ),
    ):
        limit = _read_int(_CGROUP / limit_file)
        if limit and limit < total:
            total = limit
            used = (_read_int(_CGROUP / usage_file) or 0) - _cache(_CGROUP / stat_file, prefix)
            available = min(available, max(limit - used, 0))
            break
    return round(total / GB, 1), round(available / GB, 1)


@lru_cache
def gpu_memory_gb(accel: str) -> float | None:
    if accel != "cuda":
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout
        return round(int(out.split()[0]) * 1024 * 1024 / GB, 1)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def gpu_unused(accel: str) -> bool:
    """Whether the machine has an NVIDIA driver but the app was started for the CPU."""
    return accel != "cuda" and _NVIDIA_DRIVER.exists()


def disk_free_gb(path: Path) -> float:
    return round(shutil.disk_usage(path).free / GB, 1)


def info(settings: Settings) -> dict:
    total, available = memory_gb()
    return {
        "version": __version__,
        "accelerator": settings.accel,
        "gpu_memory_gb": gpu_memory_gb(settings.accel),
        "gpu_unused": gpu_unused(settings.accel),
        "memory_total_gb": total,
        "memory_available_gb": available,
        "disk_free_gb": disk_free_gb(settings.data_dir),
        "cpu_count": settings.threads,
        "languages": [{"code": c, "name": n} for c, n in LANGUAGES.items()],
        "has_hf_token": settings.hf_token is not None,
    }
