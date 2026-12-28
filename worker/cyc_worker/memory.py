"""How much memory a model needs and how much there is. Standard library only."""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

from .download import drop_copies


def fp32_bytes(path: str) -> int:
    """Size of all safetensors weights below `path` once held as float32."""
    total = 0
    root = Path(path)
    names = [f.relative_to(root).as_posix() for f in root.rglob("*.safetensors")]
    for file in (root / n for n in drop_copies(names)):
        with file.open("rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(length))
        total += sum(4 * math.prod(t["shape"]) for k, t in header.items() if k != "__metadata__")
    return total


def available_memory(proc: str = "/proc", cgroup: str = "/sys/fs/cgroup") -> int | None:
    """Free bytes this process may still use, respecting a container limit. None if unknown."""
    try:
        found = re.search(r"MemAvailable:\s+(\d+) kB", Path(proc, "meminfo").read_text())
    except OSError:
        return None
    if not found:
        return None
    available = int(found.group(1)) * 1024
    free = _container_free(Path(cgroup))
    return available if free is None else min(available, free)


# (limit, usage, stat file, key of the reclaimable page cache) for cgroup v2 and v1
_CGROUPS = [
    ("memory.max", "memory.current", "memory.stat", "inactive_file"),
    (
        "memory/memory.limit_in_bytes",
        "memory/memory.usage_in_bytes",
        "memory/memory.stat",
        "total_inactive_file",
    ),
]


def _container_free(cgroup: Path) -> int | None:
    """Bytes left under the container's memory limit, or None without one.

    Page cache that the kernel drops on demand counts as free.
    """
    for limit_file, usage_file, stat_file, key in _CGROUPS:
        try:
            limit = (cgroup / limit_file).read_text().strip()
            used = int((cgroup / usage_file).read_text())
            if limit == "max":
                return None
            limit = int(limit)
        except (OSError, ValueError):
            continue
        try:
            cache = re.search(rf"^{key} (\d+)$", (cgroup / stat_file).read_text(), re.M)
        except OSError:
            cache = None
        return limit - used + (int(cache.group(1)) if cache else 0)
    return None
