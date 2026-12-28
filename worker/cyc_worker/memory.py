"""How much memory a model needs and how much there is. Standard library only."""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path


def fp32_bytes(path: str) -> int:
    """Size of all safetensors weights below `path` once held as float32."""
    total = 0
    for file in Path(path).rglob("*.safetensors"):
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
    try:
        limit = Path(cgroup, "memory.max").read_text().strip()
        used = int(Path(cgroup, "memory.current").read_text())
        if limit != "max":
            available = min(available, int(limit) - used)
    except (OSError, ValueError):
        pass
    return available
