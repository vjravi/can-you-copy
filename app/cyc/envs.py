"""Isolated Python environments, installed with uv the first time they are needed."""

import hashlib
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from cyc import process
from cyc.config import Settings

# Torch builds come from download.pytorch.org: uv routes only the torch packages there.
TORCH_BACKEND = {"cpu": "cpu", "cuda": "cu128"}
_MARKER = ".complete"
# Rough download and disk size of one environment, mostly torch.
SIZE_GB = {"cpu": 2.0, "cuda": 8.0}
_UV_SETTINGS = (
    "UV_CACHE_DIR", "UV_PYTHON_DOWNLOADS", "UV_PYTHON_PREFERENCE", "UV_DEFAULT_INDEX",
    "UV_INDEX_URL", "UV_LINK_MODE", "UV_HTTP_TIMEOUT",
)  # fmt: skip


class InstallError(Exception):
    pass


def requirements_hash(requirements: Path, accel: str) -> str:
    digest = hashlib.sha256(accel.encode())
    digest.update(requirements.read_bytes())
    for line in requirements.read_text(encoding="utf-8").splitlines():
        flag, _, name = line.strip().partition(" ")
        if flag in ("-r", "-c"):
            digest.update((requirements.parent / name.strip()).read_bytes())
    return digest.hexdigest()


def install_commands(uv: str, target: Path, requirements: Path, accel: str) -> list[list[str]]:
    python = getattr(sys, "_base_executable", sys.executable)
    return [
        [uv, "venv", "--relocatable", "--python", python, str(target)],
        [uv, "pip", "install", "--python", str(target / "bin" / "python"),
         "--torch-backend", TORCH_BACKEND[accel], "-r", str(requirements)],
    ]  # fmt: skip


def env_dir(settings: Settings, name: str) -> Path:
    """CPU and GPU software are kept apart, so switching does not install it again."""
    suffix = "-cuda" if settings.accel == "cuda" else ""
    return settings.data_dir / "envs" / (Path(name).name + suffix)


def is_installed(settings: Settings, name: str) -> bool:
    requirements = settings.worker_dir / "envs" / f"{Path(name).name}.txt"
    marker = env_dir(settings, name) / _MARKER
    if not (requirements.is_file() and marker.is_file()):
        return False
    return marker.read_text() == requirements_hash(requirements, settings.accel)


def ensure(
    settings: Settings,
    name: str,
    should_stop: Callable[[], bool],
    report: Callable[[str], None],
    idle_timeout: float,
) -> Path:
    """Return the Python of environment `name`, installing or rebuilding it if needed."""
    requirements = settings.worker_dir / "envs" / f"{Path(name).name}.txt"
    if not requirements.is_file():
        raise InstallError(f"This version of the app has no '{name}' environment.")
    target = env_dir(settings, name)
    digest = requirements_hash(requirements, settings.accel)
    marker = target / _MARKER
    if marker.is_file() and marker.read_text() == digest:
        return target / "bin" / "python"

    uv = shutil.which("uv")
    if not uv:
        raise InstallError("uv is not installed, so model software cannot be set up.")
    temp = target.with_name(target.name + ".tmp")
    shutil.rmtree(temp, ignore_errors=True)
    temp.parent.mkdir(parents=True, exist_ok=True)
    report("Installing the software this model needs (first time only).")
    log = process.tail()

    def on_line(line: str, _is_stdout: bool) -> None:
        log.append(line.strip())
        report(f"Installing: {line.strip()[:200]}")

    for command in install_commands(uv, temp, requirements, settings.accel):
        try:
            env = process.clean_env(*_UV_SETTINGS)
            code = process.run(command, env, should_stop, on_line, idle_timeout)
        except process.Silent:
            raise InstallError("Installing stopped responding. Check the network.") from None
        if code:
            shutil.rmtree(temp, ignore_errors=True)
            raise InstallError("Installing the model software failed.\n" + "\n".join(log))
    (temp / _MARKER).write_text(digest)
    shutil.rmtree(target, ignore_errors=True)
    temp.rename(target)
    return target / "bin" / "python"
