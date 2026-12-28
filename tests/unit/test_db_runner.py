import os
import sys

import pytest

from cyc import envs, process
from cyc.db import Database
from cyc.runner import Runner, pick_reference


def test_migrations_apply_once(tmp_path):
    db = Database(tmp_path / "x" / "app.db")
    db.migrate()
    db.migrate()
    with db.connect() as con:
        assert con.execute("PRAGMA user_version").fetchone()[0] == 3
        assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"characters", "sets", "clips", "models", "runs", "jobs", "clones"} <= tables


def clips(*durations):
    return [{"id": i, "duration_s": d} for i, d in enumerate(durations)]


def test_reference_is_the_best_earlier_clip():
    assert pick_reference(clips(2, 8, 12, 14))["id"] == 2
    assert pick_reference(clips(1, 2.5, 40, 9))["id"] == 1
    assert pick_reference(clips(5))["id"] == 0


def test_the_gpu_is_used_unless_told_otherwise(tmp_path, monkeypatch):
    from cyc.config import _accel

    monkeypatch.setenv("PATH", str(tmp_path))
    assert _accel("auto") == _accel(None) == "cpu" and _accel("cuda") == "cuda"
    tool = tmp_path / "nvidia-smi"
    tool.write_text("#!/bin/sh\necho 'GPU 0: test'\n")
    tool.chmod(0o755)
    assert _accel("auto") == _accel(None) == "cuda" and _accel("cpu") == "cpu"
    tool.write_text("#!/bin/sh\necho 'no driver'\nexit 9\n")
    assert _accel("auto") == "cpu"


def test_env_commands_use_the_torch_index_for_the_accelerator(tmp_path):
    for accel, backend in (("cpu", "cpu"), ("cuda", "cu128")):
        venv, install = envs.install_commands("uv", tmp_path, tmp_path / "r.txt", accel)
        assert venv[:2] == ["uv", "venv"]
        assert install[install.index("--torch-backend") + 1] == backend


def test_env_is_built_once_and_rebuilt_when_requirements_change(settings, tmp_path, monkeypatch):
    from dataclasses import replace

    worker = tmp_path / "worker"
    (worker / "envs").mkdir(parents=True)
    requirements = worker / "envs" / "main.txt"
    requirements.write_text("torch==1\n")
    settings = replace(settings, worker_dir=worker)
    runs = []

    def fake_run(command, env, should_stop, on_line, idle_timeout):
        if command[1] == "venv":
            os.makedirs(command[-1] + "/bin")
        runs.append(command[1])
        return 0

    monkeypatch.setattr(envs.process, "run", fake_run)
    monkeypatch.setattr(envs.shutil, "which", lambda _: "uv")
    args = (settings, "main", lambda: False, lambda *_: None, 5)
    python = envs.ensure(*args)
    assert envs.ensure(*args) == python and runs == ["venv", "pip"]
    requirements.write_text("torch==2\n")
    envs.ensure(*args)
    assert runs == ["venv", "pip"] * 2
    # A GPU gets its own copy, and going back to the CPU installs nothing.
    gpu = replace(settings, accel="cuda")
    assert envs.ensure(gpu, *args[1:]) != python
    assert envs.ensure(*args) == python and runs == ["venv", "pip"] * 3
    assert envs.is_installed(gpu, "main") and envs.is_installed(settings, "main")
    monkeypatch.setattr(envs.process, "run", lambda *a: 1)
    requirements.write_text("torch==3\n")
    with pytest.raises(envs.InstallError):
        envs.ensure(*args)


def test_install_progress_compares_received_bytes_with_the_announced_size(tmp_path, monkeypatch):
    net = tmp_path / "dev"

    def receive(count):
        net.write_text(f"Inter-| Receive\n face |bytes\n lo: 999 1\n eth0: {count} 1 0\n")

    monkeypatch.setattr(envs, "_NET", net)
    monkeypatch.setattr(envs.Download, "SETTLE_S", 0)
    receive(500)
    download = envs.Download()
    assert download.update() is None
    download.announce("Resolved 10 packages in 635ms")
    download.announce("Downloading torch (1.5MiB)")
    download.announce("Downloading numpy (512.0KiB)")
    download.announce(" Downloaded numpy")
    assert download.total == 2 * 2**20 and download.update() == 0
    receive(500 + 2**20)
    assert download.update() == 0.5
    download.announce("Downloading late (2.0MiB)")
    assert download.update() == 0.5  # a larger total never moves it back
    receive(500 + 2**24)
    assert download.update() == 0.99
    monkeypatch.setattr(envs, "_NET", tmp_path / "missing")
    unknown = envs.Download()
    unknown.announce("Downloading torch (1.5MiB)")
    assert unknown.update() is None


def run_python(code, should_stop=lambda: False, idle=20):
    lines = []
    status = process.run(
        [sys.executable, "-c", code],
        dict(os.environ),
        should_stop,
        lambda line, is_stdout: lines.append((line, is_stdout)),
        idle,
    )
    return status, lines


def test_process_reports_lines_and_exit_code():
    status, lines = run_python("import sys; print('a'); print('b', file=sys.stderr); sys.exit(3)")
    assert status == 3
    assert sorted(lines) == [("a", True), ("b", False)]


def test_process_stops_on_request_and_on_silence():
    with pytest.raises(process.Stopped):
        run_python("import time; time.sleep(30)", should_stop=lambda: True)
    with pytest.raises(process.Silent):
        run_python("import time; time.sleep(30)", idle=0.5)


def test_partial_downloads_are_removed(settings, tmp_path):
    db = Database(tmp_path / "app.db")
    blobs = settings.data_dir / "hf" / "hub" / "models--a--b" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc.123.incomplete").write_bytes(b"x")
    (blobs / "done").write_bytes(b"x")
    Runner(settings, db)._drop_partial_downloads()
    assert [p.name for p in blobs.iterdir()] == ["done"]
