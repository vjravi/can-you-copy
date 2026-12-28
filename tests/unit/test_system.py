from types import SimpleNamespace

from cyc import system


def test_file_cache_does_not_count_as_used_memory(tmp_path, monkeypatch):
    (tmp_path / "memory.max").write_text("8000000000\n")
    (tmp_path / "memory.current").write_text("7900000000\n")
    (tmp_path / "memory.stat").write_text(
        "anon 900000000\ninactive_file 6000000000\nactive_file 900000000\n"
    )
    monkeypatch.setattr(system, "_CGROUP", tmp_path)
    machine = SimpleNamespace(total=64e9, available=50e9)
    monkeypatch.setattr(system.psutil, "virtual_memory", lambda: machine)
    assert system.memory_gb() == (8.0, 7.0)
