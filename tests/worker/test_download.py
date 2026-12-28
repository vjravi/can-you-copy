import json
import struct
import threading

from cyc_worker import download
from cyc_worker.download import report_progress, wanted_files
from cyc_worker.memory import available_memory, fp32_bytes


def test_copies_are_skipped_even_when_a_pattern_matches():
    files = [
        "config.json",
        "model.safetensors",
        "model.fp32-00001-of-00002.safetensors",
        "consolidated.safetensors",
        "pytorch_model.bin",
        "weights.pt",
    ]
    assert wanted_files(files, ["*.json", "*.safetensors", "*.bin", "*.pt"]) == files[:2]
    assert wanted_files(files, None) == files[:2]


def test_files_named_exactly_are_kept():
    files = ["t3.safetensors", "s3gen.pt", "ve.pt"]
    assert wanted_files(files, ["t3.safetensors", "s3gen.pt"]) == files[:2]


def test_weights_that_only_exist_once_are_kept():
    assert wanted_files(["consolidated.safetensors"], ["*.safetensors"]) == [
        "consolidated.safetensors"
    ]
    assert wanted_files(["pytorch_model.bin", "x.onnx_data"], None) == ["pytorch_model.bin"]


def test_copies_do_not_count_towards_the_weight_size(tmp_path):
    header = json.dumps({"w": {"shape": [10, 10]}}).encode()
    for name in ("model.safetensors", "consolidated.safetensors", "model.fp32.safetensors"):
        (tmp_path / name).write_bytes(struct.pack("<Q", len(header)) + header)
    assert fp32_bytes(str(tmp_path)) == 400


def test_progress_is_only_reported_when_bytes_arrive(monkeypatch):
    sizes = iter([0, 0, 40, 40, 40, 90, 90])
    finished = threading.Event()
    seen = []
    monkeypatch.setattr(download, "stage", lambda name, progress, message: seen.append(progress))

    def size() -> int:
        got = next(sizes, None)
        if got is None:
            finished.set()
            return 90
        return got

    report_progress(size, 100, "a/b", finished, every=0)
    assert seen == [0.4, 0.9]


def cgroup_files(tmp_path, files: dict[str, str]):
    (tmp_path / "meminfo").write_text(f"MemAvailable: {16_000_000} kB\n")
    for name, text in files.items():
        path = tmp_path / "cgroup" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return available_memory(str(tmp_path), str(tmp_path / "cgroup"))


def test_reclaimable_cache_is_free_under_cgroup_v2(tmp_path):
    files = {
        "memory.max": "5000000000\n",
        "memory.current": "4000000000\n",
        "memory.stat": "active_file 1000000000\ninactive_file 2000000000\n",
    }
    assert cgroup_files(tmp_path, files) == 4_000_000_000


def test_cgroup_v1_limit_is_respected(tmp_path):
    files = {
        "memory/memory.limit_in_bytes": "5000000000\n",
        "memory/memory.usage_in_bytes": "4000000000\n",
        "memory/memory.stat": "inactive_file 1\n"
        "total_active_file 500000000\ntotal_inactive_file 1500000000\n",
    }
    assert cgroup_files(tmp_path, files) == 3_000_000_000


def test_no_container_limit(tmp_path):
    files = {"memory.max": "max\n", "memory.current": "1\n"}
    assert cgroup_files(tmp_path, files) == 16_000_000 * 1024
