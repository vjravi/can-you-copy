import json
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from cyc_worker.adapters import ADAPTERS, create
from cyc_worker.memory import available_memory, fp32_bytes
from cyc_worker.protocol import ERROR_KINDS, WorkerError, classify

WORKER = Path(__file__).resolve().parents[2] / "worker"
TRANSCRIPT = "Die Straße gilt erst morgen früh als gesperrt, sagte Jürgen."


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack("<h", 0) * 48000)
    return {"id": "c1", "wav": str(path), "wav_16k": str(path), "transcript": TRANSCRIPT}


def run_worker(tmp_path, task, model="org/model", adapter="fake", **extra):
    request = {
        "task": task,
        "adapter": adapter,
        "model": {"id": model, "revision": None},
        "device": "cpu",
        "threads": 2,
        "language": None,
        "out_dir": str(tmp_path / "out"),
        **extra,
    }
    file = tmp_path / "request.json"
    file.write_text(json.dumps(request), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "-m", "cyc_worker", "--request", str(file)],
        env={**os.environ, "PYTHONPATH": str(WORKER)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    events = [json.loads(line) for line in process.stdout.splitlines()]
    result = None
    if events[-1]["event"] == "result":
        result = json.loads(Path(events[-1]["path"]).read_text(encoding="utf-8"))
    return events, result


def test_asr(tmp_path, clip):
    events, result = run_worker(tmp_path, "asr", clips=[clip])
    assert {e["event"] for e in events[:-1]} == {"stage"}
    assert result["peak_memory_gb"] > 0
    [out] = result["clips"]
    assert out["clip_id"] == "c1" and out["language"] == "de"
    for word in out["words"]:
        assert set(word) == {"text", "start", "end", "confidence", "tokens"}
        assert 0 < word["confidence"] <= 1
    assert run_worker(tmp_path, "asr", clips=[clip])[1]["clips"][0]["words"] == out["words"]


def test_asr_without_confidence_or_times(tmp_path, clip):
    _, result = run_worker(tmp_path, "asr", model="Qwen/x", clips=[clip], language="de")
    [out] = result["clips"]
    assert out["language"] is None  # nothing was detected
    assert {(w["confidence"], w["start"], w["tokens"]) for w in out["words"]} == {(None,) * 3}


def test_tts_writes_a_wav(tmp_path, clip):
    _, result = run_worker(tmp_path, "tts", clips=[clip], synth=[{"id": "s1", "text": "Hallo du"}])
    [out] = result["outputs"]
    with wave.open(out["path"]) as w:
        assert w.getnframes() / w.getframerate() == pytest.approx(out["duration_s"], abs=0.01)


def test_align_and_similarity(tmp_path, clip):
    texts = [{"id": "t", "clip_id": "c1", "words": ["ja", "–"]}]
    _, result = run_worker(tmp_path, "align", clips=[clip], texts=texts)
    first, second = result["texts"][0]["words"]
    assert first["end"] > first["start"] and second is None
    pairs = [{"id": "p", "a": clip["wav"], "b": clip["wav"]}]
    _, result = run_worker(tmp_path, "similarity", pairs=pairs)
    assert -1 <= result["pairs"][0]["score"] <= 1


def test_unknown_adapter_is_one_error_event(tmp_path, clip):
    events, result = run_worker(tmp_path, "asr", adapter="nope", clips=[clip])
    assert result is None
    assert events == [events[-1]]
    assert events[-1]["kind"] == "unsupported"


def test_adapter_task_mismatch():
    with pytest.raises(WorkerError):
        create("asr", "qwen_tts")
    assert all(task in ("asr", "tts", "align", "similarity") for task, _ in ADAPTERS.values())


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (MemoryError(), "memory"),
        (RuntimeError("CUDA out of memory. Tried to allocate"), "memory"),
        (RuntimeError("DefaultCPUAllocator: can't allocate memory"), "memory"),
        (type("GatedRepoError", (Exception,), {})("no"), "access"),
        (type("LocalEntryNotFoundError", (Exception,), {})("no"), "download"),
        (WorkerError("unsupported", "no"), "unsupported"),
        (ValueError("boom"), "crash"),
    ],
)
def test_error_kinds(error, kind):
    assert classify(error)[0] == kind
    assert kind in ERROR_KINDS


def test_memory_estimate(tmp_path):
    header = json.dumps({"__metadata__": {}, "w": {"shape": [10, 100]}}).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    assert fp32_bytes(str(tmp_path)) == 4000
    (tmp_path / "meminfo").write_text("MemAvailable:    2048 kB\n")
    (tmp_path / "memory.max").write_text("3000000\n")
    (tmp_path / "memory.current").write_text("2000000\n")
    assert available_memory(str(tmp_path), str(tmp_path)) == 1_000_000
    assert available_memory(str(tmp_path / "none")) is None
