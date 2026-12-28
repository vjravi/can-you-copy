"""Real models, downloaded on first use. Opt in with CYC_REAL=1.

The worker runs with CYC_WORKER_PYTHON (default: this interpreter), which needs the
packages in worker/envs/main.txt. Audio is a public English sample from Hugging Face.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("CYC_REAL") != "1", reason="set CYC_REAL=1")

WORKER = Path(__file__).resolve().parents[2] / "worker"
PYTHON = os.environ.get("CYC_WORKER_PYTHON", sys.executable)
NANO = "CohereLabs/cohere-transcribe-2.0-nano"
SAMPLE = (
    "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/"
    "fleurs_en_us_test_0346.wav"
)
MODELS = [
    ("whisper", "openai/whisper-tiny"),
    ("cohere_v2", NANO),
    ("parakeet_tdt", "moondream/parakeet-ultra"),
    ("qwen3_asr", "Qwen/Qwen3-ASR-0.6B-hf"),
]


@pytest.fixture(scope="session")
def clip(tmp_path_factory):
    folder = tmp_path_factory.mktemp("audio")
    wav = folder / "sample.wav"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", SAMPLE, "-ac", "1", "-ar", "16000", str(wav)],
        check=True,
        timeout=120,
    )
    return {"id": "c", "wav": str(wav), "wav_16k": str(wav), "transcript": ""}


def run_worker(tmp_path, task, adapter, model, **extra):
    request = {
        "task": task,
        "adapter": adapter,
        "model": {"id": model, "revision": None},
        "device": "cpu",
        "threads": os.cpu_count(),
        "language": "en",
        "out_dir": str(tmp_path),
        **extra,
    }
    file = tmp_path / "request.json"
    file.write_text(json.dumps(request), encoding="utf-8")
    process = subprocess.run(
        [PYTHON, "-m", "cyc_worker", "--request", str(file)],
        env={**os.environ, "PYTHONPATH": str(WORKER)},
        capture_output=True,
        text=True,
        timeout=3600,
    )
    assert process.returncode == 0, process.stdout[-2000:] + process.stderr[-4000:]
    return json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(("adapter", "model"), MODELS)
def test_asr(tmp_path, clip, adapter, model):
    [out] = run_worker(tmp_path, "asr", adapter, model, clips=[clip])["clips"]
    assert "caves" in out["text"].lower()
    assert all(0 < w["confidence"] <= 1 for w in out["words"])
    starts = [w["start"] for w in out["words"]]
    if adapter == "qwen3_asr":
        assert set(starts) == {None}
    else:
        assert starts == sorted(starts)


def test_align(tmp_path, clip):
    words = "Their thermal behavior is not as steady".split()
    texts = [{"id": "t", "clip_id": "c", "words": words}]
    [out] = run_worker(tmp_path, "align", "align", NANO, clips=[clip], texts=texts)["texts"]
    assert len(out["words"]) == len(words)
    assert all(w["end"] > w["start"] for w in out["words"])


def test_similarity(tmp_path, clip):
    pairs = [{"id": "p", "a": clip["wav"], "b": clip["wav"]}]
    [pair] = run_worker(tmp_path, "similarity", "similarity", NANO, pairs=pairs)["pairs"]
    assert pair["score"] > 0.99
