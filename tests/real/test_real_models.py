"""Real models, downloaded on first use. Opt in with CYC_REAL=1.

The worker runs with CYC_WORKER_PYTHON (default: this interpreter), which needs the
packages in worker/envs/main.txt. Audio is a public English sample from Hugging Face.
"""

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("CYC_REAL") != "1", reason="set CYC_REAL=1")

ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "worker"
CATALOG = {
    m["id"]: m
    for m in json.loads((ROOT / "app/cyc/data/catalog.json").read_text(encoding="utf-8"))["models"]
}
PYTHON = os.environ.get("CYC_WORKER_PYTHON", sys.executable)
NANO = "CohereLabs/cohere-transcribe-2.0-nano"
SAMPLE = (
    "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/"
    "fleurs_en_us_test_0346.wav"
)
OTHER_SPEAKER = SAMPLE.replace("fleurs_en_us_test_0346.wav", "librispeech_mr_quilter.wav")
MODELS = [
    ("whisper", "openai/whisper-tiny"),
    ("cohere_v2", NANO),
    ("parakeet_tdt", "moondream/parakeet-ultra"),
    ("qwen3_asr", "Qwen/Qwen3-ASR-0.6B-hf"),
]


def fetch_audio(folder, url):
    wav = folder / f"{Path(url).stem}.wav"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", url, "-ac", "1", "-ar", "16000", str(wav)],
        check=True,
        timeout=120,
    )
    return str(wav)


@pytest.fixture(scope="session")
def clip(tmp_path_factory):
    wav = fetch_audio(tmp_path_factory.mktemp("audio"), SAMPLE)
    return {"id": "c", "wav": wav, "wav_16k": wav, "transcript": ""}


def run_worker(tmp_path, task, adapter, model, **extra):
    request = {
        "task": task,
        "adapter": adapter,
        "model": {key: CATALOG[model][key] for key in ("id", "revision", "files")},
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
    ends = [w["end"] for w in out["words"]]
    if adapter == "qwen3_asr":
        assert set(starts) == set(ends) == {None}
        return
    with wave.open(clip["wav_16k"]) as audio:
        seconds = audio.getnframes() / audio.getframerate()
    assert starts == sorted(starts)
    assert any(end is not None for end in ends)
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        if end is not None:
            following = starts[i + 1] if i + 1 < len(starts) else seconds
            assert start <= end <= following + 0.1
    if adapter == "whisper":
        assert ends[-1] is None or ends[-1] < seconds  # never filled up to the end of audio


def test_align(tmp_path, clip):
    words = "Their thermal behavior is not as steady".split()
    texts = [{"id": "t", "clip_id": "c", "words": words}]
    [out] = run_worker(tmp_path, "align", "align", NANO, clips=[clip], texts=texts)["texts"]
    assert len(out["words"]) == len(words)
    assert all(w["end"] > w["start"] for w in out["words"])


def test_similarity(tmp_path, clip):
    other = fetch_audio(tmp_path, OTHER_SPEAKER)
    pairs = [
        {"id": "same", "a": clip["wav"], "b": clip["wav"]},
        {"id": "different", "a": clip["wav"], "b": other},
    ]
    out = run_worker(tmp_path, "similarity", "similarity", NANO, pairs=pairs)["pairs"]
    scores = {pair["id"]: pair["score"] for pair in out}
    assert scores["same"] > 0.99
    assert scores["different"] < 0.5
