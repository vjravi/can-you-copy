"""Entry point: python -m cyc_worker --request <file>."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

from . import adapters, download
from .protocol import WorkerError, classify, emit, peak_memory_gb, stage, write_result


def _clip_count(done: int, total: int) -> tuple[float, str]:
    return done / total if total else 1.0, f"{min(done + 1, total)} of {total}"


def _precision(adapter) -> str | None:
    """Weights are 32-bit or 16-bit depending on free memory; it changes speed and memory."""
    dtype = str(getattr(getattr(adapter, "model", None), "dtype", ""))
    return {"torch.float32": "32-bit", "torch.bfloat16": "16-bit", "torch.float16": "16-bit"}.get(
        dtype
    )


def run(request: dict) -> dict:
    task = request["task"]
    adapter = adapters.create(task, request["adapter"])
    started = time.perf_counter()
    adapter.load(request)
    load_s = round(time.perf_counter() - started - download.waited_s, 3)
    language = request.get("language")
    out_dir = Path(request["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = request.get("clips") or []

    if task == "asr":
        results = []
        for i, clip in enumerate(clips):
            stage("running", *_clip_count(i, len(clips)))
            t0 = time.perf_counter()
            out = adapter.transcribe(clip, language)
            results.append(
                {
                    "clip_id": clip["id"],
                    "text": out["text"],
                    "language": out.get("language"),
                    "inference_s": round(time.perf_counter() - t0, 3),
                    "words": out["words"],
                }
            )
        return {
            "load_s": load_s,
            "peak_memory_gb": peak_memory_gb(),
            "precision": _precision(adapter),
            "clips": results,
        }

    if task == "tts":
        if not clips:
            raise WorkerError("crash", "A cloning request needs a reference clip.")
        synth = request.get("synth") or []
        outputs = []
        for i, item in enumerate(synth):
            stage("running", *_clip_count(i, len(synth)))
            path = out_dir / f"{Path(item['id']).name}.wav"
            t0 = time.perf_counter()
            duration = adapter.synthesize(clips[0], item["text"], language, path)
            outputs.append(
                {
                    "id": item["id"],
                    "path": str(path),
                    "inference_s": round(time.perf_counter() - t0, 3),
                    "duration_s": round(duration, 3),
                }
            )
        return {"load_s": load_s, "peak_memory_gb": peak_memory_gb(), "outputs": outputs}

    if task == "align":
        by_id = {c["id"]: c for c in clips}
        texts = request.get("texts") or []
        results = []
        for i, item in enumerate(texts):
            stage("running", *_clip_count(i, len(texts)))
            words = adapter.align(by_id[item["clip_id"]], item["words"], language)
            results.append({"id": item["id"], "words": words})
        return {"texts": results}

    pairs = request.get("pairs") or []
    results = []
    for i, pair in enumerate(pairs):
        stage("running", *_clip_count(i, len(pairs)))
        results.append({"id": pair["id"], "score": adapter.score(pair["a"], pair["b"])})
    return {"pairs": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cyc_worker")
    parser.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    try:
        request = json.loads(Path(args.request).read_text(encoding="utf-8"))
        threads = str(int(request.get("threads") or 1))
        # Must be set before any numeric library is imported.
        os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = threads
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # onnxruntime reports usage to Microsoft
        result = run(request)
        path = write_result(request["out_dir"], result)
    except BaseException as exc:  # every failure must reach the runner as one event
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        kind, message = classify(exc)
        emit({"event": "error", "kind": kind, "message": message})
        return 1
    emit({"event": "result", "path": str(path)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
