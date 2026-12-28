"""Helpers shared by the adapters that run on torch."""

from __future__ import annotations

import numpy as np
import torch

from .memory import available_memory, fp32_bytes
from .protocol import WorkerError


def setup(request: dict, path: str) -> tuple[str, torch.dtype]:
    """Apply the thread count and choose device and dtype for the model at `path`."""
    torch.set_num_threads(max(1, int(request.get("threads") or 1)))
    device = request.get("device") or "cpu"
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise WorkerError("unsupported", "No NVIDIA GPU is visible to this environment.")
        return device, torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return device, cpu_dtype(path)


def cpu_dtype(path: str) -> torch.dtype:
    """float32 when it fits comfortably, else bfloat16.

    bfloat16 halves the memory, but generation can be several times slower with it on a CPU.
    """
    available = available_memory()
    if available is not None and 2 * fp32_bytes(path) + 5e8 > available:
        return torch.bfloat16
    return torch.float32


def read_audio(path: str, rate: int = 16000) -> np.ndarray:
    """Mono float32 at `rate`."""
    import soundfile

    audio, sr = soundfile.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != rate:
        import soxr

        audio = soxr.resample(audio, sr, rate).astype("float32")
    return audio


def token_logprobs(scores: tuple, tokens: list[int]) -> list[float]:
    """Log probability of each chosen token under the decoder's score at that step."""
    return [
        float(torch.log_softmax(step[0].float(), dim=-1)[token])
        for step, token in zip(scores, tokens, strict=True)
    ]
