"""Adapter registry. Imports are lazy so an environment only loads its own libraries."""

from __future__ import annotations

import importlib

from ..base import Adapter
from ..protocol import WorkerError

# name -> (task, "module:Class")
ADAPTERS: dict[str, tuple[str, str]] = {
    "whisper": ("asr", "whisper:WhisperAdapter"),
    "cohere_v2": ("asr", "cohere_v2:CohereV2Adapter"),
    "parakeet_tdt": ("asr", "parakeet_tdt:ParakeetTdtAdapter"),
    "qwen3_asr": ("asr", "qwen3_asr:Qwen3AsrAdapter"),
    "align": ("align", "align:CohereAligner"),
    "similarity": ("similarity", "similarity:SpeakerSimilarity"),
    "qwen_tts": ("tts", "qwen_tts:QwenTtsAdapter"),
    "voxcpm": ("tts", "voxcpm:VoxCpmAdapter"),
    "chatterbox": ("tts", "chatterbox:ChatterboxAdapter"),
    "ming": ("tts", "ming:MingAdapter"),
}

FAKE = {
    "asr": "fake:FakeAsr",
    "tts": "fake:FakeTts",
    "align": "fake:FakeAligner",
    "similarity": "fake:FakeSimilarity",
}


def create(task: str, name: str) -> Adapter:
    if name == "fake" and task in FAKE:
        target = FAKE[task]
    elif name in ADAPTERS and ADAPTERS[name][0] == task:
        target = ADAPTERS[name][1]
    else:
        raise WorkerError("unsupported", f"No adapter named {name!r} for task {task!r}.")
    module, cls = target.split(":")
    return getattr(importlib.import_module(f"{__name__}.{module}"), cls)()
