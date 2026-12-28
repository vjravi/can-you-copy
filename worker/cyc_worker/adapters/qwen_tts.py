"""Qwen3-TTS Base voice cloning, through the qwen-tts package."""

from __future__ import annotations

from pathlib import Path

import soundfile
import torch
from qwen_tts import Qwen3TTSModel

from ..base import TtsAdapter
from ..download import fetch
from ..protocol import WorkerError, stage
from ..torch_common import setup

LANGUAGES = {
    "zh": "chinese", "en": "english", "ja": "japanese", "ko": "korean", "de": "german",
    "fr": "french", "ru": "russian", "pt": "portuguese", "es": "spanish", "it": "italian",
}  # fmt: skip


class QwenTtsAdapter(TtsAdapter):
    name = "qwen_tts"

    def load(self, request: dict) -> None:
        path = fetch(request["model"])
        device, dtype = setup(request, path)
        stage("loading", 0.0, "Loading model")
        self.model = Qwen3TTSModel.from_pretrained(
            path, device_map=device, dtype=dtype, attn_implementation="sdpa"
        )
        self.prompts: dict[str, list] = {}

    def synthesize(self, reference: dict, text: str, language: str | None, out: Path) -> float:
        if language and language not in LANGUAGES:
            raise WorkerError("unsupported", f"This model does not speak language {language!r}.")
        key = reference["wav"]
        if key not in self.prompts:
            transcript = reference.get("transcript")
            self.prompts[key] = self.model.create_voice_clone_prompt(
                ref_audio=key, ref_text=transcript, x_vector_only_mode=not transcript
            )
        torch.manual_seed(0)
        waves, rate = self.model.generate_voice_clone(
            text=text,
            language=LANGUAGES[language] if language else "Auto",
            voice_clone_prompt=self.prompts[key],
            max_new_tokens=min(2048, 120 + 4 * len(text)),  # 12 codes a second
        )
        soundfile.write(out, waves[0], rate, subtype="PCM_16")
        return len(waves[0]) / rate
