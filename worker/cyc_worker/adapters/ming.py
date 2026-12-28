"""Ming-3.0-tts 0.5B voice cloning.

The inference code comes from the model's repository at a pinned commit. Its text
normalizer needs pynini and is switched off, so write numbers out as words.
"""

from __future__ import annotations

from pathlib import Path

import soundfile
import torch

from ..base import TtsAdapter
from ..download import fetch
from ..protocol import WorkerError, stage
from ..source import use
from ..torch_common import setup

REPO = "inclusionAI/Ming-3.0-tts"
COMMIT = "c88c023ea6ccc08fd1e7a1d289cb6246c21deff1"
# The library loads its tokenizer with trust_remote_code, so only this reviewed revision,
# which contains no Python files, may be loaded.
MODEL = ("inclusionAI/Ming-3.0-tts-0.5B", "ffd36ab5764c39c7e5565dfed66a3aeeced58ab9")
LANGUAGES = {"zh", "en", "de", "es", "fr", "ko", "ja"}


class MingAdapter(TtsAdapter):
    name = "ming"

    def load(self, request: dict) -> None:
        if (request["model"]["id"], request["model"].get("revision")) != MODEL:
            raise WorkerError("unsupported", "Only the bundled Ming model can be used.")
        path = fetch(request["model"])
        device, _ = setup(request, path)  # the library only runs in bfloat16
        use(REPO, COMMIT)
        from ming_tts import MingTTS

        stage("loading", 0.0, "Loading model")
        self.model = MingTTS(path, device=device, text_normalization=False)
        if device == "cpu":
            # generate() mixes float32 and bfloat16 and relies on CUDA autocast to bridge
            # them. Autocast only around it: the audio front end cannot take bfloat16.
            backbone = self.model.model
            backbone.generate = torch.autocast("cpu", dtype=torch.bfloat16)(backbone.generate)

    def synthesize(self, reference: dict, text: str, language: str | None, out: Path) -> float:
        if language and language not in LANGUAGES:
            raise WorkerError("unsupported", f"This model does not speak language {language!r}.")
        torch.manual_seed(0)
        wave = self.model.synthesize(
            task="TTS",
            text=text,
            language_id=language,
            prompt_wav_path=reference["wav"],
            prompt_text=reference.get("transcript") or None,
            use_spk_emb=True,
        )
        wave = wave.squeeze(0).float().cpu().numpy()
        soundfile.write(out, wave, self.model.sample_rate, subtype="PCM_16")
        return len(wave) / self.model.sample_rate
