"""VoxCPM2 voice cloning, through the voxcpm package.

The model detects the language from the text. It runs at the dtype in its config
(bfloat16). Its audio decoder is a pickle, loaded by the library with weights_only.
"""

from __future__ import annotations

from pathlib import Path

import soundfile
import torch
from voxcpm import VoxCPM

from ..base import TtsAdapter
from ..download import fetch
from ..protocol import stage
from ..torch_common import setup


class VoxCpmAdapter(TtsAdapter):
    name = "voxcpm"

    def load(self, request: dict) -> None:
        path = fetch(request["model"])
        device, _ = setup(request, path)
        stage("loading", 0.0, "Loading model")
        self.model = VoxCPM(
            voxcpm_model_path=path, enable_denoiser=False, optimize=False, device=device
        )

    def synthesize(self, reference: dict, text: str, language: str | None, out: Path) -> float:
        transcript = reference.get("transcript") or None
        torch.manual_seed(0)
        wave = self.model.generate(
            text=text,
            # With a transcript the model continues the recording; without one it only
            # takes the voice from it.
            prompt_wav_path=reference["wav"] if transcript else None,
            prompt_text=transcript,
            reference_wav_path=reference["wav"],
            cfg_value=2.0,
            inference_timesteps=10,
        )
        rate = self.model.tts_model.sample_rate
        soundfile.write(out, wave, rate, subtype="PCM_16")
        return len(wave) / rate
