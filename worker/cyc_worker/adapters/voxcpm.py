"""VoxCPM2 voice cloning, through the voxcpm package.

The model detects the language from the text. It runs at the dtype in its config
(bfloat16), or float16 on a GPU without it. Its audio decoder is a pickle, loaded by the
library with weights_only.
"""

from __future__ import annotations

from pathlib import Path

import soundfile
import torch
from voxcpm import VoxCPM
from voxcpm.model import voxcpm as model_v1
from voxcpm.model import voxcpm2 as model_v2

from ..base import TtsAdapter
from ..download import fetch
from ..protocol import stage
from ..torch_common import setup


class VoxCpmAdapter(TtsAdapter):
    name = "voxcpm"

    def load(self, request: dict) -> None:
        path = fetch(request["model"])
        device, dtype = setup(request, path)
        if device.startswith("cuda") and dtype != torch.bfloat16:
            # The library takes the dtype from the model's config, which says bfloat16.
            model_v1.pick_runtime_dtype = model_v2.pick_runtime_dtype = lambda *_: "float16"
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
