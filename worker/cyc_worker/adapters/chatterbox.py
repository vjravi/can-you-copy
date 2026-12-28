"""Chatterbox Multilingual V3 voice cloning.

The release on PyPI predates V3 and pins a torch without current GPU builds, so the code
comes from the repository at a pinned commit and the environment lists its dependencies.
Weights include two pickles (ve.pt, s3gen.pt), loaded by the library with weights_only.
Output carries the library's inaudible watermark.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import soundfile
import torch

from ..base import TtsAdapter
from ..download import fetch
from ..protocol import WorkerError, stage
from ..source import use
from ..torch_common import setup

REPO = "resemble-ai/chatterbox"
COMMIT = "cc812d31d4a9b05452a1b906b086f5417a4cbd4a"
FILES = [  # the repo holds several generations of weights; this is what V3 reads
    "ve.pt", "t3_mtl23ls_v3.safetensors", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt", "Cangjie5_TC.json",
]  # fmt: skip


class ChatterboxAdapter(TtsAdapter):
    name = "chatterbox"

    def load(self, request: dict) -> None:
        path = fetch({"files": FILES, **request["model"]})
        device, _ = setup(request, path)  # the library only runs in float32
        root = use(REPO, COMMIT, "src")
        # The package's __init__ expects an installed distribution and imports every model
        # family, so register the folder as a bare package and import only what we use.
        package = types.ModuleType("chatterbox")
        package.__path__ = [str(root / "chatterbox")]
        sys.modules["chatterbox"] = package
        # The Chinese segmenter downloads a model from GitHub into HOME as soon as the
        # tokenizer is built. We do not offer Chinese, and the tokenizer copes without it.
        sys.modules["spacy_pkuseg"] = None
        from chatterbox.mtl_tts import SUPPORTED_LANGUAGES, ChatterboxMultilingualTTS

        stage("loading", 0.0, "Loading model")
        self.languages = SUPPORTED_LANGUAGES
        self.model = ChatterboxMultilingualTTS.from_local(path, device, t3_model="v3")
        self.reference = None

    def synthesize(self, reference: dict, text: str, language: str | None, out: Path) -> float:
        language = language or "en"  # the model needs to be told
        if language not in self.languages or language == "zh":
            raise WorkerError("unsupported", f"This model does not speak language {language!r}.")
        if reference["wav"] != self.reference:
            self.model.prepare_conditionals(reference["wav"])
            self.reference = reference["wav"]
        torch.manual_seed(0)
        wave = self.model.generate(text, language_id=language).squeeze(0).numpy()
        soundfile.write(out, wave, self.model.sr, subtype="PCM_16")
        return len(wave) / self.model.sr
