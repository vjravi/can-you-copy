"""Speaker similarity: cosine similarity of WeSpeaker ResNet34 embeddings.

Chosen because it is a standard VoxCeleb verification model, CC-BY-4.0, not gated, only
27 MB and published as ONNX, which unlike a pickled checkpoint cannot run code when loaded.
The adapter pins its own model: the request's model is the shared aligner.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime
import torch
from torchaudio.compliance import kaldi

from ..base import SimilarityAdapter
from ..download import fetch
from ..protocol import stage
from ..torch_common import read_audio

MODEL = {
    "id": "Wespeaker/wespeaker-voxceleb-resnet34-LM",
    "revision": "f0c48c298fd835726c27956a5d617bad7115627e",
    "files": ["voxceleb_resnet34_LM.onnx"],
}


class SpeakerSimilarity(SimilarityAdapter):
    name = "similarity"

    def load(self, request: dict) -> None:
        path = Path(fetch(MODEL)) / MODEL["files"][0]
        stage("loading", 0.0, "Loading speaker model")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, int(request.get("threads") or 1))
        # A tiny model: the CPU is fast enough on every machine.
        self.session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self.cache: dict[str, np.ndarray] = {}

    def _embed(self, wav: str) -> np.ndarray:
        if wav not in self.cache:
            audio = torch.from_numpy(read_audio(wav)).unsqueeze(0) * 32768  # Kaldi's int16 range
            features = kaldi.fbank(
                audio,
                num_mel_bins=80,
                frame_length=25,
                frame_shift=10,
                dither=0.0,
                sample_frequency=16000,
                window_type="hamming",
            )
            features = (features - features.mean(dim=0)).unsqueeze(0).numpy()
            vector = self.session.run(None, {self.session.get_inputs()[0].name: features})[0][0]
            self.cache[wav] = vector / np.linalg.norm(vector)
        return self.cache[wav]

    def score(self, a: str, b: str) -> float:
        return round(float(np.clip(self._embed(a) @ self._embed(b), -1.0, 1.0)), 4)
