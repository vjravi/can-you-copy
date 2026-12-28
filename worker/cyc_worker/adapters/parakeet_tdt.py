"""Parakeet TDT (ParakeetForTDT).

Confidence: derived from the token head's logprobs. Word times: native, from predicted durations.
The model picks the language itself and does not report it.
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import (
    AutoProcessor,
    LogitsProcessor,
    LogitsProcessorList,
    ParakeetFeatureExtractor,
    ParakeetForTDT,
    ParakeetProcessor,
    PreTrainedTokenizerFast,
)

from ..base import AsrAdapter
from ..download import fetch
from ..protocol import stage
from ..torch_common import read_audio, setup
from ..words import decode_words


class _Recorder(LogitsProcessor):
    """Transducer generate() drops `scores`, so keep them on the way past."""

    def __init__(self) -> None:
        self.steps: list[torch.Tensor] = []

    def __call__(self, input_ids, scores):
        self.steps.append(scores[0].detach().float().cpu())
        return scores


def _processor(path: str):
    if (Path(path) / "processor_config.json").is_file():
        return AutoProcessor.from_pretrained(path, trust_remote_code=False)
    # Some fine-tunes ship weights and tokenizer only: they keep the original's front end.
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(Path(path) / "tokenizer.json"), pad_token="<pad>", unk_token="<unk>"
    )
    features = ParakeetFeatureExtractor(feature_size=128)
    return ParakeetProcessor(features, tokenizer, decoder_type="tdt")


class ParakeetTdtAdapter(AsrAdapter):
    name = "parakeet_tdt"

    def load(self, request: dict) -> None:
        path = fetch(request["model"])
        self.device, self.dtype = setup(request, path)
        stage("loading", 0.0, "Loading model")
        self.processor = _processor(path)
        self.model = ParakeetForTDT.from_pretrained(
            path, dtype=self.dtype, trust_remote_code=False, use_safetensors=True
        ).to(self.device)
        self.model.eval()
        generation = self.model.generation_config
        if generation.decoder_start_token_id is None:  # no generation_config.json in the repo
            generation.decoder_start_token_id = self.model.config.blank_token_id
            generation.pad_token_id = self.model.config.pad_token_id
            vocab = self.model.config.vocab_size  # the logits after it predict durations
            durations = len(self.model.config.durations)
            generation.suppress_tokens = list(range(vocab, vocab + durations))
        extractor = self.processor.feature_extractor
        self.frame_s = (
            extractor.hop_length
            / extractor.sampling_rate
            * self.model.config.encoder_config.subsampling_factor
        )

    @torch.inference_mode()
    def transcribe(self, clip: dict, language: str | None) -> dict:
        audio = read_audio(clip["wav_16k"])
        inputs = self.processor(audio, sampling_rate=16000).to(self.device, self.dtype)
        recorder = _Recorder()
        out = self.model.generate(**inputs, logits_processor=LogitsProcessorList([recorder]))
        sequence = out.sequences[0].tolist()
        durations = out.durations[0].tolist()
        config = self.model.config
        skip = {config.blank_token_id, config.pad_token_id}
        ids, logprobs, times = [], [], []
        frame = 0
        first = len(sequence) - len(recorder.steps)  # the decoder start token has no score
        for i, (token, duration) in enumerate(zip(sequence, durations, strict=True)):
            if i >= first and token not in skip and token < config.vocab_size:
                head = recorder.steps[i - first][: config.vocab_size]
                ids.append(token)
                logprobs.append(float(torch.log_softmax(head, dim=-1)[token]))
                times.append((frame * self.frame_s, (frame + duration) * self.frame_s))
            frame += duration
        text, words = decode_words(ids, logprobs, self.processor.tokenizer, times)
        return {"text": text, "language": None, "words": words}
