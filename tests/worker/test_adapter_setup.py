"""What the adapters arrange around their libraries, with those libraries stubbed out."""

import importlib
import json
import os
import sys
import types
from pathlib import Path

import pytest

BF16, F16, F32 = "bfloat16", "float16", "float32"


def module(monkeypatch, name: str, **attributes) -> types.ModuleType:
    fake = types.ModuleType(name)
    fake.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, fake)
    return fake


@pytest.fixture
def adapter(monkeypatch):
    """Import an adapter against fake torch and soundfile, as on a GPU giving `dtype`."""

    def build(name: str, dtype: str):
        torch = module(monkeypatch, "torch", bfloat16=BF16, float32=F32, nn="nn")
        module(monkeypatch, "soundfile")
        module(
            monkeypatch,
            "cyc_worker.torch_common",
            setup=lambda request, path: ("cuda", dtype),
        )
        full = f"cyc_worker.adapters.{name}"
        monkeypatch.delitem(sys.modules, full, raising=False)
        imported = importlib.import_module(full)
        monkeypatch.setattr(imported, "fetch", lambda model: "/model")
        monkeypatch.setattr(imported, "stage", lambda *args: None)
        monkeypatch.delitem(sys.modules, full)
        return imported, torch

    return build


def test_chatterbox_never_loads_the_chinese_segmenter(monkeypatch, adapter):
    chatterbox, _ = adapter("chatterbox", F32)
    monkeypatch.setattr(chatterbox, "use", lambda *args: Path("/code"))
    monkeypatch.setitem(sys.modules, "chatterbox", None)
    monkeypatch.setitem(sys.modules, "spacy_pkuseg", types.ModuleType("spacy_pkuseg"))
    model = types.SimpleNamespace(from_local=lambda *args, **kwargs: None)
    module(
        monkeypatch,
        "chatterbox.mtl_tts",
        SUPPORTED_LANGUAGES={"en": "English", "zh": "Chinese"},
        ChatterboxMultilingualTTS=model,
    )
    loaded = chatterbox.ChatterboxAdapter()
    loaded.load({"model": {"id": "x"}})
    with pytest.raises(ImportError):
        import spacy_pkuseg  # noqa: F401
    with pytest.raises(chatterbox.WorkerError):
        loaded.synthesize({"wav": "a.wav"}, "text", "zh", Path("out.wav"))


@pytest.mark.parametrize("dtype", [BF16, F16])
def test_ming_uses_float32_without_bfloat16(monkeypatch, adapter, dtype):
    ming, torch = adapter("ming", dtype)
    monkeypatch.setattr(ming, "use", lambda *args: Path("/code"))
    library = module(monkeypatch, "ming_tts", torch=torch, MingTTS=lambda *a, **k: None)
    backbone = module(monkeypatch, "modeling_bailingmm", torch=torch)
    ming.MingAdapter().load({"model": dict(zip(("id", "revision"), ming.MODEL, strict=True))})
    for part in (library, backbone):
        assert part.torch.bfloat16 == (BF16 if dtype == BF16 else F32)
        assert part.torch.nn == "nn"


@pytest.mark.parametrize("dtype", [BF16, F16])
def test_voxcpm_uses_float16_without_bfloat16(monkeypatch, adapter, dtype):
    def configured(device, wanted):
        return wanted

    v1 = types.SimpleNamespace(pick_runtime_dtype=configured)
    v2 = types.SimpleNamespace(pick_runtime_dtype=configured)
    module(monkeypatch, "voxcpm", VoxCPM=lambda **kwargs: None)
    module(monkeypatch, "voxcpm.model", voxcpm=v1, voxcpm2=v2)
    voxcpm, _ = adapter("voxcpm", dtype)
    voxcpm.VoxCpmAdapter().load({"model": {"id": "x"}})
    for part in (v1, v2):
        assert part.pick_runtime_dtype("cuda", BF16) == (BF16 if dtype == BF16 else F16)


def test_worker_turns_onnxruntime_telemetry_off(monkeypatch, tmp_path):
    from cyc_worker import __main__ as worker

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "ORT_DISABLE_TELEMETRY"):
        monkeypatch.delenv(name, raising=False)
    seen = {}

    def run(request: dict) -> dict:
        seen.update(os.environ)
        return {}

    monkeypatch.setattr(worker, "run", run)
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"out_dir": str(tmp_path)}), encoding="utf-8")
    assert worker.main(["--request", str(request)]) == 0
    assert seen["ORT_DISABLE_TELEMETRY"] == "1"
