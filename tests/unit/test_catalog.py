import json
import re
import sys
import types
from dataclasses import replace

import httpx
import pytest

from cyc import catalog
from cyc.db import Database


def hub(repo_id, architecture=None, files=("model.safetensors",), **extra):
    return {
        "id": repo_id,
        "sha": "a" * 40,
        "config": {"architectures": [architecture]} if architecture else {},
        "cardData": {"license": "apache-2.0", "language": ["en", "de"]},
        "safetensors": {"total": 2_000_000, "parameters": {"F16": 2_000_000}},
        "siblings": [{"rfilename": f} for f in files],
        "downloads": 5,
        "likes": 2,
        **extra,
    }


# A trimmed copy of the shapes the Hub returns with expand[] parameters.
LISTINGS = {
    "automatic-speech-recognition": [
        hub("acme/whisper-de", "WhisperForConditionalGeneration"),
        hub("acme/mystery", "SomethingNewForASR"),
        hub("acme/whisper-GGUF", "WhisperForConditionalGeneration"),
        hub("acme/whisper-fast", "WhisperForConditionalGeneration", library_name="ctranslate2"),
        hub("acme/bin-only", "WhisperForConditionalGeneration", files=("pytorch_model.bin",)),
        hub("../../etc", "WhisperForConditionalGeneration"),
        hub("openai/whisper-tiny", "WhisperForConditionalGeneration", downloads=999),
    ],
    "text-to-speech": [
        hub("acme/Qwen3-TTS-Base", "Qwen3TTSForConditionalGeneration"),
        hub("acme/Qwen3-TTS-CustomVoice", "Qwen3TTSForConditionalGeneration"),
        hub("acme/whisper-as-tts", "WhisperForConditionalGeneration"),
    ],
}


def mock_client(handler=None):
    def listing(request: httpx.Request) -> httpx.Response:
        assert "sha" in request.url.params.get_list("expand[]")
        return httpx.Response(200, json=LISTINGS[request.url.params["pipeline_tag"]])

    return httpx.Client(transport=httpx.MockTransport(handler or listing))


@pytest.fixture
def db(tmp_path):
    db = Database(tmp_path / "app.db")
    db.migrate()
    catalog.sync_bundled(db)
    return db


def test_bundled_catalog_is_pinned_and_consistent():
    entries = catalog.bundled()
    assert len(entries) == len({m["id"] for m in entries}) == 17
    for model in entries:
        assert re.fullmatch(r"[0-9a-f]{40}", model["revision"]), model["id"]
        assert catalog.ADAPTERS[model["adapter"]][:2] == (model["task"], model["env"])
        assert model["files"] and model["download_gb"] > 0
        assert catalog.valid_repo_id(model["id"])


@pytest.mark.parametrize(
    "bad", ["", "noslash", "a/b/c", "../x", "a/..b", "a/b?x=1", "a /b", "a/b\n", "-a/b"]
)
def test_repo_id_validation(bad):
    assert not catalog.valid_repo_id(bad)


def test_refresh_adds_and_keeps_curated_entries(db):
    before = catalog.get(db, "openai/whisper-tiny")
    result = catalog.refresh(db, mock_client(), "trending", 10)
    assert result["added"] == 5 and result["updated"] == 1 and result["runnable"] == 3
    tiny = catalog.get(db, "openai/whisper-tiny")
    assert tiny["downloads"] == 999
    assert tiny["revision"] == before["revision"] and tiny["origin"] == "bundled"
    assert catalog.get(db, "acme/whisper-de")["adapter"] == "whisper"
    assert catalog.get(db, "acme/mystery")["status"] == "unsupported"
    assert catalog.get(db, "acme/Qwen3-TTS-Base")["env"] == "qwen_tts"
    assert catalog.get(db, "acme/Qwen3-TTS-CustomVoice")["status"] == "unsupported"
    assert catalog.get(db, "acme/whisper-as-tts")["status"] == "unsupported"
    for skipped in ("acme/whisper-GGUF", "acme/whisper-fast", "acme/bin-only", "../../etc"):
        assert catalog.get(db, skipped) is None
    assert json.loads(db.get_setting("refresh"))["sort"] == "trending"


def test_qwen_asr_needs_the_transformers_layout():
    original = hub("acme/qwen-asr", "Qwen3ASRForConditionalGeneration")
    native = hub(
        "acme/qwen-asr-hf",
        "Qwen3ASRForConditionalGeneration",
        files=("model.safetensors", "processor_config.json"),
    )
    assert catalog.from_hub(original, "asr")["status"] == "unsupported"
    assert catalog.from_hub(native, "asr")["adapter"] == "qwen3_asr"


def test_refresh_fails_safely_without_network(db):
    def offline(request):
        raise httpx.ConnectError("no network")

    before = catalog.load(db)
    with pytest.raises(catalog.HubError):
        catalog.refresh(db, mock_client(offline), "likes", 5)
    assert catalog.load(db) == before
    assert db.get_setting("refresh") is None


def test_sync_keeps_refreshed_counts_and_added_models(db):
    catalog.refresh(db, mock_client(), "downloads", 10)
    catalog.sync_bundled(db)
    assert catalog.get(db, "openai/whisper-tiny")["downloads"] == 999
    assert catalog.get(db, "acme/whisper-de")


def test_fit_states():
    model = {"status": "compatible", "task": "asr", "memory_gb": 4, "params": 2e8}
    assert catalog.fit(model, "cpu", 8)["state"] == "fits"
    assert catalog.fit({**model, "params": 2e9}, "cpu", 8)["state"] == "slow"
    assert catalog.fit({**model, "params": 2e9}, "cuda", 16)["state"] == "fits"
    assert catalog.fit(model, "cpu", 4)["state"] == "wont_fit"
    assert catalog.fit({**model, "memory_gb": None}, "cpu", 8)["state"] == "unknown"
    assert catalog.fit(model, "cuda", None)["state"] == "unknown"


def complete_worker(tmp_path):
    """A worker folder with every adapter and environment present."""
    for model in catalog.bundled():
        for folder, name in (("cyc_worker/adapters", ".py"), ("envs", ".txt")):
            key = model["adapter"] if name == ".py" else model["env"]
            (tmp_path / "worker" / folder).mkdir(parents=True, exist_ok=True)
            (tmp_path / "worker" / folder / f"{key}{name}").touch()
    return tmp_path / "worker"


def picks(settings, db, language="de"):
    models = catalog.present(settings, catalog.load(db), language)
    chosen = [m for m in models if m["recommended"]]
    return [m for m in chosen if m["task"] == "asr"], [m for m in chosen if m["task"] == "tts"]


@pytest.mark.parametrize("memory", [8.0, 64.0])
def test_cpu_recommendations_are_light(settings, db, tmp_path, monkeypatch, memory):
    monkeypatch.setattr(catalog.system, "memory_gb", lambda: (memory, memory - 2))
    settings = replace(settings, worker_dir=complete_worker(tmp_path))
    asr, tts = picks(settings, db)
    assert len(asr) == 3 and len({m["adapter"] for m in asr}) == 3
    assert all(m["fit"]["state"] == "fits" for m in asr)
    # Every cloning model is slow on a CPU, so the one needing least memory is offered.
    assert [m["id"] for m in tts] == ["inclusionAI/Ming-3.0-tts-0.5B"]
    assert sum(m["download_gb"] for m in asr + tts) <= 8.5


def test_gpu_recommendations(settings, db, tmp_path, monkeypatch):
    monkeypatch.setattr(catalog.system, "gpu_memory_gb", lambda _: 17.0)
    settings = replace(settings, accel="cuda", worker_dir=complete_worker(tmp_path))
    asr, tts = picks(settings, db)
    assert len(asr) == 5 and len(tts) == 3
    assert {m["adapter"] for m in asr} == {"whisper", "cohere_v2", "parakeet_tdt", "qwen3_asr"}


def test_models_without_worker_files_are_unsupported(settings, db, tmp_path, monkeypatch):
    monkeypatch.setattr(catalog.system, "memory_gb", lambda: (64.0, 60.0))
    worker = complete_worker(tmp_path)
    (worker / "envs" / "qwen_tts.txt").unlink()
    (worker / "cyc_worker" / "adapters" / "whisper.py").unlink()
    models = catalog.present(replace(settings, worker_dir=worker), catalog.load(db), "de")
    for model in models:
        if model["adapter"] in ("whisper", "qwen_tts"):
            assert model["status"] == "unsupported" and not model["recommended"]
    assert any(m["recommended"] and m["task"] == "tts" for m in models)
    assert "files" not in models[0] and "memory_cpu_gb" not in models[0]
    assert set(next(m for m in models if m["evidence"])["evidence"]) == {"text", "url", "date"}


@pytest.mark.parametrize("typed", ["OpenAI/Whisper-Tiny", "openai/WHISPER-tiny"])
def test_other_capitals_never_replace_a_bundled_entry(db, typed):
    before = catalog.get(db, "openai/whisper-tiny")
    info = hub("openai/whisper-tiny", sha="c" * 40)
    client = mock_client(lambda request: httpx.Response(200, json=info))
    assert catalog.add(db, client, typed, "tts") == before
    # A refresh that spells it differently only updates the counts.
    shouted = hub("OpenAI/Whisper-Tiny", "WhisperForConditionalGeneration", downloads=7)
    client = mock_client(lambda request: httpx.Response(200, json=[shouted]))
    assert catalog.refresh(db, client, "likes", 1)["added"] == 0
    after = catalog.get(db, "openai/whisper-tiny")
    assert after == {**before, "downloads": 7, "likes": 2}
    assert len(catalog.load(db)) == len(catalog.bundled())


def test_downloaded_follows_the_workers_marker(settings, db, monkeypatch):
    from cyc_worker import download

    real = replace(settings, fake_models=False)
    model = catalog.get(db, "openai/whisper-tiny")
    assert not catalog.is_downloaded(real, model)
    # The worker writes its marker under HF_HOME/hub, and the runner sets HF_HOME to data/hf.
    hub_cache = str(real.data_dir / "hf" / "hub")
    module = types.ModuleType("huggingface_hub")
    module.constants = types.SimpleNamespace(HF_HUB_CACHE=hub_cache)
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    marker = download._marker(model["id"], model["revision"], model["files"])
    marker.parent.mkdir(parents=True)
    marker.write_text("snapshot")
    assert catalog.is_downloaded(real, model)
    assert not catalog.is_downloaded(real, {**model, "revision": "0" * 40})


def test_refreshed_models_download_their_chat_template():
    model = catalog.from_hub(hub("acme/asr", "Qwen3ASRForConditionalGeneration"), "asr")
    assert "*.jinja" in model["files"]


def test_recognition_models_fall_back_to_16_bit_on_a_small_cpu():
    model = {"status": "compatible", "task": "asr", "params": 2e9, "memory_gb": 5.3}
    model["memory_cpu_gb"] = 9.6
    assert catalog.for_device(model, "cpu", 16)["memory_gb"] == 9.6
    small = catalog.for_device(model, "cpu", 8.6)
    assert small["memory_gb"] == 5.3
    assert catalog.fit(small, "cpu", 8.6)["state"] == "slow"
    measured = {**model, "memory_cpu16_gb": 6.9}
    assert catalog.for_device(measured, "cpu", 8.6)["memory_gb"] == 6.9
    assert catalog.for_device(measured, "cuda", 16)["memory_gb"] == 5.3
    # Cloning models have no such fallback.
    cloning = catalog.for_device({**model, "task": "tts"}, "cpu", 8.6)
    assert catalog.fit(cloning, "cpu", 8.6)["state"] == "wont_fit"


@pytest.mark.parametrize(
    ("params", "kind", "measured", "key"),
    [
        (808_878_080, "F16", 5.45, "memory_cpu_gb"),
        (1_543_490_560, "F16", 10.02, "memory_cpu_gb"),
        (808_878_080, "F32", 4.32, "memory_cpu_gb"),
        (1_543_490_560, "F16", 6.81, "memory_cpu16_gb"),
        (2_038_052_480, "BF16", 5.97, "memory_cpu16_gb"),
    ],
)
def test_memory_estimate_is_close_to_measurements(params, kind, measured, key):
    estimate = catalog._memory(params, {kind: params})[key]
    assert measured * 0.84 <= estimate <= measured * 1.1
