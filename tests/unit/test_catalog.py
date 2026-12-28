import json
import re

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


def test_small_machines_get_small_models(settings, db, monkeypatch):
    monkeypatch.setattr(catalog.system, "memory_gb", lambda: (8.0, 6.0))
    models = catalog.present(settings, catalog.load(db), "de")
    picked = [m for m in models if m["recommended"]]
    asr = [m for m in picked if m["task"] == "asr"]
    tts = [m for m in picked if m["task"] == "tts"]
    assert len(asr) == 5 and 1 <= len(tts) <= 3
    assert all(m["fit"]["state"] != "wont_fit" for m in picked)
    assert {m["adapter"] for m in asr} == {"whisper", "cohere_v2", "parakeet_tdt", "qwen3_asr"}
    assert all(m["languages"] is None or "de" in m["languages"] for m in picked)
    assert "files" not in models[0] and "memory_cpu_gb" not in models[0]
    assert set(next(m for m in models if m["evidence"])["evidence"]) == {"text", "url", "date"}


def test_downloaded_needs_the_workers_marker(settings, db):
    from dataclasses import replace

    from cyc_worker import download

    real = replace(settings, fake_models=False)
    model = catalog.get(db, "openai/whisper-tiny")
    assert not catalog.is_downloaded(real, model)
    source = download.__file__
    assert "json.dumps([repo, revision, allow])" in open(source).read()
