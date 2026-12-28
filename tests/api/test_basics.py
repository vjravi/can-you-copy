from dataclasses import replace

import httpx

from cyc import catalog, system
from tests.conftest import wav_bytes


def test_system(client):
    info = client.get("/api/system").json()
    assert info["accelerator"] == "cpu" and info["gpu_memory_gb"] is None
    assert [x["code"] for x in info["languages"]] == ["en", "de", "fr", "es", "it", "pt"]
    assert info["has_hf_token"] is False and info["memory_total_gb"] > 0


def test_says_when_a_gpu_is_not_used(client, monkeypatch, tmp_path):
    assert client.get("/api/system").json()["gpu_unused"] is False
    monkeypatch.setattr(system, "_NVIDIA_DRIVER", tmp_path)
    assert client.get("/api/system").json()["gpu_unused"] is True
    assert system.gpu_unused("cuda") is False


def test_prompts(client):
    for language in ("en", "de", "fr", "es", "it", "pt"):
        body = client.get(f"/api/prompts?language={language}").json()
        assert body["language"] == language and len(body["sentences"]) == 5
    assert client.get("/api/prompts?language=xx").status_code == 404
    assert client.get("/api/prompts?language=../../x").status_code == 404


def test_prompts_avoid_what_was_recorded_and_follow_the_file(client, tmp_path):
    folder = tmp_path / "sentences"
    folder.mkdir()
    app = client.app
    app.state.settings = replace(app.state.settings, sentences_dir=folder)
    assert "sentences/de.txt" in client.get("/api/prompts?language=de").json()["detail"]
    lines = [
        f"Übung {word} macht Spaß." for word in ("eins", "zwei", "drei", "vier", "fünf", "sechs")
    ]
    (folder / "de.txt").write_text("\ufeff# Kommentar\r\n\r\n" + "\r\n".join(lines), "utf-8")

    person = client.post("/api/characters", json={"name": "A"}).json()["id"]
    made = client.post(
        "/api/sets", json={"character_id": person, "language": "de", "source": "record"}
    ).json()
    client.post(
        f"/api/sets/{made['id']}/clips",
        files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
        data={"transcript": lines[2], "position": "0"},
    ).raise_for_status()
    url = f"/api/prompts?language=de&character_id={person}"
    assert set(client.get(url).json()["sentences"]) == {*lines} - {lines[2]}
    params = {"language": "de", "shown": lines[:1]}
    for _ in range(10):
        assert lines[0] not in client.get("/api/prompts", params=params).json()["sentences"]
    (folder / "de.txt").write_text(lines[0], "utf-8")
    assert client.get(url).json()["sentences"] == [lines[0]]


def test_host_and_origin_checks(client):
    assert client.get("/api/system", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/", headers={"Host": "evil.example:8000"}).status_code == 403
    assert client.get("/api/system", headers={"Host": "localhost:8000"}).status_code == 200
    assert client.get("/api/system", headers={"Host": "[::1]:8000"}).status_code == 200
    for origin in ("https://evil.example", "null", "http://testserver:9999"):
        response = client.post("/api/characters", json={"name": "x"}, headers={"Origin": origin})
        assert response.status_code == 403, origin
    same = client.post(
        "/api/characters", json={"name": "x"}, headers={"Origin": "http://testserver"}
    )
    assert same.status_code == 201


def test_security_headers_and_static_files(client):
    page = client.get("/")
    assert page.status_code == 200 and "Can You Copy" in page.text
    policy = page.headers["content-security-policy"]
    assert "default-src 'self'" in policy and "unsafe" not in policy
    assert page.headers["x-content-type-options"] == "nosniff"
    assert client.get("/docs").status_code == 404
    assert client.get("/..%2f..%2fpyproject.toml").status_code == 404


def test_errors_are_sentences(client):
    response = client.post("/api/characters", json={"name": "  "})
    assert response.status_code == 422 and isinstance(response.json()["detail"], str)
    assert client.patch("/api/characters/nope", json={}).json()["detail"].startswith("That")


def test_characters(api, client):
    character = api.character(consent=False, name="Narrator")
    assert character["set_count"] == 0 and character["consent"] is False
    changed = client.patch(f"/api/characters/{character['id']}", json={"consent": True}).json()
    assert changed["consent"] is True and changed["name"] == "Narrator"
    assert client.post("/api/characters", json={"name": "x", "color": "red"}).status_code == 422
    assert client.delete(f"/api/characters/{character['id']}").status_code == 204
    assert client.get("/api/characters").json() == []


def test_sets_and_clips(api, client, settings):
    created = api.set(["Grüße aus München.", "Zweiter Satz."])
    assert created["clip_count"] == 2 and created["duration_s"] == 8.0
    first = created["clips"][0]
    audio = client.get(first["audio_url"])
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"
    peaks = client.get(f"/api/clips/{first['id']}/peaks?n=50").json()
    assert len(peaks["peaks"]) == 50 and max(peaks["peaks"]) == 1.0
    assert peaks["duration_s"] == 4.0
    patched = client.patch(f"/api/clips/{first['id']}", json={"transcript": " Neu. "}).json()
    assert patched["transcript"] == "Neu."

    replaced = api.add_clip(created["id"], 0, "Ersetzt.", wav_bytes(2)).json()
    again = client.get(f"/api/sets/{created['id']}").json()
    assert [c["id"] for c in again["clips"]] == [replaced["id"], created["clips"][1]["id"]]
    assert client.get(first["audio_url"]).status_code == 404

    files = sorted(p.name for p in (settings.data_dir / "audio" / created["id"]).iterdir())
    assert len(files) == 4 and not any("evil" in name for name in files)
    assert client.delete(f"/api/clips/{replaced['id']}").status_code == 204
    assert client.delete(f"/api/sets/{created['id']}").status_code == 204
    assert not (settings.data_dir / "audio" / created["id"]).exists()


def test_upload_limits(api, client, settings):
    created = api.set([])
    bad = api.add_clip(created["id"], 0, "x", b"not audio at all")
    assert bad.status_code == 400 and "audio" in bad.json()["detail"]
    long = api.add_clip(created["id"], 0, "x", wav_bytes(61, rate=8000))
    assert long.status_code == 400 and "60 seconds" in long.json()["detail"]
    assert api.add_clip(created["id"], 0, "   ").status_code in (400, 422)
    assert api.add_clip(created["id"], 11, "x").status_code == 422
    huge = client.post(
        f"/api/sets/{created['id']}/clips",
        content=b"x",
        headers={"Content-Length": str(60 * 1024 * 1024), "Content-Type": "multipart/form-data"},
    )
    assert huge.status_code == 413
    for i in range(10):
        assert api.add_clip(created["id"], i, "x", wav_bytes(0.5)).status_code == 201
    assert api.add_clip(created["id"], 10, "x", wav_bytes(0.5)).status_code == 409
    assert len(list((settings.data_dir / "audio" / created["id"]).iterdir())) == 20


def test_playlists_cannot_read_other_files(api, tmp_path):
    secret = tmp_path / "secret.wav"
    secret.write_bytes(wav_bytes(1))
    created = api.set([])
    for playlist in (
        f"#EXTM3U\n#EXTINF:1,\nfile://{secret}\n#EXT-X-ENDLIST\n",
        f"ffconcat version 1.0\nfile '{secret}'\n",
    ):
        assert api.add_clip(created["id"], 0, "x", playlist.encode()).status_code == 400


def test_model_list(client):
    models = client.get("/api/models?task=asr&language=de").json()
    assert models and all(m["task"] == "asr" for m in models)
    assert not any("Musci" in m["id"] for m in models)
    assert all(m["downloaded"] is False for m in models)
    assert client.get("/api/models/refresh").json() == {"fetched_at": None, "sort": None}


def test_add_refresh_and_remove_models(client, monkeypatch):
    info = {
        "id": "acme/whisper-de",
        "sha": "b" * 40,
        "config": {"architectures": ["WhisperForConditionalGeneration"]},
        "cardData": {"license": "cc-by-nc-4.0"},
        "siblings": [{"rfilename": "model.safetensors"}],
    }

    def handler(request):
        if request.url.path == "/api/models":
            asr = request.url.params["pipeline_tag"] == "automatic-speech-recognition"
            return httpx.Response(200, json=[info] if asr else [])
        if request.url.path == "/api/models/acme/whisper-de":
            return httpx.Response(200, json=info)
        return httpx.Response(404)

    monkeypatch.setattr(
        catalog, "http_client", lambda _: httpx.Client(transport=httpx.MockTransport(handler))
    )
    added = client.post("/api/models", json={"id": "acme/whisper-de", "task": "asr"}).json()
    assert (
        added["license"] == "CC-BY-NC-4.0"
        and added["restricted"] is True
        and added["status"] == "compatible"
    )
    assert added["params"] is None and added["memory_gb"] is None
    assert added["fit"]["state"] == "unknown" and added["recommended"] is False
    refreshed = client.post("/api/models/refresh", json={"sort": "likes", "limit": 3}).json()
    assert refreshed["updated"] == 1 and refreshed["added"] == 0
    assert client.get("/api/models/refresh").json()["sort"] == "likes"
    missing = client.post("/api/models", json={"id": "acme/none", "task": "asr"})
    assert missing.status_code == 404
    assert client.post("/api/models", json={"id": "../x", "task": "asr"}).status_code == 400
    assert client.post("/api/models/refresh", json={"limit": 51}).status_code == 422
    assert client.delete("/api/models?id=openai/whisper-tiny").status_code == 409
    assert client.delete("/api/models?id=acme/whisper-de").status_code == 204
    assert client.delete("/api/models?id=acme/whisper-de").status_code == 404
