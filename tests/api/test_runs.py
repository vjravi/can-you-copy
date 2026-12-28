import json

import pytest
from fastapi.testclient import TestClient

from cyc import catalog, prompts
from cyc.db import new_id
from tests.conftest import REPO, Api, wav_bytes

WHISPER = "openai/whisper-tiny"
QWEN = "Qwen/Qwen3-ASR-0.6B-hf"
TTS = ["Qwen/Qwen3-TTS-12Hz-0.6B-Base", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"]
SENTENCES = [
    "Bitte schicken Sie mir die Unterlagen noch vor Donnerstagnachmittag.",
    "Die Geschwindigkeitsbegrenzung auf der Straße gilt erst ab morgen früh.",
]


@pytest.fixture(autouse=True)
def roomy(monkeypatch):
    monkeypatch.setattr(catalog.system, "memory_gb", lambda: (64.0, 60.0))


def test_recognition_run(api, client):
    created = api.set(SENTENCES)
    response = api.start(created["id"], [WHISPER, QWEN])
    assert response.status_code == 201, response.text
    assert response.json()["status"] in ("queued", "running")
    run = api.wait(response.json()["id"])
    assert run["status"] == "done", [j["message"] for j in run["jobs"]]
    assert run["model_count"] == 2 and run["best"]["name"] and run["clone_count"] == 0
    assert [c["reference"] for c in run["clips"]] == SENTENCES
    assert run["started_at"] and run["stage"] is None and run["error"] is None
    whisper, qwen = run["jobs"]
    assert whisper["model"] == {
        "id": WHISPER,
        "name": "Whisper tiny",
        "license": "Apache-2.0",
        "confidence": "derived",
        "boundaries": "native",
    }
    metrics = whisper["metrics"]
    assert metrics["ref_words"] == 19 and metrics["device"] == "cpu"
    assert metrics["wer_low"] <= metrics["wer"] <= metrics["wer_high"]
    assert metrics["audio_s"] == 8.0 and 0 < metrics["mean_confidence"] <= 1
    assert metrics["language_correct"] is None
    assert qwen["metrics"]["mean_confidence"] is None
    for job in run["jobs"]:
        for clip in job["result"]["clips"]:
            assert all(w["aligned"] for w in clip["words"])
    assert whisper["result"]["clips"][0]["words"][0]["native"]
    assert qwen["result"]["clips"][0]["words"][0]["native"] is None
    listed = client.get(f"/api/runs?character_id={run['character']['id']}").json()
    assert [r["id"] for r in listed] == [run["id"]]


def test_detect_mode_and_frozen_history(api, client):
    created = api.set(SENTENCES)
    run = api.wait(api.start(created["id"], [WHISPER], language_mode="detect").json()["id"])
    job = run["jobs"][0]
    # The fake model reports German only for sentences with umlauts; the first has none.
    assert [c["language"] for c in job["result"]["clips"]] == ["en", "de"]
    assert job["metrics"]["language_correct"] is False
    first = run["clips"][0]
    client.patch(f"/api/clips/{first['id']}", json={"transcript": "Ganz anders"})
    api.add_clip(created["id"], 0, "Neu aufgenommen", wav_bytes(1))
    after = client.get(f"/api/runs/{run['id']}").json()
    assert after["clips"][0]["reference"] == SENTENCES[0]
    assert client.get(first["audio_url"]).status_code == 200
    assert client.delete(f"/api/runs/{run['id']}").status_code == 204
    assert client.get(f"/api/runs/{run['id']}").status_code == 404
    assert client.get(first["audio_url"]).status_code == 404


def test_blind_cloning_flow(api, client):
    created = api.set(SENTENCES)
    run = api.wait(api.start(created["id"], [WHISPER, *TTS]).json()["id"])
    assert run["status"] == "done", [j["message"] for j in run["jobs"]]
    assert run["clone_count"] == 2
    for job in run["jobs"][1:]:
        assert job["task"] == "tts" and job["status"] == "done"
        assert job["metrics"] is None and job["result"] is None

    body = client.get(f"/api/runs/{run['id']}/clones").json()
    assert body["revealed"] is False and body["text"] not in SENTENCES
    assert body["reference_clip_id"] == run["clips"][-1]["id"]
    assert [c["label"] for c in body["clones"]] == ["Voice A", "Voice B"]
    hidden = {"model", "similarity", "misheard", "realtime_factor"}
    assert not any(hidden & set(c) for c in body["clones"])
    export = client.get(f"/api/runs/{run['id']}/export.json").json()
    assert not any(hidden & set(c) for c in export["clones"]["clones"])

    clone = body["clones"][0]
    assert client.get(clone["audio_url"]).content[:4] == b"RIFF"
    assert client.get(f"/api/clones/{clone['id']}/peaks?n=20").json()["peaks"]
    assert client.post(f"/api/runs/{run['id']}/reveal").status_code == 409
    score = {"like_me": 4, "natural": 3, "overall": 5, "notes": "sehr gut"}
    assert client.put(f"/api/clones/{clone['id']}/rating", json=score).status_code == 200
    assert client.post(f"/api/runs/{run['id']}/reveal").status_code == 409
    bad = client.put(f"/api/clones/{clone['id']}/rating", json={**score, "natural": 6})
    assert bad.status_code == 422
    client.put(f"/api/clones/{body['clones'][1]['id']}/rating", json=score)

    revealed = client.post(f"/api/runs/{run['id']}/reveal").json()
    assert revealed["revealed"] is True
    assert {c["model"]["id"] for c in revealed["clones"]} == set(TTS)
    for c in revealed["clones"]:
        assert 0 < c["similarity"] < 1 and c["misheard"] >= 0 and c["realtime_factor"] >= 0
        assert c["rating"] == score
    assert client.put(f"/api/clones/{clone['id']}/rating", json=score).status_code == 409
    jobs = client.get(f"/api/runs/{run['id']}").json()["jobs"]
    assert all(j["metrics"] for j in jobs)


def test_cloning_needs_consent(api):
    created = api.set(SENTENCES, consent=False)
    response = api.start(created["id"], [TTS[0]])
    assert response.status_code == 409 and "permission" in response.json()["detail"]


def test_run_validation(api, client, monkeypatch):
    created = api.set(SENTENCES)
    assert api.start(created["id"], ["acme/unknown"]).status_code == 400
    assert api.start(created["id"], []).status_code == 422
    musci = api.start(created["id"], ["Musci-research/Musci-ASR-qwen-1019-hf"])
    assert musci.status_code == 400 and "German" in musci.json()["detail"]
    empty = api.set([])
    assert api.start(empty["id"], [WHISPER]).status_code == 409
    monkeypatch.setattr(catalog.system, "memory_gb", lambda: (4.0, 3.0))
    big = "openai/whisper-large-v3"
    assert api.start(created["id"], [big]).status_code == 409
    forced = api.start(created["id"], [big], override_fit=True)
    assert forced.status_code == 201
    api.wait(forced.json()["id"])


def test_restricted_license_must_be_accepted(api, app):
    model = {**catalog.get(app.state.db, WHISPER), "id": "acme/nc", "origin": "huggingface"}
    model["restricted"] = True
    with app.state.db.connect() as con:
        catalog._save(con, model)
    created = api.set(SENTENCES)
    assert api.start(created["id"], ["acme/nc"]).status_code == 409
    accepted = api.start(created["id"], ["acme/nc"], accepted_licenses=["acme/nc"])
    assert accepted.status_code == 201
    api.wait(accepted.json()["id"])


def stub_worker(folder, body):
    """A worker that misbehaves in a chosen way."""
    package = folder / "cyc_worker"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "__main__.py").write_text("import json, os, signal, sys, time\n" + body)
    # The app only offers models whose adapter and environment files exist.
    for kind, pattern in (("cyc_worker/adapters", "*.py"), ("envs", "*.txt")):
        (folder / kind).mkdir(exist_ok=True)
        for file in (REPO / "worker" / kind).glob(pattern):
            (folder / kind / file.name).touch()
    return folder


def run_with_worker(settings, tmp_path, body, then=None):
    from dataclasses import replace

    from cyc.main import create_app

    worker = stub_worker(tmp_path / "stub", body)
    with TestClient(create_app(replace(settings, worker_dir=worker))) as client:
        api = Api(client)
        run_id = api.start(api.set(SENTENCES)["id"], [WHISPER, QWEN]).json()["id"]
        if then:
            then(client, run_id)
        return api.wait(run_id)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("os.kill(os.getpid(), signal.SIGKILL)", "ran out of memory"),
        (
            "print(json.dumps({'event':'error','kind':'download','message':'No network.'}))",
            "No network.",
        ),
        ("print('boom trace', file=sys.stderr); sys.exit(1)", "boom trace"),
    ],
)
def test_failures_become_readable_messages(settings, tmp_path, body, expected):
    run = run_with_worker(settings, tmp_path, body)
    assert run["status"] == "failed" and run["best"] is None
    for job in run["jobs"]:
        assert job["status"] == "failed" and expected in job["message"]
        assert job["metrics"] is None


def test_cancel_kills_the_worker(settings, tmp_path):
    def cancel(client, run_id):
        import time

        for _ in range(200):
            run = client.get(f"/api/runs/{run_id}").json()
            if run["jobs"][0]["stage"] == "running":
                break
            time.sleep(0.05)
        assert client.post(f"/api/runs/{run_id}/cancel").status_code == 200

    body = (
        "print(json.dumps({'event':'stage','stage':'running','progress':0,'message':'x'}),"
        " flush=True)\ntime.sleep(60)"
    )
    run = run_with_worker(settings, tmp_path, body, cancel)
    assert run["status"] == "cancelled"
    assert [j["status"] for j in run["jobs"]] == ["cancelled", "cancelled"]


def test_alignment_failure_does_not_fail_jobs(settings, tmp_path, app):
    body = """
from pathlib import Path
request = json.loads(Path(sys.argv[2]).read_text())
if request['task'] == 'align':
    sys.exit(1)
clips = [{'clip_id': c['id'], 'text': c['transcript'], 'language': None, 'inference_s': 0.1,
          'words': [{'text': w, 'start': None, 'end': None, 'confidence': None, 'tokens': None}
                    for w in c['transcript'].split()]} for c in request['clips']]
out = Path(request['out_dir']) / 'result.json'
out.write_text(json.dumps({'load_s': 1, 'peak_memory_gb': None, 'clips': clips}))
print(json.dumps({'event': 'result', 'path': str(out)}))
"""
    run = run_with_worker(settings, tmp_path, body)
    assert run["status"] == "done"
    for job in run["jobs"]:
        assert job["status"] == "done" and job["metrics"]["wer"] == 0
        assert job["metrics"]["peak_memory_gb"] is None
        assert job["result"]["clips"][0]["words"][0]["aligned"] is None


def test_restart_fails_running_jobs_and_resumes_queued_ones(settings):
    from cyc.main import create_app

    with TestClient(create_app(settings)) as client:
        api = Api(client)
        created = api.set(SENTENCES)
        first = api.wait(api.start(created["id"], [WHISPER, QWEN]).json()["id"])
    app = create_app(settings)
    with app.state.db.connect() as con:  # as if the app had died mid-run
        con.execute("UPDATE runs SET status = 'running'")
        con.execute("UPDATE jobs SET status = 'running' WHERE position = 0")
        con.execute("UPDATE jobs SET status = 'queued', metrics = NULL WHERE position = 1")
    with TestClient(app) as client:
        run = Api(client).wait(first["id"])
    assert run["status"] == "done"
    assert [j["status"] for j in run["jobs"]] == ["failed", "done"]


def test_deleting_a_character_removes_everything(api, client, settings):
    created = api.set(SENTENCES)
    run = api.wait(api.start(created["id"], [WHISPER, TTS[0]]).json()["id"])
    clone = client.get(f"/api/runs/{run['id']}/clones").json()["clones"][0]
    assert client.delete(f"/api/characters/{run['character']['id']}").status_code == 204
    for url in (f"/api/runs/{run['id']}", clone["audio_url"], f"/api/sets/{created['id']}"):
        assert client.get(url).status_code == 404
    assert not list((settings.data_dir / "audio").iterdir())
    assert not list((settings.data_dir / "runs").iterdir())


def test_run_reports_what_happens_after_the_jobs(api, app, monkeypatch):
    seen = []
    original = app.state.runner._worker

    def spy(run_id, task, *args, **kwargs):
        with app.state.db.connect() as con:
            stage = con.execute("SELECT stage FROM runs WHERE id = ?", (run_id,)).fetchone()[0]
        seen.append((task, stage))
        return original(run_id, task, *args, **kwargs)

    monkeypatch.setattr(app.state.runner, "_worker", spy)
    created = api.set(SENTENCES)
    run = api.wait(api.start(created["id"], [WHISPER, TTS[0]]).json()["id"])
    assert run["stage"] is None
    assert seen == [
        ("asr", None),
        ("tts", None),
        ("align", "aligning"),
        ("similarity", "comparing_voices"),
        ("asr", "comparing_voices"),
    ]


def test_request_file_follows_the_protocol(api, settings):
    created = api.set(SENTENCES)
    run = api.wait(api.start(created["id"], [WHISPER, TTS[0]]).json()["id"])
    folder = settings.data_dir / "runs" / run["id"]
    requests = {
        json.loads(p.read_text())["task"]: json.loads(p.read_text())
        for p in sorted(folder.glob("*/request.json")) + sorted(folder.glob("judge/*/request.json"))
    }
    assert set(requests) == {"asr", "tts", "align", "similarity"}
    tts = requests["tts"]
    assert tts["adapter"] == "fake" and tts["language"] == "de" and len(tts["clips"]) == 1
    assert tts["clips"][0]["id"] == run["clips"][0]["id"]
    assert tts["synth"][0]["text"] in prompts.for_clones(REPO / "sentences", "de")
    assert tts["model"]["files"] and len(tts["model"]["revision"]) == 40
    assert len(new_id()) == 12


def test_exports(api, client):
    created = api.set(SENTENCES)
    run = api.wait(api.start(created["id"], [WHISPER, TTS[0]]).json()["id"])
    response = client.get(f"/api/runs/{run['id']}/export.json")
    assert "attachment" in response.headers["content-disposition"]
    body = response.json()
    assert set(body["system"]) == {"accelerator", "gpu_memory_gb", "memory_total_gb"}
    assert "audio_url" not in response.text and '"path"' not in response.text
    assert body["run"]["jobs"][0]["metrics"]["wer"] is not None
    pdf = client.get(f"/api/runs/{run['id']}/export.pdf")
    assert pdf.headers["content-type"] == "application/pdf" and pdf.content.startswith(b"%PDF")
    assert client.get("/api/runs/nothing/export.pdf").status_code == 404
