"""Regressions found in code review."""

import io
import sqlite3
import time
import wave
from array import array
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from cyc import catalog, envs
from cyc.db import Database
from cyc.export import data
from cyc.main import create_app
from tests.api.test_runs import SENTENCES, TTS, WHISPER, stub_worker
from tests.conftest import Api


@pytest.fixture(autouse=True)
def roomy(monkeypatch):
    monkeypatch.setattr(catalog.system, "memory_gb", lambda: (64.0, 60.0))


def loudness(content: bytes) -> float:
    """RMS of the 20 ms frames that are not silence."""
    with wave.open(io.BytesIO(content), "rb") as w:
        samples = array("h", w.readframes(w.getnframes()))
    powers = [sum(s * s for s in samples[i : i + 480]) / 480 for i in range(0, len(samples), 480)]
    loud = [p for p in powers if p > max(powers) * 1e-4]
    return (sum(loud) / len(loud)) ** 0.5


def test_clone_audio_gives_nothing_away(api, client, settings):
    created = api.set(SENTENCES)
    run = api.wait(api.start(created["id"], [WHISPER, *TTS]).json()["id"])
    body = client.get(f"/api/runs/{run['id']}/clones").json()
    recorded = {c["transcript"] for c in client.get(f"/api/runs/{run['id']}").json()["clips"]}
    assert body["text"] not in recorded and body["reference_text"] in recorded
    responses = [client.get(c["audio_url"]) for c in body["clones"]]
    reference = client.get(body["reference_audio_url"])
    assert len({r.headers["last-modified"] for r in responses}) == 1
    for response in (*responses, reference):
        with wave.open(io.BytesIO(response.content), "rb") as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (24000, 1, 2)
            frames = w.getnframes()
        assert len(response.content) == 44 + 2 * frames  # header and samples, no metadata
        assert response.headers["cache-control"] == "no-store"
        assert "content-disposition" not in response.headers
    levels = [loudness(r.content) for r in (*responses, reference)]
    assert max(levels) / min(levels) < 1.05
    assert reference.headers["last-modified"] == responses[0].headers["last-modified"]
    partial = client.get(body["clones"][0]["audio_url"], headers={"Range": "bytes=0-99"})
    assert partial.status_code == 206 and len(partial.content) == 100
    # The models' own files stay as they were, for similarity.
    originals = list((settings.data_dir / "runs" / run["id"]).glob("*/*.wav"))
    with wave.open(str(next(p for p in originals if p.stem == body["clones"][0]["id"]))) as w:
        assert w.getframerate() == 16000
    jobs = client.get(f"/api/runs/{run['id']}").json()["jobs"]
    for job in jobs[1:]:
        assert not {"started_at", "finished_at"} & set(job)
        assert (job["metrics"], job["result"], job["message"], job["stage"]) == (None,) * 4


def test_health_reports_a_dead_runner(client, app):
    app.state.runner.stop()
    response = client.get("/api/system")
    assert response.status_code == 503 and "Restart" in response.json()["detail"]


def test_runner_survives_database_errors(api, client, app, monkeypatch):
    runner = app.state.runner
    created = api.set(SENTENCES)

    def full(*args, **kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    with monkeypatch.context() as broken:
        broken.setattr(runner, "_update_job", full)
        broken.setattr(runner, "_fail_run", full)
        first = api.start(created["id"], [WHISPER]).json()
        time.sleep(1.5)
        assert runner.alive()
        assert client.get("/api/system").status_code == 200
    # Once the disk has room again the broken run is closed and new ones work.
    assert api.wait(first["id"])["status"] == "failed"
    assert api.wait(api.start(created["id"], [WHISPER]).json()["id"])["status"] == "done"


def test_withdrawn_consent_stops_queued_cloning(api, client, app):
    created = api.set(SENTENCES)
    app.state.runner.stop()
    run = api.start(created["id"], [WHISPER, TTS[0]]).json()
    client.patch(f"/api/characters/{run['character']['id']}", json={"consent": False})
    app.state.runner.start()
    done = api.wait(run["id"])
    assert done["clone_count"] == 0
    assert done["jobs"][0]["status"] == "done"
    assert done["jobs"][1]["status"] == "failed" and "Permission" in done["jobs"][1]["message"]


def test_cancel_survives_a_restart(settings):
    app = create_app(settings)
    with TestClient(app) as client:
        api = Api(client)
        created = api.set(SENTENCES)
        app.state.runner.stop()
        run = api.start(created["id"], [WHISPER, TTS[0]]).json()
        # The app dies after the cancel request and before the worker is gone.
        with app.state.db.connect() as con:
            con.execute("UPDATE runs SET status = 'running' WHERE id = ?", (run["id"],))
            con.execute("UPDATE jobs SET status = 'running' WHERE position = 0")
        app.state.runner.current = run["id"]
        app.state.runner.cancel(run["id"])
    with TestClient(create_app(settings)) as client:
        after = Api(client).wait(run["id"])
    assert after["status"] == "cancelled"
    assert [j["status"] for j in after["jobs"]] == ["cancelled", "cancelled"]


def test_export_messages_have_no_logs_or_paths(settings, tmp_path):
    body = (
        "print(json.dumps({'event':'error','kind':'crash',"
        "'message':'OSError: cannot open /data/hf/hub/x and \\'/srv/worker/a.py\\''}))\n"
        "print('Traceback /home/someone/secret.py', file=sys.stderr)"
    )
    worker = stub_worker(tmp_path / "stub", body)
    app = create_app(replace(settings, worker_dir=worker))
    with TestClient(app) as client:
        api = Api(client)
        run = api.wait(api.start(api.set(SENTENCES)["id"], [WHISPER]).json()["id"])
        assert "secret.py" in run["jobs"][0]["message"]  # the screen keeps the log
        message = data.report(app.state.db, run["id"])["run"]["jobs"][0]["message"]
    assert message.startswith("OSError: cannot open")
    assert "/" not in message and "secret" not in message and "\n" not in message


def test_token_reaches_workers_but_not_installs(settings, tmp_path, monkeypatch):
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "SOME_SECRET"):
        monkeypatch.setenv(name, "hf_secret")
    seen = []

    def fake_run(command, env, *args):
        seen.append(env)
        if command[1] == "venv":
            envs.Path(command[-1], "bin").mkdir(parents=True)
        return 0

    with monkeypatch.context() as faked:
        faked.setattr(envs.process, "run", fake_run)
        faked.setattr(envs.shutil, "which", lambda _: "uv")
        real = replace(settings, hf_token="hf_secret")
        envs.ensure(real, "main", lambda: False, lambda *_: None, 5)
    assert len(seen) == 2
    for env in seen:
        assert "PATH" in env and "hf_secret" not in env.values()

    body = (
        "r = json.loads(open(sys.argv[2]).read())\n"
        "print(json.dumps({'event':'error','kind':'access','message':"
        "','.join(sorted(k for k, v in os.environ.items() if v in ('hf_secret', 'tok')))}))"
    )
    worker = stub_worker(tmp_path / "stub", body)
    with TestClient(create_app(replace(settings, worker_dir=worker, hf_token="tok"))) as client:
        api = Api(client)
        run = api.wait(api.start(api.set(SENTENCES)["id"], [WHISPER]).json()["id"])
    assert run["jobs"][0]["message"] == "HF_TOKEN"


def test_missing_adapter_or_env_is_unsupported(client):
    models = {m["id"]: m for m in client.get("/api/models").json()}
    worker = client.app.state.settings.worker_dir
    for model in models.values():
        present = (worker / "cyc_worker" / "adapters" / f"{model['adapter']}.py").is_file() and (
            worker / "envs" / f"{model['env']}.txt"
        ).is_file()
        if not present:
            assert model["status"] == "unsupported" and not model["recommended"], model["id"]


def test_disk_check_counts_software_and_aligner(settings):
    from cyc.api.runs import required_gb

    db = Database(settings.db_path)
    db.migrate()
    catalog.sync_bundled(db)
    stored = {m["id"]: m for m in catalog.load(db)}
    real = replace(settings, fake_models=False)
    tiny, tts = stored[WHISPER], stored[TTS[0]]
    nano = stored["CohereLabs/cohere-transcribe-2.0-nano"]
    # A cloning model alone still downloads the aligner and two environments.
    need = required_gb(real, [tts], stored)
    assert need == pytest.approx(tts["download_gb"] + nano["download_gb"] + 2 * 2.0)
    assert required_gb(real, [tiny, nano], stored) == pytest.approx(
        tiny["download_gb"] + nano["download_gb"] + 2.0
    )
    assert required_gb(replace(real, accel="cuda"), [tiny], stored) > 7


def test_download_hides_the_model_until_the_reveal(api, client):
    run = api.wait(api.start(api.set(SENTENCES)["id"], TTS).json()["id"])
    clones = client.get(f"/api/runs/{run['id']}/clones").json()["clones"]
    clone = clones[0]
    before = client.get(f"/api/clones/{clone['id']}/download")
    label = clone["label"].lower().replace(" ", "-")
    assert f'filename="can-you-copy-{label}.wav"' in before.headers["content-disposition"]
    assert before.content == client.get(clone["audio_url"]).content
    for c in clones:
        scores = {"like_me": 3, "natural": 3, "overall": 3}
        client.put(f"/api/clones/{c['id']}/rating", json=scores)
    revealed = client.post(f"/api/runs/{run['id']}/reveal").json()["clones"]
    name = next(c["model"]["name"] for c in revealed if c["id"] == clone["id"])
    after = client.get(f"/api/clones/{clone['id']}/download")
    assert name.split()[0].lower() in after.headers["content-disposition"]
    assert after.content != before.content  # the model's own file
    assert client.get("/api/clones/nope/download").status_code == 404
