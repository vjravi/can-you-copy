"""Runs and clones as the API and the exports show them."""

import json

from cyc.api.sets import clip_json
from cyc.catalog import license_name

JOB_MODEL_FIELDS = ("id", "name", "license", "confidence", "boundaries")
ACTIVE = ("queued", "running")

RUN_SELECT = (
    "SELECT r.*, c.name AS character_name, c.color AS character_color "
    "FROM runs r JOIN characters c ON c.id = r.character_id"
)


def job_model(job) -> dict:
    model = json.loads(job["model"])
    shown = {k: model.get(k) for k in JOB_MODEL_FIELDS}
    shown["license"] = license_name(shown["license"])
    return shown


def jobs_of(con, run_id: str) -> list:
    return con.execute(
        "SELECT * FROM jobs WHERE run_id = ? ORDER BY position", (run_id,)
    ).fetchall()


def summary(run, jobs: list) -> dict:
    scored = []
    for job in jobs:
        if job["task"] == "asr" and job["status"] == "done":
            wer = json.loads(job["metrics"])["wer"]
            if wer is not None:
                scored.append({"name": job_model(job)["name"], "wer": wer})
    return {
        "id": run["id"],
        "character": {
            "id": run["character_id"],
            "name": run["character_name"],
            "color": run["character_color"],
        },
        "language": run["language"],
        "status": run["status"],
        "created_at": run["created_at"],
        "finished_at": run["finished_at"],
        "model_count": len(jobs),
        "best": min(scored, key=lambda s: s["wer"]) if scored else None,
    }


def _job_json(job, revealed: bool) -> dict:
    hidden = job["task"] == "tts" and not revealed
    return {
        "id": job["id"],
        "model": job_model(job),
        "task": job["task"],
        "status": job["status"],
        "stage": job["stage"],
        "progress": job["progress"],
        "message": job["message"],
        "metrics": None if hidden or not job["metrics"] else json.loads(job["metrics"]),
        "result": None if hidden or not job["result"] else json.loads(job["result"]),
    }


def run_json(con, run) -> dict:
    jobs = jobs_of(con, run["id"])
    clips = json.loads(run["snapshot"])["clips"]
    clone_count = 0
    if run["status"] not in ACTIVE:
        clone_count = con.execute(
            "SELECT COUNT(*) FROM clones WHERE run_id = ?", (run["id"],)
        ).fetchone()[0]
    return {
        **summary(run, jobs),
        "started_at": run["started_at"],
        "stage": run["stage"],
        "error": run["error"],
        "language_mode": run["language_mode"],
        "clips": [{**clip_json(c), "reference": c["transcript"]} for c in clips],
        "jobs": [_job_json(j, bool(run["revealed"])) for j in jobs],
        "revealed": bool(run["revealed"]),
        "clone_count": clone_count,
    }


def clones_json(con, run) -> dict:
    """Clones in label order. Nothing identifies the model until the reveal."""
    revealed = bool(run["revealed"])
    snapshot = json.loads(run["snapshot"])
    held_out = snapshot["clips"][-1]
    rows = []
    # While models are still running, the order clones appear in would give them away.
    if run["status"] not in ACTIVE:
        rows = con.execute(
            "SELECT k.*, j.model AS model, j.metrics AS metrics FROM clones k "
            "JOIN jobs j ON j.id = k.job_id WHERE k.run_id = ? ORDER BY k.label",
            (run["id"],),
        ).fetchall()
    clones = []
    for row in rows:
        clone = {
            "id": row["id"],
            "label": row["label"],
            "audio_url": f"/api/clones/{row['id']}/audio",
            "duration_s": row["duration_s"],
            "rating": {k: row[k] for k in ("like_me", "natural", "overall", "notes")},
        }
        if revealed:
            clone["model"] = job_model(row)
            clone["similarity"] = row["similarity"]
            clone["misheard"] = row["misheard"]
            clone["realtime_factor"] = json.loads(row["metrics"] or "{}").get("realtime_factor")
        clones.append(clone)
    return {
        "revealed": revealed,
        "reference_clip_id": held_out["id"],
        "reference_audio_url": f"/api/runs/{run['id']}/reference/audio",
        "reference_text": held_out["transcript"],
        "text": snapshot.get("clone_text") or held_out["transcript"],
        "clones": clones,
    }
