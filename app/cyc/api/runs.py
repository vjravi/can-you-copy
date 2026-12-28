import json
import os
import secrets
import shutil
import string
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from cyc import catalog, envs, prompts, system, views
from cyc.api import db_of, one, runner_of, settings_of
from cyc.config import LANGUAGES, Settings
from cyc.db import new_id, now
from cyc.runner import ALIGN_MODEL, remove_run_files

router = APIRouter()
MAX_MODELS = 20


class NewRun(BaseModel):
    set_id: str
    model_ids: list[str] = Field(min_length=1, max_length=MAX_MODELS)
    language_mode: Literal["set", "detect"] = "set"
    accepted_licenses: list[str] = []
    override_fit: bool = False  # start models that look too large for this machine


def _run_row(con, run_id: str):
    return one(con, f"{views.RUN_SELECT} WHERE r.id = ?", (run_id,), "run")


def required_gb(settings: Settings, chosen: list[dict], stored: dict[str, dict]) -> float:
    """What a run still has to download: models, the shared aligner and environments."""
    needed = {m["id"]: m for m in chosen}
    if ALIGN_MODEL in stored:
        needed[ALIGN_MODEL] = stored[ALIGN_MODEL]
    models = sum(
        m["download_gb"] or 0 for m in needed.values() if not catalog.is_downloaded(settings, m)
    )
    names = {m["env"] for m in needed.values()} | {"main"}
    missing = sum(not envs.is_installed(settings, name) for name in names)
    return models + missing * envs.SIZE_GB[settings.accel]


def _chosen_models(request: Request, body: NewRun, language: str, consent: bool) -> list[dict]:
    db, settings = db_of(request), settings_of(request)
    stored = {m["id"]: m for m in catalog.load(db)}
    capacity = catalog.capacity_gb(settings)
    chosen = []
    for model_id in dict.fromkeys(body.model_ids):
        model = stored.get(model_id)
        if model is None:
            raise HTTPException(400, f"{model_id} is not in the model list.")
        name = model["name"]
        if model["status"] == "unsupported" or not catalog.available(settings, model):
            raise HTTPException(400, f"{name} cannot be run by this app yet.")
        if model["languages"] is not None and language not in model["languages"]:
            raise HTTPException(400, f"{name} does not support {LANGUAGES[language]}.")
        if model["restricted"] and model_id not in body.accepted_licenses:
            raise HTTPException(409, f"Accept the license of {name} before using it.")
        if model["task"] == "tts" and not consent:
            raise HTTPException(409, "Confirm that you have permission to clone this voice first.")
        sized = catalog.for_device(model, settings.accel, capacity)
        fitness = catalog.fit(sized, settings.accel, capacity)
        if fitness["state"] == "wont_fit" and not body.override_fit:
            raise HTTPException(409, f"{name} will not fit. {fitness['reason']}")
        chosen.append(model)

    if not settings.fake_models:
        download = required_gb(settings, chosen, stored)
        free = system.disk_free_gb(settings.data_dir)
        if download > free:
            raise HTTPException(
                409,
                f"These models and their software need about {download:.1f} GB, "
                f"but only {free:g} GB of disk space is free.",
            )
    return sorted(chosen, key=lambda m: m["task"] != "asr")  # recognition first


def _keep_audio(data: Path, run_id: str, clips: list) -> list[dict]:
    """Copy the clips into the run, so later edits never change old results."""
    folder = data / "runs" / run_id / "clips"
    folder.mkdir(parents=True)
    kept = []
    for clip in clips:
        entry = {k: clip[k] for k in ("id", "position", "transcript", "duration_s")}
        for key, suffix in (("path", ".wav"), ("path_16k", ".16k.wav")):
            target = folder / (clip["id"] + suffix)
            try:
                os.link(data / clip[key], target)
            except OSError:
                shutil.copyfile(data / clip[key], target)
            entry[key] = str(target.relative_to(data))
        kept.append(entry)
    return kept


@router.post("/runs", status_code=201)
def create_run(body: NewRun, request: Request):
    db, settings = db_of(request), settings_of(request)
    with db.connect() as con:
        set_row = one(con, "SELECT * FROM sets WHERE id = ?", (body.set_id,), "set")
        character = one(
            con, "SELECT * FROM characters WHERE id = ?", (set_row["character_id"],), "character"
        )
        clips = con.execute(
            "SELECT * FROM clips WHERE set_id = ? ORDER BY position", (body.set_id,)
        ).fetchall()
        used = [
            r["text"]
            for r in con.execute(
                "SELECT k.text FROM clones k JOIN runs r ON r.id = k.run_id "
                "WHERE r.character_id = ? ORDER BY r.created_at",
                (character["id"],),
            )
        ]
    if not clips:
        raise HTTPException(409, "Add at least one recording before running a test.")
    models = _chosen_models(request, body, set_row["language"], bool(character["consent"]))

    # Random labels, so job order says nothing about which voice is which model.
    speakers = sum(m["task"] == "tts" for m in models)
    labels = [f"Voice {letter}" for letter in string.ascii_uppercase[:speakers]]
    secrets.SystemRandom().shuffle(labels)

    run_id = new_id()
    try:
        snapshot = {"clips": _keep_audio(settings.data_dir, run_id, clips)}
        if speakers:
            snapshot["clone_text"] = prompts.clone_sentence(
                prompts.for_clones(settings.sentences_dir, set_row["language"]),
                [c["transcript"] for c in clips],
                used,
            )
        total, _ = system.memory_gb()
        machine = {
            "accelerator": settings.accel,
            "gpu_memory_gb": system.gpu_memory_gb(settings.accel),
            "memory_total_gb": total,
        }
        with db.connect() as con:
            con.execute(
                "INSERT INTO runs (id, set_id, character_id, language, language_mode, status, "
                "snapshot, system, created_at) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?)",
                (
                    run_id,
                    body.set_id,
                    character["id"],
                    set_row["language"],
                    body.language_mode,
                    json.dumps(snapshot),
                    json.dumps(machine),
                    now(),
                ),
            )
            for position, model in enumerate(models):
                keys = (*views.JOB_MODEL_FIELDS, "adapter", "env", "revision", "files")
                job_model = {k: model.get(k) for k in keys}
                if model["task"] == "tts":
                    job_model["clone_label"] = labels.pop()
                con.execute(
                    "INSERT INTO jobs (id, run_id, model_id, task, position, status, model) "
                    "VALUES (?, ?, ?, ?, ?, 'queued', ?)",
                    (new_id(), run_id, model["id"], model["task"], position, json.dumps(job_model)),
                )
            result = views.run_json(con, _run_row(con, run_id))
    except BaseException:
        remove_run_files(settings, run_id)
        raise
    runner_of(request).wake()
    return result


@router.get("/runs")
def list_runs(request: Request, character_id: str | None = None):
    where, args = ("WHERE r.character_id = ?", (character_id,)) if character_id else ("", ())
    with db_of(request).connect() as con:
        rows = con.execute(
            f"{views.RUN_SELECT} {where} ORDER BY r.created_at DESC, r.rowid DESC", args
        ).fetchall()
        return [views.summary(r, views.jobs_of(con, r["id"])) for r in rows]


@router.get("/runs/{run_id}")
def get_run(run_id: str, request: Request):
    with db_of(request).connect() as con:
        con.execute("BEGIN")  # one consistent view while the runner writes
        return views.run_json(con, _run_row(con, run_id))


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str, request: Request):
    with db_of(request).connect() as con:
        _run_row(con, run_id)
    runner_of(request).cancel(run_id)
    return get_run(run_id, request)


@router.delete("/runs/{run_id}", status_code=204)
def delete_run(run_id: str, request: Request):
    db, runner = db_of(request), runner_of(request)
    with db.connect() as con:
        _run_row(con, run_id)
    runner.cancel(run_id)
    runner.wait_released(run_id)
    with db.connect() as con:
        con.execute("DELETE FROM runs WHERE id = ?", (run_id,))
    remove_run_files(settings_of(request), run_id)
