"""Sets and their clips."""

import re
import shutil
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, StringConstraints

from cyc import audio
from cyc.api import db_of, one, runner_of, settings_of
from cyc.config import LANGUAGES, Settings
from cyc.db import new_id, now
from cyc.runner import remove_run_files

router = APIRouter()
MAX_CLIPS = 10
MAX_TRANSCRIPT = 1000
Transcript = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TRANSCRIPT)
]


class NewSet(BaseModel):
    character_id: str
    language: str
    source: Literal["record", "upload"]
    name: Annotated[str, StringConstraints(strip_whitespace=True, max_length=80)] | None = None


class ClipChange(BaseModel):
    transcript: Transcript


SELECT = (
    "SELECT s.*, COUNT(c.id) AS clip_count, COALESCE(SUM(c.duration_s), 0) AS duration_s "
    "FROM sets s LEFT JOIN clips c ON c.set_id = s.id"
)


def delete_set_files(settings: Settings, set_id: str) -> None:
    shutil.rmtree(settings.data_dir / "audio" / Path(set_id).name, ignore_errors=True)


def clip_json(clip) -> dict:
    return {
        "id": clip["id"],
        "position": clip["position"],
        "transcript": clip["transcript"],
        "duration_s": clip["duration_s"],
        "audio_url": f"/api/clips/{clip['id']}/audio",
    }


def _set_json(row) -> dict:
    return {**dict(row), "duration_s": round(row["duration_s"], 3)}


def _get_set(con, set_id: str) -> dict:
    row = one(con, f"{SELECT} WHERE s.id = ? GROUP BY s.id", (set_id,), "set")
    clips = con.execute("SELECT * FROM clips WHERE set_id = ? ORDER BY position", (set_id,))
    return {**_set_json(row), "clips": [clip_json(c) for c in clips]}


@router.get("/sets")
def list_sets(request: Request, character_id: str | None = None):
    where, args = ("WHERE s.character_id = ?", (character_id,)) if character_id else ("", ())
    with db_of(request).connect() as con:
        rows = con.execute(
            f"{SELECT} {where} GROUP BY s.id ORDER BY s.created_at DESC, s.rowid DESC", args
        ).fetchall()
    return [_set_json(r) for r in rows]


@router.post("/sets", status_code=201)
def create_set(body: NewSet, request: Request):
    if body.language not in LANGUAGES:
        raise HTTPException(400, "That language is not supported yet.")
    set_id, created = new_id(), now()
    name = body.name or f"{LANGUAGES[body.language]}, {created[:10]}"
    with db_of(request).connect() as con:
        one(con, "SELECT id FROM characters WHERE id = ?", (body.character_id,), "character")
        con.execute(
            "INSERT INTO sets VALUES (?, ?, ?, ?, ?, ?)",
            (set_id, body.character_id, name, body.language, body.source, created),
        )
        return _get_set(con, set_id)


@router.get("/sets/{set_id}")
def get_set(set_id: str, request: Request):
    with db_of(request).connect() as con:
        return _get_set(con, set_id)


@router.delete("/sets/{set_id}", status_code=204)
def delete_set(set_id: str, request: Request):
    db, settings, runner = db_of(request), settings_of(request), runner_of(request)
    with db.connect() as con:
        one(con, "SELECT id FROM sets WHERE id = ?", (set_id,), "set")
        runs = [r["id"] for r in con.execute("SELECT id FROM runs WHERE set_id = ?", (set_id,))]
    for run_id in runs:
        runner.cancel(run_id)
        runner.wait_released(run_id)
    with db.connect() as con:
        con.execute("DELETE FROM sets WHERE id = ?", (set_id,))
    for run_id in runs:
        remove_run_files(settings, run_id)
    delete_set_files(settings, set_id)


@router.post("/sets/{set_id}/clips", status_code=201)
def add_clip(
    set_id: str,
    request: Request,
    audio_file: Annotated[UploadFile, File(alias="audio")],
    transcript: Annotated[str, Form()],
    position: Annotated[int, Form(ge=0, le=MAX_CLIPS)],
):
    db, settings = db_of(request), settings_of(request)
    transcript = transcript.strip()
    if not 0 < len(transcript) <= MAX_TRANSCRIPT:
        raise HTTPException(400, f"Add what is said, in at most {MAX_TRANSCRIPT} characters.")
    with db.connect() as con:
        one(con, "SELECT id FROM sets WHERE id = ?", (set_id,), "set")
        used = {
            r["position"]
            for r in con.execute("SELECT position FROM clips WHERE set_id = ?", (set_id,))
        }
    if position not in used and len(used) >= MAX_CLIPS:
        raise HTTPException(409, f"A set holds at most {MAX_CLIPS} clips.")

    clip_id = new_id()
    folder = settings.data_dir / "audio" / set_id
    folder.mkdir(parents=True, exist_ok=True)
    upload = folder / f"{clip_id}.upload"  # the browser's file name is never used
    wav, wav_16k = folder / f"{clip_id}.wav", folder / f"{clip_id}.16k.wav"
    try:
        size = 0
        with upload.open("wb") as out:
            while chunk := audio_file.file.read(1 << 20):
                size += len(chunk)
                if size > audio.MAX_BYTES:
                    raise HTTPException(413, "A clip can be at most 50 MB.")
                out.write(chunk)
        try:
            duration, rate = audio.decode(upload, wav, wav_16k)
        except audio.AudioError as exc:
            raise HTTPException(400, str(exc)) from None
        with db.connect() as con:
            old = con.execute(
                "SELECT * FROM clips WHERE set_id = ? AND position = ?", (set_id, position)
            ).fetchone()
            if old:
                con.execute("DELETE FROM clips WHERE id = ?", (old["id"],))
            con.execute(
                "INSERT INTO clips VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    clip_id,
                    set_id,
                    position,
                    transcript,
                    str(wav.relative_to(settings.data_dir)),
                    str(wav_16k.relative_to(settings.data_dir)),
                    duration,
                    rate,
                    now(),
                ),
            )
    except BaseException:
        wav.unlink(missing_ok=True)
        wav_16k.unlink(missing_ok=True)
        raise
    finally:
        upload.unlink(missing_ok=True)
    if old:
        _remove_clip_files(settings, old)
    return {
        "id": clip_id,
        "position": position,
        "transcript": transcript,
        "duration_s": duration,
        "audio_url": f"/api/clips/{clip_id}/audio",
    }


def _remove_clip_files(settings: Settings, clip) -> None:
    for key in ("path", "path_16k"):
        (settings.data_dir / clip[key]).unlink(missing_ok=True)


@router.patch("/clips/{clip_id}")
def change_clip(clip_id: str, body: ClipChange, request: Request):
    with db_of(request).connect() as con:
        one(con, "SELECT id FROM clips WHERE id = ?", (clip_id,), "clip")
        con.execute("UPDATE clips SET transcript = ? WHERE id = ?", (body.transcript, clip_id))
        return clip_json(one(con, "SELECT * FROM clips WHERE id = ?", (clip_id,), "clip"))


@router.delete("/clips/{clip_id}", status_code=204)
def delete_clip(clip_id: str, request: Request):
    with db_of(request).connect() as con:
        clip = one(con, "SELECT * FROM clips WHERE id = ?", (clip_id,), "clip")
        con.execute("DELETE FROM clips WHERE id = ?", (clip_id,))
    _remove_clip_files(settings_of(request), clip)


def clip_path(request: Request, clip_id: str) -> Path:
    """The clip's WAV. Clips replaced since a run are still found in that run's copy."""
    settings = settings_of(request)
    with db_of(request).connect() as con:
        row = con.execute("SELECT path FROM clips WHERE id = ?", (clip_id,)).fetchone()
    path = settings.data_dir / row["path"] if row else None
    if path is None and re.fullmatch(r"[a-z0-9]{12}", clip_id):
        path = next(settings.data_dir.glob(f"runs/*/clips/{clip_id}.wav"), None)
    if path is None or not path.is_file():
        raise HTTPException(404, "That clip no longer exists.")
    return path


@router.get("/clips/{clip_id}/audio")
def clip_audio(clip_id: str, request: Request):
    return FileResponse(clip_path(request, clip_id), media_type="audio/wav")


@router.get("/clips/{clip_id}/peaks")
def clip_peaks(clip_id: str, request: Request, n: int = 300):
    return audio.peaks(clip_path(request, clip_id), min(max(n, 1), 4000))
