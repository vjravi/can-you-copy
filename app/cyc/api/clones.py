import json
import re
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from cyc import audio, views
from cyc.api import db_of, one, settings_of
from cyc.runner import REFERENCE_COPY, play_path

router = APIRouter()
Score = Annotated[int, Field(ge=1, le=5)] | None


class Rating(BaseModel):
    like_me: Score = None
    natural: Score = None
    overall: Score = None
    notes: str = Field("", max_length=2000)


def _run(con, run_id: str):
    return one(con, f"{views.RUN_SELECT} WHERE r.id = ?", (run_id,), "run")


@router.get("/runs/{run_id}/clones")
def get_clones(run_id: str, request: Request):
    with db_of(request).connect() as con:
        return views.clones_json(con, _run(con, run_id))


@router.put("/clones/{clone_id}/rating")
def rate_clone(clone_id: str, body: Rating, request: Request):
    with db_of(request).connect() as con:
        clone = one(
            con,
            "SELECT k.run_id, r.revealed FROM clones k JOIN runs r ON r.id = k.run_id "
            "WHERE k.id = ?",
            (clone_id,),
            "clone",
        )
        if clone["revealed"]:
            raise HTTPException(409, "Ratings are locked once the models are revealed.")
        con.execute(
            "UPDATE clones SET like_me = ?, natural = ?, overall = ?, notes = ? WHERE id = ?",
            (body.like_me, body.natural, body.overall, body.notes, clone_id),
        )
    return body


@router.post("/runs/{run_id}/reveal")
def reveal(run_id: str, request: Request):
    with db_of(request).connect() as con:
        run = _run(con, run_id)
        if run["status"] in views.ACTIVE:
            raise HTTPException(409, "Wait for the run to finish.")
        total, unrated = con.execute(
            "SELECT COUNT(*), "
            "COALESCE(SUM(like_me IS NULL OR natural IS NULL OR overall IS NULL), 0) "
            "FROM clones WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if not total:
            raise HTTPException(409, "This run has no cloned voices.")
        if unrated:
            raise HTTPException(409, "Give every voice all three scores first.")
        con.execute("UPDATE runs SET revealed = 1 WHERE id = ?", (run_id,))
        return views.clones_json(con, _run(con, run_id))


def _clone_path(request: Request, clone_id: str) -> Path:
    """The copy made for listening, never the model's own file."""
    with db_of(request).connect() as con:
        row = one(con, "SELECT path FROM clones WHERE id = ?", (clone_id,), "clone")
    path = play_path(settings_of(request).data_dir / row["path"])
    if not path.is_file():
        raise HTTPException(404, "The audio for this voice is missing.")
    return path


def _play(path: Path) -> FileResponse:
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@router.get("/clones/{clone_id}/audio")
def clone_audio(clone_id: str, request: Request):
    return _play(_clone_path(request, clone_id))


@router.get("/clones/{clone_id}/download")
def download_clone(clone_id: str, request: Request):
    """The voice as a file. Its name and format give nothing away before the reveal."""
    with db_of(request).connect() as con:
        row = one(
            con,
            "SELECT k.path, k.label, r.revealed, j.model FROM clones k "
            "JOIN runs r ON r.id = k.run_id JOIN jobs j ON j.id = k.job_id WHERE k.id = ?",
            (clone_id,),
            "clone",
        )
    path, name = _clone_path(request, clone_id), row["label"]
    if row["revealed"]:
        original = settings_of(request).data_dir / row["path"]
        path = original if original.is_file() else path
        name = json.loads(row["model"])["name"]
    name = re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-.") or "voice"
    headers = {
        "Cache-Control": "no-store",
        "Content-Disposition": f'attachment; filename="can-you-copy-{name}.wav"',
    }
    return FileResponse(path, media_type="audio/wav", headers=headers)


@router.get("/runs/{run_id}/reference/audio")
def reference_audio(run_id: str, request: Request):
    """Your own recording of the sentence, prepared exactly like the clones."""
    with db_of(request).connect() as con:
        _run(con, run_id)
    path = settings_of(request).data_dir / "runs" / run_id / REFERENCE_COPY
    if not path.is_file():
        raise HTTPException(404, "This run has no recording to compare with.")
    return _play(path)


@router.get("/clones/{clone_id}/peaks")
def clone_peaks(clone_id: str, request: Request, n: int = 300):
    try:
        return audio.peaks(_clone_path(request, clone_id), min(max(n, 1), 4000))
    except (audio.wave.Error, EOFError, audio.AudioError):
        raise HTTPException(404, "The waveform is not available for this voice.") from None
