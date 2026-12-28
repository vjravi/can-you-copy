import json
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from cyc import catalog
from cyc.api import db_of, settings_of

router = APIRouter()


class Refresh(BaseModel):
    sort: Literal["trending", "downloads", "likes"] = "trending"
    limit: int = Field(20, ge=1, le=50)


class NewModel(BaseModel):
    id: str = Field(max_length=200)
    task: Literal["asr", "tts"]


def _present(request: Request, language: str | None = None) -> list[dict]:
    return catalog.present(settings_of(request), catalog.load(db_of(request)), language)


@router.get("/models")
def list_models(
    request: Request, task: Literal["asr", "tts"] | None = None, language: str | None = None
):
    return catalog.filter_models(_present(request, language), task, language)


@router.post("/models/refresh")
def refresh_models(body: Refresh, request: Request):
    try:
        with catalog.http_client(settings_of(request).hf_token) as client:
            return catalog.refresh(db_of(request), client, body.sort, body.limit)
    except catalog.HubError as exc:
        raise HTTPException(502, str(exc)) from None


@router.get("/models/refresh")
def last_refresh(request: Request):
    value = db_of(request).get_setting("refresh")
    return json.loads(value) if value else {"fetched_at": None, "sort": None}


@router.post("/models", status_code=201)
def add_model(body: NewModel, request: Request):
    repo_id = body.id.strip()
    if not catalog.valid_repo_id(repo_id):
        raise HTTPException(400, "Enter a Hugging Face model id like organisation/model.")
    try:
        with catalog.http_client(settings_of(request).hf_token) as client:
            model = catalog.add(db_of(request), client, repo_id, body.task)
    except catalog.HubError:
        raise HTTPException(502, "Hugging Face could not be reached. Try again later.") from None
    if model is None:
        raise HTTPException(404, "Hugging Face has no public model with that id.")
    if model["task"] != body.task:
        raise HTTPException(409, "That model is already listed under the other task.")
    return next(m for m in _present(request) if m["id"] == model["id"])


@router.delete("/models", status_code=204)
def delete_model(id: str, request: Request):
    db = db_of(request)
    model = catalog.get(db, id)
    if model is None:
        raise HTTPException(404, "That model is not in the list.")
    if model["origin"] == "bundled":
        raise HTTPException(409, "Models that come with the app cannot be removed.")
    with db.connect() as con:
        con.execute("DELETE FROM models WHERE id = ?", (id,))
