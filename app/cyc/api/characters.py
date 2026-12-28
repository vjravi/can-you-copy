from typing import Annotated

from fastapi import APIRouter, Request
from pydantic import BaseModel, StringConstraints

from cyc.api import db_of, one, runner_of, settings_of
from cyc.api.sets import delete_set_files
from cyc.db import new_id, now
from cyc.runner import remove_run_files

router = APIRouter()

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Color = Annotated[str, StringConstraints(pattern=r"^#[0-9a-fA-F]{6}$")]
Notes = Annotated[str, StringConstraints(max_length=2000)]


class NewCharacter(BaseModel):
    name: Name
    color: Color = "#0f5663"
    notes: Notes = ""
    consent: bool = False


class CharacterChange(BaseModel):
    name: Name | None = None
    color: Color | None = None
    notes: Notes | None = None
    consent: bool | None = None


SELECT = (
    "SELECT c.*, (SELECT COUNT(*) FROM sets s WHERE s.character_id = c.id) AS set_count, "
    "(SELECT COUNT(*) FROM runs r WHERE r.character_id = c.id) AS run_count FROM characters c"
)


def _character(row) -> dict:
    return {**dict(row), "consent": bool(row["consent"])}


def _get(con, character_id: str) -> dict:
    return _character(one(con, f"{SELECT} WHERE c.id = ?", (character_id,), "character"))


@router.get("/characters")
def list_characters(request: Request):
    with db_of(request).connect() as con:
        rows = con.execute(f"{SELECT} ORDER BY c.created_at, c.rowid").fetchall()
    return [_character(r) for r in rows]


@router.post("/characters", status_code=201)
def create_character(body: NewCharacter, request: Request):
    character_id = new_id()
    with db_of(request).connect() as con:
        con.execute(
            "INSERT INTO characters VALUES (?, ?, ?, ?, ?, ?)",
            (character_id, body.name, body.color, body.notes, body.consent, now()),
        )
        return _get(con, character_id)


@router.patch("/characters/{character_id}")
def change_character(character_id: str, body: CharacterChange, request: Request):
    changes = body.model_dump(exclude_none=True)
    with db_of(request).connect() as con:
        _get(con, character_id)
        for column, value in changes.items():
            con.execute(f"UPDATE characters SET {column} = ? WHERE id = ?", (value, character_id))
        return _get(con, character_id)


@router.delete("/characters/{character_id}", status_code=204)
def delete_character(character_id: str, request: Request):
    db, settings, runner = db_of(request), settings_of(request), runner_of(request)
    with db.connect() as con:
        _get(con, character_id)
        runs = [
            r["id"]
            for r in con.execute("SELECT id FROM runs WHERE character_id = ?", (character_id,))
        ]
        sets = [
            r["id"]
            for r in con.execute("SELECT id FROM sets WHERE character_id = ?", (character_id,))
        ]
    for run_id in runs:
        runner.cancel(run_id)
        runner.wait_released(run_id)
    with db.connect() as con:
        con.execute("DELETE FROM characters WHERE id = ?", (character_id,))
    for run_id in runs:
        remove_run_files(settings, run_id)
    for set_id in sets:
        delete_set_files(settings, set_id)
