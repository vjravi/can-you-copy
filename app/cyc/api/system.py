from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request

from cyc import prompts, system
from cyc.api import db_of, runner_of, settings_of
from cyc.config import LANGUAGES

router = APIRouter()


@router.get("/system")
def get_system(request: Request):
    # The container's health check calls this too.
    if not runner_of(request).alive():
        raise HTTPException(503, "The test runner has stopped. Restart the app.")
    return system.info(settings_of(request))


@router.get("/prompts")
def get_prompts(
    request: Request,
    language: str = "en",
    character_id: str | None = None,
    shown: Annotated[list[str] | None, Query()] = None,
):
    if language not in LANGUAGES:
        raise HTTPException(404, "There are no prompt sentences for that language.")
    sentences = prompts.to_read(settings_of(request).sentences_dir, language)
    if not sentences:
        raise HTTPException(
            500, f"sentences/{language}.txt is missing or empty. Add one sentence per line."
        )
    with db_of(request).connect() as con:
        said = [
            row["transcript"]
            for row in con.execute(
                "SELECT c.transcript FROM clips c JOIN sets s ON s.id = c.set_id "
                "WHERE s.character_id = ?",
                (character_id,),
            )
        ]
    return {"language": language, "sentences": prompts.pick(sentences, said + (shown or []))}
