import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from cyc import system
from cyc.api import runner_of, settings_of
from cyc.config import LANGUAGES

router = APIRouter()
PROMPTS = Path(__file__).parents[1] / "data" / "prompts"


@router.get("/system")
def get_system(request: Request):
    # The container's health check calls this too.
    if not runner_of(request).alive():
        raise HTTPException(503, "The test runner has stopped. Restart the app.")
    return system.info(settings_of(request))


@router.get("/prompts")
def get_prompts(language: str = "en"):
    if language not in LANGUAGES:
        raise HTTPException(404, "There are no prompt sentences for that language.")
    return json.loads((PROMPTS / f"{language}.json").read_text(encoding="utf-8"))
