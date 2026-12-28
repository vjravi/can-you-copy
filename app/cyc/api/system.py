from fastapi import APIRouter, HTTPException, Request

from cyc import prompts, system
from cyc.api import runner_of, settings_of
from cyc.config import LANGUAGES

router = APIRouter()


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
    return {k: v for k, v in prompts.load(language).items() if k != "clone_sentences"}
