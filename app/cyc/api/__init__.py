"""HTTP API. Every module here has a `router`."""

from fastapi import HTTPException, Request

from cyc.config import Settings
from cyc.db import Database
from cyc.runner import Runner


def settings_of(request: Request) -> Settings:
    return request.app.state.settings


def db_of(request: Request) -> Database:
    return request.app.state.db


def runner_of(request: Request) -> Runner:
    return request.app.state.runner


def one(con, sql: str, args: tuple, what: str):
    """The first row, or a 404 that names what is missing."""
    row = con.execute(sql, args).fetchone()
    if row is None:
        raise HTTPException(404, f"That {what} no longer exists.")
    return row
