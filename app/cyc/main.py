"""The FastAPI application."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from cyc import __version__, catalog, config
from cyc.api import characters, clones, exports, models, runs, sets, system
from cyc.config import Settings
from cyc.db import Database
from cyc.runner import Runner
from cyc.security import SecurityMiddleware


def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
    error = exc.errors()[0]
    field = ".".join(str(p) for p in error["loc"][1:]) or "request"
    return JSONResponse({"detail": f"Check '{field}': {error['msg']}."}, 422)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or config.load()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        app.state.db.migrate()
        catalog.sync_bundled(app.state.db)
        app.state.runner.start()
        yield
        app.state.runner.stop()

    app = FastAPI(
        title="Can You Copy",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,  # the docs pages load scripts from a CDN
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings
    app.state.db = Database(settings.db_path)
    app.state.runner = Runner(settings, app.state.db)
    app.add_exception_handler(RequestValidationError, _invalid)
    app.add_middleware(SecurityMiddleware, allowed_hosts=settings.allowed_hosts)
    for module in (system, characters, sets, models, runs, clones, exports):
        app.include_router(module.router, prefix="/api")
    if settings.web_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
    return app


def __getattr__(name: str) -> FastAPI:
    """`uvicorn cyc.main:app` builds the app; importing this module alone does not."""
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
