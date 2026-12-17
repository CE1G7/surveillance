import asyncio
from contextlib import asynccontextmanager
from alembic import command
from alembic.script import ScriptDirectory
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.config import database_url, get_settings
from app.db import dispose_engine, init_engine, migration_config
from app.retention import run_retention
from app.routers import admin, areas, auth, cameras, edge, edge_status, events, media, users, root


def upgrade_database() -> None:
    config = migration_config()
    if ScriptDirectory.from_config(config).get_current_head() is None:
        raise RuntimeError("No Alembic revisions found. Include the migrations directory in the deployment.")
    command.upgrade(config, "head")


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_settings()  # fail at startup, if a required secret is missing
    await run_in_threadpool(upgrade_database)
    init_engine(database_url())
    stop = asyncio.Event()
    retention = asyncio.create_task(run_retention(stop))
    try:
        yield
    finally:
        stop.set()
        try:
            await retention  # Finish the current batch before disposing its connection.
        finally:
            dispose_engine()


app = FastAPI(title="Surveillance API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, error: RequestValidationError):
    # Validation failures must not echo credentials or uploaded media.
    detail = [{key: entry[key] for key in ("loc", "msg", "type")} for entry in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


app.include_router(root.router)

for module in (auth, users, areas, cameras, events, edge, edge_status, media, admin):
    app.include_router(module.router, prefix=get_settings().api_prefix)
