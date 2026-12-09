from contextlib import asynccontextmanager
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from app.config import database_url, get_settings
from app.db import dispose_engine, init_engine
from app.routers import areas, auth, cameras, edge, events, media, users, root


def upgrade_database() -> None:
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    if ScriptDirectory.from_config(config).get_current_head() is None:
        raise RuntimeError("No Alembic revisions found. Include the migrations directory in the deployment.")
    config.attributes["apply_model_additions"] = True
    command.upgrade(config, "head")


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_settings()  # fail at startup, if a required secret is missing
    await run_in_threadpool(upgrade_database)
    init_engine(database_url())
    try:
        yield
    finally:
        dispose_engine()


app = FastAPI(title="Surveillance API", lifespan=lifespan)

app.include_router(root.router)

for module in (auth, users, areas, cameras, events, edge, media):
    app.include_router(module.router, prefix=get_settings().api_prefix)
