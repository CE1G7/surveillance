from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import database_url, get_settings
from app.db import dispose_engine, init_engine
from app.routers import areas, auth, cameras, edge, events, media, users, root


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_settings()  # fail at startup, if a required secret is missing
    init_engine(database_url())
    yield
    dispose_engine()


app = FastAPI(title="Surveillance API", lifespan=lifespan)

app.include_router(root.router)

for module in (auth, users, areas, cameras, events, edge, media):
    app.include_router(module.router, prefix=get_settings().api_prefix)
