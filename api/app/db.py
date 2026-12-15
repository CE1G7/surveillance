from pathlib import Path

from alembic.config import Config
from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import sessionmaker


SessionLocal = sessionmaker(expire_on_commit=False)

_engine: Engine | None = None


def migration_config() -> Config:
    return Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))


def init_engine(url: str | URL, **engine_kwargs) -> Engine:
    global _engine
    options: dict = {"pool_pre_ping": True}  # replaces connections that died, e.g. after a DB restart
    options.update(pool_size=10, max_overflow=10)
    options.update(engine_kwargs)
    _engine = create_engine(url, **options)
    SessionLocal.configure(bind=_engine)
    return _engine


def dispose_engine() -> None:
    global _engine
    if _engine is not None:
        _engine.dispose()
        _engine = None
