"""Database engine and session factory (synchronous SQLAlchemy 2.0).

The engine is created once at startup (see app/main.py) and disposed at shutdown. FastAPI runs plain `def`
endpoints in a thread pool, so each request gets its own thread and its own session.
"""
from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import sessionmaker

# Not bound to an engine until init_engine() runs, so importing this module needs no database.
# expire_on_commit=False: objects stay readable after commit() while the response is being built.
SessionLocal = sessionmaker(expire_on_commit=False)

_engine: Engine | None = None


def init_engine(url: str | URL, **engine_kwargs) -> Engine:
    """Create the engine and bind the session factory to it.

    url: a sqlalchemy URL (see config.database_url) or a string such as postgresql+psycopg://user:password@host:5432/dbname.
    """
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
