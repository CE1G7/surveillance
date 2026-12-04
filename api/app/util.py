from datetime import datetime, timezone

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.schemas import Page

def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@contextmanager
def conflict_on_integrity(session: Session, detail: str) -> Iterator[None]:
    """Turn a database constraint violation inside the block (duplicate email, area still in use, ...) into a
    409 instead of a 500, after rolling the transaction back. Wrap the writes *and* the commit: repositories
    flush right away, so a violation can surface at either point. Also covers two requests racing to create
    the same unique value."""
    try:
        yield
    except IntegrityError:
        session.rollback()
        raise HTTPException(status_code=409, detail=detail) from None


def scope_area_ids(allowed: list[int] | None, requested: int | None) -> list[int] | None:
    """Combine the areas a user may see (None = all, for admins) with an optional ?area_id= filter.
    A requested area the user may not see yields [], i.e. no results, and doesn't reveal that it exists."""
    if requested is None:
        return allowed
    if allowed is None or requested in allowed:
        return [requested]
    return []


def page_of(schema: type, items: Sequence[Any], total: int, page: int, limit: int) -> Page:
    return Page[schema](items=[schema.model_validate(i) for i in items], total=total, page=page, limit=limit)
