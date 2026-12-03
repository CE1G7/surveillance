"""Shared repository base class and pagination helper.

Rules for all repositories:
  * They receive a Session and only run queries. They never call commit() or rollback();
    the endpoint (or a service) owns the transaction.
  * They flush() after writes, so constraint errors surface at the call site and generated values
    (ids, seq) are available.
"""
from collections.abc import Sequence
from typing import Any, Generic, TypeVar

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

T = TypeVar("T")


class UnknownReference(ValueError):
    """An id that was passed in does not exist (map this to HTTP 422 in the API layer)."""


class Repository(Generic[T]):
    model: type[T]

    def __init__(self, session: Session):
        self.session = session

    def get(self, id_: Any) -> T | None:
        return self.session.get(self.model, id_)

    def add(self, obj: T) -> T:
        self.session.add(obj)
        self.session.flush()
        return obj

    def delete(self, obj: T) -> None:
        self.session.delete(obj)
        self.session.flush()


def paginate(session: Session, stmt: Select, page: int, limit: int) -> tuple[Sequence, int]:
    """Run `stmt` for one page. `page` is 1-based. Returns (items, total number of matching rows),
    matching the Page schema. `stmt` must already have its ORDER BY."""
    total = session.scalar(select(func.count()).select_from(stmt.order_by(None).subquery())) or 0
    items = session.scalars(stmt.offset((page - 1) * limit).limit(limit)).all()
    return items, total
