from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.repositories import (
    AreaRepository,
    AuditLogRepository,
    CameraRepository,
    EdgeRepository,
    EventRepository,
    RefreshTokenRepository,
    UserRepository,
)


def get_session() -> Iterator[Session]:
    with SessionLocal() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]


def get_users(session: SessionDep) -> UserRepository:
    return UserRepository(session)


def get_areas(session: SessionDep) -> AreaRepository:
    return AreaRepository(session)


def get_cameras(session: SessionDep) -> CameraRepository:
    return CameraRepository(session)


def get_events(session: SessionDep) -> EventRepository:
    return EventRepository(session)


def get_tokens(session: SessionDep) -> RefreshTokenRepository:
    return RefreshTokenRepository(session)


def get_audit(session: SessionDep) -> AuditLogRepository:
    return AuditLogRepository(session)


def get_edge(session: SessionDep) -> EdgeRepository:
    return EdgeRepository(session)


UsersDep = Annotated[UserRepository, Depends(get_users)]
AreasDep = Annotated[AreaRepository, Depends(get_areas)]
CamerasDep = Annotated[CameraRepository, Depends(get_cameras)]
EventsDep = Annotated[EventRepository, Depends(get_events)]
TokensDep = Annotated[RefreshTokenRepository, Depends(get_tokens)]
AuditDep = Annotated[AuditLogRepository, Depends(get_audit)]
EdgeDep = Annotated[EdgeRepository, Depends(get_edge)]
