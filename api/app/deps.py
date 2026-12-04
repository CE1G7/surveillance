import hmac
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Query, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import SessionLocal
from app.enums import Role
from app.models import User
from app.repositories import (
    AreaRepository,
    AuditLogRepository,
    CameraRepository,
    EdgeRepository,
    EventRepository,
    RefreshTokenRepository,
    UserRepository,
)
from app.security import TokenError, decode_access_token
from app.storage import LocalStorage, get_storage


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
StorageDep = Annotated[LocalStorage, Depends(get_storage)]

PageQ = Annotated[int, Query(ge=1)]
LimitQ = Annotated[int, Query(ge=1, le=200)]

_bearer = HTTPBearer(auto_error=False)
_edge_key = APIKeyHeader(name="X-Edge-Key", auto_error=False)


def _unauthenticated(detail: str = "Not authenticated") -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"})


def _user_id_from(creds: HTTPAuthorizationCredentials | None) -> int:
    if creds is None:
        raise _unauthenticated()
    try:
        return decode_access_token(creds.credentials)
    except TokenError:
        raise _unauthenticated("Invalid or expired token") from None


def get_current_user(users: UsersDep, creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> User:
    user = users.get(_user_id_from(creds))
    if user is None:
        raise _unauthenticated("Invalid or expired token")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def require_admin(user: CurrentUser) -> User:
    if user.role != Role.admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Administrator access required")
    return user


AdminUser = Annotated[User, Depends(require_admin)]


def ensure_area_access(user: User, area_id: int) -> None:
    if user.role != Role.admin and area_id not in user.area_ids:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")


@dataclass(frozen=True)
class Principal:
    # Who is calling, without holding a database session open. For the SSE stream.
    id: int
    area_ids: list[int] | None  # None = every area (admin)


def get_principal(creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> Principal:
    user_id = _user_id_from(creds)
    with SessionLocal() as session:
        user = session.get(User, user_id)
        if user is None:
            raise _unauthenticated("Invalid or expired token")
        return Principal(id=user.id, area_ids=None if user.role == Role.admin else user.area_ids)


PrincipalDep = Annotated[Principal, Depends(get_principal)]


def require_edge(key: Annotated[str | None, Depends(_edge_key)]) -> None:
    expected = get_settings().edge_api_key
    if not key or not hmac.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid edge key")
