from fastapi import APIRouter, HTTPException

from app.deps import AuditDep, SessionDep, TokensDep, UsersDep
from app.schemas import LoginRequest, RefreshRequest, TokenPair
from app.security import (
    TokenError,
    create_access_token,
    create_refresh_token,
    decode_refresh_token,
    verify_dummy,
    verify_password,
)
from app.serializers import aware
from app.util import utcnow

router = APIRouter(prefix="/auth", tags=["auth"])


def _invalid_refresh() -> HTTPException:
    return HTTPException(401, "Invalid refresh token", headers={"WWW-Authenticate": "Bearer"})


def _issue_pair(user_id: int, tokens: TokensDep) -> TokenPair:
    access, expires_in = create_access_token(user_id)
    refresh, jti, expires_at = create_refresh_token(user_id)
    tokens.issue(jti, user_id, expires_at)
    return TokenPair(access_token=access, refresh_token=refresh, expires_in=expires_in)


@router.post("/login", response_model=TokenPair)
def login(body: LoginRequest, session: SessionDep, users: UsersDep, tokens: TokensDep, audit: AuditDep):
    user = users.get_by_email(body.email)
    if user is None:
        verify_dummy(body.password)  # same response time whether or not the email exists
    if user is None or not verify_password(body.password, user.password_hash):
        audit.record("login_failed", user_id=user.id if user else None, detail=None if user else "unknown email")
        session.commit()  # keep the failed attempt in the audit log although we answer with an error
        raise HTTPException(401, "Incorrect email or password", headers={"WWW-Authenticate": "Bearer"})
    pair = _issue_pair(user.id, tokens)
    audit.record("login", user_id=user.id)
    session.commit()
    return pair


@router.post("/refresh", response_model=TokenPair)
def refresh(body: RefreshRequest, session: SessionDep, users: UsersDep, tokens: TokensDep, audit: AuditDep):
    try:
        user_id, jti = decode_refresh_token(body.refresh_token)
    except TokenError:
        raise _invalid_refresh() from None
    # Serialize rotations for this user, including reuse detection and revocation.
    if users.get_for_update(user_id) is None:
        raise _invalid_refresh()
    record = tokens.get(jti)
    if record is None or record.user_id != user_id:
        raise _invalid_refresh()
    if record.revoked:
        # An already-used token is being presented again: it may have been stolen. End all of the user's sessions.
        tokens.revoke_all_for_user(user_id)
        audit.record("refresh_token_reuse", user_id=user_id)
        session.commit()
        raise _invalid_refresh()
    if aware(record.expires_at) <= utcnow():
        raise _invalid_refresh()
    record.revoked = True
    pair = _issue_pair(user_id, tokens)
    session.commit()
    return pair


@router.post("/logout", status_code=204)
def logout(body: RefreshRequest, session: SessionDep, tokens: TokensDep, users: UsersDep):
    # Always 204, so it can't be used to probe tokens.
    try:
        user_id, jti = decode_refresh_token(body.refresh_token)
    except TokenError:
        return None
    if users.get_for_update(user_id) is not None and tokens.revoke(jti):
        session.commit()
    return None
