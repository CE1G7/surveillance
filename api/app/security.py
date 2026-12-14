import uuid
from datetime import datetime, timedelta
from functools import lru_cache

import jwt
from pwdlib import PasswordHash

from app.config import get_settings
from app.util import utcnow

ALGORITHM = "HS256"
_hasher = PasswordHash.recommended()  # Argon2id


class TokenError(Exception): # The token is missing, malformed, expired, of the wrong kind, or for another resource.
    pass

def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return _hasher.verify(password, password_hash)


@lru_cache
def _dummy_hash() -> str:
    return _hasher.hash("not-a-real-password")


def verify_dummy(password: str) -> None:
    # Spend the same time as a real check. Call it when the email doesn't exist, so response time doesn't reveal which emails are registered.
    _hasher.verify(password, _dummy_hash())


def _encode(claims: dict, secret: str, ttl: timedelta) -> tuple[str, datetime]:
    now = utcnow()
    expires_at = now + ttl
    token = jwt.encode({**claims, "iat": now, "exp": expires_at}, secret, algorithm=ALGORITHM)
    return token, expires_at


def _decode(token: str, secret: str, typ: str) -> dict:
    try:
        payload = jwt.decode(token, secret, algorithms=[ALGORITHM], options={"require": ["exp", "iat", "sub"]})
    except jwt.PyJWTError as exc:
        raise TokenError(str(exc)) from exc
    if payload.get("typ") != typ:
        raise TokenError("wrong token type")
    return payload


def _user_id(payload: dict) -> int:
    try:
        return int(payload["sub"])
    except (KeyError, ValueError) as exc:
        raise TokenError("bad subject") from exc


def create_access_token(user_id: int) -> tuple[str, int]:
    ttl = timedelta(minutes=get_settings().access_token_minutes)
    token, _ = _encode({"sub": str(user_id), "typ": "access"}, get_settings().jwt_secret, ttl)
    return token, int(ttl.total_seconds())


def decode_access_claims(token: str) -> tuple[int, int]:
    payload = _decode(token, get_settings().jwt_secret, "access")
    return _user_id(payload), int(payload["exp"])


def decode_access_token(token: str) -> int:
    return decode_access_claims(token)[0]


def create_refresh_token(user_id: int) -> tuple[str, str, datetime]:
    jti = uuid.uuid4().hex
    ttl = timedelta(days=get_settings().refresh_token_days)
    token, expires_at = _encode({"sub": str(user_id), "typ": "refresh", "jti": jti}, get_settings().jwt_secret, ttl)
    return token, jti, expires_at


def decode_refresh_token(token: str) -> tuple[int, str]:
    payload = _decode(token, get_settings().jwt_secret, "refresh")
    jti = payload.get("jti")
    if not isinstance(jti, str):
        raise TokenError("missing jti")
    return _user_id(payload), jti


def create_media_token(kind: str, resource_id: str, user_id: int) -> str:
    ttl = timedelta(seconds=get_settings().media_url_ttl_seconds)
    token, _ = _encode(
        {"sub": str(user_id), "typ": "media", "kind": kind, "rid": resource_id}, get_settings().jwt_secret, ttl
    )
    return token


def decode_media_token(token: str, kind: str, resource_id: str) -> int:
    payload = _decode(token, get_settings().jwt_secret, "media")
    if payload.get("kind") != kind or payload.get("rid") != resource_id:
        raise TokenError("token is for another resource")
    return _user_id(payload)


def create_stream_token(stream_path: str, user_id: int) -> tuple[str, datetime]:
    # Short-lived token for watching one stream. Signed with MEDIA_TOKEN_SECRET (HS256); the media server must be configured to validate it.
    ttl = timedelta(minutes=get_settings().stream_token_minutes)
    return _encode(
        {"sub": str(user_id), "typ": "stream", "path": stream_path}, get_settings().media_token_secret, ttl
    )
