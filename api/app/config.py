"""Settings, read from environment variables.

Variables are read from the environment, and from a .env file found by searching upward from this file.
Database (all required): POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB
Required:
  JWT_SECRET           signs access/refresh tokens and the signed media URLs
  EDGE_API_KEY         shared secret the edge device sends in the X-Edge-Key header
  MEDIA_TOKEN_SECRET   signs the short-lived stream tokens; share it with the media server only,
                       never reuse JWT_SECRET for it
  RTSP_ENCRYPTION_KEY  Fernet key that encrypts camera URLs in the database. Generate one with
                       python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
                       Keep a backup: without it the stored camera URLs can't be read.
Optional (defaults in the class below):
  ACCESS_TOKEN_MINUTES, REFRESH_TOKEN_DAYS, MEDIA_URL_TTL_SECONDS, STREAM_TOKEN_MINUTES, MEDIA_DIR,
  EDGE_MEDIA_URL, CLOUD_MEDIA_URL, MAX_SNAPSHOT_BYTES, MAX_CLIP_BYTES, EDGE_OFFLINE_AFTER_SECONDS, API_PREFIX
"""
import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import find_dotenv, load_dotenv
from sqlalchemy.engine import URL

load_dotenv(find_dotenv())  # finds .env in this folder or any parent, whatever directory the app is started from


@dataclass(frozen=True)
class Settings:
    jwt_secret: str
    edge_api_key: str
    media_token_secret: str
    rtsp_encryption_key: str
    access_token_minutes: int = 15
    refresh_token_days: int = 7
    media_url_ttl_seconds: int = 900  # how long a signed clip/snapshot URL in an event stays valid
    stream_token_minutes: int = 5
    media_dir: str = "media_data"  # where snapshots and clips are stored (local disk)
    edge_media_url: str = "https://edge.site.example"  # media server on the site's LAN
    cloud_media_url: str = "https://media.example.com"  # media server in the cloud
    max_snapshot_bytes: int = 5 * 1024 * 1024
    max_clip_bytes: int = 200 * 1024 * 1024
    edge_offline_after_seconds: int = 90  # no heartbeat for this long = edge offline (set to ~3x its interval)
    api_prefix: str = "/api/v1"


@lru_cache
def get_settings() -> Settings:
    env = os.environ
    optional = {}
    for field, cast in [
        ("access_token_minutes", int), ("refresh_token_days", int), ("media_url_ttl_seconds", int),
        ("stream_token_minutes", int), ("media_dir", str), ("edge_media_url", str), ("cloud_media_url", str),
        ("max_snapshot_bytes", int), ("max_clip_bytes", int), ("edge_offline_after_seconds", int),
        ("api_prefix", str),
    ]:
        if field.upper() in env:
            optional[field] = cast(env[field.upper()])
    return Settings(
        jwt_secret=env["JWT_SECRET"],
        edge_api_key=env["EDGE_API_KEY"],
        media_token_secret=env["MEDIA_TOKEN_SECRET"],
        rtsp_encryption_key=env["RTSP_ENCRYPTION_KEY"],
        **optional,
    )


def database_url() -> URL:
    """PostgreSQL connection URL built from the POSTGRES_* variables. Built with URL.create, not an f-string,
    so a password containing characters like @ or / still works. psycopg is the synchronous driver."""
    env = os.environ
    return URL.create(
        "postgresql+psycopg",
        username=env["POSTGRES_USER"],
        password=env["POSTGRES_PASSWORD"],
        host=env["POSTGRES_HOST"],
        port=int(env["POSTGRES_PORT"]),
        database=env["POSTGRES_DB"],
    )
