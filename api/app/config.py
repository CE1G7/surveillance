import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import find_dotenv, load_dotenv
from sqlalchemy.engine import URL

load_dotenv(find_dotenv())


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
    env = os.environ
    return URL.create(
        "postgresql+psycopg",
        username=env["POSTGRES_USER"],
        password=env["POSTGRES_PASSWORD"],
        host=env["POSTGRES_HOST"],
        port=int(env["POSTGRES_PORT"]),
        database=env["POSTGRES_DB"],
    )
