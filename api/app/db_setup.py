import argparse
import os
import secrets
import sys
import uuid
from datetime import timedelta
from pathlib import Path

from dotenv import find_dotenv, set_key
from sqlalchemy import text

from app.config import database_url
from app.db import SessionLocal, dispose_engine, init_engine
from app.enums import CameraKind, Role
from app.models import Area, Base, Camera, User
from app.repositories import AreaRepository, CameraRepository, EdgeRepository, EventRepository, UserRepository
from app.security import hash_password
from app.util import utcnow

PASSWORD = os.environ.get("SEED_PASSWORD", "string")
EVENT_NAMESPACE = uuid.UUID("5e0b3f6e-2c0e-4c43-9a55-0d5c6f1d7a10")  # fixed, so demo event ids never change

FENCE_ZONE = {"id": "fence01", "name": "Fence line", "polygon": [[0.1, 0.4], [0.9, 0.4], [0.9, 0.9], [0.1, 0.9]]}


def _fernet_key() -> str:
    from cryptography.fernet import Fernet

    return Fernet.generate_key().decode()


# Secrets the app needs. This script makes up any that are missing, for local development.
APP_SECRETS = {
    "JWT_SECRET": lambda: secrets.token_urlsafe(48),
    "EDGE_API_KEY": lambda: secrets.token_urlsafe(32),
    "MEDIA_TOKEN_SECRET": lambda: secrets.token_urlsafe(48),
    "RTSP_ENCRYPTION_KEY": _fernet_key,
}


def ensure_secrets(engine) -> None:
    """Generate any missing secret and save it to .env (created if needed), so a new checkout works with one command.
    A secret that is already set is never touched. Development only: for a real deployment, set the secrets yourself
    and keep a backup of RTSP_ENCRYPTION_KEY."""
    missing = [name for name in APP_SECRETS if not os.environ.get(name)]
    if not missing:
        return
    if "RTSP_ENCRYPTION_KEY" in missing:
        with engine.connect() as conn:  # raw SQL: the ORM type would try to decrypt with the missing key
            stored = conn.execute(text("select count(*) from cameras where rtsp_url is not null")).scalar_one()
        if stored:
            sys.exit(
                "RTSP_ENCRYPTION_KEY is missing, but the database holds encrypted camera URLs that only that key can read. "
                "Restore the key in .env, or run with --reset to delete the data and start over."
            )
    env_file = Path(find_dotenv() or Path.cwd() / ".env")
    env_file.touch(mode=0o600, exist_ok=True)  # a new .env is readable by you only
    for name in missing:
        value = APP_SECRETS[name]()
        set_key(str(env_file), name, value)
        os.environ[name] = value  # this run uses it right away
    print(f"Generated {', '.join(missing)} and saved them to {env_file}")


def create_tables(engine, *, reset: bool) -> None:
    """Create every table, enum type and sequence that doesn't exist yet. With reset, drop them all first."""
    if reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def seed() -> None:
    with SessionLocal() as s:
        users, areas, cameras = UserRepository(s), AreaRepository(s), CameraRepository(s)
        edge, events = EdgeRepository(s), EventRepository(s)

        area = areas.get_by_name("North perimeter") or areas.add(
            Area(name="North perimeter", description="Demo area")
        )

        if not users.get_by_email("admin@example.com"):
            users.add(User(email="admin@example.com", name="Demo admin", role=Role.admin,
                           password_hash=hash_password(PASSWORD)))
        if not users.get_by_email("user@example.com"):
            operator = users.add(User(email="user@example.com", name="Demo operator", role=Role.operator,
                                      password_hash=hash_password(PASSWORD)))
            users.set_areas(operator, [area.id])

        existing = {c.name: c for c in cameras.list_all()}
        added_camera = False
        for name, kind, rtsp_url, zones in [
            ("Fence camera", CameraKind.fixed, "rtsp://demo:demo@192.168.1.20:554/stream1", [FENCE_ZONE]),
            ("Drone", CameraKind.drone, None, []),
        ]:
            if name not in existing:
                camera = cameras.add(Camera(name=name, kind=kind, area_id=area.id, rtsp_url=rtsp_url, zones=zones,
                                            stream_path=f"pending-{uuid.uuid4().hex}"))
                camera.stream_path = f"camera-{camera.id}"  # same naming as the API
                existing[name] = camera
                added_camera = True
        if added_camera:
            edge.bump_config_version()  # the edge device must re-fetch its configuration

        fence = existing["Fence camera"]
        config_version = edge.get_config().version
        now = utcnow()
        for i, (hours_ago, confidence) in enumerate([(2, 0.93), (26, 0.81), (50, 0.67)]):
            events.add_if_new(  # same id every run, so repeated runs don't add duplicates
                {
                    "id": uuid.uuid5(EVENT_NAMESPACE, f"demo-event-{i}"),
                    "camera_id": fence.id,
                    "area_id": fence.area_id,
                    "detected_at": now - timedelta(hours=hours_ago),
                    "confidence": confidence,
                    "bbox": {"x": 0.35, "y": 0.45, "w": 0.1, "h": 0.3},
                    "zone_id": FENCE_ZONE["id"],
                    "config_version": config_version,
                    "starred": i == 0,
                    "snapshot_path": "snapshots/sample_snapshot.jpg",
                    "clip_path": "clips/sample_clip.mp4"
                }
            )
        s.commit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the tables and add demo data.")
    parser.add_argument("--reset", action="store_true", help="drop and recreate all tables first (deletes all data)")
    args = parser.parse_args()

    url = database_url()
    if args.reset:
        answer = input(f"This deletes ALL data in database '{url.database}' on {url.host}. Type the database name to continue: ")
        if answer.strip() != url.database:
            sys.exit("Cancelled.")

    engine = init_engine(url)
    try:
        create_tables(engine, reset=args.reset)
        ensure_secrets(engine)
        seed()
    finally:
        dispose_engine()
    print(f"Seeded. Log in as admin@example.com or user@example.com with password: {PASSWORD}")
