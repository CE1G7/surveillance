"""Where snapshots and clips live. Local disk for now; the database only stores the keys
(Event.snapshot_path / Event.clip_path), so moving to S3 or similar later means replacing this class."""
import os
import uuid
from collections.abc import AsyncIterator
from functools import lru_cache
from pathlib import Path
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from app.config import get_settings


class ClipTooLarge(Exception):
    pass


class LocalStorage:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def path(self, key: str) -> Path:
        full = (self.root / key).resolve()
        if self.root not in full.parents:  # keys are built from UUIDs, this is a safety net
            raise ValueError("invalid storage key")
        return full

    def _write_atomic(self, key: str, data: bytes) -> None:
        target = self.path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, target)

    def save_snapshot(self, event_id: UUID, data: bytes) -> str:
        key = f"snapshots/{event_id}.jpg"
        self._write_atomic(key, data)
        return key

    async def save_clip(self, event_id: UUID, chunks: AsyncIterator[bytes], max_bytes: int) -> tuple[str, int]:
        """Stream an uploaded clip to disk without holding it in memory. Written to a temp file and moved into
        place when complete, so a failed or oversized upload never leaves a partial clip. Returns (key, size)."""
        key = f"clips/{event_id}.mp4"
        target = self.path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        size = 0
        try:
            with open(tmp, "wb") as f:
                async for chunk in chunks:
                    size += len(chunk)
                    if size > max_bytes:
                        raise ClipTooLarge
                    await run_in_threadpool(f.write, chunk)
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return key, size

    def delete(self, key: str) -> None:
        self.path(key).unlink(missing_ok=True)


@lru_cache
def get_storage() -> LocalStorage:
    return LocalStorage(Path(get_settings().media_dir))
