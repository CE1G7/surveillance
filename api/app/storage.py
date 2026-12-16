import logging
import os
import uuid
from collections.abc import AsyncIterator
from functools import lru_cache
from pathlib import Path
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from app.config import get_settings

logger = logging.getLogger(__name__)


class ClipTooLarge(Exception):
    pass


class LocalStorage:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def path(self, key: str) -> Path:
        full = (self.root / key).resolve()
        if self.root not in full.parents:
            raise ValueError("invalid storage key")
        return full

    def _write_atomic(self, key: str, data: bytes) -> None:
        target = self.path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)

    def save_snapshot(self, event_id: UUID, data: bytes) -> str:
        key = f"snapshots/{event_id}-{uuid.uuid4().hex}.jpg"
        self._write_atomic(key, data)
        return key

    async def save_clip(self, event_id: UUID, chunks: AsyncIterator[bytes], max_bytes: int) -> tuple[str, int]:
        key = f"clips/{event_id}-{uuid.uuid4().hex}.mp4"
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

    def delete(self, key: str, *, raise_on_error: bool = False) -> None:
        try:
            self.path(key).unlink(missing_ok=True)
        except OSError:
            if raise_on_error:
                raise
            logger.exception("Could not remove unused media file %s", key)


@lru_cache
def get_storage() -> LocalStorage:
    return LocalStorage(Path(get_settings().media_dir))
