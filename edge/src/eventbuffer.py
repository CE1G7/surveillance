import json
import logging
import shutil
import threading
import time
from pathlib import Path
from uuid import UUID

log = logging.getLogger(__name__)

EVENT_FILE = "event.json"
CLIP_FILE = "clip.mp4"
TMP_PREFIX = "."


class BufferedEvent:
    def __init__(self, path: Path):
        self.path = path
        self.event_id = UUID(path.name.split("_", 1)[1])

    def load(self) -> tuple[dict, bytes | None]:
        event = json.loads((self.path / EVENT_FILE).read_text())
        clip_path = self.path / CLIP_FILE
        clip = clip_path.read_bytes() if clip_path.exists() else None
        return event, clip


class EventBuffer:
    def __init__(self, directory: str | Path, max_events: int = 200):
        self.dir = Path(directory)
        self.max_events = max_events
        self._lock = threading.Lock()
        self.dir.mkdir(parents=True, exist_ok=True)
        for leftover in self.dir.glob(f"{TMP_PREFIX}*"):  # writes cut short by a crash
            shutil.rmtree(leftover, ignore_errors=True)

    def put(self, event_id: UUID, event: dict, clip: bytes | None) -> None:
        name = f"{time.time_ns():020d}_{event_id}"
        tmp = self.dir / f"{TMP_PREFIX}{name}"
        tmp.mkdir()
        (tmp / EVENT_FILE).write_text(json.dumps(event))
        if clip:
            (tmp / CLIP_FILE).write_bytes(clip)
        with self._lock:
            tmp.rename(self.dir / name)
            self._drop_oldest_over_limit()

    def attach_clip(self, event_id: UUID, clip: bytes) -> bool:
        with self._lock:
            for entry in self._entries():
                if entry.name.endswith(f"_{event_id}"):
                    tmp = entry / f"{TMP_PREFIX}{CLIP_FILE}"
                    tmp.write_bytes(clip)
                    tmp.rename(entry / CLIP_FILE)  # atomic: a reader never sees half a clip
                    return True
        return False

    def pending(self) -> list[BufferedEvent]:
        with self._lock:
            return [BufferedEvent(p) for p in self._entries()]

    def remove(self, item: BufferedEvent) -> None:
        shutil.rmtree(item.path, ignore_errors=True)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries())

    def _entries(self) -> list[Path]:
        return sorted(p for p in self.dir.iterdir() if p.is_dir() and not p.name.startswith(TMP_PREFIX))

    def _drop_oldest_over_limit(self) -> None:
        entries = self._entries()
        for old in entries[:max(0, len(entries) - self.max_events)]:
            log.warning("event buffer full (%d), dropping oldest event %s", self.max_events, old.name)
            shutil.rmtree(old, ignore_errors=True)
