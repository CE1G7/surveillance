"""Durable per-UUID disk queue for two-phase edge alerts and MP4 clips."""
import base64
import copy
import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from uuid import UUID

log = logging.getLogger(__name__)

EDGE_PREFIX = "/api/v1/edge"
SNAPSHOT_LIMIT = 5 * 1024**2
CLIP_LIMIT = 200 * 1024**2
MANIFEST, SNAPSHOT, CLIP = "manifest.json", "snapshot.jpg", "clip.mp4"


def upload_path(uid) -> str:
    return f"{EDGE_PREFIX}/events/{uid}/clip"


def valid_upload_url(url, uid) -> bool:
    return (isinstance(url, str) and url.startswith("/") and not url.startswith("//")
            and "?" not in url and url.endswith(upload_path(uid)))


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class EventBuffer:
    """Disk-backed queue under ``<dir>/<uuid>/`` (``manifest.json``, ``snapshot.jpg``, ``clip.mp4``)."""

    def __init__(self, directory, max_events: int | None = None, *, clock=time.time):
        self.dir = Path(directory)
        self.max_events = max(1, int(os.getenv("EVENT_BUFFER_MAX", "200") if max_events is None else max_events))
        self.clock = clock
        self._cv = threading.Condition(threading.RLock())
        self._version = 0
        self._entries: dict[str, dict] = {}
        self._in_flight: dict[str, set[str]] = {"alerts": set(), "clips": set()}
        self.stats = dict(created=0, evicted=0, failed=0, delivered=0, clips_sent=0)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._recover()

    @property
    def version(self) -> int:
        with self._cv:
            return self._version

    def _bump(self) -> None:
        self._version += 1
        self._cv.notify_all()

    def notify(self) -> None:
        with self._cv:
            self._bump()

    def wait(self, seen_version: int, timeout: float | None = None) -> bool:
        with self._cv:
            return self._cv.wait_for(lambda: self._version != seen_version, timeout=timeout)

    def __len__(self) -> int:
        with self._cv:
            return len(self._entries)

    def ids(self) -> list[UUID]:
        with self._cv:
            return [UUID(e["id"]) for e in sorted(self._entries.values(), key=lambda e: (e["created_at"], e["id"]))]

    def get(self, uid) -> dict | None:
        with self._cv:
            e = self._entries.get(str(uid))
            return copy.deepcopy(e) if e is not None else None

    def snapshot_path(self, uid) -> Path:
        return self.dir / str(uid) / SNAPSHOT

    def clip_path(self, uid) -> Path:
        return self.dir / str(uid) / CLIP

    def _recover(self) -> None:
        for child in sorted(self.dir.iterdir()):
            if child.name == "failed" or child.name.startswith(".") or not child.is_dir():
                continue
            for tmp in child.glob("*.tmp"):
                tmp.unlink(missing_ok=True)
            try:
                uid = str(UUID(child.name))
                data = json.loads((child / MANIFEST).read_bytes())
                if not isinstance(data, dict) or not isinstance(data.get("payload"), dict):
                    raise ValueError("invalid manifest")
                clip_ok = (child / CLIP).is_file() and (child / CLIP).stat().st_size > 0
                entry = {
                    "id": uid, "payload": data["payload"],
                    "alert_sent": bool(data.get("alert_sent", False)),
                    "clip_ready": bool(data.get("clip_ready", False)) and clip_ok,
                    "clip_upload_url": data.get("clip_upload_url"),
                    "attempts": int(data.get("attempts", 0)),
                    "next_retry_at": float(data.get("next_retry_at", 0.0)),
                    "created_at": float(data.get("created_at", self.clock())),
                    "no_clip": bool(data.get("no_clip", False)),
                }
                if entry["alert_sent"] and entry["no_clip"] and not entry["clip_ready"]:
                    shutil.rmtree(child, ignore_errors=True)
                    continue
                self._entries[uid] = entry
            except Exception as e:
                log.warning("eventbuffer: isolating corrupt entry %s (%s)", child.name, e)
                self._archive(child)

    def _save(self, uid: str) -> None:
        _atomic_write(self.dir / uid / MANIFEST, json.dumps(self._entries[uid], sort_keys=True).encode("utf-8"))

    def _delete(self, uid: str) -> None:
        self._entries.pop(uid, None)
        self._in_flight["alerts"].discard(uid)
        self._in_flight["clips"].discard(uid)
        shutil.rmtree(self.dir / uid, ignore_errors=True)

    def _archive(self, src: Path) -> None:
        dst_root = self.dir / "failed"
        dst_root.mkdir(parents=True, exist_ok=True)
        dst = dst_root / src.name
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        shutil.move(str(src), str(dst))

    def create_alert(self, uid, payload: dict, snapshot_bytes: bytes | None = None) -> dict:
        uid_str = str(UUID(str(uid)))
        with self._cv:
            edir = self.dir / uid_str
            edir.mkdir(parents=True, exist_ok=True)
            if snapshot_bytes:
                _atomic_write(edir / SNAPSHOT, bytes(snapshot_bytes))
            entry = {
                "id": uid_str, "payload": copy.deepcopy(payload),
                "alert_sent": False, "clip_ready": False, "clip_upload_url": None,
                "attempts": 0, "next_retry_at": 0.0, "created_at": float(self.clock()), "no_clip": False,
            }
            self._entries[uid_str] = entry
            self._save(uid_str)
            self.stats["created"] += 1
            busy = self._in_flight["alerts"] | self._in_flight["clips"]
            while len(self._entries) > self.max_events:
                victims = [e for k, e in self._entries.items() if k not in busy]
                if not victims:
                    break
                oldest = min(victims, key=lambda e: (e["created_at"], e["id"]))
                self._delete(oldest["id"])
                self.stats["evicted"] += 1
            self._bump()
            return copy.deepcopy(entry)

    def attach_clip(self, uid, mp4_path) -> bool:
        uid_str, src = str(uid), Path(mp4_path)
        with self._cv:
            entry = self._entries.get(uid_str)
            if entry is None:
                src.unlink(missing_ok=True)
                return False
            dst = self.clip_path(uid_str)
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(src, dst)
            except OSError:
                shutil.move(str(src), str(dst))
            entry["clip_ready"], entry["no_clip"] = True, False
            if entry["alert_sent"]:
                entry["next_retry_at"] = 0.0
            self._save(uid_str)
            self._bump()
            return True

    def mark_clip_failed(self, uid, reason: str = "") -> None:
        uid_str = str(uid)
        with self._cv:
            entry = self._entries.get(uid_str)
            if entry is None:
                return
            entry["no_clip"] = True
            if reason:
                entry["last_error"] = str(reason)[:200]
            if entry["alert_sent"]:
                self._delete(uid_str)
            else:
                self._save(uid_str)
            self._bump()

    def load_alert_payload(self, uid) -> dict:
        uid_str = str(uid)
        with self._cv:
            body = copy.deepcopy(self._entries[uid_str]["payload"])
        snap = self.snapshot_path(uid_str)
        body["snapshot_base64"] = base64.b64encode(snap.read_bytes()).decode("ascii") if snap.is_file() else None
        return body

    def update_snapshot(self, uid, snapshot_bytes: bytes | None, *, reduced: bool = False) -> None:
        uid_str = str(uid)
        with self._cv:
            entry = self._entries.get(uid_str)
            if entry is None:
                return
            snap = self.snapshot_path(uid_str)
            if snapshot_bytes:
                _atomic_write(snap, bytes(snapshot_bytes))
            else:
                snap.unlink(missing_ok=True)
            if reduced:
                entry["snapshot_reduced"] = True
                self._save(uid_str)
            self._bump()

    def _eligible(self, lane: str) -> list[dict]:
        busy = self._in_flight[lane]
        if lane == "alerts":
            return [e for k, e in self._entries.items() if not e["alert_sent"] and k not in busy]
        return [e for k, e in self._entries.items() if e["alert_sent"] and e["clip_ready"] and k not in busy]

    def _take(self, lane: str) -> dict | None:
        now = float(self.clock())
        with self._cv:
            ready = [e for e in self._eligible(lane) if e["next_retry_at"] <= now]
            if not ready:
                return None
            chosen = min(ready, key=lambda e: (e["next_retry_at"], e["created_at"], e["id"]))
            self._in_flight[lane].add(chosen["id"])
            return copy.deepcopy(chosen)

    def next_alert(self) -> dict | None:
        return self._take("alerts")

    def next_clip(self) -> dict | None:
        return self._take("clips")

    def next_due(self, lane: str) -> float | None:
        with self._cv:
            times = [e["next_retry_at"] for e in self._eligible(lane)]
            return min(times) if times else None

    def mark_alert_sent(self, uid, clip_upload_url: str | None, has_clip: bool = False) -> None:
        uid_str = str(uid)
        with self._cv:
            self._in_flight["alerts"].discard(uid_str)
            entry = self._entries.get(uid_str)
            if entry is None:
                return
            self.stats["delivered"] += 1
            if has_clip or (entry.get("no_clip") and not entry["clip_ready"]):
                self._delete(uid_str)
            else:
                entry.update(alert_sent=True, clip_upload_url=clip_upload_url, attempts=0, next_retry_at=0.0)
                self._save(uid_str)
            self._bump()

    def mark_clip_sent(self, uid) -> None:
        uid_str = str(uid)
        with self._cv:
            if uid_str in self._entries:
                self.stats["clips_sent"] += 1
                self._delete(uid_str)
            else:
                self._in_flight["clips"].discard(uid_str)
            self._bump()

    def reschedule(self, uid, delay_s: float, error: str = "", *, reset_alert: bool = False) -> None:
        uid_str = str(uid)
        with self._cv:
            self._in_flight["alerts"].discard(uid_str)
            self._in_flight["clips"].discard(uid_str)
            entry = self._entries.get(uid_str)
            if entry is None:
                return
            entry["attempts"] = int(entry.get("attempts", 0)) + 1
            entry["next_retry_at"] = float(self.clock()) + max(0.0, float(delay_s))
            if error:
                entry["last_error"] = str(error)[:200]
            if reset_alert:
                entry["alert_sent"] = False
            self._save(uid_str)
            self._bump()

    def move_to_failed(self, uid, reason: str = "") -> None:
        uid_str = str(uid)
        with self._cv:
            self._in_flight["alerts"].discard(uid_str)
            self._in_flight["clips"].discard(uid_str)
            entry = self._entries.pop(uid_str, None)
            if entry is not None:
                if reason:
                    entry["last_error"] = str(reason)[:200]
                edir = self.dir / uid_str
                if edir.exists():
                    _atomic_write(edir / MANIFEST, json.dumps(entry, sort_keys=True).encode("utf-8"))
                    self._archive(edir)
                self.stats["failed"] += 1
            self._bump()
