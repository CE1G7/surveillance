"""Durable per-UUID disk queue for two-phase edge alerts and MP4 clips."""
import base64
import json
import logging
import os
import shutil
import threading
import time
from collections import Counter
from pathlib import Path
from uuid import UUID

log = logging.getLogger(__name__)
EDGE_PREFIX = "/api/v1/edge"
SNAPSHOT_LIMIT, CLIP_LIMIT = 5 * 1024**2, 200 * 1024**2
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
        self.clock, self._cv = clock, threading.Condition(threading.RLock())
        self._version, self._entries, self._in_flight = 0, {}, set()
        self.stats = Counter()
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
            return dict(e) if (e := self._entries.get(str(uid))) is not None else None

    def snapshot_path(self, uid) -> Path:
        return self.dir / str(uid) / SNAPSHOT

    def clip_path(self, uid) -> Path:
        return self.dir / str(uid) / CLIP

    def _entry(self, uid: str, payload: dict, d: dict | None = None, *, clip_ok: bool = False) -> dict:
        d = d or {}
        return {
            "id": uid, "payload": dict(payload), "alert_sent": bool(d.get("alert_sent")),
            "clip_ready": bool(d.get("clip_ready")) and clip_ok, "clip_upload_url": d.get("clip_upload_url"),
            "attempts": int(d.get("attempts", 0)), "next_retry_at": float(d.get("next_retry_at", 0.0)),
            "created_at": float(d.get("created_at", self.clock())), "no_clip": bool(d.get("no_clip")),
        }

    def _recover(self) -> None:
        for child in sorted(self.dir.iterdir()):
            if child.name.startswith(".") or not child.is_dir():
                continue
            for tmp in child.glob("*.tmp"):
                tmp.unlink(missing_ok=True)
            try:
                uid, data = str(UUID(child.name)), json.loads((child / MANIFEST).read_bytes())
                if not isinstance(data, dict) or not isinstance(data.get("payload"), dict):
                    raise ValueError("invalid manifest")
                clip_ok = (child / CLIP).is_file() and (child / CLIP).stat().st_size > 0
                entry = self._entry(uid, data["payload"], data, clip_ok=clip_ok)
                if entry["alert_sent"] and entry["no_clip"] and not entry["clip_ready"]:
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    self._entries[uid] = entry
            except Exception as e:
                log.warning("eventbuffer: removing corrupt entry %s (%s)", child.name, e)
                shutil.rmtree(child, ignore_errors=True)

    def _save(self, uid: str) -> None:
        _atomic_write(self.dir / uid / MANIFEST, json.dumps(self._entries[uid], sort_keys=True).encode("utf-8"))

    def _delete(self, uid: str) -> None:
        self._entries.pop(uid, None)
        self._in_flight.discard(uid)
        shutil.rmtree(self.dir / uid, ignore_errors=True)

    def create_alert(self, uid, payload: dict, snapshot_bytes: bytes | None = None) -> dict:
        uid = str(UUID(str(uid)))
        with self._cv:
            edir = self.dir / uid
            edir.mkdir(parents=True, exist_ok=True)
            if snapshot_bytes:
                _atomic_write(edir / SNAPSHOT, bytes(snapshot_bytes))
            self._entries[uid] = entry = self._entry(uid, payload)
            self._save(uid)
            self.stats["created"] += 1
            while len(self._entries) > self.max_events:
                if not (victims := [e for k, e in self._entries.items() if k not in self._in_flight]):
                    break
                self._delete(min(victims, key=lambda e: (e["created_at"], e["id"]))["id"])
                self.stats["evicted"] += 1
            self._bump()
            return dict(entry)

    def attach_clip(self, uid, mp4_path) -> bool:
        uid, src = str(uid), Path(mp4_path)
        with self._cv:
            if (entry := self._entries.get(uid)) is None:
                src.unlink(missing_ok=True)
                return False
            shutil.move(str(src), str(self.clip_path(uid)))
            entry["clip_ready"], entry["no_clip"] = True, False
            if entry["alert_sent"]:
                entry["next_retry_at"] = 0.0
            self._save(uid)
            self._bump()
            return True

    def mark_clip_failed(self, uid, reason: str = "") -> None:
        uid = str(uid)
        with self._cv:
            if (entry := self._entries.get(uid)) is None:
                return
            entry["no_clip"] = True
            self._delete(uid) if entry["alert_sent"] else self._save(uid)
            self._bump()

    def load_alert_payload(self, uid) -> dict:
        uid = str(uid)
        with self._cv:
            body = dict(self._entries[uid]["payload"])
        snap = self.snapshot_path(uid)
        body["snapshot_base64"] = base64.b64encode(snap.read_bytes()).decode("ascii") if snap.is_file() else None
        return body

    def _eligible(self, lane: str) -> list[dict]:
        return [e for k, e in self._entries.items() if k not in self._in_flight
                and (not e["alert_sent"] if lane == "alerts" else (e["alert_sent"] and e["clip_ready"]))]

    def _take(self, lane: str) -> dict | None:
        now = float(self.clock())
        with self._cv:
            if not (ready := [e for e in self._eligible(lane) if e["next_retry_at"] <= now]):
                return None
            chosen = min(ready, key=lambda e: (e["next_retry_at"], e["created_at"], e["id"]))
            self._in_flight.add(chosen["id"])
            return dict(chosen)

    def next_alert(self) -> dict | None:
        return self._take("alerts")

    def next_clip(self) -> dict | None:
        return self._take("clips")

    def next_due(self, lane: str) -> float | None:
        with self._cv:
            return min((e["next_retry_at"] for e in self._eligible(lane)), default=None)

    def mark_alert_sent(self, uid, clip_upload_url: str | None, has_clip: bool = False) -> None:
        uid = str(uid)
        with self._cv:
            self._in_flight.discard(uid)
            if (entry := self._entries.get(uid)) is None:
                return
            self.stats["delivered"] += 1
            if has_clip or (entry.get("no_clip") and not entry["clip_ready"]):
                self._delete(uid)
            else:
                entry.update(alert_sent=True, clip_upload_url=clip_upload_url, attempts=0, next_retry_at=0.0)
                self._save(uid)
            self._bump()

    def mark_clip_sent(self, uid) -> None:
        uid = str(uid)
        with self._cv:
            if uid in self._entries:
                self.stats["clips_sent"] += 1
                self._delete(uid)
            self._in_flight.discard(uid)
            self._bump()

    def reschedule(self, uid, delay_s: float, error: str = "", *, reset_alert: bool = False) -> None:
        uid = str(uid)
        with self._cv:
            self._in_flight.discard(uid)
            if (entry := self._entries.get(uid)) is None:
                return
            entry["attempts"] = int(entry.get("attempts", 0)) + 1
            entry["next_retry_at"] = float(self.clock()) + max(0.0, float(delay_s))
            if reset_alert:
                entry["alert_sent"] = False
            self._save(uid)
            self._bump()

    def drop(self, uid, reason: str = "") -> None:
        uid = str(uid)
        with self._cv:
            if uid in self._entries:
                log.warning("eventbuffer: dropping %s (%s)", uid, reason or "terminal")
                self._delete(uid)
                self.stats["dropped"] += 1
            self._in_flight.discard(uid)
            self._bump()
