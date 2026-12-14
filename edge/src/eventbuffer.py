"""Durable per-UUID event store shared by the recorder, the encoder and the dispatcher.

One directory per event UUID holds ``manifest.json`` (replaced atomically, file and
directory fsynced), the JPEG snapshot, the persisted recording frames and the
validated MP4. The manifest separates three state dimensions:

* ``alert``     pending -> in_flight -> confirmed | rejected
* ``recording`` open -> closed -> encoding -> ready | partial | terminal_failure
* ``upload``    waiting -> pending -> in_flight -> confirmed | reconciling | terminal_failure

Every network or encoder operation first *reserves* a lease for one ``op`` of one
UUID (``post``, ``reconcile``, ``put`` or ``encode``), releases the lock for the
slow work and then applies its result to the state as it is at that moment. A
second reservation of the same operation for the same UUID is refused, and a
result for a lease that is no longer held is ignored. The entry is only removed
once the alert is confirmed (or rejected), the evidence is resolved and no lease
or open recording remains, so a reader that saw "no clip" can never delete a
recording that is still being written or encoded.
"""
import base64
import copy
import hashlib
import io
import json
import logging
import math
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

import av

log = logging.getLogger(__name__)

SNAPSHOT_LIMIT = 5 * 1024**2   # API default for a decoded snapshot
CLIP_LIMIT = 200 * 1024**2     # API default for a clip upload
MANIFEST = "manifest.json"
SNAPSHOT = "snapshot.jpg"
CLIP = "clip.mp4"
FRAME_GLOB = "frame-*.jpg"
EDGE_PREFIX = "/api/v1/edge"
# Disk charged per entry for its manifest. Two slots: an atomic replace briefly needs both.
SLOT = 8192
ERROR_CHARS = 200
READY = ("ready", "partial")
OPS = ("post", "reconcile", "put", "encode")
STATES = {
    "alert": ("pending", "in_flight", "confirmed", "rejected"),
    "recording": ("open", "closed", "encoding", *READY, "terminal_failure"),
    "upload": ("waiting", "pending", "in_flight", "reconciling", "confirmed", "terminal_failure"),
}
DIAGNOSTIC_DIRS = ("failed", "corrupt")


def sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, data, *, durable_dir=True):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)
    if durable_dir:
        sync_dir(path.parent)


def clip_info(data):
    """Size and hash of an MP4 that opens and yields at least one video frame."""
    if not data or len(data) > CLIP_LIMIT or data[4:8] != b"ftyp":
        raise ValueError("invalid MP4 size or signature")
    try:
        with av.open(io.BytesIO(data)) as container:
            if not container.streams.video or next(container.decode(video=0), None) is None:
                raise ValueError("unreadable MP4")
    except av.error.FFmpegError as e:
        raise ValueError(f"unreadable MP4: {type(e).__name__}") from None
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def upload_path(uid):
    return f"{EDGE_PREFIX}/events/{uid}/clip"


def valid_upload_url(url, uid):
    """Only a path on the configured API: never send the edge key to another host."""
    return (isinstance(url, str) and url.startswith("/") and not url.startswith("//")
            and "?" not in url and url.endswith(upload_path(uid)))


def short(error):
    return str(error)[:ERROR_CHARS]


@dataclass(frozen=True)
class Job:
    """A reserved operation: the state as it was when the lease was taken."""
    path: Path
    op: str
    generation: int
    state: dict

    @property
    def uid(self):
        return UUID(self.path.name)

    def payload(self):
        """The stable EdgeEventCreate body, snapshot re-attached from disk."""
        body = dict(self.state["body"])
        body["snapshot_base64"] = None
        if self.state["snapshot"]:
            data = (self.path / SNAPSHOT).read_bytes()
            if hashlib.sha256(data).hexdigest() != self.state["snapshot"]:
                raise ValueError("snapshot changed on disk")
            body["snapshot_base64"] = base64.b64encode(data).decode("ascii")
        return body

    def snapshot(self):
        return (self.path / SNAPSHOT).read_bytes() if self.state["snapshot"] else None

    def frames(self):
        return sorted(self.path.glob(FRAME_GLOB))

    def clip(self):
        """The published MP4, checked against the hash recorded when it was validated."""
        data = (self.path / CLIP).read_bytes()
        info = self.state.get("clip") or {}
        if len(data) != info.get("size") or hashlib.sha256(data).hexdigest() != info.get("sha256"):
            raise ValueError("clip changed on disk")
        return data


class EventBuffer:
    def __init__(self, directory, max_events=None, max_bytes=None, *, clock=time.time,
                 archive_max=None, archive_bytes=None):
        self.dir = Path(directory)
        self.max_events = int(os.getenv("EVENT_BUFFER_MAX", "200")) if max_events is None else int(max_events)
        self.max_bytes = (int(os.getenv("EVENT_BUFFER_MAX_BYTES", str(4 * 1024**3)))
                          if max_bytes is None else int(max_bytes))
        if self.max_events < 1 or self.max_bytes < 4 * SLOT:
            raise ValueError("event buffer budget too small")
        self.archive_max = max(1, self.max_events // 4) if archive_max is None else archive_max
        self.archive_bytes = self.max_bytes // 4 if archive_bytes is None else archive_bytes
        self.clock = clock
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._version = 0
        self._index = {}
        self._reserved = 0
        self.stats = dict(rejected_alerts=0, evicted=0, dropped_frames=0, archived=0, corrupt=0)
        self.dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._recover()

    # --- inspection ---------------------------------------------------------

    def __len__(self):
        with self._lock:
            return len(self._index)

    def read(self, uid):
        """The committed manifest on disk."""
        return json.loads((self.dir / str(uid) / MANIFEST).read_bytes())

    def state(self, uid):
        """A copy of the current state, or None once the entry is gone."""
        with self._lock:
            state = self._index.get(self.dir / str(uid))
            return copy.deepcopy(state) if state else None

    def ids(self):
        with self._lock:
            return [UUID(p.name) for p, _ in self._ordered()]

    def used_bytes(self):
        with self._lock:
            return sum(2 * SLOT + s["bytes"] for s in self._index.values()) + self._reserved

    def metrics(self):
        """Backlog for health reporting: entries, bytes, age of the oldest undelivered alert."""
        with self._lock:
            now = self.clock()
            pending = [s["created"] for s in self._index.values() if s["alert"] in ("pending", "in_flight")]
            uploads = [s for s in self._index.values() if s["upload"] not in ("confirmed", "terminal_failure")]
            return dict(entries=len(self._index), bytes=self.used_bytes(),
                        pending_alerts=len(pending), pending_uploads=len(uploads),
                        oldest_pending_alert_s=now - min(pending) if pending else 0.0, **self.stats)

    @property
    def version(self):
        with self._lock:
            return self._version

    def wait(self, seen, timeout):
        """Block until something changed since ``seen`` (a ``version``) or timeout."""
        with self._changed:
            return self._changed.wait_for(lambda: self._version != seen, timeout)

    def notify(self):
        with self._changed:
            self._version += 1
            self._changed.notify_all()

    def next_due(self, ops):
        ops = (ops,) if isinstance(ops, str) else ops
        with self._lock:
            due = [s["due"].get(op, 0) for s in self._index.values() for op in ops
                   if self._eligible(s, op) and op not in s["leases"]]
            return min(due) if due else None

    # --- persistence primitives --------------------------------------------

    def _ordered(self):
        return sorted(self._index.items(), key=lambda item: (item[1]["created"], item[0].name))

    def _save(self, path, state):
        state["generation"] += 1
        data = json.dumps(state, allow_nan=False, sort_keys=True).encode()
        if len(data) > SLOT:
            raise ValueError("manifest too large")
        atomic_write(path / MANIFEST, data)

    def _commit(self, path, state):
        if state["alert"] == "confirmed" and state["upload"] == "waiting":
            if state["recording"] in READY:
                state["upload"] = "pending"
            elif state["recording"] == "terminal_failure":
                state["upload"] = "terminal_failure"
        self._save(path, state)
        self._index[path] = state
        self._finish(path, state)
        self._version += 1
        self._changed.notify_all()

    def _finish(self, path, state):
        """Release the entry once nothing can still change it."""
        if state["leases"] or state["recording"] == "open":
            return
        if state["alert"] == "rejected":
            self._archive(path, "failed")
        elif state["alert"] == "confirmed" and state["upload"] in ("confirmed", "terminal_failure"):
            if state["upload"] == "terminal_failure":
                self._archive(path, "failed")
            else:
                self._discard(path)
        else:
            return
        self._index.pop(path, None)

    def _discard(self, path):
        # A crash during recursive deletion leaves only a committed tombstone.
        trash = self.dir / (".done-" + uuid4().hex)
        path.rename(trash)
        sync_dir(self.dir)
        shutil.rmtree(trash, ignore_errors=True)

    def _archive(self, path, reason):
        """Keep terminal failures apart for diagnosis, under their own budget."""
        archive = self.dir / reason
        archive.mkdir(exist_ok=True)
        path.rename(archive / f"{time.time_ns():020d}-{path.name}")
        sync_dir(archive)
        sync_dir(self.dir)
        self.stats["corrupt" if reason == "corrupt" else "archived"] += 1
        log.warning("event %s moved to %s/", path.name, reason)
        total = 0
        for n, entry in enumerate(sorted(archive.iterdir(), reverse=True)):
            if entry.is_dir():
                total += sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
            if n >= self.archive_max or total > self.archive_bytes:
                shutil.rmtree(entry, ignore_errors=True) if entry.is_dir() else entry.unlink()

    def _room(self, amount, evidence=True):
        """Evidence may not use the space reserved for the manifests of new alerts."""
        used = sum(2 * SLOT + s["bytes"] for s in self._index.values()) + self._reserved
        reserve = min(self.max_bytes // 10, self.max_events * 2 * SLOT) if evidence else 0
        return used + amount <= self.max_bytes - reserve

    def _evict(self):
        """Free one entry for a new alert: the oldest confirmed alert whose clip is
        still pending. Its evidence goes to the bounded archive, counted, never silently."""
        for path, state in self._ordered():
            if (state["alert"] == "confirmed" and not state["leases"] and state["recording"] != "open"
                    and state["upload"] not in ("confirmed", "terminal_failure")):
                state = copy.deepcopy(state)
                state["upload"] = "terminal_failure"
                state["errors"]["upload"] = "evicted: event buffer full"
                self.stats["evicted"] += 1
                log.error("event buffer full: clip of %s evicted to make room for a new alert", path.name)
                self._commit(path, state)
                return True
        return False

    # --- recording ------------------------------------------------------------

    def begin(self, uid: UUID, body: dict, snapshot: bytes | None = None, *, created=None, fps=24.0):
        """Accept an alert on disk: manifest and snapshot, before any network I/O.
        Returns False for a UUID that already exists. Raises BufferError if full."""
        path = self.dir / str(uid)
        body = dict(body)
        encoded = body.pop("snapshot_base64", None)
        if snapshot is None and encoded:
            snapshot = base64.b64decode(encoded, validate=True)
        data = snapshot or b""
        with self._lock:
            if path in self._index or path.exists():
                return False
            while ((len(self._index) >= self.max_events or not self._room(2 * SLOT, False))
                   and self._evict()):
                pass
            if len(self._index) >= self.max_events or not self._room(2 * SLOT, False):
                self.stats["rejected_alerts"] += 1
                raise BufferError("event capacity exceeded")
            if len(data) > SNAPSHOT_LIMIT or not self._room(2 * SLOT + len(data)):
                log.warning("omitting oversized snapshot for %s (%d bytes)", uid, len(data))
                data = b""
            state = dict(version=1, id=str(uid), body=body, generation=0, bytes=len(data),
                         created=self.clock() if created is None else created, fps=float(fps),
                         snapshot=hashlib.sha256(data).hexdigest() if data else None,
                         alert="pending", recording="open", upload="waiting", quality=0,
                         leases={}, attempts={}, due={}, errors={}, acks={})
            tmp = self.dir / f".new-{uid}"
            tmp.mkdir()
            try:
                if data:
                    atomic_write(tmp / SNAPSHOT, data, durable_dir=False)
                self._save(tmp, state)
                tmp.rename(path)
                sync_dir(self.dir)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
            self._index[path] = state
            self.notify()
            return True

    def append(self, uid, frame_id, jpeg):
        """Persist one recording frame. The manifest is not rewritten per frame:
        recovery derives the index from the frame files themselves."""
        path = self.dir / str(uid)
        jpeg = bytes(jpeg)
        with self._lock:
            state = self._index.get(path)
            if not state or state["recording"] != "open" or state["alert"] == "rejected":
                return False
            if not self._room(len(jpeg)):
                self.stats["dropped_frames"] += 1
                raise BufferError("evidence capacity exceeded")
            self._reserved += len(jpeg)
        try:
            atomic_write(path / f"frame-{int(frame_id):020d}.jpg", jpeg, durable_dir=False)
        finally:
            with self._lock:
                self._reserved -= len(jpeg)
        with self._lock:
            state = self._index.get(path)
            if state:
                state["bytes"] += len(jpeg)
        return True

    def close(self, uid, error=None, *, dropped=0):
        """Seal the recording. The encoder may only start after this commit."""
        path = self.dir / str(uid)
        with self._lock:
            current = self._index.get(path)
            if not current or current["recording"] != "open":
                return False
            sync_dir(path)  # frame renames become durable together
            state = copy.deepcopy(current)
            state["frames"] = len(list(path.glob(FRAME_GLOB)))
            state["dropped"] = state.get("dropped", 0) + dropped
            if error:
                state["errors"]["recording"] = short(error)
                state["recording"] = "terminal_failure"
            else:
                state["recording"] = "closed"
            self._commit(path, state)
            return True

    # --- operations -----------------------------------------------------------

    @staticmethod
    def _eligible(state, op):
        if op == "post":
            return state["alert"] == "pending"
        if op == "reconcile":
            return state["alert"] == "confirmed" and state["upload"] == "reconciling"
        if op == "put":
            return state["upload"] == "pending"
        if op == "encode":
            return (state["recording"] == "closed" and state["alert"] != "rejected"
                    and state["upload"] not in ("confirmed", "terminal_failure"))
        raise ValueError(op)

    def reserve(self, ops, uid=None):
        """Lease the oldest due operation among ``ops``. One lease per (UUID, op)."""
        ops = (ops,) if isinstance(ops, str) else tuple(ops)
        with self._lock:
            now = self.clock()
            for path, current in self._ordered():
                if uid is not None and path.name != str(uid):
                    continue
                for op in ops:
                    if (not self._eligible(current, op) or op in current["leases"]
                            or current["due"].get(op, 0) > now):
                        continue
                    state = copy.deepcopy(current)
                    if op == "post":
                        state["alert"] = "in_flight"
                        state.setdefault("first_attempt", now)
                    elif op == "put":
                        state["upload"] = "in_flight"
                    elif op == "encode":
                        state["recording"] = "encoding"
                    state["attempts"][op] = state["attempts"].get(op, 0) + 1
                    state["leases"][op] = state["generation"] + 1
                    self._commit(path, state)
                    return Job(path, op, state["generation"], copy.deepcopy(state))
        return None

    def _leased(self, job):
        current = self._index.get(job.path)
        if not current or current["leases"].get(job.op) != job.generation:
            return None
        state = copy.deepcopy(current)
        del state["leases"][job.op]
        return state

    def complete(self, job, ack=None, *, error=None, retry_at=None, omit_snapshot=False,
                 snapshot=None, reencode=False, note=None):
        """Apply the result of a reserved operation to the *current* state.

        ``error`` with ``retry_at`` reschedules (persisted); without it the
        operation failed terminally. ``reencode`` sends the recording back to the
        encoder at the next quality step (413 on a clip)."""
        with self._lock:
            state = self._leased(job)
            if state is None:
                return False
            op = job.op
            state.update(note or {})
            if omit_snapshot or snapshot is not None:
                self._replace_snapshot(job.path, state, snapshot)
            if reencode:
                clip = job.path / CLIP
                if clip.exists():
                    state["bytes"] = max(0, state["bytes"] - clip.stat().st_size)
                    clip.unlink()
                state.pop("clip", None)
                state["quality"] = state.get("quality", 0) + 1
                state["recording"] = "closed"
                state["upload"] = "waiting"
                state["errors"][op] = short(error)
            elif error is not None:
                state["errors"][op] = short(error)
                if retry_at is not None:
                    state["due"][op] = retry_at
                if op == "post":
                    state["alert"] = "pending" if retry_at is not None else "rejected"
                elif op == "encode":
                    state["recording"] = "closed" if retry_at is not None else "terminal_failure"
                elif retry_at is None:
                    state["upload"] = "terminal_failure"
                else:  # ambiguous PUT or failed reconciliation: ask the API first
                    state["upload"] = "reconciling"
                    state["due"]["reconcile"] = retry_at
            else:
                state["errors"].pop(op, None)
                state["acks"][op] = ack
                if op == "put":
                    state["upload"] = "confirmed"
                else:  # post or reconcile: a valid EdgeEventAck for this UUID
                    state["alert"] = "confirmed"
                    state["upload_url"] = ack["clip_upload_url"]
                    if ack["has_clip"]:
                        state["upload"] = "confirmed"
                    elif op == "reconcile" or state["upload"] == "waiting":
                        state["upload"] = "pending" if state["recording"] in READY else "waiting"
            self._commit(job.path, state)
            return True

    def _replace_snapshot(self, path, state, data):
        file = path / SNAPSHOT
        if data:
            atomic_write(file, data)
            state["snapshot"] = hashlib.sha256(data).hexdigest()
        else:
            file.unlink(missing_ok=True)
            state["snapshot"] = None
        state["bytes"] = sum(f.stat().st_size for f in path.iterdir()
                             if f.is_file() and f.name != MANIFEST)

    def publish(self, job, data, *, partial=False):
        """Store a validated MP4 for a reserved ``encode`` and mark it ready."""
        info = clip_info(data)
        with self._lock:
            if self._leased(job) is None:
                return False
            if not self._room(len(data)):
                raise BufferError("clip capacity exceeded")
            self._reserved += len(data)
        try:
            atomic_write(job.path / CLIP, data)
            with self._lock:
                state = self._leased(job)
                if state is None:
                    return False
                state.update(clip=info, bytes=state["bytes"] + len(data),
                             recording="partial" if partial else "ready")
                state["errors"].pop("encode", None)
                self._commit(job.path, state)
                return True
        finally:
            with self._lock:
                self._reserved -= len(data)

    # --- recovery -------------------------------------------------------------

    def _restore(self, path):
        uid = UUID(path.name)
        state = self.read(uid)
        if (state["id"] != str(uid) or state["version"] != 1 or
                not isinstance(state["body"], dict) or type(state["generation"]) is not int or
                not math.isfinite(state["created"]) or not math.isfinite(state["fps"]) or
                any(state[k] not in choices for k, choices in STATES.items()) or
                any(not isinstance(state[k], dict) for k in ("leases", "acks", "attempts", "due", "errors")) or
                any(not math.isfinite(t) for t in state["due"].values()) or
                any(type(n) is not int for n in state["attempts"].values())):
            raise ValueError("invalid manifest")
        if state["alert"] == "confirmed":
            ack = state["acks"].get("post") or state["acks"].get("reconcile")
            if not ack or ack["id"] != str(uid) or not valid_upload_url(state.get("upload_url"), uid):
                raise ValueError("invalid persisted acknowledgement")
        for leftover in path.glob("*.tmp"):
            leftover.unlink()
        if state["snapshot"]:
            try:
                Job(path, "post", 0, state).payload()
            except (OSError, ValueError):
                log.warning("event %s: snapshot unreadable after restart, sending without it", uid)
                state["errors"]["snapshot"] = "unreadable after restart"
                state["snapshot"] = None
                (path / SNAPSHOT).unlink(missing_ok=True)
        # Operations cut short by the restart are repeated or reconciled, never assumed.
        state["leases"].clear()
        if state["alert"] == "in_flight":
            state["alert"] = "pending"
        if state["upload"] == "in_flight":
            state["upload"] = "reconciling"
            state["due"]["reconcile"] = 0
        clip = path / CLIP
        if clip.exists():
            try:
                if clip.stat().st_size > CLIP_LIMIT:
                    raise ValueError("oversized clip")
                info = clip_info(clip.read_bytes())
                if state.get("clip", info) != info:
                    raise ValueError("clip changed")
                state["clip"] = info
                if state["recording"] not in READY:
                    state["recording"] = "partial" if state.get("interrupted") else "ready"
            except ValueError as e:
                log.warning("event %s: discarding invalid clip (%s)", uid, e)
                clip.rename(path / f"invalid-{time.time_ns()}.mp4")
                state.pop("clip", None)
                if state["recording"] in READY:
                    state["recording"] = "closed"
        elif state["recording"] in READY:
            state.pop("clip", None)
            state["recording"] = "closed"
        if state["recording"] == "open":
            state["interrupted"] = True  # nothing after the crash can be recorded
            state["recording"] = "closed"
        elif state["recording"] == "encoding":
            state["recording"] = "closed"
        if state["recording"] == "closed" and state["upload"] == "pending":
            state["upload"] = "waiting"
        if state["recording"] == "closed" and not any(path.glob(FRAME_GLOB)):
            state["recording"] = "terminal_failure"
            state["errors"]["recording"] = "no evidence persisted"
        state["bytes"] = sum(f.stat().st_size for f in path.iterdir() if f.is_file() and f.name != MANIFEST)
        self._commit(path, state)

    def _recover(self):
        legacy = []
        for path in sorted(self.dir.iterdir()):
            name = path.name
            if path.is_symlink() or not path.is_dir() or name in DIAGNOSTIC_DIRS:
                continue
            try:
                if name.startswith(".done-"):
                    if len(name) == 38 and UUID(name[6:]).hex == name[6:]:
                        shutil.rmtree(path)  # our own committed tombstone
                    continue
                if name.startswith(".new-"):
                    dest = self.dir / str(UUID(name[5:]))
                    if not (path / MANIFEST).exists():
                        raise ValueError("staging directory without manifest")
                    if dest.exists():
                        raise ValueError("duplicate staging directory")
                    path.rename(dest)
                    sync_dir(self.dir)
                    path = dest
                elif "_" in name and name.lstrip(".").split("_", 1)[0].isdigit():
                    legacy.append(path)
                    continue
                elif name.startswith("."):
                    continue  # not ours: never delete unknown hidden directories
                self._restore(path)
            except (KeyError, ValueError, TypeError, AttributeError, OSError, json.JSONDecodeError) as e:
                log.error("isolating unreadable event directory %s: %s", name, short(e))
                if path.exists():
                    self._archive(path, "corrupt")
        # Migrate the previous ``timestamp_UUID/event.json`` layout after the
        # canonical entries are loaded: an interrupted migration can see both.
        for path in legacy:
            try:
                self._migrate(path)
            except BufferError:
                log.error("legacy event %s kept for later: event buffer full", path.name)
            except (KeyError, ValueError, TypeError, OSError, json.JSONDecodeError) as e:
                log.error("isolating unreadable legacy event %s: %s", path.name, short(e))
                if path.exists():
                    self._archive(path, "corrupt")

    def _migrate(self, path):
        stamp, key = path.name.lstrip(".").split("_", 1)
        uid = UUID(key)
        body = json.loads((path / "event.json").read_bytes())
        if not isinstance(body, dict):
            raise ValueError("invalid legacy payload")
        dest = self.dir / str(uid)
        clip = path / CLIP
        data = None
        if clip.exists():
            if clip.stat().st_size > CLIP_LIMIT:
                raise ValueError("oversized legacy clip")
            data = clip.read_bytes()
            clip_info(data)
        if dest not in self._index:
            self.begin(uid, body, created=int(stamp) / 1e9)
            if data is None:
                self.close(uid, "legacy event without clip")
            else:
                self.close(uid)
                job = self.reserve("encode", uid)
                if job is None or not self.publish(job, data):
                    raise ValueError("could not import legacy clip")
        else:
            current = self._index[dest]
            expected = dict(body)
            expected.pop("snapshot_base64", None)
            if current["body"] != expected:
                raise ValueError("legacy entry conflicts with an existing UUID")
        self._discard(path)
