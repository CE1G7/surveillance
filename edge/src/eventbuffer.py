"""Durable per-UUID event store shared by the recorder, the encoder and the dispatcher.

One directory per event UUID holds ``manifest.json`` (replaced atomically, file and
directory fsynced), the JPEG snapshot, the persisted recording frames (raw JPEG
files, hard-linked between overlapping recordings of a camera, plus a
``frames.jsonl`` index with capture time and boxes) and the validated MP4. The manifest separates three state dimensions:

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

Due operations are served in the order they became due: a retry by its due time,
new work (never scheduled) by its creation time, then the oldest entry. An entry
rescheduled again and again goes behind work that was due before it, and a retry
whose time has come is never overtaken indefinitely by work created after it; a
retry still backing off is not eligible at all and lets the next entry through.

Evidence is admitted together with a margin (``OUTPUT_MARGIN``) for the MP4 it will
become. The margins are *soft*: a new alert may take them (alerts have priority), so
at most the free space is counted for them and ``used_bytes() <= max_bytes`` always
holds. An MP4 is published only if the buffer stays within ``max_bytes`` once it is
in place; a clip that does not fit fails after bounded retries, never over budget.

Recovery tells corruption from I/O: an unreadable or invalid manifest or MP4 goes to
``corrupt/`` (or the clip is set aside), but an ``OSError`` (ENOSPC, EIO...), PyAV's
I/O errors included, leaves the entry untouched on disk, marks the buffer
``degraded`` and is retried later. A staging directory promoted to its canonical
name is indexed even if the directory fsync after the rename fails; that fsync is
retried (``degraded``) until it succeeds. A manifest that recovery does not change
is not rewritten.
"""
import base64
import copy
import errno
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

if __package__:
    from .utils import sha256_file
else:
    from utils import sha256_file

log = logging.getLogger(__name__)

SNAPSHOT_LIMIT = 5 * 1024**2   # API default for a decoded snapshot
CLIP_LIMIT = 200 * 1024**2     # API default for a clip upload
MANIFEST = "manifest.json"
SNAPSHOT = "snapshot.jpg"
CLIP = "clip.mp4"
FRAME_GLOB = "frame-*.jpg"
FRAME_INDEX = "frames.jsonl"
CLIP_PART = "clip.part.tmp"  # encoder output before validation; removed on restart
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
OUTPUT_MARGIN = float(os.getenv("EVENT_OUTPUT_MARGIN", "0.5"))  # MP4 room per evidence byte
RECOVERY_RETRY_S = 30.0


class _Later(OSError):
    """Not corrupt, not possible yet: keep the directory and retry the recovery."""


# System errors PyAV may report while opening or decoding a perfectly valid file:
# they say nothing about the MP4 itself.
TRANSIENT_ERRNOS = frozenset(getattr(errno, name) for name in (
    "EIO", "ENOSPC", "ENOMEM", "EACCES", "EPERM", "EROFS", "EAGAIN", "EWOULDBLOCK", "EINTR", "EBUSY",
    "ETIMEDOUT", "ENFILE", "EMFILE", "ESTALE", "EDQUOT", "ENOENT", "ENXIO", "ENODEV") if hasattr(errno, name))


def _av_failure(error, what="MP4"):
    """The exception to raise for a PyAV error while validating an MP4: a builtin
    ``OSError`` for an I/O problem (retried, the file is kept), ``ValueError`` only
    for a file PyAV demonstrably cannot read (corrupt)."""
    code = getattr(error, "errno", None)
    if isinstance(error, (OSError, MemoryError)) or code in TRANSIENT_ERRNOS:
        return OSError(code if code in TRANSIENT_ERRNOS else errno.EIO,
                       f"I/O error while reading the {what}: {type(error).__name__}: {short(error)}")
    return ValueError(f"unreadable {what}: {type(error).__name__}")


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


def clip_file_info(path):
    """``clip_info`` for a file, hashed and decoded without loading it in memory."""
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(8)
    if not size or size > CLIP_LIMIT or head[4:8] != b"ftyp":
        raise ValueError("invalid MP4 size or signature")
    try:
        with av.open(str(path)) as container:
            if not container.streams.video or next(container.decode(video=0), None) is None:
                raise ValueError("unreadable MP4")
    except av.error.FFmpegError as e:
        raise _av_failure(e) from e
    return {"size": size, "sha256": sha256_file(path)}


def clip_info(data):
    """Size and hash of an MP4 that opens and yields at least one video frame."""
    if not data or len(data) > CLIP_LIMIT or data[4:8] != b"ftyp":
        raise ValueError("invalid MP4 size or signature")
    try:
        with av.open(io.BytesIO(data)) as container:
            if not container.streams.video or next(container.decode(video=0), None) is None:
                raise ValueError("unreadable MP4")
    except av.error.FFmpegError as e:
        raise _av_failure(e) from e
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

    def index(self):
        """frame id -> recorded info (capture time, boxes...). A line cut short by a
        crash is ignored: its frame is still encoded, timed by the declared fps."""
        entries = {}
        try:
            lines = (self.path / FRAME_INDEX).read_bytes().splitlines()
        except FileNotFoundError:
            return entries
        for line in lines:
            try:
                entry = json.loads(line)
                entries[int(entry["id"])] = entry
            except (ValueError, KeyError, TypeError):
                continue
        return entries

    def clip_path(self):
        """The published MP4, checked against its recorded size and hash while
        streaming it from disk (never read whole into memory)."""
        path = self.path / CLIP
        info = self.state.get("clip") or {}
        if path.stat().st_size != info.get("size"):
            raise ValueError("clip changed on disk")
        if sha256_file(path) != info.get("sha256"):
            raise ValueError("clip changed on disk")
        return path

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
        self._deferred = {}           # directory -> "entry" | "legacy" | "sync": recovery to retry (I/O)
        self._deferred_sizes = {}     # directory -> reserved bytes while deferred and not yet indexed
        self._deferred_unmeasured = set()  # deferred unindexed dirs whose size could not be stat'd
        self._retry_at = 0.0
        self.stats = dict(rejected_alerts=0, evicted=0, dropped_frames=0, archived=0, corrupt=0,
                          linked_frames=0, recovery_io_errors=0, encode_budget_failures=0)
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

    @property
    def degraded(self):
        """Some entries could not be recovered because of I/O errors (retried)."""
        with self._lock:
            return bool(self._deferred)

    @staticmethod
    def _output_reserve(state):
        """Room kept for the MP4 of a recording that has not published one yet."""
        if state["recording"] in ("open", "closed", "encoding") and not state.get("clip"):
            return math.ceil(state["bytes"] * OUTPUT_MARGIN)
        return 0

    def _entry_disk_bytes(self, path, kind="entry"):
        """Best-effort byte size of a deferred directory not yet in ``_index``.
        Returns ``(bytes, measured)``; when ``measured`` is False, capacity is
        reserved conservatively so new alerts cannot overrun ``max_bytes``."""
        try:
            if kind == "legacy":
                clip = path / CLIP
                body = clip.stat().st_size if clip.exists() else 0
            else:
                body = sum(f.stat().st_size for f in path.iterdir() if f.is_file() and f.name != MANIFEST)
            return 2 * SLOT + body, True
        except OSError:
            return 2 * SLOT, False

    def _has_unmeasured_deferred(self):
        return any(p in self._deferred and p not in self._index for p in self._deferred_unmeasured)

    def _deferred_hard(self):
        """Disk bytes already committed by unindexed deferred entries so new alerts
        cannot consume space that deferred recovery needs."""
        total = 0
        for p, kind in self._deferred.items():
            if p in self._index:
                continue
            if kind == "legacy":
                try:
                    _, key = p.name.lstrip(".").split("_", 1)
                    dest = self.dir / str(UUID(key))
                    if dest in self._index or dest in self._deferred:
                        continue
                except (ValueError, IndexError):
                    pass
            total += self._deferred_sizes.get(p, 2 * SLOT)
        return total

    def _deferred_entry_count(self):
        return sum(1 for p, kind in self._deferred.items() if p not in self._index and kind != "legacy")

    def _used(self, margins=True):
        """Bytes in use: manifests, evidence, MP4s, deferred unindexed entries and
        reservations in flight (the *hard* part) plus, with ``margins``, the MP4
        margins of open recordings. A margin is soft: a new alert may take it, so
        only what is still free beyond the hard part is counted for them (never more
        than ``max_bytes`` in all)."""
        hard = sum(2 * SLOT + s["bytes"] for s in self._index.values()) + self._deferred_hard() + self._reserved
        if self._has_unmeasured_deferred():
            hard = max(hard, self.max_bytes)
        if not margins:
            return hard
        soft = sum(self._output_reserve(s) for s in self._index.values())
        return hard + min(soft, max(0, self.max_bytes - hard))

    def used_bytes(self):
        with self._lock:
            return self._used()

    def metrics(self):
        """Backlog for health reporting: entries, bytes, age of the oldest undelivered alert."""
        with self._lock:
            now = self.clock()
            pending = [s["created"] for s in self._index.values() if s["alert"] in ("pending", "in_flight")]
            uploads = [s for s in self._index.values() if s["upload"] not in ("confirmed", "terminal_failure")]
            return dict(entries=len(self._index), bytes=self.used_bytes(),
                        pending_alerts=len(pending), pending_uploads=len(uploads),
                        recovery_pending=len(self._deferred), degraded=bool(self._deferred),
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
            if self._deferred:
                self._maybe_retry_recovery()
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

    @staticmethod
    def _settle(state):
        if state["alert"] == "confirmed" and state["upload"] == "waiting":
            if state["recording"] in READY:
                state["upload"] = "pending"
            elif state["recording"] == "terminal_failure":
                state["upload"] = "terminal_failure"

    def _commit(self, path, state):
        self._settle(state)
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

    def _free(self, evidence=True):
        """Evidence may not use the space reserved for the manifests of new alerts, nor
        the MP4 margins of other recordings; a new alert may use both (priority)."""
        reserve = min(self.max_bytes // 10, self.max_events * 2 * SLOT) if evidence else 0
        return self.max_bytes - reserve - self._used(margins=evidence)

    def _room(self, amount, evidence=True):
        return amount <= self._free(evidence)

    def _output_fits(self, path, size, claimed=0):
        """An MP4 of ``size`` bytes can replace the margin of the recording at ``path``
        (plus ``claimed`` bytes reserved for it) without the buffer ever exceeding
        ``max_bytes``. Beyond its own credit it may only use evidence room: never the
        reserve kept for new alerts nor the margins of other recordings."""
        current = self._index[path]
        credit = claimed + self._output_reserve(current)
        if self._used(margins=False) - claimed + size > self.max_bytes:
            return False  # alerts took the margin meanwhile: publishing would overrun the budget
        return size <= credit or self._room(size - credit)

    @staticmethod
    def _evictable(state):
        return (state["alert"] == "confirmed" and not state["leases"] and state["recording"] != "open"
                and state["upload"] not in ("confirmed", "terminal_failure"))

    def _evict(self):
        """Free one entry for a new alert: the oldest confirmed alert whose clip is
        still pending. Its evidence goes to the bounded archive, counted, never silently."""
        for path, state in self._ordered():
            if self._evictable(state):
                state = copy.deepcopy(state)
                state["upload"] = "terminal_failure"
                state["errors"]["upload"] = "evicted: event buffer full"
                self.stats["evicted"] += 1
                log.error("event buffer full: clip of %s evicted to make room for a new alert", path.name)
                self._commit(path, state)
                return True
        return False

    # --- recording ------------------------------------------------------------

    def begin_when_available(self, *args, timeout, stopping, **kwargs):
        """Give an in-flight delivery or a confirmed recording time to free a slot.

        The condition releases the store lock while waiting. Recheck admission
        under the same lock so an encoder lease cannot take the last candidate.
        Offline buffers with only undelivered alerts still fail immediately.
        """
        def can_try():
            return (stopping.is_set() or len(self._index) + self._deferred_entry_count() < self.max_events
                    or self._has_unmeasured_deferred()
                    or any(self._evictable(s) for s in self._index.values())
                    or not any(s["alert"] in ("confirmed", "in_flight") for s in self._index.values()))

        with self._changed:
            self._changed.wait_for(can_try, timeout)
            return self.begin(*args, **kwargs)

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
            if self._has_unmeasured_deferred():
                self.stats["rejected_alerts"] += 1
                raise BufferError("event capacity exceeded")
            while ((len(self._index) + self._deferred_entry_count() >= self.max_events
                    or not self._room(2 * SLOT, False)) and self._evict()):
                pass
            if len(self._index) + self._deferred_entry_count() >= self.max_events or not self._room(2 * SLOT, False):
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
            promoted = False
            try:
                if data:
                    atomic_write(tmp / SNAPSHOT, data, durable_dir=False)
                self._save(tmp, state)
                tmp.rename(path)
                promoted = True
            except BaseException:
                if not promoted:
                    shutil.rmtree(tmp, ignore_errors=True)
                raise
            # The directory now lives under its canonical UUID name: index it immediately.
            # If the directory fsync fails, keep it indexed and degraded until sync succeeds
            # (same promotion-recovery semantics as _recover_entry).
            self._index[path] = state
            try:
                sync_dir(self.dir)
            except OSError as e:
                self._defer(path, "sync", e)
            self.notify()
            return True

    def frame_path(self, uid, frame_id):
        return self.dir / str(uid) / f"frame-{int(frame_id):020d}.jpg"

    def append(self, uid, frame_id, jpeg, info=None, *, link=None):
        """Persist one recording frame and, with ``info``, its index line. The
        manifest is not rewritten per frame: recovery reads the files themselves.

        ``link`` names the same JPEG already persisted for an overlapping recording:
        it is hard-linked instead of written again (the budget still charges every
        entry for it, an upper bound of the real usage)."""
        path = self.dir / str(uid)
        line = b""
        if info is not None:
            line = json.dumps({"id": int(frame_id), **info}, allow_nan=False, sort_keys=True).encode() + b"\n"
        size = len(jpeg) + len(line)
        with self._lock:
            state = self._index.get(path)
            if not state or state["recording"] != "open" or state["alert"] == "rejected":
                return False
            if not self._room(size + math.ceil(size * OUTPUT_MARGIN)):  # and room for its MP4
                self.stats["dropped_frames"] += 1
                raise BufferError("evidence capacity exceeded")
            self._reserved += size
        dest = path / f"frame-{int(frame_id):020d}.jpg"
        persisted = False
        try:
            linked = False
            if link is not None:
                try:
                    os.link(link, dest)
                    linked = True
                except FileExistsError:
                    linked = True
                except OSError:
                    pass
            if not linked:
                atomic_write(dest, bytes(jpeg), durable_dir=False)
            persisted = True
            if line:
                with (path / FRAME_INDEX).open("ab") as index:
                    index.write(line)
        finally:
            # Transfer the reservation without an admission gap. If the index
            # write failed, the JPEG still exists and the line may be partial.
            with self._lock:
                self._reserved -= size
                state = self._index.get(path)
                if persisted and state:
                    state["bytes"] += size
                    self.stats["linked_frames"] += int(linked)
        return True

    def close(self, uid, error=None, *, dropped=0, note=None):
        """Seal the recording. The encoder may only start after this commit.
        ``note`` documents the window (reason, preroll, gaps...) in the manifest."""
        path = self.dir / str(uid)
        with self._lock:
            current = self._index.get(path)
            if not current or current["recording"] != "open":
                return False
            index = path / FRAME_INDEX
            if index.exists():
                with index.open("rb") as f:
                    os.fsync(f.fileno())
            sync_dir(path)  # frame renames become durable together
            state = copy.deepcopy(current)
            if note:
                state["window"] = note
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

    @staticmethod
    def _due(state, op):
        """When ``op`` became due: its scheduled retry, or for work never scheduled
        (due 0) the creation of the entry. Ordering by this instant serves work in
        the order it became ready: fresh work never overtakes a retry that was due
        before it was created, however much of it keeps arriving."""
        due = state["due"].get(op, 0)
        return due if due > 0 else state["created"]

    def _next(self, ops, uid=None):
        """The due ``(path, op)`` to serve next: the one due earliest (see
        :meth:`_due`), then the oldest entry. A retry still backing off is skipped."""
        if self._deferred:
            self._maybe_retry_recovery()
        now = self.clock()
        best = None
        for path, current in self._index.items():
            if uid is not None and path.name != str(uid):
                continue
            for rank, op in enumerate(ops):
                due = current["due"].get(op, 0)
                if not self._eligible(current, op) or op in current["leases"] or due > now:
                    continue
                key = (self._due(current, op), current["created"], path.name, rank)
                if best is None or key < best[0]:
                    best = (key, path, op)
        return (None, None) if best is None else best[1:]

    def peek(self, ops, uid=None):
        """A copy of the state :meth:`reserve` would lease next, without leasing it."""
        ops = (ops,) if isinstance(ops, str) else tuple(ops)
        with self._lock:
            path, _ = self._next(ops, uid)
            return None if path is None else copy.deepcopy(self._index[path])

    def reserve(self, ops, uid=None):
        """Lease the next due operation among ``ops``. One lease per (UUID, op)."""
        ops = (ops,) if isinstance(ops, str) else tuple(ops)
        with self._lock:
            now = self.clock()
            path, op = self._next(ops, uid)
            if path is None:
                return None
            state = copy.deepcopy(self._index[path])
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

    def release(self, job):
        """Give a reserved ``encode`` back untouched (encoder full or stopping): the
        recording is sealed again and the attempt is not counted."""
        with self._lock:
            state = self._leased(job)
            if state is None:
                return False
            if job.op == "encode" and state["recording"] == "encoding":
                state["recording"] = "closed"
            state["attempts"][job.op] = max(0, state["attempts"].get(job.op, 1) - 1)
            self._commit(job.path, state)
            return True

    def claim(self, amount):
        """Reserve disk for output still being produced (the encoder's MP4)."""
        with self._lock:
            if not self._room(amount):
                return False
            self._reserved += amount
            return True

    def claim_output(self, job, estimate):
        """Disk for an encoder's MP4 beyond the margin its recording already reserved
        when the evidence was admitted: what is available, up to ``estimate``. Never
        refuses: the real size is checked by :meth:`publish_file`. Returns the
        amount to hand back with ``claimed``."""
        with self._lock:
            state = self._index.get(job.path)
            own = self._output_reserve(state) if state else 0
            extra = min(max(0, int(estimate) - own), max(0, self._free()))
            self._reserved += extra
            return extra

    def unclaim(self, amount):
        with self._lock:
            self._reserved -= amount

    def publish_file(self, job, tmp, *, info=None, partial=False, claimed=0):
        """Publish an MP4 already written (and fsynced) at ``tmp`` inside the entry:
        validated, renamed atomically into place, then marked ready. ``claimed``
        bytes reserved for it with ``claim`` are released here."""
        try:
            info = info or clip_file_info(tmp)
            with self._lock:
                if self._leased(job) is None:
                    return False
                # The recording's own MP4 margin is released by publishing: it counts,
                # but only as far as the buffer as a whole stays within ``max_bytes``.
                if not self._output_fits(job.path, info["size"], claimed):
                    self.stats["encode_budget_failures"] += 1
                    raise BufferError("clip capacity exceeded")
                tmp.replace(job.path / CLIP)
                sync_dir(job.path)
                state = self._leased(job)
                state.update(clip=info, bytes=state["bytes"] + info["size"],
                             recording="partial" if partial else "ready")
                state["errors"].pop("encode", None)
                # The claim becomes the clip itself in the same step: never counted twice.
                self._reserved -= claimed
                claimed = 0
                self._commit(job.path, state)
                return True
        finally:
            tmp.unlink(missing_ok=True)
            if claimed:
                self.unclaim(claimed)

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
        # A concurrent append/encode owns its reservation until commit. Scanning
        # the directory here would charge its in-progress files a second time.
        # A missing or altered snapshot may itself be the reason for retry.
        # Never credit unverified bytes against other evidence.
        old_size = 0
        if state["snapshot"]:
            try:
                with file.open("rb") as src:
                    old = src.read(SNAPSHOT_LIMIT + 1)
                if hashlib.sha256(old).hexdigest() == state["snapshot"]:
                    old_size = len(old)
            except FileNotFoundError:
                pass
        delta = len(data or b"") - old_size
        if delta > 0 and not self._room(delta):
            raise BufferError("snapshot capacity exceeded")
        if data:
            atomic_write(file, data)
            state["snapshot"] = hashlib.sha256(data).hexdigest()
        else:
            file.unlink(missing_ok=True)
            state["snapshot"] = None
        state["bytes"] += delta

    def publish(self, job, data, *, partial=False):
        """Store a validated MP4 for a reserved ``encode`` and mark it ready."""
        info = clip_info(data)
        with self._lock:
            if self._leased(job) is None:
                return False
            if not self._output_fits(job.path, len(data)):
                self.stats["encode_budget_failures"] += 1
                raise BufferError("clip capacity exceeded")
            self._reserved += len(data)
        reserved = len(data)
        try:
            atomic_write(job.path / CLIP, data)
            with self._lock:
                state = self._leased(job)
                if state is None:
                    return False
                state.update(clip=info, bytes=state["bytes"] + len(data),
                             recording="partial" if partial else "ready")
                state["errors"].pop("encode", None)
                self._reserved -= reserved  # the reservation becomes the clip: never counted twice
                reserved = 0
                self._commit(job.path, state)
                return True
        finally:
            with self._lock:
                self._reserved -= reserved

    # --- recovery -------------------------------------------------------------

    @staticmethod
    def _comparable(state):
        """What recovery may change on disk (``bytes`` is recomputed, in memory only)."""
        return {k: v for k, v in state.items() if k not in ("bytes", "generation")}

    def _restore(self, path):
        """Load one entry. ValueError & co. mean demonstrated corruption; an OSError
        is an I/O problem (ENOSPC, EIO...) that leaves the entry untouched for a retry."""
        uid = UUID(path.name)
        try:
            raw = (path / MANIFEST).read_bytes()
        except FileNotFoundError:
            raise ValueError("missing manifest") from None
        state = json.loads(raw)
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
        original = copy.deepcopy(state)
        for leftover in path.glob("*.tmp"):
            leftover.unlink()
        if state["snapshot"]:
            try:
                Job(path, "post", 0, state).payload()
            except (FileNotFoundError, ValueError):  # missing or changed; other I/O errors propagate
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
                info = clip_file_info(clip)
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
        self._settle(state)
        if self._comparable(state) != self._comparable(original):
            self._commit(path, state)
        else:  # nothing to record: the manifest on disk is already right
            self._index[path] = state
            self._finish(path, state)
            self._version += 1
            self._changed.notify_all()

    def _recover_entry(self, path):
        """Restore (or promote from staging) one directory. Returns False when it was
        kept in place because of an I/O error."""
        name = path.name
        unsynced = None  # the promotion rename happened but is not durable yet
        try:
            if name.startswith(".new-"):
                dest = self.dir / str(UUID(name[5:]))
                if not (path / MANIFEST).exists():
                    raise ValueError("staging directory without manifest")
                if dest.exists():
                    raise ValueError("duplicate staging directory")
                path.rename(dest)
                path = dest  # from here on the entry only exists under its canonical name
                try:
                    sync_dir(self.dir)
                except OSError as e:
                    unsynced = e
            self._restore(path)
            self._undefer(path)
            if unsynced is not None:
                # Indexed and served, but the rename may not survive a power cut yet:
                # degraded until the directory fsync succeeds.
                self._defer(path, "sync", unsynced)
            return True
        except (KeyError, ValueError, TypeError, AttributeError) as e:  # JSONDecodeError included
            log.error("isolating unreadable event directory %s: %s", name, short(e))
            self._index.pop(path, None)
            self._undefer(path)
            if path.exists():
                try:
                    self._archive(path, "corrupt")
                except OSError as err:
                    self._defer(path, "entry", err)
                    return False
            return True
        except OSError as e:
            # Not proven corrupt: keep it exactly where it is and try again later.
            self._index.pop(path, None)
            self._defer(path, "entry" if unsynced is None else "sync", e)
            return False

    def _retry_sync(self, path):
        """Make a promotion rename durable, then (re)load the entry if it is not
        indexed yet. The entry stays deferred (degraded) until both succeed."""
        try:
            sync_dir(self.dir)
        except OSError as e:
            self._defer(path, "sync", e)
            return False
        self._undefer(path)
        if path not in self._index:
            return self._recover_entry(path)
        return True

    def _undefer(self, path):
        self._deferred.pop(path, None)
        self._deferred_sizes.pop(path, None)
        self._deferred_unmeasured.discard(path)

    def _defer(self, path, kind, error):
        self._deferred[path] = kind
        if path not in self._index:
            size, measured = self._entry_disk_bytes(path, kind)
            self._deferred_sizes[path] = size
            if measured:
                self._deferred_unmeasured.discard(path)
            else:
                self._deferred_unmeasured.add(path)
        else:
            self._deferred_sizes.pop(path, None)
            self._deferred_unmeasured.discard(path)
        self.stats["recovery_io_errors"] += 1
        self._retry_at = self.clock() + RECOVERY_RETRY_S
        log.error("event directory %s kept in place after an I/O error (degraded, retried in %.0fs): %s",
                  path.name, RECOVERY_RETRY_S, short(error))

    def _recover(self):
        legacy = []
        for path in sorted(self.dir.iterdir()):
            name = path.name
            if path.is_symlink() or not path.is_dir() or name in DIAGNOSTIC_DIRS:
                continue
            if name.startswith(".done-"):
                try:
                    if len(name) == 38 and UUID(name[6:]).hex == name[6:]:
                        shutil.rmtree(path)  # our own committed tombstone
                except ValueError:
                    pass
                except OSError as e:
                    log.error("tombstone %s not removed: %s", name, short(e))
                continue
            if "_" in name and name.lstrip(".").split("_", 1)[0].isdigit():
                legacy.append(path)
                continue
            if name.startswith(".") and not name.startswith(".new-"):
                continue  # not ours: never delete unknown hidden directories
            self._recover_entry(path)
        # Migrate the previous ``timestamp_UUID/event.json`` layout after the
        # canonical entries are loaded: an interrupted migration can see both.
        for path in legacy:
            self._recover_legacy(path)

    def _recover_legacy(self, path):
        try:
            self._migrate(path)
            self._undefer(path)
        except BufferError:
            log.error("legacy event %s kept for later: event buffer full", path.name)
        except (KeyError, ValueError, TypeError) as e:
            log.error("isolating unreadable legacy event %s: %s", path.name, short(e))
            self._undefer(path)
            if path.exists():
                try:
                    self._archive(path, "corrupt")
                except OSError as err:
                    self._defer(path, "legacy", err)
        except OSError as e:
            self._defer(path, "legacy", e)

    def retry_recovery(self):
        """Recover again the directories an I/O error kept out of the index."""
        with self._lock:
            pending = list(self._deferred.items())
            self._retry_at = self.clock() + RECOVERY_RETRY_S
            for path, kind in sorted(pending, key=lambda item: item[1] == "legacy"):
                if not path.exists():
                    self._undefer(path)
                elif kind == "legacy":
                    self._recover_legacy(path)
                elif kind == "sync":
                    self._retry_sync(path)
                else:
                    self._recover_entry(path)
            if not self._deferred:
                log.info("event buffer recovered from its I/O errors")
            return not self._deferred

    def _maybe_retry_recovery(self):
        if self.clock() >= self._retry_at:
            self.retry_recovery()

    def _migrate(self, path):
        """Import one legacy entry. The legacy directory is removed only once the
        canonical entry holds everything it had (alert and, if any, the clip): a crash
        anywhere in between is resumed on the next start, never lost."""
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
            if dest in self._deferred:
                raise _Later("canonical entry not recovered yet")
            if dest.exists():
                self._recover_entry(dest)
                if dest not in self._index:
                    raise _Later("canonical entry not recovered yet")
            else:
                if not self.begin(uid, body, created=int(stamp) / 1e9):
                    raise _Later("canonical entry not available yet")
        current = self._index.get(dest)
        if current is None:
            raise _Later("canonical entry not available")
        expected = dict(body)
        expected.pop("snapshot_base64", None)
        if current["body"] != expected:
            raise ValueError("legacy entry conflicts with an existing UUID")
        if data is not None and not self._holds_clip(current):
            self._import_clip(uid, data)
            if not self._holds_clip(self._index.get(dest)):
                raise _Later("legacy clip not imported yet")
        elif current["recording"] == "open":
            self.close(uid, "legacy event without clip")
        self._discard(path)

    @staticmethod
    def _holds_clip(state):
        """The entry no longer needs a clip from elsewhere."""
        return state is None or (state["recording"] in READY and bool(state.get("clip"))) \
            or state["upload"] == "confirmed"

    def _import_clip(self, uid, data):
        """Publish a validated MP4 from outside the encoder (legacy migration)."""
        path = self.dir / str(uid)
        info = clip_info(data)
        if self._index[path]["recording"] == "open":
            self.close(uid)
        current = self._index[path]
        if current["leases"]:
            raise _Later("entry busy")
        if not self._output_fits(path, len(data)):
            raise BufferError("clip capacity exceeded")
        old = path / CLIP
        if old.exists():  # a clip the manifest does not acknowledge: replaced
            old.rename(path / f"invalid-{time.time_ns()}.mp4")
        atomic_write(path / CLIP, data)
        state = copy.deepcopy(current)
        state.pop("interrupted", None)
        state["errors"].pop("recording", None)
        state["errors"].pop("encode", None)
        state.update(clip=info, bytes=state["bytes"] + len(data), recording="ready")
        self._commit(path, state)
