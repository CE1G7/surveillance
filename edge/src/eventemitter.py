"""HTTP client for the edge API and the two-phase event dispatcher.

Phase A sends the alert (``POST /api/v1/edge/events/{id}``) as soon as it is on
disk. Phase B uploads the clip (``PUT`` to the returned ``clip_upload_url``) once
the alert is acknowledged *and* the clip is validated, in whichever order they
happen. Each phase has its own worker threads, queue order and timeouts, so a
blocked upload, a stopped encoder or one UUID in backoff never delays the alert
of another UUID. Every attempt is a single request; retries are rescheduled on
disk by the buffer, never slept away inside the request.

Redirects are never followed: ``X-Edge-Key`` must only reach the configured API, so
a ``3xx`` (other than ``304`` on a conditional config GET) is a controlled failure.
"""
import email.utils
import logging
import random
import threading
import time
from collections import deque
from datetime import timezone
from uuid import UUID

import cv2
import numpy as np
import requests

from eventbuffer import CLIP_LIMIT, EDGE_PREFIX, SNAPSHOT_LIMIT, EventBuffer, short, valid_upload_url

log = logging.getLogger(__name__)

TRANSIENT = {408, 425, 429}
AUTH = {401, 403}
MAX_BACKOFF_EXPONENT = 32  # 2**32 s is already past any max_backoff_s: never overflow a float


def is_redirect(status) -> bool:
    """A redirect that must not be followed (``304 Not Modified`` is not one)."""
    return 300 <= status < 400 and status != 304


class RedirectRefused(requests.HTTPError):
    """The API answered with a redirect: refused, the edge key is never re-sent."""
LANES = {"alerts": ("post",), "clips": ("reconcile", "put")}


class EdgeApi:
    def __init__(self, base_url: str, edge_key: str, timeout: float = 10, retries: int = 3, backoff_s: float = 1.0):
        self.base_url = base_url.rstrip("/")
        self.edge_key = edge_key
        self.timeout = timeout
        self.retries = retries
        self.backoff_s = backoff_s
        self._stop = threading.Event()

    def cancel(self):
        """Interrupt any retry backoff sleep during graceful shutdown (P2-04)."""
        self._stop.set()

    def _url(self, path: str) -> str:
        if not path.startswith("/") or path.startswith("//"):
            raise ValueError("only paths on the configured API are allowed")
        return f"{self.base_url}{path}"

    def send(self, method: str, path: str, *, timeout: float, **kwargs) -> requests.Response:
        """One attempt, no retries and no raise on HTTP status. Transport errors raise.
        Redirects are never followed (the ``3xx`` is returned): the edge key would be
        re-sent to wherever the ``Location`` points."""
        headers = {"X-Edge-Key": self.edge_key, **kwargs.pop("headers", {})}
        kwargs.pop("allow_redirects", None)
        return requests.request(method, self._url(path), headers=headers, timeout=timeout,
                                allow_redirects=False, **kwargs)

    def request(self, method: str, path: str, *, timeout: float | None = None, **kwargs) -> requests.Response:
        """Heartbeat/config helper: retries transport errors and 5xx, raises 4xx."""
        for attempt in range(self.retries + 1):
            try:
                response = self.send(method, path, timeout=timeout or self.timeout, **kwargs)
                if is_redirect(response.status_code):
                    raise RedirectRefused(f"redirect {response.status_code} from {method} {path} refused",
                                          response=response)
                if response.status_code < 500:
                    response.raise_for_status()
                    return response
                error: Exception = requests.HTTPError(f"{response.status_code} from {method} {path}", response=response)
            except requests.HTTPError:
                raise  # 4xx: retrying will not help
            except requests.RequestException as e:
                error = e
            if attempt == self.retries or self._stop.is_set():
                raise error
            delay = self.backoff_s * 2 ** attempt
            log.warning("%s %s failed (%s), retry in %.0fs", method, path, type(error).__name__, delay)
            if self._stop.wait(delay):
                raise error
        raise AssertionError("unreachable")

    def get_config(self, version: int | None = None) -> dict | None:
        """The configuration, or None on ``304 Not Modified`` for ``version`` (whose
        quoted ETag is sent as ``If-None-Match``); a 304 body is never parsed."""
        headers = {"If-None-Match": f'"{int(version)}"'} if version is not None else {}
        response = self.request("GET", f"{EDGE_PREFIX}/config", headers=headers)
        if response.status_code == 304:
            return None
        return response.json()

    def heartbeat(self, config_version: int | None, uptime_seconds: int, cameras: list[dict]) -> dict:
        body = {"config_version": config_version, "uptime_seconds": uptime_seconds, "cameras": cameras}
        return self.request("POST", f"{EDGE_PREFIX}/heartbeat", json=body).json()


def describe(response) -> str:
    """Status plus the API's short reason (FastAPI ``detail``). Never headers or URLs."""
    reason = ""
    try:
        detail = response.json().get("detail")
        reason = detail if isinstance(detail, str) else type(detail).__name__ if detail else ""
    except Exception:
        pass
    return f"HTTP {response.status_code}{': ' + reason[:120] if reason else ''}"


def event_ack(response, uid: UUID) -> dict | None:
    """A valid EdgeEventAck for exactly this UUID, or None."""
    try:
        data = response.json()
        if not isinstance(data, dict) or UUID(str(data["id"])) != uid:
            return None
        if not all(isinstance(data.get(k), bool) for k in ("created", "has_snapshot", "has_clip")):
            return None
        if not valid_upload_url(data.get("clip_upload_url"), uid):
            return None
        return {"id": str(uid), "created": data["created"], "has_snapshot": data["has_snapshot"],
                "has_clip": data["has_clip"], "clip_upload_url": data["clip_upload_url"]}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def clip_ack(response, uid: UUID, size: int) -> dict | None:
    """A valid ClipAck for this UUID and exactly the bytes that were sent."""
    try:
        data = response.json()
        if not isinstance(data, dict) or UUID(str(data["id"])) != uid:
            return None
        if type(data.get("size_bytes")) is not int or data["size_bytes"] != size:
            return None
        return {"id": str(uid), "size_bytes": size}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def retry_after(response, now: float) -> float | None:
    """Seconds to wait from a ``Retry-After`` header (delta-seconds or HTTP date)."""
    value = (getattr(response, "headers", None) or {}).get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        moment = email.utils.parsedate_to_datetime(value)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return max(0.0, moment.timestamp() - now)
    except (TypeError, ValueError, IndexError):
        return None


def shrink_jpeg(data: bytes, limit: int = SNAPSHOT_LIMIT) -> bytes | None:
    """Half the resolution at a lower quality, or None if it cannot be decoded."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 60])
    if not ok or len(jpg) >= len(data) or len(jpg) > limit:
        return None
    return jpg.tobytes()


class EventEmitter:
    """Dispatches the operations persisted in an EventBuffer to the API."""

    def __init__(self, api: EdgeApi, buffer: EventBuffer, *, alert_workers: int = 2, clip_workers: int = 1,
                 post_timeout: float = 10.0, put_timeout: float = 120.0, backoff_s: float = 1.0,
                 max_backoff_s: float = 300.0, auth_backoff_s: float = 60.0, max_retry_after_s: float = 3600.0,
                 max_invalid_acks: int = 8, max_reencodes: int = 2, idle_s: float = 5.0,
                 clock=time.time, monotonic=time.monotonic, rand=random.random):
        self.api = api
        self.buffer = buffer
        self.workers = {"alerts": alert_workers, "clips": clip_workers}
        self.post_timeout = post_timeout
        self.put_timeout = put_timeout
        self.backoff_s = backoff_s
        self.max_backoff_s = max_backoff_s
        self.auth_backoff_s = auth_backoff_s
        self.max_retry_after_s = max_retry_after_s
        self.max_invalid_acks = max_invalid_acks
        self.max_reencodes = max_reencodes
        self.idle_s = idle_s
        self.clock = clock
        self.monotonic = monotonic
        self.rand = rand
        self.auth_failed = threading.Event()  # credentials signal for health reporting
        self._draining = threading.Event()
        self._halt = threading.Event()
        self._deadline = None
        self._threads = []
        self._stats_lock = threading.Lock()
        self.stats = dict(delivered=0, clips=0, retries=0, rejected=0, auth_failures=0,
                          invalid_acks=0, reconciliations=0, reencodes=0, redirects=0)
        self.first_attempt_ms = deque(maxlen=1000)  # alert accepted on disk -> first POST attempt

    # --- lifecycle ------------------------------------------------------------

    def start(self):
        for lane, count in self.workers.items():
            for n in range(count):
                t = threading.Thread(target=self._loop, args=(lane,), name=f"edge-{lane}-{n}", daemon=True)
                self._threads.append(t)
                t.start()

    def stop(self, timeout: float = 10.0) -> bool:
        """Stop taking new work after a bounded drain of what is already due.
        Anything not finished stays on disk and is reconciled on the next start."""
        self._deadline = self.monotonic() + timeout
        self._draining.set()
        self.buffer.notify()
        for t in self._threads:
            t.join(max(0.0, self._deadline - self.monotonic()))
        self._halt.set()
        self.buffer.notify()
        alive = [t.name for t in self._threads if t.is_alive()]
        if alive:
            log.warning("dispatcher stopped with requests still in flight: %s", ", ".join(alive))
        return not alive

    def _loop(self, lane):
        ops = LANES[lane]
        while not self._halt.is_set():
            if self._draining.is_set() and self.monotonic() >= self._deadline:
                return
            seen = self.buffer.version
            try:
                if self.run_once(lane):
                    continue
            except Exception:
                log.exception("%s dispatcher failed", lane)
                self.buffer.wait(seen, self.idle_s)
                continue
            if self._draining.is_set():
                return  # nothing due now: do not wait for backoffs while stopping
            due = self.buffer.next_due(ops)
            timeout = self.idle_s if due is None else min(self.idle_s, max(0.0, due - self.clock()))
            self.buffer.wait(seen, timeout)

    def run_once(self, lane) -> bool:
        """Reserve and process one due operation of ``lane``. False if none is due."""
        job = self.buffer.reserve(LANES[lane])
        if job is None:
            return False
        try:
            if job.op == "put":
                self._put(job)
            else:
                self._post(job)
        except Exception as e:
            # Never leave a lease behind: reschedule and keep the queue moving, even if
            # computing the backoff itself fails.
            log.exception("event %s: %s failed unexpectedly", job.uid, job.op)
            try:
                retry_at = self._backoff(job)
            except Exception:
                log.exception("event %s: backoff failed, using the maximum", job.uid)
                retry_at = self.clock() + self.max_backoff_s
            self.buffer.complete(job, error=f"internal: {type(e).__name__}", retry_at=retry_at)
        return True

    # --- helpers --------------------------------------------------------------

    def _count(self, key):
        with self._stats_lock:
            self.stats[key] += 1

    def _backoff(self, job, response=None, floor=0.0):
        now = self.clock()
        wait = retry_after(response, now) if response is not None else None
        if wait is not None:
            return now + min(max(wait, floor), self.max_retry_after_s)
        attempts = max(1, int(job.state["attempts"].get(job.op, 1)))
        # Saturate the exponent first: 2 ** 2000 cannot be converted to a float.
        exponent = min(attempts - 1, MAX_BACKOFF_EXPONENT)
        delay = min(self.max_backoff_s, self.backoff_s * 2.0 ** exponent)
        delay = delay * (0.5 + self.rand() / 2)  # jitter: spread reconnecting edges
        return now + max(delay, floor)

    def _retry(self, job, error, response=None, floor=0.0):
        self._count("retries")
        at = self._backoff(job, response, floor)
        log.warning("event %s: %s failed (%s), retry in %.1fs", job.uid, job.op, error, at - self.clock())
        self.buffer.complete(job, error=error, retry_at=at)

    def _reject(self, job, error):
        self._count("rejected")
        log.error("event %s: %s rejected terminally (%s), kept for diagnosis", job.uid, job.op, error)
        self.buffer.complete(job, error=error)

    def _auth(self, job, response):
        self._count("auth_failures")
        if not self.auth_failed.is_set():
            log.error("edge API key rejected (%s): check EDGE_API_KEY; events are kept", describe(response))
        self.auth_failed.set()
        self._retry(job, describe(response), response, floor=self.auth_backoff_s)

    # --- phase A: alert and reconciliation ---------------------------------------

    def _post(self, job):
        uid = job.uid
        state = job.state
        try:
            body = job.payload()
        except (OSError, ValueError) as e:
            log.error("event %s: snapshot unreadable (%s), sending without it", uid, short(e))
            self.buffer.complete(job, error=f"snapshot: {short(e)}", retry_at=self.clock(), omit_snapshot=True)
            return
        if job.op == "post" and state["attempts"]["post"] == 1:
            elapsed = max(0.0, (self.clock() - state["created"]) * 1000)
            self.first_attempt_ms.append(elapsed)
            log.info("event %s: first POST %.0f ms after local acceptance", uid, elapsed)
        if job.op == "reconcile":
            self._count("reconciliations")
        try:
            response = self.api.send("POST", f"{EDGE_PREFIX}/events/{uid}", json=body, timeout=self.post_timeout)
        except requests.RequestException as e:
            self._retry(job, type(e).__name__)
            return
        status = response.status_code
        if is_redirect(status):
            self._redirect(job, response)
        elif status in (200, 201):
            ack = event_ack(response, uid)
            if ack is None:
                self._count("invalid_acks")
                if state["attempts"][job.op] >= self.max_invalid_acks:
                    self._reject(job, "invalid acknowledgement")
                else:
                    self._retry(job, "invalid acknowledgement")
                return
            self.auth_failed.clear()
            self.buffer.complete(job, ack)
            if job.op == "post":
                self._count("delivered")
            log.info("event %s: alert %s (%s)", uid, "created" if ack["created"] else "already known",
                     "clip already stored" if ack["has_clip"] else "clip pending")
        elif status >= 500 or status in TRANSIENT:
            self._retry(job, describe(response), response)
        elif status in AUTH:
            self._auth(job, response)
        elif status == 413:
            if state["snapshot"] and job.op == "post" and not state.get("snapshot_reduced"):
                smaller = shrink_jpeg(job.snapshot())
                self._degrade(job, smaller)
            elif state["snapshot"]:
                self._degrade(job, None)
            else:
                self._reject(job, describe(response))
        else:  # 400, 404, 409, 415, 422 ...: this body will never be accepted
            self._reject(job, describe(response))

    def _redirect(self, job, response):
        self._count("redirects")
        log.error("event %s: %s answered with a redirect (HTTP %s): not followed, check API_URL",
                  job.uid, job.op, response.status_code)
        self._retry(job, f"redirect refused: HTTP {response.status_code}", floor=self.auth_backoff_s)

    def _degrade(self, job, smaller):
        log.warning("event %s: alert too large, %s", job.uid,
                    "retrying with a smaller snapshot" if smaller else "retrying without snapshot")
        self.buffer.complete(job, error="HTTP 413", retry_at=self.clock(), snapshot=smaller,
                             omit_snapshot=smaller is None, note={"snapshot_reduced": True})

    # --- phase B: clip upload -------------------------------------------------------

    def _put(self, job):
        uid = job.uid
        state = job.state
        try:
            if (job.path / "clip.mp4").stat().st_size > CLIP_LIMIT:
                raise ValueError("clip over the upload limit")
            path = job.clip_path()  # size and hash checked while streaming from disk
            size = state["clip"]["size"]
        except (OSError, ValueError) as e:
            self._reencode(job, f"local clip unusable: {short(e)}")
            return
        url = state["upload_url"]
        try:
            # Streamed from the file: the clip is never held whole in memory.
            with path.open("rb") as clip:
                response = self.api.send("PUT", url, data=clip, timeout=self.put_timeout,
                                         headers={"Content-Type": "video/mp4"})
        except requests.RequestException as e:  # (a subclass of OSError: test it first)
            # The server may or may not have stored it: reconcile through has_clip first.
            self._retry(job, f"ambiguous: {type(e).__name__}")
            return
        except OSError as e:
            self._reencode(job, f"local clip unusable: {short(e)}")
            return
        status = response.status_code
        if is_redirect(status):
            self._redirect(job, response)
        elif status in (200, 201):
            ack = clip_ack(response, uid, size)
            if ack is None:
                self._count("invalid_acks")
                self._retry(job, "invalid clip acknowledgement")
                return
            self.auth_failed.clear()
            self.buffer.complete(job, ack)
            self._count("clips")
            log.info("event %s: clip uploaded (%d bytes, sha256 %s…)", uid, size, state["clip"]["sha256"][:12])
        elif status == 404:
            # Ask the idempotent POST for the real state and upload URL, with an
            # exponential backoff per UUID: a persistent 404 never monopolises the lane.
            self._retry(job, describe(response))
        elif status >= 500 or status in TRANSIENT:
            self._retry(job, describe(response), response)
        elif status in AUTH:
            self._auth(job, response)
        elif status == 413:
            self._reencode(job, describe(response))
        else:
            self._reject(job, describe(response))

    def _reencode(self, job, error):
        if job.state.get("quality", 0) >= self.max_reencodes:
            self._reject(job, error)
            return
        self._count("reencodes")
        log.warning("event %s: clip refused (%s), re-encoding smaller", job.uid, error)
        self.buffer.complete(job, error=error, reencode=True)
