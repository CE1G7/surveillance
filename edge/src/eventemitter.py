"""HTTP client for the edge API and two-phase event dispatcher (alerts + clips)."""
import email.utils
import logging
import random
import threading
import time
from datetime import timezone
from uuid import UUID

import cv2
import numpy as np
import requests

from eventbuffer import CLIP_LIMIT, EDGE_PREFIX, SNAPSHOT_LIMIT, EventBuffer, valid_upload_url

log = logging.getLogger(__name__)
TRANSIENT, AUTH = {408, 425, 429}, {401, 403}


def is_redirect(status: int) -> bool:
    return 300 <= status < 400 and status != 304


class RedirectRefused(requests.HTTPError):
    """Redirects are never followed so X-Edge-Key never leaves the configured API."""


class EdgeApi:
    def __init__(self, base_url: str, edge_key: str, timeout: float = 10, retries: int = 3, backoff_s: float = 1.0):
        self.base_url, self.edge_key = base_url.rstrip("/"), edge_key
        self.timeout, self.retries, self.backoff_s = timeout, retries, backoff_s
        self._stop = threading.Event()

    def cancel(self) -> None:
        self._stop.set()

    def _url(self, path: str) -> str:
        if not path.startswith("/") or path.startswith("//"):
            raise ValueError("only relative API paths are allowed")
        return f"{self.base_url}{path}"

    def send(self, method: str, path: str, *, timeout: float, **kwargs) -> requests.Response:
        headers = {"X-Edge-Key": self.edge_key, **kwargs.pop("headers", {})}
        kwargs.pop("allow_redirects", None)
        return requests.request(method, self._url(path), headers=headers, timeout=timeout,
                                allow_redirects=False, **kwargs)

    def request(self, method: str, path: str, *, timeout: float | None = None, **kwargs) -> requests.Response:
        for attempt in range(self.retries + 1):
            try:
                resp = self.send(method, path, timeout=timeout or self.timeout, **kwargs)
                if is_redirect(resp.status_code):
                    raise RedirectRefused(f"redirect {resp.status_code} refused", response=resp)
                if resp.status_code < 500:
                    resp.raise_for_status()
                    return resp
                err: Exception = requests.HTTPError(f"{resp.status_code} from {method} {path}", response=resp)
            except requests.HTTPError:
                raise
            except requests.RequestException as e:
                err = e
            if attempt == self.retries or self._stop.is_set() or self._stop.wait(self.backoff_s * (2 ** attempt)):
                raise err
        raise AssertionError("unreachable")

    def get_config(self, version: int | None = None) -> dict | None:
        headers = {"If-None-Match": f'"{int(version)}"'} if version is not None else {}
        resp = self.request("GET", f"{EDGE_PREFIX}/config", headers=headers)
        return None if resp.status_code == 304 else resp.json()

    def heartbeat(self, config_version: int | None, uptime_seconds: int, cameras: list[dict]) -> dict:
        body = {"config_version": config_version, "uptime_seconds": uptime_seconds, "cameras": cameras}
        return self.request("POST", f"{EDGE_PREFIX}/heartbeat", json=body).json()


def retry_after(response, now: float) -> float | None:
    value = (getattr(response, "headers", None) or {}).get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            dt = email.utils.parsedate_to_datetime(value)
            dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
            return max(0.0, dt.timestamp() - now)
        except (TypeError, ValueError, IndexError):
            return None


def shrink_jpeg(data: bytes, limit: int = SNAPSHOT_LIMIT) -> bytes | None:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 60])
    return jpg.tobytes() if ok and len(jpg) < len(data) and len(jpg) <= limit else None


class EventEmitter:
    """Two independent worker threads: ``alerts`` (Phase A POST) and ``clips`` (Phase B PUT)."""

    def __init__(self, api: EdgeApi, buffer: EventBuffer, *, post_timeout: float = 10.0, put_timeout: float = 120.0,
                 backoff_s: float = 1.0, max_backoff_s: float = 300.0, auth_backoff_s: float = 60.0,
                 max_retry_after_s: float = 3600.0, max_invalid_acks: int = 8, idle_s: float = 5.0,
                 clock=time.time, monotonic=time.monotonic, rand=random.random):
        self.api, self.buffer = api, buffer
        self.post_timeout, self.put_timeout = post_timeout, put_timeout
        self.backoff_s, self.max_backoff_s, self.auth_backoff_s = backoff_s, max_backoff_s, auth_backoff_s
        self.max_retry_after_s, self.max_invalid_acks, self.idle_s = max_retry_after_s, max_invalid_acks, idle_s
        self.clock, self.monotonic, self.rand = clock, monotonic, rand
        self.auth_failed = threading.Event()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self.stats = dict(delivered=0, clips=0, retries=0, rejected=0, auth_failures=0, invalid_acks=0, redirects=0)

    def start(self) -> None:
        self._stop.clear()
        self._threads = [threading.Thread(target=self._loop, args=(lane,), name=f"edge-{lane}", daemon=True)
                         for lane in ("alerts", "clips")]
        for t in self._threads:
            t.start()

    def stop(self, timeout: float = 10.0) -> bool:
        deadline = self.monotonic() + max(0.0, float(timeout))
        self._stop.set()
        self.buffer.notify()
        for t in self._threads:
            t.join(max(0.0, deadline - self.monotonic()))
        return not any(t.is_alive() for t in self._threads)

    def _loop(self, lane: str) -> None:
        while not self._stop.is_set():
            seen = self.buffer.version
            try:
                if self.run_once(lane):
                    continue
            except Exception:
                log.exception("%s lane failed", lane)
                self.buffer.wait(seen, self.idle_s)
                continue
            due = self.buffer.next_due(lane)
            wait_s = self.idle_s if due is None else min(self.idle_s, max(0.0, due - self.clock()))
            self.buffer.wait(seen, wait_s)

    def run_once(self, lane: str) -> bool:
        entry = self.buffer.next_alert() if lane == "alerts" else self.buffer.next_clip()
        if entry is None:
            return False
        uid = UUID(entry["id"])
        try:
            self._send_alert(uid, entry) if lane == "alerts" else self._send_clip(uid, entry)
        except Exception as e:
            log.exception("event %s: %s unexpected failure", uid, lane)
            self._retry(uid, entry, f"internal: {type(e).__name__}")
        return True

    def _inc(self, key: str) -> None:
        with self._lock:
            self.stats[key] += 1

    def _retry(self, uid: UUID, entry: dict, error: str, resp=None, floor: float = 0.0, reset_alert: bool = False) -> None:
        self._inc("retries")
        wait = retry_after(resp, self.clock()) if resp is not None else None
        if wait is not None:
            delay = min(max(wait, floor), self.max_retry_after_s)
        else:
            exp = min(max(0, int(entry.get("attempts", 0))), 30)
            delay = max(floor, min(self.max_backoff_s, self.backoff_s * (2.0 ** exp)) * (0.5 + self.rand() / 2.0))
        log.warning("event %s: %s, retry in %.1fs", uid, error, delay)
        self.buffer.reschedule(uid, delay, error, reset_alert=reset_alert)

    def _handle_common(self, uid: UUID, entry: dict, resp) -> bool:
        status = resp.status_code
        if is_redirect(status):
            self._inc("redirects")
            self._retry(uid, entry, f"redirect HTTP {status}", floor=self.auth_backoff_s)
            return True
        if status >= 500 or status in TRANSIENT:
            self._retry(uid, entry, f"HTTP {status}", resp)
            return True
        if status in AUTH:
            self._inc("auth_failures")
            if not self.auth_failed.is_set():
                log.error("edge API key rejected (HTTP %s): check EDGE_API_KEY", status)
            self.auth_failed.set()
            self._retry(uid, entry, f"HTTP {status}", floor=self.auth_backoff_s)
            return True
        return False

    def _reject(self, uid: UUID, error: str) -> None:
        self._inc("rejected")
        log.error("event %s: rejected terminally (%s)", uid, error)
        self.buffer.move_to_failed(uid, error)

    def _send_alert(self, uid: UUID, entry: dict) -> None:
        body = self.buffer.load_alert_payload(uid)
        try:
            resp = self.api.send("POST", f"{EDGE_PREFIX}/events/{uid}", json=body, timeout=self.post_timeout)
        except requests.RequestException as e:
            self._retry(uid, entry, type(e).__name__)
            return
        if resp.status_code in (200, 201):
            try:
                ack = resp.json()
                ok = (isinstance(ack, dict) and UUID(str(ack["id"])) == uid
                      and all(isinstance(ack.get(k), bool) for k in ("created", "has_snapshot", "has_clip"))
                      and valid_upload_url(ack.get("clip_upload_url"), uid))
            except Exception:
                ok = False
            if not ok:
                self._inc("invalid_acks")
                if int(entry.get("attempts", 0)) + 1 >= self.max_invalid_acks:
                    self._reject(uid, "invalid alert ack")
                else:
                    self._retry(uid, entry, "invalid alert ack")
                return
            self.auth_failed.clear()
            self.buffer.mark_alert_sent(uid, ack["clip_upload_url"], has_clip=ack["has_clip"])
            self._inc("delivered")
        elif self._handle_common(uid, entry, resp):
            return
        elif resp.status_code == 413 and body.get("snapshot_base64"):
            snap = self.buffer.snapshot_path(uid)
            smaller = (shrink_jpeg(snap.read_bytes())
                       if not entry.get("snapshot_reduced") and snap.is_file() else None)
            self.buffer.update_snapshot(uid, smaller, reduced=True)
            self.buffer.reschedule(uid, 0.0, "HTTP 413")
        else:
            self._reject(uid, f"HTTP {resp.status_code}")

    def _send_clip(self, uid: UUID, entry: dict) -> None:
        url, clip_path = entry.get("clip_upload_url"), self.buffer.clip_path(uid)
        if not valid_upload_url(url, uid):
            self._reject(uid, "invalid clip_upload_url")
            return
        if not clip_path.is_file():
            self.buffer.mark_clip_failed(uid, "clip missing on disk")
            return
        size = clip_path.stat().st_size
        if size <= 0 or size > CLIP_LIMIT:
            self._reject(uid, f"invalid clip size {size}")
            return
        try:
            with clip_path.open("rb") as fh:
                resp = self.api.send("PUT", url, data=fh, timeout=self.put_timeout,
                                     headers={"Content-Type": "video/mp4", "Content-Length": str(size)})
        except requests.RequestException as e:
            self._retry(uid, entry, type(e).__name__)
            return
        if resp.status_code in (200, 201):
            try:
                ack = resp.json()
                ok = isinstance(ack, dict) and UUID(str(ack["id"])) == uid and type(ack.get("size_bytes")) is int and ack["size_bytes"] == size
            except Exception:
                ok = False
            if not ok:
                self._inc("invalid_acks")
                self._retry(uid, entry, "invalid clip ack")
                return
            self.auth_failed.clear()
            self.buffer.mark_clip_sent(uid)
            self._inc("clips")
        elif resp.status_code == 404:
            self._retry(uid, entry, "HTTP 404", reset_alert=True)
        elif not self._handle_common(uid, entry, resp):
            self._reject(uid, f"HTTP {resp.status_code}")
