"""HTTP client for the edge API and two-phase event dispatcher (alerts + clips)."""
import logging
import random
import threading
import time
from collections import Counter
from uuid import UUID

import requests

from eventbuffer import CLIP_LIMIT, EDGE_PREFIX, EventBuffer, valid_upload_url

log = logging.getLogger(__name__)
TRANSIENT, AUTH = {408, 425, 429}, {401, 403}
POST_TIMEOUT, PUT_TIMEOUT = 10.0, 120.0
BACKOFF_S, MAX_BACKOFF_S, AUTH_BACKOFF_S, MAX_RETRY_AFTER_S = 1.0, 300.0, 60.0, 3600.0


def is_redirect(status: int) -> bool:
    return 300 <= status < 400 and status != 304


def retry_after(response) -> float | None:
    value = (getattr(response, "headers", None) or {}).get("Retry-After")
    try:
        return max(0.0, float(value)) if value else None
    except ValueError:
        return None


class EdgeApi:
    def __init__(self, base_url: str, edge_key: str, timeout: float = 10, retries: int = 3, backoff_s: float = 1.0):
        self.base_url, self.edge_key = base_url.rstrip("/"), edge_key
        self.timeout, self.retries, self.backoff_s, self._stop = timeout, retries, backoff_s, threading.Event()

    def cancel(self) -> None:
        self._stop.set()

    def send(self, method: str, path: str, *, timeout: float, **kwargs) -> requests.Response:
        if not path.startswith("/") or path.startswith("//"):
            raise ValueError("only relative API paths are allowed")
        headers = {"X-Edge-Key": self.edge_key, **kwargs.pop("headers", {})}
        kwargs.pop("allow_redirects", None)
        return requests.request(method, f"{self.base_url}{path}", headers=headers, timeout=timeout,
                                allow_redirects=False, **kwargs)

    def request(self, method: str, path: str, *, timeout: float | None = None, **kwargs) -> requests.Response:
        for attempt in range(self.retries + 1):
            try:
                resp = self.send(method, path, timeout=timeout or self.timeout, **kwargs)
                if is_redirect(resp.status_code):
                    raise requests.HTTPError(f"redirect {resp.status_code} refused", response=resp)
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


class EventEmitter:
    """Two independent worker threads: ``alerts`` (Phase A POST) and ``clips`` (Phase B PUT)."""

    def __init__(self, api: EdgeApi, buffer: EventBuffer, *, max_backoff_s: float = MAX_BACKOFF_S,
                 idle_s: float = 5.0, clock=time.time, monotonic=time.monotonic, rand=random.random):
        self.api, self.buffer, self.max_backoff_s, self.idle_s = api, buffer, max_backoff_s, idle_s
        self.clock, self.monotonic, self.rand = clock, monotonic, rand
        self.auth_failed, self._stop, self._threads, self.stats = threading.Event(), threading.Event(), [], Counter()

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
            self.buffer.wait(seen, self.idle_s if due is None else min(self.idle_s, max(0.0, due - self.clock())))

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

    def _retry(self, uid: UUID, entry: dict, error: str, resp=None, floor: float = 0.0, reset_alert: bool = False) -> None:
        self.stats["retries"] += 1
        wait = retry_after(resp) if resp is not None else None
        if wait is not None:
            delay = min(max(wait, floor), MAX_RETRY_AFTER_S)
        else:
            exp = min(max(0, int(entry.get("attempts", 0))), 30)
            delay = max(floor, min(self.max_backoff_s, BACKOFF_S * (2.0 ** exp)) * (0.5 + self.rand() / 2.0))
        log.warning("event %s: %s, retry in %.1fs", uid, error, delay)
        self.buffer.reschedule(uid, delay, error, reset_alert=reset_alert)

    def _handle_error(self, uid: UUID, entry: dict, resp) -> None:
        status = resp.status_code
        if is_redirect(status):
            self.stats["redirects"] += 1
            self._retry(uid, entry, f"redirect HTTP {status}", floor=AUTH_BACKOFF_S)
        elif status >= 500 or status in TRANSIENT:
            self._retry(uid, entry, f"HTTP {status}", resp)
        elif status in AUTH:
            self.stats["auth_failures"] += 1
            if not self.auth_failed.is_set():
                log.error("edge API key rejected (HTTP %s): check EDGE_API_KEY", status)
            self.auth_failed.set()
            self._retry(uid, entry, f"HTTP {status}", floor=AUTH_BACKOFF_S)
        else:
            self._reject(uid, f"HTTP {status}")

    def _reject(self, uid: UUID, error: str) -> None:
        self.stats["rejected"] += 1
        log.error("event %s: rejected terminally (%s)", uid, error)
        self.buffer.drop(uid, error)

    def _json_ack(self, resp, uid: UUID) -> dict | None:
        try:
            ack = resp.json()
            return ack if isinstance(ack, dict) and UUID(str(ack["id"])) == uid else None
        except Exception:
            return None

    def _send_alert(self, uid: UUID, entry: dict) -> None:
        try:
            resp = self.api.send("POST", f"{EDGE_PREFIX}/events/{uid}",
                                 json=self.buffer.load_alert_payload(uid), timeout=POST_TIMEOUT)
        except requests.RequestException as e:
            return self._retry(uid, entry, type(e).__name__)
        if resp.status_code not in (200, 201):
            return self._handle_error(uid, entry, resp)
        ack = self._json_ack(resp, uid)
        if (ack is None or not all(isinstance(ack.get(k), bool) for k in ("created", "has_snapshot", "has_clip"))
                or not valid_upload_url(ack.get("clip_upload_url"), uid)):
            self.stats["invalid_acks"] += 1
            return self._retry(uid, entry, "invalid alert ack")
        self.auth_failed.clear()
        self.buffer.mark_alert_sent(uid, ack["clip_upload_url"], has_clip=ack["has_clip"])
        self.stats["delivered"] += 1

    def _send_clip(self, uid: UUID, entry: dict) -> None:
        url, clip_path = entry.get("clip_upload_url"), self.buffer.clip_path(uid)
        if not valid_upload_url(url, uid):
            return self._reject(uid, "invalid clip_upload_url")
        if not clip_path.is_file():
            return self.buffer.mark_clip_failed(uid, "clip missing on disk")
        size = clip_path.stat().st_size
        if size <= 0 or size > CLIP_LIMIT:
            return self._reject(uid, f"invalid clip size {size}")
        try:
            with clip_path.open("rb") as fh:
                resp = self.api.send("PUT", url, data=fh, timeout=PUT_TIMEOUT,
                                     headers={"Content-Type": "video/mp4", "Content-Length": str(size)})
        except requests.RequestException as e:
            return self._retry(uid, entry, type(e).__name__)
        if resp.status_code == 404:
            return self._retry(uid, entry, "HTTP 404", reset_alert=True)
        if resp.status_code not in (200, 201):
            return self._handle_error(uid, entry, resp)
        ack = self._json_ack(resp, uid)
        if ack is None or type(ack.get("size_bytes")) is not int or ack["size_bytes"] != size:
            self.stats["invalid_acks"] += 1
            return self._retry(uid, entry, "invalid clip ack")
        self.auth_failed.clear()
        self.buffer.mark_clip_sent(uid)
        self.stats["clips"] += 1
