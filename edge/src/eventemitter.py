import logging
import threading
import time
from uuid import UUID

import requests

from eventbuffer import EventBuffer

log = logging.getLogger(__name__)

EDGE_PREFIX = "/api/v1/edge"


class EdgeApi:
    def __init__(self, base_url: str, edge_key: str, timeout: float = 10, retries: int = 3, backoff_s: float = 1.0):
        self.base_url = base_url.rstrip("/")
        self.edge_key = edge_key
        self.timeout = timeout
        self.retries = retries
        self.backoff_s = backoff_s

    def request(self, method: str, path: str, *, timeout: float | None = None, **kwargs) -> requests.Response:
        headers = {"X-Edge-Key": self.edge_key, **kwargs.pop("headers", {})}
        url = path if path.startswith("http") else f"{self.base_url}{path}"
        for attempt in range(self.retries + 1):
            try:
                response = requests.request(method, url, headers=headers, timeout=timeout or self.timeout, **kwargs)
                if response.status_code < 500:
                    response.raise_for_status()
                    return response
                error: Exception = requests.HTTPError(f"{response.status_code} from {method} {path}", response=response)
            except requests.HTTPError:
                raise  # 4xx: retrying will not help
            except requests.RequestException as e:
                error = e
            if attempt == self.retries:
                raise error
            delay = self.backoff_s * 2 ** attempt
            log.warning("%s %s failed (%s), retry in %.0fs", method, path, error, delay)
            time.sleep(delay)
        raise AssertionError("unreachable")

    def get_config(self) -> dict:
        return self.request("GET", f"{EDGE_PREFIX}/config").json()

    def heartbeat(self, config_version: int | None, uptime_seconds: int | None, cameras: list[dict]) -> dict:
        body = {"config_version": config_version, "uptime_seconds": uptime_seconds, "cameras": cameras}
        return self.request("POST", f"{EDGE_PREFIX}/heartbeat", json=body).json()

    def create_event(self, event_id: UUID, event: dict) -> dict:
        return self.request("POST", f"{EDGE_PREFIX}/events/{event_id}", json=event).json()

    def upload_clip(self, upload_path: str, clip: bytes) -> dict:
        # Clips can be large: allow longer than the default timeout.
        return self.request("PUT", upload_path, data=clip, headers={"Content-Type": "video/mp4"}, timeout=120).json()


def describe(error: requests.RequestException) -> str:
    """The error, plus the API's reason from the response body (FastAPI puts it in "detail")."""
    response = getattr(error, "response", None)
    body = getattr(response, "text", "") if response is not None else ""
    return f"{error} - {body[:500]}" if body else str(error)


def worth_retrying(error: requests.RequestException) -> bool:
    response = getattr(error, "response", None)
    return response is None or response.status_code >= 500


class EventEmitter:

    def __init__(self, api: EdgeApi, buffer: EventBuffer | None = None, flush_interval_s: float = 10):
        self.api = api
        self.buffer = buffer
        self.flush_interval_s = flush_interval_s

    def emit(self, event_id: UUID, event: dict, clip: bytes | None = None) -> bool:
        if self.buffer is not None and len(self.buffer):
            self.buffer.put(event_id, event, clip)
            log.info("event %s buffered (%d waiting)", event_id, len(self.buffer))
            return False
        try:
            self.send(event_id, event, clip)
        except requests.RequestException as e:
            if self.buffer is not None and worth_retrying(e):
                self.buffer.put(event_id, event, clip)
                log.warning("event %s not delivered (%s), buffered for retry", event_id, e)
            else:
                log.error("event %s not delivered: %s", event_id, describe(e))
            return False
        return True

    def start(self) -> None:
        if self.buffer is not None:
            threading.Thread(target=self.run, daemon=True, name="event-flush").start()

    def run(self) -> None:
        while True:
            time.sleep(self.flush_interval_s)
            try:
                delivered = self.flush()
                if delivered:
                    print(f"Flushed {delivered} events.")
            except Exception:
                log.exception("flushing the event buffer failed")

    def flush(self) -> int:
        delivered = 0
        for item in self.buffer.pending():
            try:
                event, clip = item.load()
            except (OSError, ValueError) as e:
                log.error("buffered event %s is unreadable, dropping it: %s", item.event_id, e)
                self.buffer.remove(item)
                continue
            try:
                self.send(item.event_id, event, clip)
            except requests.RequestException as e:
                if worth_retrying(e):
                    log.warning("API still unreachable (%s), %d events buffered", e, len(self.buffer))
                    break
                log.error("buffered event %s rejected by the API, dropping it: %s", item.event_id, describe(e))
            else:
                delivered += 1
            self.buffer.remove(item)
        return delivered

    def send(self, event_id: UUID, event: dict, clip: bytes | None) -> None:
        ack = self.api.create_event(event_id, event)
        if clip and not ack.get("has_clip"):
            self.api.upload_clip(ack["clip_upload_url"], clip)
        log.info("event %s delivered (%s)", event_id, "new" if ack.get("created") else "already known")
