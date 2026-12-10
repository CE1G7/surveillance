"""Client for the API's edge endpoints (/api/v1/edge/*), reached through the proxy.

Every request carries the shared secret in X-Edge-Key. Event ids are made
here, on the edge, so a retry after a dropped connection sends the SAME id and
the API answers "already have it" instead of creating a duplicate.
"""
import logging
import time
from uuid import UUID

import requests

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

    def heartbeat(self, config_version: int | None, uptime_seconds: int, cameras: list[dict]) -> dict:
        body = {"config_version": config_version, "uptime_seconds": uptime_seconds, "cameras": cameras}
        return self.request("POST", f"{EDGE_PREFIX}/heartbeat", json=body).json()

    def create_event(self, event_id: UUID, event: dict) -> dict:
        return self.request("POST", f"{EDGE_PREFIX}/events/{event_id}", json=event).json()

    def upload_clip(self, upload_path: str, clip: bytes) -> dict:
        # Clips can be large: allow longer than the default timeout.
        return self.request("PUT", upload_path, data=clip, headers={"Content-Type": "video/mp4"}, timeout=120).json()


class EventEmitter:
    """Sends one detection event: the event first, then its clip."""

    def __init__(self, api: EdgeApi):
        self.api = api

    def emit(self, event_id: UUID, event: dict, clip: bytes | None = None) -> bool:
        try:
            ack = self.api.create_event(event_id, event)
            print(ack)
            if clip and not ack.get("has_clip"):
                self.api.upload_clip(ack["clip_upload_url"], clip)
        except requests.RequestException as e:
            log.error("event %s not delivered: %s", event_id, e)
            return False
        log.info("event %s delivered (%s)", event_id, "new" if ack.get("created") else "already known")
        return True
