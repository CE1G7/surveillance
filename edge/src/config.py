"""Edge configuration parsing, drone attribution and atomic 0600 offline cache."""
import json
import logging
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from zones import ZoneError, validate_zones

log = logging.getLogger(__name__)
KINDS = ("fixed", "drone")
URL_SCHEMES = ("rtsp://", "rtsps://", "rtmp://", "rtmps://", "http://", "https://")
DEFAULT_CACHE = "edge_state/config.json"


class ConfigError(ValueError):
    pass


def _is_int(v, lo: int = 0) -> bool:
    return not isinstance(v, bool) and isinstance(v, int) and v >= lo


@dataclass(frozen=True)
class Detection:
    confidence_threshold: float = 0.5
    cooldown_seconds: float = 20.0
    min_frames: int = 3


@dataclass(frozen=True)
class CameraConfig:
    id: int
    name: str
    kind: str
    area_id: int
    enabled: bool
    rtsp_url: str | None
    stream_path: str | None
    zones: tuple


@dataclass(frozen=True)
class EdgeConfig:
    version: int
    cameras: MappingProxyType
    detection: Detection
    retention_days: int | None
    raw: dict = field(repr=False, compare=False, hash=False)

    def camera(self, camera_id):
        return self.cameras.get(camera_id)


def parse_camera(raw) -> CameraConfig:
    if not isinstance(raw, dict):
        raise ConfigError("camera is not an object")
    cid, kind, enabled = raw.get("id"), raw.get("kind"), raw.get("enabled")
    if not _is_int(cid, 1) or kind not in KINDS or not isinstance(enabled, bool):
        raise ConfigError(f"invalid camera {cid!r}")
    url = raw.get("rtsp_url")
    if url is not None:
        url = url.strip() if isinstance(url, str) else ""
        if not url or any(c.isspace() for c in url) or not url.lower().startswith(URL_SCHEMES):
            raise ConfigError(f"camera {cid}: invalid rtsp_url")
    if kind == "fixed" and enabled and not url:
        raise ConfigError(f"camera {cid}: enabled fixed camera needs rtsp_url")
    try:
        zones = validate_zones(raw.get("zones", []))
    except ZoneError as e:
        raise ConfigError(f"camera {cid}: invalid zones ({e})") from None
    return CameraConfig(cid, str(raw.get("name", "")), kind, int(raw.get("area_id", 0)),
                        enabled, url, raw.get("stream_path"), zones)


def parse_config(raw) -> EdgeConfig:
    if not isinstance(raw, dict) or not _is_int(raw.get("version")) or not isinstance(raw.get("cameras"), list) or not isinstance(raw.get("detection"), dict):
        raise ConfigError("invalid configuration structure")
    cameras = {}
    for c in raw["cameras"]:
        cam = parse_camera(c)
        if cam.id in cameras:
            raise ConfigError(f"duplicate camera id {cam.id}")
        cameras[cam.id] = cam
    d = raw["detection"]
    conf, cooldown, mf = float(d.get("confidence_threshold", 0.5)), float(d.get("cooldown_seconds", 20.0)), d.get("min_frames", 3)
    if not (0.0 <= conf <= 1.0) or cooldown < 0 or not _is_int(mf, 1):
        raise ConfigError("invalid detection parameters")
    return EdgeConfig(raw["version"], MappingProxyType(cameras), Detection(conf, cooldown, mf), raw.get("retention_days"), raw)


def select_drone(config: EdgeConfig, override: int | None = None) -> int | None:
    if override is not None:
        cam = config.camera(override)
        if cam is None or not cam.enabled:
            raise ConfigError(f"CAMERA_ID={override} missing or disabled in v{config.version}")
        return cam.id
    drones = [c.id for c in config.cameras.values() if c.kind == "drone" and c.enabled]
    if len(drones) > 1:
        raise ConfigError(f"{len(drones)} enabled drones {drones}: set CAMERA_ID to choose one")
    return drones[0] if drones else None


def parse_override(value) -> int | None:
    if value is None or not str(value).strip():
        return None
    try:
        cid = int(str(value).strip())
    except ValueError:
        raise ConfigError(f"CAMERA_ID={value!r} is not an integer") from None
    if cid < 1:
        raise ConfigError(f"CAMERA_ID={value!r} is not a valid id")
    return cid


def heartbeat_seconds(value, offline_after: float = 90.0, default: float = 30.0) -> float:
    try:
        s = float(value) if value is not None and str(value).strip() else default
    except ValueError:
        return default
    return min(s, offline_after / 3) if math.isfinite(s) and s > 0 else default


class ConfigStore:
    """Last valid configuration on disk, stored atomically with mode 0600."""

    def __init__(self, path):
        self.path = Path(path)

    def save(self, config: EdgeConfig) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=self.path.parent)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(json.dumps(config.raw, sort_keys=True).encode())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
            os.chmod(self.path, 0o600)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def load(self) -> EdgeConfig | None:
        try:
            raw = json.loads(self.path.read_bytes())
            if self.path.stat().st_mode & 0o077:
                os.chmod(self.path, 0o600)
            return parse_config(raw)
        except (FileNotFoundError, OSError, ValueError, ConfigError) as e:
            if not isinstance(e, FileNotFoundError):
                log.error("stored configuration %s unusable: %s", self.path, e)
            return None
