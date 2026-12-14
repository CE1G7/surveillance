"""Edge configuration as served by ``GET /api/v1/edge/config``: strict validation,
the immutable snapshot the workers apply between frames, its durable copy for an
offline start, and the choice of the camera the drone stream is filed under.

Nothing here invents a camera: without a valid configuration there is no
``camera_id`` to attribute an alert to, and the edge reports itself degraded.

What is stored on disk is the configuration *as applied* (``EdgeConfig.raw``): a
camera whose new zones were rejected keeps its previous valid zones in memory, so
the stored copy holds those same zones (plus the rejection reason), never the
invalid list. An offline restart therefore applies exactly what ran before it.
"""
import copy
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
ZONES_ERROR_KEY = "_edge_zones_error"  # stored copy only: why the API's zones were not applied


class ConfigError(ValueError):
    """The configuration (or the camera assignment) cannot be applied."""


@dataclass(frozen=True)
class Detection:
    confidence_threshold: float = 0.5
    cooldown_seconds: float = 20.0
    min_frames: int = 3

    @property
    def window(self) -> int:
        """M of the N-of-M rule: ``max(N + 2, 5)``."""
        return max(self.min_frames + 2, 5)


@dataclass(frozen=True)
class CameraConfig:
    id: int
    name: str
    kind: str
    area_id: int
    enabled: bool
    rtsp_url: str | None
    stream_path: str | None
    zones: tuple | None          # None: no valid zone list known (alerts suspended)
    zones_error: str | None = None
    zones_raw: object = field(default=None, compare=False, hash=False, repr=False)  # JSON of ``zones``

    @property
    def source(self):
        """What a change of requires a new capture (and a new tracker)."""
        return (self.kind, self.rtsp_url)


@dataclass(frozen=True)
class EdgeConfig:
    version: int
    cameras: MappingProxyType      # id -> CameraConfig, in API order
    detection: Detection
    retention_days: int | None
    raw: dict = field(repr=False, compare=False, hash=False)

    def camera(self, camera_id):
        return self.cameras.get(camera_id)


def _int(value, what, minimum=None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{what} is not an integer")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{what} below {minimum}")
    return value


def _number(value, what) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ConfigError(f"{what} is not a finite number")
    return float(value)


def parse_detection(raw) -> Detection:
    if not isinstance(raw, dict):
        raise ConfigError("detection is not an object")
    d = Detection()
    conf = _number(raw.get("confidence_threshold", d.confidence_threshold), "confidence_threshold")
    if not 0.0 <= conf <= 1.0:
        raise ConfigError("confidence_threshold outside [0, 1]")
    cooldown = _number(raw.get("cooldown_seconds", d.cooldown_seconds), "cooldown_seconds")
    if cooldown < 0:
        raise ConfigError("cooldown_seconds is negative")
    min_frames = _int(raw.get("min_frames", d.min_frames), "min_frames", 1)
    return Detection(conf, cooldown, min_frames)


def parse_camera(raw, previous: "CameraConfig | None" = None) -> CameraConfig:
    if not isinstance(raw, dict):
        raise ConfigError("camera is not an object")
    cid = _int(raw.get("id"), "camera id", 1)
    kind = raw.get("kind")
    if kind not in KINDS:
        raise ConfigError(f"camera {cid}: unknown kind {kind!r}")
    enabled = raw.get("enabled")
    if not isinstance(enabled, bool):
        raise ConfigError(f"camera {cid}: enabled is not a boolean")
    name = raw.get("name", "")
    if not isinstance(name, str):
        raise ConfigError(f"camera {cid}: name is not a string")
    area = _int(raw.get("area_id"), f"camera {cid} area_id", 0)
    url = raw.get("rtsp_url")
    if url is not None:
        if not isinstance(url, str) or not url.strip() or any(c.isspace() for c in url.strip()):
            raise ConfigError(f"camera {cid}: invalid rtsp_url")
        url = url.strip()
        if not url.lower().startswith(URL_SCHEMES):
            raise ConfigError(f"camera {cid}: unsupported stream URL scheme")
    if kind == "fixed" and enabled and not url:
        raise ConfigError(f"camera {cid}: an enabled fixed camera needs rtsp_url")
    stream_path = raw.get("stream_path")
    if stream_path is not None and not isinstance(stream_path, str):
        raise ConfigError(f"camera {cid}: stream_path is not a string")
    zones, error, zones_raw = None, None, None
    try:
        zones_raw = raw.get("zones", [])
        zones = validate_zones(zones_raw)
        stored_error = raw.get(ZONES_ERROR_KEY)  # a stored copy that kept older zones
        if isinstance(stored_error, str) and stored_error:
            error = stored_error
    except ZoneError as e:
        # Keep the last valid zones of this camera; never fall back to "no zones".
        error = str(e)
        zones_raw = None
        if previous is not None and previous.zones is not None:
            zones, zones_raw = previous.zones, copy.deepcopy(previous.zones_raw)
            log.error("camera %s: invalid zones (%s), keeping the last valid ones", cid, e)
        else:
            log.error("camera %s: invalid zones (%s) and none valid before: alerts suspended", cid, e)
    return CameraConfig(cid, name, kind, area, enabled, url, stream_path, zones, error, zones_raw)


def parse_config(raw, previous: EdgeConfig | None = None) -> EdgeConfig:
    """A validated snapshot or ConfigError. Invalid zones of one camera are not
    fatal: that camera keeps its previous zones, or suspends alerts."""
    if not isinstance(raw, dict):
        raise ConfigError("configuration is not an object")
    version = _int(raw.get("version"), "version", 0)
    cams = raw.get("cameras")
    if not isinstance(cams, list):
        raise ConfigError("cameras is not a list")
    cameras = {}
    for c in cams:
        prev = previous.camera(c.get("id")) if previous is not None and isinstance(c, dict) else None
        cam = parse_camera(c, prev)
        if cam.id in cameras:
            raise ConfigError(f"duplicate camera id {cam.id}")
        cameras[cam.id] = cam
    detection = parse_detection(raw.get("detection"))
    retention = raw.get("retention_days")
    if retention is not None:
        retention = _int(retention, "retention_days", 0)
    return EdgeConfig(version, MappingProxyType(cameras), detection, retention, effective_raw(raw, cameras))


def effective_raw(raw: dict, cameras: dict) -> dict:
    """The configuration as applied, in the API's format: a camera that kept its
    previous zones carries those zones (and why the new ones were rejected)."""
    out = copy.deepcopy(raw)
    for cam_raw in out["cameras"]:
        cam = cameras[cam_raw["id"]]
        cam_raw.pop(ZONES_ERROR_KEY, None)
        if cam.zones_error is None:
            continue
        cam_raw[ZONES_ERROR_KEY] = cam.zones_error
        if cam.zones is not None and cam.zones_raw is not None:
            cam_raw["zones"] = copy.deepcopy(cam.zones_raw)
        # zones None: the invalid list is kept, so a reload is suspended exactly as now
    return out


def select_drone(config: EdgeConfig, override: int | None = None) -> int | None:
    """The camera the drone stream is filed under: the ``CAMERA_ID`` override when it
    names an enabled camera of this configuration, else the only enabled drone.
    None when there is no enabled drone. ConfigError when the choice is ambiguous
    or the override is not usable: never a guessed id."""
    if override is not None:
        cam = config.camera(override)
        if cam is None:
            raise ConfigError(f"CAMERA_ID={override} is not in configuration v{config.version}")
        if not cam.enabled:
            raise ConfigError(f"CAMERA_ID={override} is disabled in configuration v{config.version}")
        if cam.kind != "drone":
            log.warning("CAMERA_ID=%s is a %s camera: the drone stream is filed under it", override, cam.kind)
        return cam.id
    drones = [c.id for c in config.cameras.values() if c.kind == "drone" and c.enabled]
    if len(drones) > 1:
        raise ConfigError(f"{len(drones)} enabled drones {drones}: set CAMERA_ID to choose one")
    return drones[0] if drones else None


def parse_override(value) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        cid = int(str(value).strip())
    except ValueError:
        raise ConfigError(f"CAMERA_ID={value!r} is not an integer") from None
    if cid < 1:
        raise ConfigError(f"CAMERA_ID={value!r} is not a valid id")
    return cid


def heartbeat_seconds(value, offline_after: float = 90.0, default: float = 30.0) -> float:
    """``HEARTBEAT_SECONDS`` such that the API (offline after ``offline_after`` s
    without a heartbeat) tolerates at least two lost beats."""
    if value is None or str(value).strip() == "":
        return default
    try:
        seconds = float(value)
    except ValueError:
        log.error("HEARTBEAT_SECONDS=%r is not a number, using %ss", value, default)
        return default
    if not math.isfinite(seconds) or seconds <= 0:
        log.error("HEARTBEAT_SECONDS=%r must be positive, using %ss", value, default)
        return default
    limit = offline_after / 3
    if seconds > limit:
        log.error("HEARTBEAT_SECONDS=%s would let the API mark the edge offline (after %ss): using %ss",
                  value, offline_after, limit)
        return limit
    return seconds


class ConfigStore:
    """The last valid configuration on disk, written atomically with mode 0600."""

    def __init__(self, path):
        self.path = Path(path)

    def save(self, config: EdgeConfig):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(config.raw, sort_keys=True).encode()
        fd, tmp = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=self.path.parent)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
            os.chmod(self.path, 0o600)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
        try:
            dfd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass

    def load(self) -> EdgeConfig | None:
        """The stored configuration if it is still valid, else None (never raises)."""
        try:
            raw = json.loads(self.path.read_bytes())
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            log.error("stored configuration %s unreadable: %s", self.path, e)
            return None
        try:
            mode = self.path.stat().st_mode & 0o777
            if mode & 0o077:
                log.warning("stored configuration %s had mode %o, restricting to 0600", self.path, mode)
                os.chmod(self.path, 0o600)
            return parse_config(raw)
        except (ConfigError, OSError) as e:
            log.error("stored configuration %s invalid: %s", self.path, e)
            return None
