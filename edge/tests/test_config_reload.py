"""P1-08 / BUG-04 / BUG-05: configuration download, validation, applied version,
offline start, camera selection and reconciliation of the running workers."""
import copy
import importlib
import json
import os
import stat
import sys

import pytest
import requests

from conftest import KEY, FakeClock, FakeResponse
from config import (ConfigError, ConfigStore, heartbeat_seconds, parse_config, parse_override,
                    select_drone)
from eventbuffer import EventBuffer
from eventemitter import EdgeApi
from heartbeat import Heartbeat
from supervisor import DRONE_STREAM, RTSP, CameraSupervisor

ZONE = {"id": "fence01", "name": "Fence line", "polygon": [[0.1, 0.4], [0.9, 0.4], [0.9, 0.9], [0.1, 0.9]]}


def config(version=2, **changes):
    raw = {
        "version": version,
        "cameras": [
            {"id": 1, "name": "Fence camera", "kind": "fixed", "area_id": 1, "enabled": True,
             "rtsp_url": "rtsp://cam/1", "stream_path": "camera-1", "zones": [ZONE]},
            {"id": 7, "name": "Drone", "kind": "drone", "area_id": 1, "enabled": True,
             "rtsp_url": None, "stream_path": "camera-7", "zones": []},
        ],
        "detection": {"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 3},
        "retention_days": 90,
    }
    raw.update(changes)
    return raw


def camera(raw, cid):
    return next(c for c in raw["cameras"] if c["id"] == cid)


def api():
    return EdgeApi("http://proxy", KEY)


# --- validation -------------------------------------------------------------------

def test_valid_configuration_snapshot():
    cfg = parse_config(config())
    assert cfg.version == 2 and list(cfg.cameras) == [1, 7]
    assert cfg.camera(1).zones[0].id == "fence01" and cfg.camera(7).zones == ()
    assert cfg.detection.min_frames == 3 and cfg.detection.window == 5
    with pytest.raises(TypeError):
        cfg.cameras[9] = None  # an immutable snapshot


@pytest.mark.parametrize("mutate, why", [
    (lambda r: r["detection"].update(confidence_threshold=1.5), r"\[0, 1\]"),
    (lambda r: r["detection"].update(confidence_threshold=-0.1), r"\[0, 1\]"),
    (lambda r: r["detection"].update(cooldown_seconds=-1), "negative"),
    (lambda r: r["detection"].update(min_frames=0), "below 1"),
    (lambda r: r["detection"].update(min_frames=2.5), "integer"),
    (lambda r: r["detection"].update(min_frames=True), "integer"),
    (lambda r: r.update(version="3"), "version"),
    (lambda r: r.update(cameras={}), "cameras"),
    (lambda r: camera(r, 1).update(id=7), "duplicate camera"),
    (lambda r: camera(r, 1).update(id=0), "camera id"),
    (lambda r: camera(r, 1).update(kind="ptz"), "kind"),
    (lambda r: camera(r, 1).update(enabled="yes"), "enabled"),
    (lambda r: camera(r, 1).update(rtsp_url=None), "needs rtsp_url"),
    (lambda r: camera(r, 1).update(rtsp_url="file:///etc/passwd"), "scheme"),
    (lambda r: camera(r, 1).update(rtsp_url="rtsp://a b"), "invalid rtsp_url"),
])
def test_invalid_configurations_are_rejected(mutate, why):
    raw = config()
    mutate(raw)
    with pytest.raises(ConfigError, match=why):
        parse_config(raw)


def test_drone_selection_never_guesses_an_id():
    cfg = parse_config(config())
    assert select_drone(cfg) == 7                    # discovered, not the old hardcoded 2
    assert select_drone(cfg, override=1) == 1         # a valid override wins
    with pytest.raises(ConfigError, match="not in configuration"):
        select_drone(cfg, override=2)
    off = config()
    camera(off, 7)["enabled"] = False
    assert select_drone(parse_config(off)) is None
    with pytest.raises(ConfigError, match="disabled"):
        select_drone(parse_config(off), override=7)
    two = config()
    two["cameras"].append(dict(camera(two, 7), id=8, stream_path="camera-8"))
    with pytest.raises(ConfigError, match="set CAMERA_ID"):
        select_drone(parse_config(two))
    assert select_drone(parse_config(two), override=8) == 8


def test_environment_values():
    assert parse_override(None) is None and parse_override(" ") is None and parse_override("7") == 7
    for bad in ("x", "0", "-1"):
        with pytest.raises(ConfigError):
            parse_override(bad)
    assert heartbeat_seconds(None) == 30 and heartbeat_seconds("10") == 10
    assert heartbeat_seconds("120") == 30            # 90 s offline threshold: at most 90 / 3
    assert heartbeat_seconds("nan") == 30 and heartbeat_seconds("-5") == 30 and heartbeat_seconds("x") == 30


# --- durable copy -------------------------------------------------------------------

def test_store_is_atomic_and_private(tmp_path):
    store = ConfigStore(tmp_path / "state" / "config.json")
    store.save(parse_config(config()))
    assert stat.S_IMODE(os.stat(store.path).st_mode) == 0o600
    assert [p.name for p in store.path.parent.iterdir()] == ["config.json"]  # no temporary left
    assert store.load().version == 2
    os.chmod(store.path, 0o644)
    assert store.load().version == 2 and stat.S_IMODE(os.stat(store.path).st_mode) == 0o600
    store.path.write_text("{not json")
    assert store.load() is None
    bad = config()
    bad["detection"]["min_frames"] = 0
    store.path.write_text(json.dumps(bad))
    assert store.load() is None
    assert ConfigStore(tmp_path / "missing.json").load() is None


# --- heartbeat and download -----------------------------------------------------------

class Server:
    """The API's /edge/config and /edge/heartbeat with an ETag and failure switches."""

    def __init__(self, raw):
        self.raw = raw
        self.down = False
        self.config_down = False
        self.gets = []
        self.beats = []

    def get(self, method, url, kw):
        self.gets.append(kw["headers"].get("If-None-Match"))
        if self.down or self.config_down:
            raise requests.ConnectionError("down")
        etag = f'"{self.raw["version"]}"'
        if kw["headers"].get("If-None-Match") == etag:
            return FakeResponse(304, ValueError("a 304 has no body"), {"ETag": etag})
        return FakeResponse(200, copy.deepcopy(self.raw), {"ETag": etag})

    def beat(self, method, url, kw):
        if self.down:
            raise requests.ConnectionError("down")
        self.beats.append(kw["json"])
        latest = self.raw["version"]
        return FakeResponse(200, {"latest_config_version": latest,
                                  "config_changed": kw["json"]["config_version"] != latest})

    def replies(self):
        return {("GET", "/edge/config"): [self.get], ("POST", "/edge/heartbeat"): [self.beat]}


@pytest.fixture
def server(http):
    s = Server(config())
    http(s.replies())
    return s


def test_first_beat_downloads_applies_and_stores(server, tmp_path):
    mono = FakeClock(500.0)
    store = ConfigStore(tmp_path / "config.json")
    hb = Heartbeat(api(), {}, store=store, monotonic=mono)
    applied = []
    hb.listeners.append(applied.append)
    mono.advance(12.7)
    hb.beat()
    assert server.beats[0]["config_version"] is None and server.beats[0]["uptime_seconds"] == 12
    assert server.gets == [None]                        # no valid copy: unconditional GET
    assert hb.applied_config_version == 2 and [c.version for c in applied] == [2]
    assert stat.S_IMODE(os.stat(store.path).st_mode) == 0o600
    hb.beat()
    assert server.beats[1]["config_version"] == 2 and server.gets == [None]  # unchanged: no GET


def test_failed_download_after_a_new_announced_version_keeps_the_applied_one(server):
    hb = Heartbeat(api(), {})
    hb.beat()
    server.raw = config(version=3, detection={"confidence_threshold": 0.7, "cooldown_seconds": 5,
                                              "min_frames": 2})
    server.config_down = True
    hb.beat()
    assert hb.latest_config_version == 3 and hb.applied_config_version == 2
    assert hb.config.detection.confidence_threshold == 0.5 and hb.stats["fetch_failures"] == 1
    server.config_down = False
    hb.beat()
    assert server.beats[-1]["config_version"] == 2    # the API still sees the old applied version
    assert hb.applied_config_version == 3 and hb.config.detection.min_frames == 2
    assert server.gets[-1] == '"2"'                   # conditional on the valid copy


def test_304_keeps_the_configuration_without_reading_a_body(server):
    hb = Heartbeat(api(), {})
    hb.refresh()
    assert hb.refresh() is False                      # the 304 body would raise if read
    assert server.gets == [None, '"2"'] and hb.stats["not_modified"] == 1 and hb.applied_config_version == 2


def test_304_without_a_valid_copy_asks_again_unconditionally(http):
    calls = []

    def get(method, url, kw):
        calls.append(kw["headers"].get("If-None-Match"))
        return FakeResponse(304, ValueError("no body")) if len(calls) == 1 else FakeResponse(200, config())

    http({("GET", "/edge/config"): [get]})
    hb = Heartbeat(api(), {})
    assert hb.refresh() and calls == [None, None] and hb.applied_config_version == 2


def test_invalid_download_keeps_the_previous_configuration(server):
    hb = Heartbeat(api(), {})
    hb.beat()
    bad = config(version=3)
    bad["detection"]["min_frames"] = 0
    server.raw = bad
    hb.beat()
    assert hb.applied_config_version == 2 and hb.stats["invalid"] == 1
    older = config(version=1)
    server.raw = older
    hb.refresh()
    assert hb.applied_config_version == 2             # never downgrades


def test_offline_start_from_the_private_copy(server, tmp_path):
    store = ConfigStore(tmp_path / "config.json")
    store.save(parse_config(config()))
    server.down = True
    hb = Heartbeat(api(), {}, store=store)
    assert hb.load_offline() and hb.applied_config_version == 2 and not hb.degraded
    with pytest.raises(requests.ConnectionError):
        hb.beat()
    assert hb.applied_config_version == 2
    server.down = False
    hb.beat()
    assert server.gets == []                          # the API already has v2: nothing to fetch


def test_offline_start_without_copy_is_degraded_and_attributes_nothing(server, tmp_path):
    server.down = True
    hb = Heartbeat(api(), {}, store=ConfigStore(tmp_path / "none.json"))
    created = []
    supervisor = CameraSupervisor(lambda rt, src: created.append(rt) or FakeWorker(rt), hb)
    hb.listeners.append(supervisor.apply)
    assert not hb.load_offline() and hb.degraded
    with pytest.raises(requests.ConnectionError):
        hb.beat()
    assert hb._try_refresh() is False                  # what the loop does while degraded
    assert hb.config is None and created == [] and hb.cameras == {}
    server.down = False
    hb.beat()
    assert [rt.camera.id for rt in created] == [7] and set(hb.cameras) == {7}


def test_heartbeat_thread_stops():
    class Api:
        def heartbeat(self, *a):
            raise requests.ConnectionError("down")

        def get_config(self, version=None):
            raise requests.ConnectionError("down")

    hb = Heartbeat(Api(), {}, interval_s=30, retry_s=30)
    hb.start()
    assert hb.stop(timeout=2) and not hb._thread.is_alive()


# --- reconciliation ---------------------------------------------------------------------

class FakeWorker:
    def __init__(self, runtime):
        self.camera_id = runtime.camera.id
        self.runtime = runtime
        self.applied = []
        self.started = self.stopped = False
        self.framebuffer = object()

    def start(self):
        self.started = True

    def stop(self, timeout=None):
        self.stopped = True
        return True

    def apply_config(self, runtime, wait=None):
        self.applied.append(runtime)


class Factory:
    def __init__(self):
        self.made = []

    def __call__(self, runtime, source):
        worker = FakeWorker(runtime)
        worker.source = source
        self.made.append(worker)
        return worker


def test_reconcile_additions_changes_and_removals():
    factory, hb = Factory(), type("Hb", (), {"cameras": {}})()
    sup = CameraSupervisor(factory, hb, serve_fixed=True)
    sup.apply(parse_config(config()))
    drone, fence = sup.workers[7], sup.workers[1]
    assert drone.source == (DRONE_STREAM, "drone") and fence.source == (RTSP, "fixed", "rtsp://cam/1")
    assert drone.started and set(hb.cameras) == {1, 7}

    # zones and detection change: handed to the running workers, nothing restarts
    v3 = config(version=3)
    camera(v3, 1)["zones"] = [dict(ZONE, polygon=[[0, 0], [1, 0], [1, 1], [0, 1]])]
    sup.apply(parse_config(v3))
    assert sup.workers[1] is fence and fence.applied[-1].version == 3
    assert fence.applied[-1].zonemap.zones[0].polygon[1] == (1.0, 0.0)

    # a new URL restarts that camera only; a new camera is added
    v4 = config(version=4)
    camera(v4, 1)["rtsp_url"] = "rtsp://cam/1-new"
    v4["cameras"].append({"id": 9, "name": "Gate", "kind": "fixed", "area_id": 1, "enabled": True,
                          "rtsp_url": "rtsp://cam/9", "stream_path": "camera-9", "zones": [ZONE]})
    sup.apply(parse_config(v4))
    assert fence.stopped and sup.workers[1] is not fence and sup.workers[7] is drone
    assert set(sup.workers) == {1, 7, 9}

    # disabled and removed cameras stop; the kind of the drone camera changes
    v5 = config(version=5)
    camera(v5, 1)["enabled"] = False
    sup.apply(parse_config(v5))
    assert set(sup.workers) == {7} and set(hb.cameras) == {7}
    v6 = config(version=6)
    camera(v6, 7).update(kind="fixed", rtsp_url="rtsp://drone-relay")
    sup.apply(parse_config(v6))
    # a new kind is a new source: the drone worker stops, camera 7 is served as a fixed one
    assert drone.stopped and sup.workers[7].source == (RTSP, "fixed", "rtsp://drone-relay")
    assert any("no enabled drone" in p for p in sup.problems)


def test_ambiguous_drones_start_no_drone_worker():
    factory = Factory()
    two = config()
    two["cameras"].append(dict(camera(two, 7), id=8, stream_path="camera-8"))
    sup = CameraSupervisor(factory, None)
    sup.apply(parse_config(two))
    assert sup.workers == {} and any("CAMERA_ID" in p for p in sup.problems)
    sup = CameraSupervisor(factory, None, override=8)
    sup.apply(parse_config(two))
    assert set(sup.workers) == {8}


def test_disabling_a_camera_keeps_its_pending_events(tmp_path, clock):
    buffer = EventBuffer(tmp_path / "events", clock=clock)
    uid = __import__("uuid").uuid4()
    buffer.create_alert(uid, {"camera_id": 7, "detected_at": "2026-12-14T00:00:00+00:00", "confidence": 0.9,
                              "bbox": None, "zone_id": None, "config_version": 2})
    sup = CameraSupervisor(Factory(), None)
    sup.apply(parse_config(config()))
    off = config(version=3)
    camera(off, 7)["enabled"] = False
    sup.apply(parse_config(off))
    assert sup.workers == {} and buffer.ids() == [uid] and buffer.get(uid)["alert_sent"] is False


def test_late_configuration_after_shutdown_starts_nothing():
    factory = Factory()
    sup = CameraSupervisor(factory, None)
    assert sup.stop_all(timeout=1)
    sup.apply(parse_config(config()))
    assert factory.made == [] and sup.workers == {}


# --- .env (BUG-05) ------------------------------------------------------------------------

def test_main_loads_dotenv_before_reading_the_environment(tmp_path, monkeypatch):
    env = tmp_path / "edge.env"
    env.write_text("EDGE_TEST_DOTENV=loaded\nEDGE_TEST_EXPORTED=from-file\n")
    monkeypatch.setenv("EDGE_ENV_FILE", str(env))
    monkeypatch.setenv("EDGE_TEST_EXPORTED", "exported")
    monkeypatch.delenv("EDGE_TEST_DOTENV", raising=False)
    sys.modules.pop("main", None)
    try:
        importlib.import_module("main")
        assert os.environ["EDGE_TEST_DOTENV"] == "loaded"
        assert os.environ["EDGE_TEST_EXPORTED"] == "exported"   # an exported variable wins
        assert os.environ["YOLO_AUTOINSTALL"] == "False"
    finally:
        os.environ.pop("EDGE_TEST_DOTENV", None)
        sys.modules.pop("main", None)
