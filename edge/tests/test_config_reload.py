"""Unit tests for config validation, ConfigStore, Heartbeat sync and CameraSupervisor."""
import copy
import importlib
import os
import stat
import sys
import uuid

import pytest
import requests

from conftest import KEY, FakeClock, FakeResponse
from config import ConfigError, ConfigStore, heartbeat_seconds, parse_config, parse_override, select_drone
from eventbuffer import EventBuffer
from eventemitter import EdgeApi
from heartbeat import Heartbeat
from supervisor import DRONE_STREAM, RTSP, CameraSupervisor

ZONE = {"id": "fence01", "name": "Fence", "polygon": [[0.1, 0.4], [0.9, 0.4], [0.9, 0.9], [0.1, 0.9]]}


def _cfg(version=2, **changes):
    raw = {
        "version": version,
        "cameras": [
            {"id": 1, "name": "Fence", "kind": "fixed", "area_id": 1, "enabled": True,
             "rtsp_url": "rtsp://cam/1", "stream_path": "camera-1", "zones": [ZONE]},
            {"id": 7, "name": "Drone", "kind": "drone", "area_id": 1, "enabled": True,
             "rtsp_url": None, "stream_path": "camera-7", "zones": []},
        ],
        "detection": {"confidence_threshold": 0.5, "cooldown_seconds": 20, "min_frames": 3},
        "retention_days": 90,
    }
    raw.update(changes)
    return raw


def _cam(raw, cid):
    return next(c for c in raw["cameras"] if c["id"] == cid)


def test_parse_config_select_drone_and_env_helpers():
    cfg = parse_config(_cfg())
    assert cfg.version == 2 and select_drone(cfg) == 7 and select_drone(cfg, override=1) == 1
    with pytest.raises(ConfigError):
        select_drone(cfg, override=99)
    two = _cfg()
    two["cameras"].append(dict(_cam(two, 7), id=8, stream_path="camera-8"))
    with pytest.raises(ConfigError, match="CAMERA_ID"):
        select_drone(parse_config(two))
    for mut in (lambda r: r["detection"].update(confidence_threshold=1.5),
                lambda r: r["detection"].update(min_frames=0),
                lambda r: _cam(r, 1).update(rtsp_url="file:///etc/passwd")):
        bad = _cfg()
        mut(bad)
        with pytest.raises(ConfigError):
            parse_config(bad)
    assert parse_override("7") == 7 and parse_override(" ") is None
    assert heartbeat_seconds("120") == 30 and heartbeat_seconds("10") == 10


def test_config_store_atomic_and_private(tmp_path):
    store = ConfigStore(tmp_path / "state" / "config.json")
    store.save(parse_config(_cfg()))
    assert stat.S_IMODE(os.stat(store.path).st_mode) == 0o600
    assert store.load().version == 2
    store.path.write_text("{corrupt")
    assert store.load() is None


def test_heartbeat_conditional_get_304_retry_on_listener_failure_and_offline_start(http, tmp_path):
    state = {"raw": _cfg(), "down": False, "gets": [], "beats": []}

    def get(_m, _u, kw):
        state["gets"].append(kw["headers"].get("If-None-Match"))
        if state["down"]:
            raise requests.ConnectionError("down")
        etag = f'"{state["raw"]["version"]}"'
        if kw["headers"].get("If-None-Match") == etag:
            return FakeResponse(304, ValueError("no body"), {"ETag": etag})
        return FakeResponse(200, copy.deepcopy(state["raw"]), {"ETag": etag})

    def beat(_m, _u, kw):
        if state["down"]:
            raise requests.ConnectionError("down")
        state["beats"].append(kw["json"])
        v = state["raw"]["version"]
        return FakeResponse(200, {"latest_config_version": v, "config_changed": kw["json"]["config_version"] != v})

    http({("GET", "/edge/config"): [get], ("POST", "/edge/heartbeat"): [beat]})
    store = ConfigStore(tmp_path / "config.json")
    hb = Heartbeat(EdgeApi("http://proxy", KEY), {}, store=store, monotonic=FakeClock(100.0))

    # Listener failure does not advance applied_config_version -> next beat retries
    fail_once = {"fail": True}
    hb.listeners.append(lambda cfg: False if fail_once.pop("fail", False) else True)
    hb.beat()
    assert hb.applied_config_version is None and hb.stats["apply_failures"] == 1
    hb.beat()
    assert hb.applied_config_version == 2
    assert hb.refresh() is False and state["gets"][-1] == '"2"' and hb.stats["not_modified"] == 1

    # Offline restart loads cached config
    state["down"] = True
    hb2 = Heartbeat(EdgeApi("http://proxy", KEY), {}, store=store)
    assert hb2.load_offline() and hb2.applied_config_version == 2


def test_supervisor_reconcile_and_keep_pending_events(tmp_path, clock):
    class FakeWorker:
        def __init__(self, rt, src):
            self.camera_id, self.runtime, self.source = rt.camera.id, rt, src
            self.applied, self.started, self.stopped, self.framebuffer = [], False, False, object()
        def start(self): self.started = True
        def stop(self, timeout=None): self.stopped = True; return True
        def apply_config(self, rt): self.applied.append(rt); return True

    hb = type("HB", (), {"cameras": {}, "workers": {}})()
    sup = CameraSupervisor(lambda rt, src: FakeWorker(rt, src), hb, serve_fixed=True)
    assert sup.apply(parse_config(_cfg())) is True
    drone, fence = sup.workers[7], sup.workers[1]
    assert drone.source == (DRONE_STREAM, "drone") and fence.source == (RTSP, "fixed", "rtsp://cam/1")

    # Zone change reconfigures in place; URL change restarts camera 1 only
    v3 = _cfg(version=3)
    _cam(v3, 1)["zones"] = [dict(ZONE, polygon=[[0, 0], [1, 0], [1, 1], [0, 1]])]
    assert sup.apply(parse_config(v3)) is True and sup.workers[1] is fence and fence.applied[-1].version == 3

    v4 = _cfg(version=4)
    _cam(v4, 1)["rtsp_url"] = "rtsp://cam/1-new"
    assert sup.apply(parse_config(v4)) is True and fence.stopped and sup.workers[1] is not fence and sup.workers[7] is drone

    # Disabling camera leaves its persisted EventBuffer entries intact
    buf = EventBuffer(tmp_path / "events", clock=clock)
    uid = uuid.uuid4()
    buf.create_alert(uid, {"camera_id": 7, "detected_at": "2026-12-17T00:00:00+00:00", "confidence": 0.9,
                           "bbox": None, "zone_id": None, "config_version": 4})
    v5 = _cfg(version=5)
    _cam(v5, 7)["enabled"] = False
    assert sup.apply(parse_config(v5)) is True and 7 not in sup.workers and buf.ids() == [uid]
    assert sup.stop_all(timeout=1.0) is True


def test_main_loads_dotenv_without_overwriting_exported(tmp_path, monkeypatch):
    env = tmp_path / "edge.env"
    env.write_text("EDGE_TEST_DOTENV=loaded\nEDGE_TEST_EXPORTED=from-file\n")
    monkeypatch.setenv("EDGE_ENV_FILE", str(env))
    monkeypatch.setenv("EDGE_TEST_EXPORTED", "exported")
    monkeypatch.delenv("EDGE_TEST_DOTENV", raising=False)
    sys.modules.pop("main", None)
    try:
        importlib.import_module("main")
        assert os.environ["EDGE_TEST_DOTENV"] == "loaded" and os.environ["EDGE_TEST_EXPORTED"] == "exported"
        assert os.environ["YOLO_AUTOINSTALL"] == "False"
    finally:
        os.environ.pop("EDGE_TEST_DOTENV", None)
        sys.modules.pop("main", None)
