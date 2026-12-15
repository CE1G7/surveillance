"""3B / P1-13: Per-camera RTMP/RTSP capture, isolated options, reconnection, freshness
and heartbeat streaming state on CPU (no network or MediaMTX required)."""
import os
import queue
import random
import threading
import time

import pytest

from conftest import FakeClock, make_image
from framebuffer import FrameBuffer
from heartbeat import Heartbeat
from streaming import (
    ListenConflictError,
    RTMPServer,
    StreamCapture,
    build_ffmpeg_options,
)
from worker import Worker, default_runtime


class ScriptedSource:
    """Thread-safe fake stream source delivering queued frames / errors / EOF."""

    def __init__(self, items, *, fps=15.0):
        self._q = queue.Queue()
        for it in items:
            self._q.put(it)
        self.fps = fps
        self.closed = False

    def push(self, item):
        self._q.put(item)

    def interrupt(self):
        self._q.put(None)

    def read(self):
        item = self._q.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self.closed = True


def _wait_until(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def test_options_are_per_instance_and_never_mutate_global_env():
    before = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
    rtsp_opts = build_ffmpeg_options("rtsp://mediamtx:8554/live/stream", transport="tcp", listen=False, read_timeout_s=3.0)
    rtmp_opts = build_ffmpeg_options("rtmp://0.0.0.0:1935/live/stream", listen=True, read_timeout_s=4.0)
    assert rtsp_opts["rtsp_transport"] == "tcp" and "listen" not in rtsp_opts and rtsp_opts["stimeout"] == "3000000"
    assert rtmp_opts["listen"] == "1" and "rtsp_transport" not in rtmp_opts and rtmp_opts["rw_timeout"] == "4000000"
    with pytest.raises(ValueError, match="listen=True"):
        build_ffmpeg_options("rtsp://cam/1", listen=True)
    assert os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS") == before


def test_two_rtmp_listeners_cannot_bind_same_port():
    fb1, fb2 = FrameBuffer(camera_id=1), FrameBuffer(camera_id=2)
    s1 = ScriptedSource([])
    cap1 = RTMPServer(fb1, "rtmp://0.0.0.0:1935/live/stream", opener=lambda *a: s1, backoff_initial_s=0.02)
    cap2 = RTMPServer(fb2, "rtmp://0.0.0.0:1935/live/other", opener=lambda *a: ScriptedSource([]), backoff_initial_s=0.02)
    cap1.start()
    try:
        with pytest.raises(ListenConflictError):
            cap2.start()
    finally:
        assert cap1.stop(timeout=2)
    # Port slot released after clean stop
    s2 = ScriptedSource([])
    cap3 = RTMPServer(fb2, "rtmp://0.0.0.0:1935/live/other", opener=lambda *a: s2, backoff_initial_s=0.02)
    cap3.start()
    assert cap3.stop(timeout=2)


def test_distinguishes_server_unreachable_from_stream_not_published():
    fb = FrameBuffer(camera_id=7)
    stage = {"mode": "down"}
    opened = []

    def probe(url, timeout):
        if stage["mode"] == "down":
            return False, "server_unreachable: connection refused"
        return True, None

    def opener(url, opts, timeout):
        opened.append(opts)
        if stage["mode"] == "not_published":
            raise RuntimeError("404 Stream not found")
        src = ScriptedSource([(make_image(1), 0.1), (make_image(2), 0.2)])
        stage["src"] = src
        return src

    cap = StreamCapture(
        fb, "rtsp://mediamtx:8554/live/stream",
        opener=opener, server_probe=probe,
        backoff_initial_s=0.02, backoff_max_s=0.05, jitter=0.0,
    )
    cap.start()
    try:
        assert _wait_until(lambda: cap.metrics()["server_unreachable"] >= 1)
        assert not cap.streaming and cap.server_reachable is False and opened == []

        stage["mode"] = "not_published"
        assert _wait_until(lambda: cap.metrics()["stream_not_published"] >= 1)
        assert not cap.streaming and cap.server_reachable is True

        stage["mode"] = "live"
        assert _wait_until(lambda: cap.metrics()["frames"] >= 2)
        assert cap.metrics()["connections"] >= 1
    finally:
        assert cap.stop(timeout=2)


def test_disconnect_bumps_epoch_flips_streaming_false_and_reconnects():
    mono = FakeClock(100.0)
    fb = FrameBuffer(camera_id=3, monotonic=mono)
    disconnects = []
    sources = []

    def opener(url, opts, timeout):
        if len(sources) == 0:
            s = ScriptedSource([(make_image(10), 0.1), RuntimeError("TCP reset")])
        else:
            s = ScriptedSource([(make_image(20), 0.2)])
        sources.append(s)
        return s

    cap = StreamCapture(
        fb, "rtsp://cam/3",
        opener=opener,
        backoff_initial_s=0.02, backoff_max_s=0.04, jitter=0.1,
        on_disconnect=lambda r: disconnects.append(r),
        monotonic=mono,
        rng=random.Random(7),
    )
    # Attach to a real Worker + Heartbeat to verify streaming=False on disconnect
    class _EM:
        def confirm(self, *a, **k): return None
        def extend(self, *a, **k): pass
        def finish(self, *a, **k): pass

    class _Det:
        def recognize(self, im):
            from tracking import Detections
            return Detections([], [], [])

    worker = Worker(_EM(), 3, capture=cap, framebuffer=fb, recognizer=_Det(),
                    runtime=default_runtime(3, kind="fixed", zones=()), monotonic=mono)
    hb = Heartbeat(None, {3: fb}, monotonic=mono)
    hb.workers = {3: worker}

    cap.start()
    try:
        assert _wait_until(lambda: len(sources) >= 2 and cap.metrics()["frames"] >= 2)
        # First connection errored -> disconnect callback fired & epoch bumped
        assert disconnects and "TCP reset" in disconnects[0]
        assert fb.epoch >= 3  # open#1 (+1), disconnect#1 (+1), open#2 (+1)
        assert cap.metrics()["reconnects"] >= 1
        assert sources[0].closed
        # While connected and fresh, heartbeat reports streaming=True
        assert hb.camera_status() == [{"camera_id": 3, "streaming": True}]
        # Advance clock past stale_timeout_s with no new frames -> streaming=False immediately
        mono.advance(6.0)
        assert not cap.streaming
        assert hb.camera_status() == [{"camera_id": 3, "streaming": False}]
    finally:
        assert cap.stop(timeout=2)


def test_fixed_camera_disconnect_does_not_block_sibling_camera():
    fb_bad = FrameBuffer(camera_id=1)
    fb_good = FrameBuffer(camera_id=2)
    bad_cap = StreamCapture(
        fb_bad, "rtsp://cam/bad",
        opener=lambda *a: (_ for _ in ()).throw(ConnectionError("camera offline")),
        backoff_initial_s=0.02, backoff_max_s=0.05, jitter=0.0,
    )
    good_src = ScriptedSource([(make_image(i), i * 0.05) for i in range(10)])
    good_cap = StreamCapture(
        fb_good, "rtsp://cam/good",
        opener=lambda *a: good_src,
        backoff_initial_s=0.02, backoff_max_s=0.05, jitter=0.0,
    )
    bad_cap.start()
    good_cap.start()
    try:
        assert _wait_until(lambda: good_cap.metrics()["frames"] >= 10)
        assert _wait_until(lambda: bad_cap.metrics()["attempts"] >= 2)
        assert not bad_cap.streaming
        assert fb_good.metrics()["frames"] >= 10
    finally:
        assert bad_cap.stop(timeout=2)
        assert good_cap.stop(timeout=2)


def test_p1_a02_stop_prevents_publishing_frame_after_unblocked_read():
    """P1-A02: Unblocking read() after stop() must never publish another frame to FrameBuffer."""
    in_read = threading.Event()
    release_read = threading.Event()

    class BlockingSource:
        fps = 10.0
        def read(self):
            in_read.set()
            release_read.wait(timeout=3.0)
            return make_image(70), 0.1
        def close(self):
            pass

    fb = FrameBuffer(camera_id=1)
    cap = StreamCapture(fb, "rtsp://cam/1", opener=lambda u, o, t: BlockingSource())
    cap.start()
    assert in_read.wait(timeout=2.0)
    assert cap.stop(timeout=0.05) is False  # thread still blocked in read()
    release_read.set()
    cap.thread.join(timeout=2.0)
    assert fb.stats["frames"] == 0  # never published after stop()!


def test_p1_a04_stale_watchdog_invalidates_epoch_and_fires_on_disconnect_once():
    """P1-A04: When a connected source stops producing frames past stale_timeout_s while
    blocked inside read(), the watchdog transitions state to 'stale', bumps epoch, and
    calls on_disconnect('stale') exactly once without closing the container cross-thread."""
    release_block = threading.Event()
    closed_threads = []
    run_threads = []

    class HangingAfterOneFrame:
        fps = 10.0
        def __init__(self):
            self.n = 0
        def read(self):
            run_threads.append(threading.current_thread().ident)
            self.n += 1
            if self.n == 1:
                return make_image(50), 0.0
            release_block.wait(timeout=3.0)
            return None
        def close(self):
            closed_threads.append(threading.current_thread().ident)

    fb = FrameBuffer(camera_id=2)
    reasons = []
    cap = StreamCapture(
        fb, "rtsp://cam/2",
        stale_timeout_s=0.2,
        backoff_initial_s=0.5,
        on_disconnect=reasons.append,
        opener=lambda u, o, t: HangingAfterOneFrame(),
    )
    cap.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not cap.streaming:
            time.sleep(0.01)
        assert cap.streaming is True
        epoch_connected = fb.epoch

        # Wait past stale_timeout_s (0.2 s) while read() is STILL blocked
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and cap.state != "stale":
            time.sleep(0.02)
        assert cap.state == "stale"
        assert cap.streaming is False
        assert fb.epoch > epoch_connected
        assert cap.stats["disconnects"] == 1
        assert reasons == ["stale"]

        # Release blocked read(): owner thread closes container, NO duplicate on_disconnect!
        release_block.set()
        time.sleep(0.1)
        assert reasons == ["stale"]
        assert cap.stats["disconnects"] == 1
    finally:
        release_block.set()
        assert cap.stop(timeout=2.0)
    assert closed_threads and all(tid == run_threads[0] for tid in closed_threads)


def test_p1_a10_credentials_and_tokens_redacted_from_logs_and_metrics(caplog):
    """P1-A10: RTSP credentials and query tokens must never appear in metrics or logs."""
    from streaming import redact_url

    secret_url = "rtsp://admin:SuperSecret99@10.0.0.5:554/live/ch1?token=TokSecretXYZ#frag"
    assert redact_url(secret_url) == "rtsp://10.0.0.5:554/live/ch1"

    fb = FrameBuffer(camera_id=3)
    calls = {"n": 0}

    def fail_opener(u, o, t):
        calls["n"] += 1
        raise RuntimeError(f"failed opening {u}")

    cap = StreamCapture(fb, secret_url, backoff_initial_s=0.5, opener=fail_opener)
    with caplog.at_level("INFO"):
        cap.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and calls["n"] < 1:
            time.sleep(0.01)
        time.sleep(0.05)
        cap.stop(timeout=2.0)

    m = cap.metrics()
    blob = str(m) + "\n" + "\n".join(r.getMessage() for r in caplog.records)
    assert "SuperSecret99" not in blob
    assert "TokSecretXYZ" not in blob
    assert "admin:" not in blob
    assert m["url"] == "rtsp://10.0.0.5:554/live/ch1"


def test_p2_a03_default_rtsp_port_invalid_port_and_wildcard_listen_conflict(monkeypatch):
    """P2-A03: Default RTSP port is 554 (not 8554), invalid port returns invalid_url without
    raising ValueError, and 0.0.0.0:1935 conflicts with 127.0.0.1:1935."""
    import socket
    from streaming import ListenConflictError, probe_server

    probed = []

    class _DummySock:
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake_connect(addr, timeout=None):
        probed.append(addr)
        return _DummySock()

    monkeypatch.setattr(socket, "create_connection", fake_connect)
    assert probe_server("rtsp://cam.local/stream") == (True, None)
    assert probed == [("cam.local", 554)]

    # Invalid port returns (False, "invalid_url") cleanly
    assert probe_server("rtsp://cam.local:99999/stream") == (False, "invalid_url")
    assert probe_server("rtsp://cam.local:notaport/stream") == (False, "invalid_url")

    # Wildcard 0.0.0.0:1935 conflicts with 127.0.0.1:1935
    fb1, fb2 = FrameBuffer(camera_id=10), FrameBuffer(camera_id=11)
    gate = threading.Event()

    class WaitSource:
        fps = 10.0
        def read(self):
            gate.wait(timeout=2.0)
            return None
        def close(self):
            pass

    c1 = StreamCapture(fb1, "rtmp://0.0.0.0:1935/live/stream", listen=True, opener=lambda u, o, t: WaitSource())
    c2 = StreamCapture(fb2, "rtmp://127.0.0.1:1935/live/stream", listen=True, opener=lambda u, o, t: WaitSource())
    c1.start()
    try:
        with pytest.raises(ListenConflictError):
            c2.start()
    finally:
        gate.set()
        assert c1.stop(timeout=2.0)
