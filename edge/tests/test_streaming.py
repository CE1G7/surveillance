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
