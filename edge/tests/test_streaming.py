"""Unit tests for per-camera StreamCapture, FFmpeg option isolation and URL redaction."""
import os
import queue
import time

import pytest

from conftest import FakeClock, make_image
from framebuffer import FrameBuffer
from heartbeat import Heartbeat
from streaming import RTMPServer, StreamCapture, build_ffmpeg_options, redact_url
from worker import Worker, default_runtime


class ScriptedSource:
    def __init__(self, items, *, fps=15.0):
        self._q = queue.Queue()
        for it in items:
            self._q.put(it)
        self.fps = fps
        self.closed = False

    def interrupt(self):
        self._q.put(None)

    def read(self):
        it = self._q.get()
        if isinstance(it, BaseException):
            raise it
        return it

    def close(self):
        self.closed = True


def _wait(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def test_options_are_per_instance_and_never_mutate_env():
    before = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
    rtsp = build_ffmpeg_options("rtsp://mediamtx:8554/live/stream", transport="tcp", read_timeout_s=3.0)
    rtmp = build_ffmpeg_options("rtmp://0.0.0.0:1935/live/stream", listen=True, read_timeout_s=4.0)
    assert rtsp["rtsp_transport"] == "tcp" and rtsp["stimeout"] == "3000000" and "listen" not in rtsp
    assert rtmp["listen"] == "1" and rtmp["rw_timeout"] == "4000000" and "rtsp_transport" not in rtmp
    with pytest.raises(ValueError, match="listen=True"):
        build_ffmpeg_options("rtsp://cam/1", listen=True)
    assert os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS") == before


def test_redact_url_strips_credentials_query_and_fragment():
    assert redact_url("rtsp://admin:Secret99@10.0.0.5:554/live/ch1?token=abc#frag") == "rtsp://10.0.0.5:554/live/ch1"
    assert redact_url("rtmp://0.0.0.0:1935/live/stream") == "rtmp://0.0.0.0:1935/live/stream"


def test_disconnect_bumps_epoch_notifies_and_reconnects():
    mono = FakeClock(100.0)
    fb = FrameBuffer(camera_id=3, monotonic=mono)
    disconnects, sources = [], []

    def opener(url, opts, timeout):
        s = ScriptedSource([(make_image(10), 0.1), RuntimeError("TCP reset")] if not sources else [(make_image(20), 0.2)])
        sources.append(s)
        return s

    cap = StreamCapture(fb, "rtsp://cam/3", opener=opener, backoff_initial_s=0.02, backoff_max_s=0.05,
                        on_disconnect=disconnects.append, monotonic=mono)
    em = type("EM", (), {"confirm": lambda *a, **k: None, "extend": lambda *a: None, "finish": lambda *a: None})()
    det = type("D", (), {"recognize": lambda self, im: []})()
    worker = Worker(em, 3, capture=cap, framebuffer=fb, recognizer=det,
                    runtime=default_runtime(3, kind="fixed", zones=()), monotonic=mono)
    hb = Heartbeat(None, {3: fb}, monotonic=mono)
    hb.workers = {3: worker}

    cap.start()
    try:
        assert _wait(lambda: len(sources) >= 2 and cap.stats["frames"] >= 2)
        assert disconnects and "TCP reset" in disconnects[0]
        assert fb.epoch >= 3 and sources[0].closed
        assert hb.camera_status() == [{"camera_id": 3, "streaming": True}]
        mono.advance(6.0)
        assert not cap.streaming and hb.camera_status() == [{"camera_id": 3, "streaming": False}]
    finally:
        assert cap.stop(timeout=2)


def test_failing_camera_does_not_block_sibling_and_rtmp_alias_sets_listen():
    fb_bad, fb_good = FrameBuffer(camera_id=1), FrameBuffer(camera_id=2)
    bad = StreamCapture(fb_bad, "rtsp://cam/bad", opener=lambda *a: (_ for _ in ()).throw(ConnectionError("offline")),
                        backoff_initial_s=0.02, backoff_max_s=0.05)
    good = RTMPServer(fb_good, "rtmp://0.0.0.0:1935/live/stream",
                      opener=lambda *a: ScriptedSource([(make_image(i), i * 0.05) for i in range(6)]),
                      backoff_initial_s=0.02)
    assert good.listen is True and good.options["listen"] == "1"
    bad.start()
    good.start()
    try:
        assert _wait(lambda: good.stats["frames"] >= 6 and bad.stats["attempts"] >= 2)
        assert not bad.streaming and fb_good.metrics()["frames"] >= 6
    finally:
        assert bad.stop(timeout=2) and good.stop(timeout=2)
