"""Unit tests for clip encoding (timeline, PyAV libx264, boxes, fallback, Encoder queue)."""
import threading
import time

import av
import cv2
import numpy as np
import pytest

from conftest import make_image
from encoder import (
    BackendError,
    ClipFrame,
    EncodeError,
    Encoder,
    PyAVBackend,
    draw_boxes,
    encode_clip,
    even_size,
    timeline,
)


def _jpg(val=0, h=64, w=80):
    ok, buf = cv2.imencode(".jpg", make_image(val, h, w), [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return buf.tobytes()


def test_even_size_and_draw_boxes():
    assert even_size(65, 49) == (64, 48)
    assert even_size(64, 48, 0.5) == (32, 24)
    img = make_image(0, 40, 50)
    draw_boxes(img, [(5, 5, 25, 25)])
    assert img[5, 5].tolist() == [255, 0, 0] and img[0, 0].tolist() == [0, 0, 0]


def test_timeline_monotonic_vfr_and_limit():
    frames = [ClipFrame(b"", 10.0), ClipFrame(b"", 10.1), ClipFrame(b"", 10.1), ClipFrame(b"", 10.6)]
    pts, last_dur, adjusted = timeline(frames, fps=10, limit_t=10.7)
    assert pts[0] == 0 and pts[1] == 9000 and pts[2] == 9001 and pts[3] == 54000
    assert adjusted == 1
    assert last_dur == 9000  # clamped to limit_t (63000 - 54000)

    # Fallback to fps when timestamps missing
    pts_fps, dur_fps, _ = timeline([ClipFrame(b""), ClipFrame(b""), ClipFrame(b"")], fps=20)
    assert pts_fps == [0, 4500, 9000] and dur_fps == 4500


def test_encode_clip_libx264_produces_playable_mp4_with_exact_frame_count(tmp_path):
    frames = [ClipFrame(_jpg(i * 30, h=65, w=81), 100.0 + i * 0.1, ((4, 4, 20, 20),) if i == 2 else None)
              for i in range(6)]
    out = tmp_path / "clip.mp4"
    res = encode_clip(frames, out, fps=10, backends=[PyAVBackend()])

    assert res.backend == "libx264"
    assert res.frames == 6 and res.width == 80 and res.height == 64
    assert out.stat().st_size == res.size and res.size > 0
    with av.open(str(out)) as c:
        decoded = list(c.decode(video=0))
        assert len(decoded) == 6
        assert c.streams.video[0].codec_context.pix_fmt == "yuv420p"


def test_encode_clip_skips_corrupt_frames_and_rejects_all_corrupt(tmp_path):
    frames = [ClipFrame(_jpg(10), 0.0), ClipFrame(b"not-a-jpeg", 0.1), ClipFrame(_jpg(50), 0.2)]
    res = encode_clip(frames, tmp_path / "ok.mp4", fps=10, backends=[PyAVBackend()])
    assert res.frames == 2 and res.corrupt == 1

    with pytest.raises(EncodeError, match="no decodable"):
        encode_clip([ClipFrame(b"bad", 0.0)], tmp_path / "bad.mp4", fps=10, backends=[PyAVBackend()])


def test_encode_clip_falls_back_from_failing_backend_to_libx264(tmp_path):
    class FailingBackend:
        name = "broken-hw"

        def open(self, path, w, h, rate):
            raise BackendError("device busy")

    stats = {}
    frames = [ClipFrame(_jpg(i * 40), i * 0.1) for i in range(4)]
    res = encode_clip(frames, tmp_path / "fb.mp4", fps=10, backends=[FailingBackend(), PyAVBackend()], stats=stats)
    assert res.backend == "libx264" and res.fallback_from == ("broken-hw",)
    assert stats["fallbacks"] == 1


def test_encoder_queue_bounds_jobs_and_drains_on_stop():
    gate, entered = threading.Event(), threading.Event()
    done = []

    enc = Encoder(max_jobs=2, name="test-enc")
    enc.start()

    def slow():
        entered.set()
        gate.wait(5)
        done.append("slow")

    assert enc.submit(slow)
    assert entered.wait(2)
    assert enc.submit(lambda: done.append("q1"))
    assert enc.submit(lambda: done.append("q2"))
    assert enc.submit(lambda: done.append("drop")) is False  # queue full (maxsize=2)
    assert enc.stats["dropped"] == 1

    gate.set()
    assert enc.stop(timeout=3.0) is True
    assert done == ["slow", "q1", "q2"] and enc.stats["done"] == 3
