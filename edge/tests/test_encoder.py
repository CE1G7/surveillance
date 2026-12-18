"""Unit tests for clip encoding (timeline, PyAV libx264, boxes, max_fps, Encoder queue)."""
import threading

import av
import cv2
import pytest

from conftest import make_image
from encoder import (
    ClipFrame,
    EncodeError,
    Encoder,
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
    img = make_image(0, 40, 50)
    draw_boxes(img, [(5, 5, 25, 25)])
    assert img[5, 5].tolist() == [255, 0, 0] and img[0, 0].tolist() == [0, 0, 0]


def test_timeline_monotonic_vfr_and_limit():
    frames = [ClipFrame(b"", 10.0), ClipFrame(b"", 10.1), ClipFrame(b"", 10.1), ClipFrame(b"", 10.6)]
    pts, last_dur, adjusted = timeline(frames, fps=10, limit_t=10.7)
    assert pts[0] == 0 and pts[1] == 9000 and pts[2] == 9001 and pts[3] == 54000
    assert adjusted == 1
    assert last_dur == 9000  # clamped to limit_t (63000 - 54000)

    pts_fps, dur_fps, _ = timeline([ClipFrame(b""), ClipFrame(b""), ClipFrame(b"")], fps=20)
    assert pts_fps == [0, 4500, 9000] and dur_fps == 4500


def test_encode_clip_libx264_produces_playable_mp4_with_exact_frame_count(tmp_path):
    frames = [ClipFrame(_jpg(i * 30, h=65, w=81), 100.0 + i * 0.1, ((4, 4, 20, 20),) if i == 2 else None)
              for i in range(6)]
    out = tmp_path / "clip.mp4"
    res = encode_clip(frames, out, fps=10, max_fps=None)

    assert res.frames == 6 and res.width == 80 and res.height == 64
    assert out.stat().st_size == res.size and res.size > 0
    with av.open(str(out)) as c:
        decoded = list(c.decode(video=0))
        assert len(decoded) == 6
        assert c.streams.video[0].codec_context.pix_fmt == "yuv420p"


def test_encode_clip_max_fps_subsamples_but_preserves_boxed_frames(tmp_path):
    # 30 fps stream (dt=1/30s) over 1 second = 30 frames; boxed frames at idx 1, 2 must all be kept
    frames = [
        ClipFrame(_jpg(i * 8), 10.0 + i / 30.0, ((5, 5, 25, 25),) if i in (1, 2) else None)
        for i in range(30)
    ]
    out = tmp_path / "capped.mp4"
    res = encode_clip(frames, out, fps=30, max_fps=15.0)
    assert 15 <= res.frames <= 18  # subsampled from 30, while keeping consecutive boxed frames

    # Every boxed frame is preserved even when packed tighter than 1/max_fps
    boxed_only = [ClipFrame(_jpg(i * 20), 10.0 + i * 0.01, ((4, 4, 20, 20),)) for i in range(5)]
    res_boxed = encode_clip(boxed_only, tmp_path / "boxed.mp4", fps=30, max_fps=15.0)
    assert res_boxed.frames == 5


def test_encode_clip_skips_corrupt_frames_and_rejects_all_corrupt(tmp_path):
    frames = [ClipFrame(_jpg(10), 0.0), ClipFrame(b"not-a-jpeg", 0.1), ClipFrame(_jpg(50), 0.2)]
    res = encode_clip(frames, tmp_path / "ok.mp4", fps=10, max_fps=None)
    assert res.frames == 2 and res.corrupt == 1

    with pytest.raises(EncodeError, match="no decodable"):
        encode_clip([ClipFrame(b"bad", 0.0)], tmp_path / "bad.mp4", fps=10, max_fps=None)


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
