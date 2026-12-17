"""Unit tests for FrameBuffer: newest inference frame, bounded JPEG ring and annotations."""
import queue

import cv2
import numpy as np
import pytest

from conftest import FakeClock, make_image
from data import FrameMeta, JpegRef, Obj
from framebuffer import IN_FLIGHT, PENDING, SKIPPED, FrameBuffer


def _fb(clock=None, fps=10, seconds=30, **kw):
    clock = clock or FakeClock(1000.0)
    return FrameBuffer(fps, seconds, monotonic=clock, clock=clock, **kw)


def _feed(fb, clock, n, step=0.1, value=None, h=48, w=64):
    metas = []
    for i in range(n):
        metas.append(fb.set_frame(make_image(i if value is None else value, h, w), fps=10))
        clock.advance(step)
    return metas


def test_get_frame_returns_newest_with_meta_and_jpeg():
    clock = FakeClock(500.0)
    fb = _fb(clock, camera_id=7)
    fb.set_frame(make_image(1, 49, 65), fps=29.97)
    meta = fb.set_frame(make_image(9, 49, 65), fps=0, pts=1.25)  # invalid fps ignored
    assert fb.fps == pytest.approx(29.97)
    frame = fb.get_frame(timeout=0.1)
    assert frame.id == 1 and frame.meta is meta and isinstance(frame.jpeg, JpegRef)
    assert meta.key == (7, 0, 1) and meta.size == (65, 49) and meta.pts == 1.25
    with pytest.raises(queue.Empty):
        fb.get_frame(timeout=0.01)


def test_ring_trimmed_by_monotonic_age_count_and_bytes():
    mono, wall = FakeClock(100.0), FakeClock(2_000_000_000.0)
    fb = FrameBuffer(10, 2, monotonic=mono, clock=wall)
    for i in range(40):
        fb.set_frame(make_image(i), fps=10)
        mono.advance(0.1)
        wall.advance(-3600 if i == 5 else 0.1)  # NTP jump ignored
    assert len(fb.buffer) in (20, 21)

    c = FakeClock()
    one = len(cv2.imencode(".jpg", make_image(5), [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
    fb_b = _fb(c, max_frames=10, max_bytes=one * 4 + 1)
    _feed(fb_b, c, 20, value=5)
    assert len(fb_b.buffer) == 4 and fb_b.ring_bytes <= fb_b.max_bytes


def test_dimension_change_and_new_epoch():
    c = FakeClock()
    fb = _fb(c)
    a = fb.set_frame(make_image(h=48, w=64))
    b = fb.set_frame(make_image(h=60, w=80))
    assert a.stream_epoch == 0 and b.stream_epoch == 1 and fb.metrics()["dimension_changes"] == 1
    assert fb.new_epoch() == 2


def test_window_refs_since_find_and_exact_annotations():
    c = FakeClock()
    fb = _fb(c, camera_id=3)
    metas = _feed(fb, c, 30)
    refs, complete = fb.window(0, metas[20].captured_mono - 1.0)
    assert complete and refs[0].meta.frame_id == 10 and refs[-1].meta.frame_id == 29
    assert [r.meta.frame_id for r in fb.refs_since(26)] == [27, 28, 29]
    assert fb.find((3, 0, 15)).meta.frame_id == 15 and fb.find((3, 1, 15)) is None

    fb2 = _fb(c, camera_id=3)
    m0 = fb2.set_frame(make_image(1))
    taken = fb2.get_frame(timeout=0.1)
    assert fb2.analysis(taken.jpeg) == IN_FLIGHT
    fb2.set_frame(make_image(2))
    m2 = fb2.set_frame(make_image(3))
    assert fb2.analysis(fb2.buffer[1]) == SKIPPED and fb2.analysis(fb2.buffer[2]) == PENDING
    box = Obj(1, 2, 3, 4, 0, 0.9)
    assert fb2.annotate(m0, [box]) and fb2.analysis(fb2.buffer[0]) == (box,)
    assert not fb2.annotate(FrameMeta(3, 1, m2.frame_id, 0, 0, 64, 48), [box])
    assert not hasattr(FrameBuffer, "get_missing")
