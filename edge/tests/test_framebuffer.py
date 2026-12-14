"""FrameBuffer: newest frame for inference and a bounded ring of immutable JPEG
references (1B). The clip/drawing regressions of the former FrameBuffer.decode and
paint_objs live in test_encoder.py; get_missing is gone (no re-inference)."""
import queue

import cv2
import numpy as np
import pytest

from conftest import FakeClock, make_image
from data import FrameMeta, JpegRef, Obj
from framebuffer import IN_FLIGHT, PENDING, SKIPPED, FrameBuffer


def make_fb(clock=None, fps=10, seconds=30, **kw):
    clock = clock or FakeClock(1000.0)
    return FrameBuffer(fps, seconds, monotonic=clock, clock=clock, **kw)


def feed(fb, clock, n, step=0.1, value=None, h=48, w=64):
    metas = []
    for i in range(n):
        metas.append(fb.set_frame(make_image(i if value is None else value, h, w), fps=10))
        clock.advance(step)
    return metas


# --- set_frame / get_frame -------------------------------------------------

def test_get_frame_returns_newest_only():
    fb = make_fb()
    fb.set_frame(make_image(0), fps=10)
    fb.set_frame(make_image(1), fps=10)
    fb.set_frame(make_image(2), fps=10)

    frame = fb.get_frame(timeout=0.1)
    assert frame.id == 2
    assert frame.image[0, 0, 0] == 2
    with pytest.raises(queue.Empty):
        fb.get_frame(timeout=0.01)


def test_ids_increase_from_zero():
    fb = make_fb()
    fb.set_frame(make_image(), fps=10)
    assert fb.get_frame(timeout=0.1).id == 0
    fb.set_frame(make_image(), fps=10)
    assert fb.get_frame(timeout=0.1).id == 1


def test_set_frame_updates_fps():
    fb = make_fb()
    fb.set_frame(make_image(), fps=29.97)
    assert fb.fps == pytest.approx(29.97)  # not truncated to 29


@pytest.mark.parametrize("bad_fps", [0, 0.0, None, 1000, -5])
def test_set_frame_ignores_unusable_fps(bad_fps):
    fb = make_fb()
    fb.set_frame(make_image(), fps=25)
    fb.set_frame(make_image(), fps=bad_fps)
    assert fb.fps == 25


def test_image_metadata_and_jpeg_are_published_together():
    clock = FakeClock(500.0)
    fb = make_fb(clock, camera_id=7)
    meta = fb.set_frame(make_image(9, 49, 65), fps=10, pts=1.25)
    frame = fb.get_frame(timeout=0.1)

    assert frame.meta is meta and frame.jpeg.meta is meta
    assert meta.key == (7, 0, 0) and (meta.width, meta.height) == (65, 49)
    assert meta.captured_mono == 500.0 and meta.captured_utc == 500.0 and meta.pts == 1.25
    decoded = cv2.imdecode(np.frombuffer(frame.jpeg.data, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (49, 65, 3) and abs(int(decoded[0, 0, 0]) - 9) <= 2
    assert isinstance(frame.jpeg.data, bytes)  # immutable
    with pytest.raises(AttributeError):
        frame.jpeg.data = b""
    assert frame.to_dict() == {"id": 0, "objs": []}  # nothing new reaches the API


def test_failed_compression_is_checked_and_counted(monkeypatch):
    import framebuffer
    fb = make_fb()
    monkeypatch.setattr(framebuffer.cv2, "imencode", lambda *a, **k: (False, None))
    meta = fb.set_frame(make_image(), fps=10)
    frame = fb.get_frame(timeout=0.1)
    assert frame.jpeg is None and frame.image is not None  # inference still gets it
    assert fb.metrics()["jpeg_failures"] == 1 and len(fb.buffer) == 0
    assert not fb.annotate(meta, [])  # no evidence to attach a result to


# --- bounded ring ---------------------------------------------------------------

def test_ring_is_trimmed_by_monotonic_age():
    clock = FakeClock()
    fb = make_fb(clock, seconds=2)
    feed(fb, clock, 50, step=0.1)
    ages = [clock() - 0.1 - r.meta.captured_mono for r in fb.buffer]
    assert max(ages) <= 2.0 + 1e-9 and len(fb.buffer) in (20, 21)
    assert fb.metrics()["evicted"] == 50 - len(fb.buffer)


def test_wall_clock_jumps_do_not_touch_the_ring():
    clock = FakeClock()
    wall = FakeClock(2_000_000_000.0)
    fb = FrameBuffer(10, 2, monotonic=clock, clock=wall)
    for i in range(10):
        fb.set_frame(make_image(i), fps=10)
        clock.advance(0.1)
        wall.advance(-3600 if i == 4 else 0.1)  # NTP step backwards
    assert len(fb.buffer) == 10  # age is monotonic: nothing evicted by the jump


def test_ring_is_trimmed_by_frame_count():
    clock = FakeClock()
    fb = make_fb(clock, max_frames=10)
    feed(fb, clock, 25)
    assert len(fb.buffer) == 10
    assert [r.meta.frame_id for r in fb.buffer] == list(range(15, 25))
    newest = cv2.imdecode(np.frombuffer(fb.buffer[-1].data, np.uint8), cv2.IMREAD_COLOR)
    assert newest.shape == (48, 64, 3)


def test_ring_is_trimmed_by_bytes_and_accounting_is_exact():
    clock = FakeClock()
    one = len(cv2.imencode(".jpg", make_image(5), [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
    fb = make_fb(clock, max_bytes=one * 4 + 1)
    feed(fb, clock, 20, value=5)
    m = fb.metrics()
    assert m["frames_in_ring"] == 4
    assert m["ring_bytes"] == sum(r.nbytes for r in fb.buffer) <= fb.max_bytes
    assert m["evicted"] == 16 and m["evicted_bytes"] == 16 * one
    assert m["resident_bytes"] == m["ring_bytes"]


def test_dimension_change_starts_a_new_epoch():
    clock = FakeClock()
    fb = make_fb(clock)
    a = fb.set_frame(make_image(h=48, w=64))
    b = fb.set_frame(make_image(h=48, w=64))
    c = fb.set_frame(make_image(h=60, w=80))
    assert a.stream_epoch == b.stream_epoch == 0 and c.stream_epoch == 1
    assert fb.new_epoch() == 2
    d = fb.set_frame(make_image(h=60, w=80))
    assert d.stream_epoch == 2 and d.frame_id == 3  # ids keep increasing across epochs
    assert fb.metrics()["dimension_changes"] == 1


# --- pinned references --------------------------------------------------------------

def test_pinned_references_outlive_the_ring_and_are_counted_once():
    clock = FakeClock()
    fb = make_fb(clock, max_frames=5)
    feed(fb, clock, 5)
    held = list(fb.buffer)[:3]
    for _ in range(30):  # 30 overlapping recordings hold the same three frames
        fb.pin(held)
    total = sum(r.nbytes for r in held)
    assert fb.metrics()["pinned_bytes"] == total and fb.metrics()["pinned_refs"] == 3
    assert fb.metrics()["pinned_outside_ring_bytes"] == 0

    feed(fb, clock, 5)  # the pinned frames leave the ring
    m = fb.metrics()
    assert m["frames_in_ring"] == 5 and m["pinned_outside_ring_bytes"] == total
    assert m["resident_bytes"] == m["ring_bytes"] + total

    for _ in range(29):
        fb.unpin(held)
    assert fb.metrics()["pinned_outside_ring_bytes"] == total  # one holder left
    fb.unpin(held)
    m = fb.metrics()
    assert m["pinned_bytes"] == m["pinned_outside_ring_bytes"] == 0 and m["pinned_refs"] == 0
    assert m["tracked_results"] == 5  # results of evicted frames are released too
    with pytest.raises(ValueError):
        fb.unpin(held[:1])


def test_window_returns_the_preroll_and_whether_it_was_complete():
    clock = FakeClock()
    fb = make_fb(clock)
    metas = feed(fb, clock, 50)  # 5 s at 10 fps
    hit = metas[40]
    refs, complete = fb.window(hit.stream_epoch, hit.captured_mono - 3)
    assert complete and refs[0].meta.frame_id == 10 and refs[-1].meta.frame_id == 49

    refs, complete = fb.window(0, metas[20].captured_mono - 3)  # only 2 s before it exist
    assert not complete and refs[0].meta.frame_id == 0
    fb.new_epoch()
    assert fb.window(1, 0) == ([], False)


def test_refs_since_and_find():
    clock = FakeClock()
    fb = make_fb(clock, max_frames=10)
    feed(fb, clock, 30)
    assert [r.meta.frame_id for r in fb.refs_since(25)] == [26, 27, 28, 29]
    assert [r.meta.frame_id for r in fb.refs_since(3)] == list(range(20, 30))  # evicted ids skipped, never invented
    assert fb.refs_since(29) == []
    assert fb.find((0, 0, 22)).meta.frame_id == 22
    assert fb.find((0, 0, 5)) is None and fb.find((0, 1, 22)) is None


# --- association of inference results ------------------------------------------------------

def test_results_attach_only_to_the_exact_capture():
    clock = FakeClock()
    fb = make_fb(clock, camera_id=3)
    first = fb.set_frame(make_image(1))
    taken = fb.get_frame(timeout=0.1)
    assert fb.analysis(taken.jpeg) is IN_FLIGHT
    second = fb.set_frame(make_image(2))
    third = fb.set_frame(make_image(3))   # replaces 'second' before inference took it
    ref2, ref3 = fb.buffer[1], fb.buffer[2]
    assert fb.analysis(ref2) is SKIPPED and fb.analysis(ref3) is PENDING

    box = Obj(1, 2, 3, 4, 0, 0.9)
    assert fb.annotate(first, [box])
    assert fb.analysis(fb.buffer[0]) == (box,)
    # Same frame id, other epoch or camera: never attached.
    assert not fb.annotate(FrameMeta(3, 1, third.frame_id, 0, 0, 64, 48), [box])
    assert not fb.annotate(FrameMeta(4, 0, third.frame_id, 0, 0, 64, 48), [box])
    assert fb.analysis(ref3) is PENDING
    assert fb.annotate(third, [])  # analysed, nobody there
    assert fb.analysis(ref3) == ()
    m = fb.metrics()
    assert m["not_analysed"] == 1 and m["stale_results"] == 2 and m["analysed"] == 2
    assert second.frame_id == 1


def test_frame_buffer_has_no_recognizer_and_never_reinfers(recognizer):
    import framebuffer
    assert not hasattr(FrameBuffer, "get_missing") and not hasattr(FrameBuffer, "get_clip")
    assert "Recognize" not in vars(framebuffer) and "inference" not in vars(framebuffer)
    fb = make_fb()
    assert not hasattr(fb, "recognizer")
    clock = FakeClock()
    feed(make_fb(clock), clock, 10)
    assert recognizer.calls == 0


def test_jpeg_ref_is_shared_not_copied():
    clock = FakeClock()
    fb = make_fb(clock)
    fb.set_frame(make_image(4))
    a = fb.refs_since(-1)[0]
    b = fb.window(0, 0)[0][0]
    c = fb.get_frame(timeout=0.1).jpeg
    assert a is b is c
    assert isinstance(a, JpegRef)
