import io

import av
import cv2
import numpy as np
import pytest

from conftest import make_image
from data import Frame, Obj
from framebuffer import FrameBuffer


def decode_mp4(data: bytes):
    """Read an mp4 back and return (frame count, width, height)."""
    with av.open(io.BytesIO(data)) as container:
        frames = list(container.decode(video=0))
    return len(frames), frames[0].width, frames[0].height


# --- set_frame / get_frame -------------------------------------------------

def test_get_frame_returns_newest_only(recognizer):
    fb = FrameBuffer(fps=10, queue_len_s=1, recognizer=recognizer)
    fb.set_frame(make_image(0), fps=10)
    fb.set_frame(make_image(1), fps=10)
    fb.set_frame(make_image(2), fps=10)

    frame = fb.get_frame(timeout=0.1)
    assert frame.id == 2
    assert frame.image[0, 0, 0] == 2


def test_ids_increase_from_zero(recognizer):
    fb = FrameBuffer(fps=10, queue_len_s=1, recognizer=recognizer)
    fb.set_frame(make_image(), fps=10)
    assert fb.get_frame(timeout=0.1).id == 0
    fb.set_frame(make_image(), fps=10)
    assert fb.get_frame(timeout=0.1).id == 1


def test_set_frame_updates_fps(recognizer):
    fb = FrameBuffer(fps=10, queue_len_s=1, recognizer=recognizer)
    fb.set_frame(make_image(), fps=29.97)
    assert fb.fps == pytest.approx(29.97)  # not truncated to 29


@pytest.mark.parametrize("bad_fps", [0, 0.0, None, 1000, -5])
def test_set_frame_ignores_unusable_fps(recognizer, bad_fps):
    fb = FrameBuffer(fps=10, queue_len_s=1, recognizer=recognizer)
    fb.set_frame(make_image(), fps=25)
    fb.set_frame(make_image(), fps=bad_fps)
    assert fb.fps == 25


def test_clip_encodes_at_fractional_fps(recognizer):
    fb = FrameBuffer(fps=10, queue_len_s=1, recognizer=recognizer)
    fb.set_frame(make_image(), fps=29.97)
    clip = fb.decode([Frame(i, make_image(i), []) for i in range(3)])
    assert decode_mp4(clip)[0] == 3


def test_buffer_is_capped_and_stores_jpegs(recognizer):
    fb = FrameBuffer(fps=5, queue_len_s=2, recognizer=recognizer)  # maxlen 10
    for i in range(25):
        fb.set_frame(make_image(i), fps=5)

    assert len(fb.buffer) == 10
    newest = cv2.imdecode(fb.buffer[0], cv2.IMREAD_COLOR)
    assert newest.shape == (48, 64, 3)


# --- decode (mp4 encoding) -------------------------------------------------

def test_decode_produces_playable_mp4(recognizer):
    fb = FrameBuffer(fps=10, queue_len_s=1, recognizer=recognizer)
    frames = [Frame(i, make_image(i * 20), []) for i in range(5)]

    clip = fb.decode(frames)

    assert clip[4:8] == b"ftyp"  # mp4 signature
    count, w, h = decode_mp4(clip)
    assert count == 5
    assert (w, h) == (64, 48)


def test_decode_trims_odd_dimensions(recognizer):
    fb = FrameBuffer(fps=10, queue_len_s=1, recognizer=recognizer)
    frames = [Frame(i, make_image(h=49, w=65), []) for i in range(3)]

    _, w, h = decode_mp4(fb.decode(frames))
    assert (w, h) == (64, 48)


def test_paint_objs_draws_box_without_touching_original(recognizer):
    fb = FrameBuffer(fps=10, queue_len_s=1, recognizer=recognizer)
    original = make_image(0)
    frame = Frame(0, original, [Obj(10, 10, 20, 20, 0)])

    painted = fb.paint_objs([frame])[0]

    assert tuple(painted.image[10, 10]) == (255, 0, 0)  # blue in BGR
    assert original.sum() == 0


# --- get_missing / get_clip ------------------------------------------------

def fill(fb, n):
    for i in range(n):
        fb.set_frame(make_image(i), fps=10)


def test_get_missing_fills_gaps(recognizer):
    fb = FrameBuffer(fps=10, queue_len_s=2, recognizer=recognizer)
    fill(fb, 10)
    detections = [Frame(i, make_image(), []) for i in (2, 3, 6, 8)]

    result = fb.get_missing(detections)

    assert recognizer.seen_ids == [4, 5, 7]
    assert [f.id for f in result] == [2, 3, 4, 5, 6, 7, 8]


def test_get_missing_fetches_correct_frames(recognizer):
    fb = FrameBuffer(fps=10, queue_len_s=2, recognizer=recognizer)
    fill(fb, 10)  # frame i has pixel value i
    detections = [Frame(3, make_image(), []), Frame(5, make_image(), [])]

    result = fb.get_missing(detections)

    filled = next(f for f in result if f.id == 4)
    assert filled.image[0, 0, 0] == pytest.approx(4, abs=2)  # JPEG is lossy


def test_get_missing_skips_frames_dropped_from_buffer(recognizer):
    # Regression: an event longer than the buffer raised IndexError.
    fb = FrameBuffer(fps=5, queue_len_s=2, recognizer=recognizer)  # maxlen 10
    fill(fb, 30)  # ids 0..29, only 20..29 still buffered
    detections = [Frame(i, make_image(), []) for i in (5, 25)]

    result = fb.get_missing(detections)

    assert recognizer.seen_ids == [20, 21, 22, 23, 24]
    assert [f.id for f in result] == [5, 20, 21, 22, 23, 24, 25]


def test_get_clip_without_gaps_skips_recognizer(recognizer):
    fb = FrameBuffer(fps=10, queue_len_s=2, recognizer=recognizer)
    fill(fb, 5)
    detections = [Frame(i, make_image(), []) for i in range(5)]

    clip, frames = fb.get_clip(detections)

    assert recognizer.seen_ids == []
    assert len(frames) == 5
    assert decode_mp4(clip)[0] == 5


def test_get_clip_with_gaps_includes_filled_frames(recognizer):
    fb = FrameBuffer(fps=10, queue_len_s=2, recognizer=recognizer)
    fill(fb, 10)
    detections = [Frame(i, make_image(), []) for i in (1, 4)]

    clip, frames = fb.get_clip(detections)

    assert [f.id for f in frames] == [1, 2, 3, 4]
    assert decode_mp4(clip)[0] == 4


# --- jpegs: ring lookup used for frames captured between analysed hits -------

def test_jpegs_returns_frames_still_in_the_ring(recognizer):
    fb = FrameBuffer(fps=5, queue_len_s=2, recognizer=recognizer)  # maxlen 10
    fill(fb, 30)  # ids 0..29, only 20..29 still buffered

    frames = fb.jpegs(18, 23)

    assert [i for i, _ in frames] == [20, 21, 22, 23]  # evicted ids are skipped, never invented
    image = cv2.imdecode(frames[0][1], cv2.IMREAD_COLOR)
    assert image[0, 0, 0] == pytest.approx(20, abs=2)
    assert fb.jpegs(29, 40) == [(29, fb.buffer[0])]
    assert fb.jpegs(5, 4) == []
