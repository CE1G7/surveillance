"""1B: bounded evidence and software encoding.

* encoder unit tests: playable MP4, even trim, fractional fps, drawing without
  mutation (migrated from the former FrameBuffer.decode/paint_objs), VFR timeline,
  faststart, validation, bounded admission;
* P1-01 long episode with a stalled encoder and the network down: ring, pinned
  references, persistence queue, encode queue and disk stay bounded, no BGR kept;
* P1-02 thirty overlapping sessions for 90 s: shared references counted once,
  hard-linked files, independent closure at MAX_CLIP_SECONDS, no new alert;
* P1-03 variable fps, 29.97, UTC jumps, inference gaps, dimension change and a
  preroll about to expire: decoded with PyAV, checking format, PTS, duration and
  which frame carries which box;
* P1-11 backend failure with explicit libx264 fallback, corrupt frames, and an
  encoder that fails without holding back the alerts (P0-04).

Everything runs on fake clocks, on the calling thread unless stated, without sleeps.
"""
import os
import threading
import uuid
from fractions import Fraction

import av
import cv2
import numpy as np
import pytest
import requests

from conftest import KEY, FakeApi, FakeClock, make_image, make_mp4
from data import Frame, Obj
from encoder import (BACKENDS, SOFTWARE, BackendError, ClipFrame, EncodeError, Encoder, PyAVBackend,
                     default_backends, encode_clip, mp4_boxes, paint, register_backend, timeline,
                     validate_mp4)
from eventbuffer import CLIP_PART, EventBuffer
from eventemitter import EdgeApi, EventEmitter
from EventManager import EventManager
from framebuffer import FrameBuffer

NTSC = Fraction(1001, 30000)  # 29.97 fps frame interval
TICK = 1 / 90000


class Hb:
    config_version = 1


def jpeg(image, quality=95):
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def coded(frame_id, h=120, w=160, bg=100):
    """Grey frame with a patch whose level encodes the frame id."""
    image = np.full((h, w, 3), bg, np.uint8)
    image[h - 14:h - 2, 8:24] = patch_level(frame_id)  # below every box used here
    return image


def patch_level(frame_id):
    return 30 + (frame_id * 37) % 190


def read_patch(image):
    h = image.shape[0]
    return float(image[h - 12:h - 4, 10:22].mean())


def decode(path):
    """(frames as BGR, their PTS in seconds, stream facts) of an MP4 file."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        facts = dict(codec=stream.codec_context.name, pix_fmt=stream.codec_context.pix_fmt,
                     width=stream.codec_context.width, height=stream.codec_context.height,
                     frames=stream.frames, duration=float(stream.duration * stream.time_base))
        images, pts = [], []
        for frame in container.decode(video=0):
            images.append(frame.to_ndarray(format="bgr24"))
            pts.append(float(frame.pts * frame.time_base))
    return images, pts, facts


def has_box(image, box):
    """The top edge of ``box`` is drawn in blue (BGR) after lossy encoding."""
    x1, y1, x2, _ = (int(v) for v in box)
    band = image[y1:y1 + 2, x1 + 6:x2 - 6].astype(int)
    return band[..., 0].mean() - band[..., 2].mean() > 40


def assert_playable(path, facts):
    kinds = [k for k, _, _ in mp4_boxes(path)]
    assert kinds[0] == "ftyp" and kinds.index("moov") < kinds.index("mdat")  # faststart
    assert facts["codec"] == "h264" and facts["pix_fmt"] == "yuv420p"
    assert facts["width"] % 2 == 0 and facts["height"] % 2 == 0


def files(tmp_path, images, times=None, boxes=None):
    out = []
    for i, image in enumerate(images):
        path = tmp_path / f"f{i:04d}.jpg"
        path.write_bytes(jpeg(image))
        out.append(ClipFrame(path, None if times is None else times[i], None if boxes is None else boxes[i]))
    return out


# --- encoder basics (migrated from FrameBuffer.decode / paint_objs) ---------------------

def test_encode_produces_playable_mp4(tmp_path):
    out = tmp_path / "clip.mp4"
    result = encode_clip(files(tmp_path, [make_image(i * 20) for i in range(5)]), out, fps=10)
    images, pts, facts = decode(out)
    assert out.read_bytes()[4:8] == b"ftyp"
    assert len(images) == result.frames == facts["frames"] == 5
    assert (facts["width"], facts["height"]) == (64, 48)
    assert_playable(out, facts)
    assert result.backend == SOFTWARE and result.fallback_from == ()
    assert result.size == out.stat().st_size and len(result.sha256) == 64


def test_encode_trims_odd_dimensions(tmp_path):
    out = tmp_path / "clip.mp4"
    encode_clip(files(tmp_path, [make_image(h=49, w=65)] * 3), out, fps=10)
    _, _, facts = decode(out)
    assert (facts["width"], facts["height"]) == (64, 48)


def test_clip_encodes_at_fractional_fps_without_capture_times(tmp_path):
    out = tmp_path / "clip.mp4"
    encode_clip(files(tmp_path, [make_image(i) for i in range(3)]), out, fps=29.97)
    _, pts, facts = decode(out)
    assert len(pts) == 3
    assert pts[1] == pytest.approx(1 / 29.97, abs=2 * TICK)
    assert facts["duration"] == pytest.approx(3 / 29.97, abs=2 * TICK)


def test_paint_draws_box_without_touching_original():
    original = make_image(0)
    painted = paint(original, [(10, 10, 20, 20)])
    assert tuple(painted[10, 10]) == (255, 0, 0)  # blue in BGR
    assert original.sum() == 0


def test_quality_step_halves_the_resolution(tmp_path):
    out = tmp_path / "clip.mp4"
    encode_clip(files(tmp_path, [make_image(h=120, w=160)] * 2), out, fps=10, quality=1)
    assert decode(out)[2]["width"] == 80


# --- P1-03: timeline ------------------------------------------------------------------------------

def test_timeline_is_strictly_increasing_and_capped():
    frames = [ClipFrame(b"", t) for t in (10.0, 10.1, 10.1, 10.05, 10.3)]
    pts, last, adjusted = timeline(frames, fps=10, limit_t=10.32)
    assert pts == [0, 9000, 9001, 9002, 27000] and adjusted == 2
    assert last == pytest.approx(0.02 * 90000, abs=1)  # never past the window limit


def test_variable_fps_and_ntsc_pts_and_duration_follow_capture(tmp_path):
    # 29.97 fps, then a 0.4 s hole (lost frames), then 12 fps, then 29.97 again.
    times, t = [], 50.0
    for n, step in [(30, NTSC), (1, Fraction(2, 5)), (12, Fraction(1, 12)), (30, NTSC)]:
        for _ in range(n):
            times.append(t)
            t += float(step)
    out = tmp_path / "clip.mp4"
    result = encode_clip(files(tmp_path, [coded(i) for i in range(len(times))], times), out, fps=29.97)
    images, pts, facts = decode(out)
    assert_playable(out, facts)
    assert len(pts) == len(times) == facts["frames"]
    assert all(b > a for a, b in zip(pts, pts[1:]))  # monotonic, decoded in order
    for p, t in zip(pts, times):
        assert p == pytest.approx(t - times[0], abs=TICK)
    expected = times[-1] - times[0] + float(NTSC)  # last frame lasts the typical interval
    assert facts["duration"] == pytest.approx(expected, abs=2 * TICK)
    assert result.duration == pytest.approx(expected, abs=2 * TICK)
    for i, image in enumerate(images):  # each decoded frame is the captured one
        assert read_patch(image) == pytest.approx(patch_level(i), abs=8)


def test_ten_seconds_at_29_97_have_an_exact_duration(tmp_path):
    times = [100 + float(i * NTSC) for i in range(300)]
    out = tmp_path / "clip.mp4"
    encode_clip(files(tmp_path, [make_image(i % 200, 24, 32) for i in range(300)], times), out, fps=29.97)
    _, pts, facts = decode(out)
    assert facts["duration"] == pytest.approx(300 * 1001 / 30000, abs=0.001)
    assert len(pts) == 300


def test_boxes_are_drawn_only_on_their_own_frames(tmp_path):
    box = (20, 20, 120, 90)
    boxes = [None, (box,), (), (box,), None]  # None: not analysed, (): analysed, empty
    out = tmp_path / "clip.mp4"
    encode_clip(files(tmp_path, [coded(i) for i in range(5)], [i / 10 for i in range(5)], boxes), out)
    images, _, _ = decode(out)
    assert [has_box(image, box) for image in images] == [False, True, False, True, False]


def test_dimension_change_inside_a_clip_is_resized_not_broken(tmp_path):
    images = [coded(0, 120, 160), coded(1, 120, 160), coded(2, 150, 200), coded(3, 120, 160)]
    out = tmp_path / "clip.mp4"
    result = encode_clip(files(tmp_path, images, [0, 0.1, 0.2, 0.3]), out)
    decoded, _, facts = decode(out)
    assert (facts["width"], facts["height"]) == (160, 120) and len(decoded) == 4
    assert result.resized == 1


def test_validation_rejects_non_progressive_and_empty_files(tmp_path):
    late_moov = tmp_path / "late.mp4"
    late_moov.write_bytes(make_mp4())  # muxed without faststart: moov after mdat
    with pytest.raises(EncodeError, match="moov after mdat"):
        validate_mp4(late_moov)
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(EncodeError):
        validate_mp4(empty)


# --- P1-11: backends and bad input ---------------------------------------------------------------

class FailingBackend:
    """A hardware path that is missing (fails to open) or breaks after some frames."""

    def __init__(self, after=None):
        self.name = "fake-hw"
        self.after = after

    def open(self, path, width, height, rate):
        if self.after is None:
            raise BackendError("device not present")
        writer = PyAVBackend().open(path, width, height, rate)
        backend = self

        class Breaking:
            count = 0

            def write(self, *a):
                Breaking.count += 1
                if Breaking.count > backend.after:
                    raise BackendError("hardware encoder stalled")
                writer.write(*a)

            def close(self):
                writer.close()

            def abort(self):
                writer.abort()

        return Breaking()


@pytest.mark.parametrize("after", [None, 2])
def test_backend_failure_falls_back_to_libx264_explicitly(tmp_path, caplog, after):
    stats = {}
    out = tmp_path / "clip.mp4"
    frames = files(tmp_path, [coded(i) for i in range(6)], [i / 10 for i in range(6)])
    result = encode_clip(frames, out, backends=[FailingBackend(after), PyAVBackend()], stats=stats)
    assert result.backend == SOFTWARE and result.fallback_from == ("fake-hw",)
    assert stats["fallbacks"] == 1 and "falling back" in caplog.text
    images, pts, facts = decode(out)
    assert len(images) == 6 and facts["duration"] == pytest.approx(0.6, abs=2 * TICK)


def test_every_backend_failing_is_an_error_and_leaves_no_file(tmp_path):
    out = tmp_path / "clip.mp4"
    with pytest.raises(EncodeError, match="every encoder backend failed"):
        encode_clip(files(tmp_path, [coded(0)]), out, backends=[FailingBackend()])
    assert not out.exists()


def test_backend_registry_and_env_order(monkeypatch):
    register_backend("fake-hw", lambda: FailingBackend())
    try:
        monkeypatch.setenv("ENCODER_BACKENDS", "fake-hw,not-installed")
        assert [b.name for b in default_backends()] == ["fake-hw", SOFTWARE]  # libx264 always last
    finally:
        BACKENDS.pop("fake-hw")


def test_corrupt_frame_is_skipped_and_counted(tmp_path):
    frames = files(tmp_path, [coded(i) for i in range(5)], [i / 10 for i in range(5)])
    frames[2].source.write_bytes(b"\xff\xd8 not a jpeg")
    out = tmp_path / "clip.mp4"
    result = encode_clip(frames, out)
    images, pts, facts = decode(out)
    assert result.corrupt == 1 and result.frames == len(images) == 4
    assert pts == pytest.approx([0, 0.1, 0.3, 0.4], abs=TICK)  # the previous frame covers the hole
    assert facts["duration"] == pytest.approx(0.5, abs=2 * TICK)
    assert [read_patch(i) for i in images] == pytest.approx([patch_level(i) for i in (0, 1, 3, 4)], abs=8)


def test_no_decodable_frame_is_an_encode_error_not_a_fallback(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"garbage")
    stats = {}
    with pytest.raises(EncodeError, match="no decodable frames"):
        encode_clip([ClipFrame(bad, 0.0)], tmp_path / "clip.mp4", stats=stats)
    assert "fallbacks" not in stats


# --- bounded consumer ----------------------------------------------------------------------------

def test_admission_is_bounded_by_jobs_and_bytes():
    enc = Encoder(max_jobs=2, max_bytes=100)
    assert enc.submit(lambda: None, 60)
    assert not enc.submit(lambda: None, 60)        # bytes
    assert enc.submit(lambda: None, 30)
    assert not enc.submit(lambda: None, 1)         # jobs
    m = enc.metrics()
    assert (m["queued_jobs"], m["bytes"], m["refused"]) == (2, 90, 2)
    assert enc.run_one() and enc.run_one() and not enc.run_one()
    assert enc.metrics()["bytes"] == 0
    assert enc.submit(lambda: None, 10_000)        # alone, an oversized job still runs
    assert not enc.submit(lambda: None, 1)


def test_consumer_survives_failing_jobs_and_stop_hands_back_queued_ones():
    enc = Encoder(max_jobs=3, max_bytes=10)
    done, returned = [], []
    gate = threading.Event()

    def boom():
        raise EncodeError("corrupt input")

    def slow():
        gate.wait(5)
        done.append("slow")

    enc.submit(boom, 1)
    enc.submit(lambda: done.append("ok"), 1)
    enc.start()
    try:
        deadline = threading.Event()
        for _ in range(500):
            if done == ["ok"]:
                break
            deadline.wait(0.01)
        assert done == ["ok"] and enc.metrics()["failed"] == 1  # still consuming after a failure
        enc.submit(slow, 1)
        for _ in range(500):
            if enc.metrics()["running_jobs"]:
                break
            deadline.wait(0.01)
        enc.submit(lambda: done.append("never"), 1, on_drop=lambda: returned.append(1))
        assert enc.stop(timeout=0.05) is False  # the running job is still busy
    finally:
        gate.set()
        enc._thread.join(5)
    assert returned == [1] and "never" not in done and done[-1] == "slow"
    assert not enc.submit(lambda: None, 1)  # closed


# --- helpers for the pipeline scenarios ---------------------------------------------------------

class Rig:
    """Camera ring, manager and disk on fake clocks, driven step by step."""

    def __init__(self, tmp_path, fps=10, *, ring_s=30, encode_queue=None, buffer_bytes=None,
                 max_events=None, manager_kw=None, **fb_kw):
        self.mono = FakeClock(1000.0)
        self.wall = FakeClock(1_700_000_000.0)
        self.fb = FrameBuffer(fps, ring_s, camera_id=1, monotonic=self.mono, clock=self.wall, **fb_kw)
        self.buffer = EventBuffer(tmp_path / "buffer", clock=self.wall, max_bytes=buffer_bytes,
                                  max_events=max_events)
        self.manager = EventManager(self.buffer, Hb(), clock=self.wall, monotonic=self.mono,
                                    encode_queue=encode_queue, **(manager_kw or {}))

    def capture(self, image, step):
        meta = self.fb.set_frame(image)
        self.mono.advance(step)
        self.wall.advance(step)
        return meta

    def pump(self):
        self.manager.record_once()
        self.manager.process_queue()


def box_at(k):
    """A distinct place for each of up to 30 people in a 160x120 frame."""
    x, y = 2 + (k % 10) * 15, 2 + (k // 10) * 36
    return Obj(x, y, x + 12, y + 30, 0, 0.9)


# --- P1-03: the whole path with a hostile timeline -----------------------------------------------

def test_p1_03_hostile_timeline_decodes_with_exact_pts_duration_and_boxes(tmp_path):
    rig = Rig(tmp_path, fps=29.97, ring_s=3.2)
    fb, manager = rig.fb, rig.manager
    box = Obj(20, 20, 120, 90, 0, 0.9)
    metas, analysed, hits = {}, {}, set()
    session = None
    step = float(NTSC)
    for i in range(130):
        if i == 20:
            rig.wall.advance(-3600)       # NTP steps the wall clock back an hour
        if i == 60:
            rig.wall.advance(+7200)       # ...and forward again
        size = (120, 160) if i < 115 else (150, 200)  # new dimensions: the window must close
        meta = metas[i] = fb.set_frame(coded(i, *size))
        if i % 3 == 0:                    # inference keeps up with one frame in three
            frame = fb.get_frame(timeout=0)
            objs = [box] if i in (93, 96, 105) else []
            if objs:
                hit = Frame(frame.id, None, objs, frame.ts, meta=frame.meta)
                if session is None:
                    session = manager.confirm(1, fb, [hit])
                else:
                    manager.extend(session, hit)
                hits.add(i)
            fb.annotate(frame.meta, objs)
            analysed[i] = objs
        if i < 100:  # the recorder is late: the preroll leaves the ring before it is read
            rig.mono.advance(step)
            rig.wall.advance(step)
            continue
        rig.pump()
        rig.mono.advance(step + (0.02 if i % 7 == 0 else 0))  # jitter: variable fps
        rig.wall.advance(step)
    rig.pump()
    assert fb.metrics()["evicted"] > 0 and fb.metrics()["pinned_refs"] == 0

    state = rig.buffer.state(session.uid)
    window = state["window"]
    first = min(i for i in metas if metas[i].captured_mono >= metas[93].captured_mono - 3)
    assert window["reason"] == "epoch"  # the dimension change at frame 115
    assert window["preroll_complete"] and window["preroll_s"] == pytest.approx(3.0, abs=step)
    assert window["frames"] == 115 - first and window["missing"] == 0
    assert window["unanalysed"] == sum(1 for i in range(first, 115) if i not in analysed)

    assert rig.manager.encode_once()
    job_path = rig.buffer.dir / str(session.uid) / "clip.mp4"
    images, pts, facts = decode(job_path)
    assert_playable(job_path, facts)
    assert (facts["width"], facts["height"]) == (160, 120) and len(images) == 115 - first
    t0 = metas[first].captured_mono
    for k, p in enumerate(pts):
        assert p == pytest.approx(metas[first + k].captured_mono - t0, abs=TICK)
    assert all(b > a for a, b in zip(pts, pts[1:]))
    gap = metas[114].captured_mono - metas[113].captured_mono
    assert facts["duration"] == pytest.approx(metas[114].captured_mono - t0 + gap, abs=0.04)
    for k, image in enumerate(images):
        i = first + k
        assert read_patch(image) == pytest.approx(patch_level(i), abs=8)
        assert has_box(image, (20, 20, 120, 90)) == (i in hits), i


# --- P1-01: a long episode with a stalled encoder and no network ---------------------------------

def test_p1_01_long_episodes_stalled_encoder_and_network_down_stay_bounded(tmp_path, http, monkeypatch):
    from tracking import Detections
    from worker import Worker, default_runtime

    http({("POST", ""): [requests.ConnectionError("network down")]})
    queue = Encoder(max_jobs=2, max_bytes=1_000_000)  # never started: the encoder is stalled
    rig = Rig(tmp_path, fps=10, ring_s=30, max_frames=200, max_bytes=150_000, encode_queue=queue,
              buffer_bytes=3_000_000, max_events=40, manager_kw=dict(max_queued_frames=64,
                                                                    max_queued_bytes=40_000))
    present = {"on": False}

    class Detector:
        def recognize(self, image):
            # A person when present, else a car (not a person): the real tracker runs.
            return Detections([[10, 10, 40, 70]], [0.9], [0 if present["on"] else 2])

    worker = Worker(rig.manager, 1, recognizer=Detector(), framebuffer=rig.fb,
                    runtime=default_runtime(1, min_frames=3), monotonic=rig.mono)
    emitter = EventEmitter(EdgeApi("http://proxy", KEY), rig.buffer, clock=rig.wall, rand=lambda: 1.0)
    peaks = dict(resident=0, outside=0, ring=0, frames=0, queue_bytes=0, disk=0, jobs=0, enc_bytes=0)
    on_disk_peak = 0
    image = make_image(80)

    for i in range(3000):  # 300 s at 10 fps
        second = i / 10
        present["on"] = 10 <= second < 130 or 140 <= second < 200 or 205 <= second < 290
        rig.capture(image, 0.1)
        if i % 4:  # inference slower than capture: one frame in four is never analysed
            worker.process(rig.fb.get_frame(timeout=0))
        worker.tick()  # stable exits expire on the monotonic timer
        if i % 5 == 0:
            rig.manager.record_once()
            m = rig.manager.metrics()
            peaks["queue_bytes"] = max(peaks["queue_bytes"], m["queued_bytes"])
            rig.manager.process_queue()
            rig.manager.dispatch_encode()
            emitter.run_once("alerts")
            rig.wall.now = max(rig.wall.now, rig.buffer.next_due("post") or 0)
        fm, em = rig.fb.metrics(), queue.metrics()
        peaks["resident"] = max(peaks["resident"], fm["resident_bytes"])
        peaks["outside"] = max(peaks["outside"], fm["pinned_outside_ring_bytes"])
        peaks["ring"] = max(peaks["ring"], fm["ring_bytes"])
        peaks["frames"] = max(peaks["frames"], fm["frames_in_ring"])
        peaks["jobs"] = max(peaks["jobs"], em["queued_jobs"] + em["running_jobs"])
        peaks["enc_bytes"] = max(peaks["enc_bytes"], em["bytes"])
        peaks["disk"] = max(peaks["disk"], rig.buffer.used_bytes())
        if i % 100 == 0:
            on_disk_peak = max(on_disk_peak, sum(f.stat().st_size for f in rig.buffer.dir.rglob("*")
                                                 if f.is_file()))
        # Zero BGR arrays in the episode history (BUG-08); candidacies stay within N-of-M.
        votes = [v for c in worker.machine.candidates.values() for v in c.votes]
        assert all(hit is None or hit.image is None for _, hit in votes) and len(votes) <= 5
    worker.stop()
    rig.mono.advance(10)
    rig.pump()

    # Ring: every limit holds at once.
    assert peaks["ring"] <= 150_000 and peaks["frames"] <= 200
    # Pinned references outside the ring: bounded by the persistence queue and the
    # result wait, not by the episode length.
    assert peaks["outside"] <= 40_000 + 2 * 10 * rig.fb.buffer[-1].nbytes
    assert peaks["resident"] <= 150_000 + peaks["outside"]
    assert peaks["queue_bytes"] <= 40_000
    # Encoder queue: bounded by jobs (and bytes); the third sealed recording waits on disk.
    assert peaks["jobs"] <= 2 and peaks["enc_bytes"] <= 1_000_000
    assert sorted(rig.buffer.state(u)["recording"] for u in rig.buffer.ids()) == ["closed", "encoding", "encoding"]
    # Disk: the charged budget, and the real usage below it.
    assert peaks["disk"] <= 3_000_000 and on_disk_peak <= 3_000_000

    # One UUID per episode: three episodes, the 120 s one sealed once at 15 s.
    states = [rig.buffer.state(u) for u in rig.buffer.ids()]
    assert len(states) == 3
    assert all(s["alert"] == "pending" for s in states)  # the network never came back
    windows = sorted((s["window"]["first_t"], s["window"]) for s in states)
    durations = [w["last_t"] - w["first_t"] for _, w in windows]
    assert all(d < 15 for d in durations)
    assert windows[0][1]["reason"] == "max_duration" and windows[0][1]["preroll_complete"]
    assert all(w["reason"] == "max_duration" for _, w in windows)
    assert windows[0][1]["unanalysed"] > 0
    assert rig.manager.stats["alerts"] == 3

    # The stalled encoder resumes: the backlog drains into valid clips.
    while queue.run_one() or rig.manager.dispatch_encode():
        pass
    for uid in rig.buffer.ids():
        state = rig.buffer.state(uid)
        assert state["recording"] == "ready", state["errors"]
        _, _, facts = decode(rig.buffer.dir / str(uid) / "clip.mp4")
        assert facts["duration"] <= 15.0


# --- P1-02: thirty overlapping sessions for ninety seconds ------------------------------------------

def test_p1_02_thirty_overlapping_sessions_share_frames_and_close_independently(tmp_path):
    fps, step = 4, 0.25  # exact binary steps: window boundaries fall on frames
    rig = Rig(tmp_path, fps=fps, ring_s=30, buffer_bytes=200_000_000, max_events=100)
    fb, manager = rig.fb, rig.manager
    sessions = {}
    peak_pinned_refs = peak_queue = 0
    total_frames = 416  # 104 s

    def enters(k):
        return 24 + 2 * k  # person k appears at 6 s + 0.5 s * k and stays 90 s

    for i in range(total_frames):
        meta = rig.capture(coded(i), step)
        frame = fb.get_frame(timeout=0)
        boxes = []
        for k in range(30):
            if enters(k) <= i < enters(k) + 90 * fps:
                hit = Frame(frame.id, None, [box_at(k)], frame.ts, meta=meta)
                if k not in sessions:
                    sessions[k] = manager.confirm(1, fb, [hit])
                else:
                    manager.extend(sessions[k], hit)
                boxes.append(box_at(k))
            elif k in sessions and not sessions[k].closed:
                manager.finish(sessions[k])
        fb.annotate(meta, boxes)
        manager.record_once()
        peak_queue = max(peak_queue, manager.metrics()["queued_bytes"])
        peak_pinned_refs = max(peak_pinned_refs, fb.metrics()["pinned_refs"])
        manager.process_queue()
    rig.mono.advance(5)
    rig.pump()

    assert len(sessions) == 30 and manager.stats["alerts"] == 30 and len(rig.buffer) == 30  # no new alert
    assert manager.seals == {"max_duration": 30}
    # Shared references: never more pinned than distinct recent frames, instead of
    # 30 copies of each window (30 x 60 frames).
    assert peak_pinned_refs <= 18 * fps and fb.metrics()["pinned_refs"] == 0
    assert peak_queue <= 18 * fps * max(r.nbytes for r in fb.buffer)
    frame_files, inodes = 0, {}
    for k, session in sessions.items():
        window = rig.buffer.state(session.uid)["window"]
        assert window["first_t"] == pytest.approx(1000 + (enters(k) - 3 * fps) * step)  # 3 s preroll
        assert window["frames"] == 15 * fps  # preroll included
        assert window["last_t"] - window["first_t"] == pytest.approx(15 - step)
        for path in (rig.buffer.dir / str(session.uid)).glob("frame-*.jpg"):
            frame_files += 1
            inodes[path.stat().st_ino] = path.stat().st_size
    assert frame_files == 30 * 15 * fps
    assert len(inodes) < total_frames and rig.buffer.stats["linked_frames"] == frame_files - len(inodes)

    for k in (0, 29):  # two of them, encoded and decoded
        session = sessions[k]
        rig.manager._encode_job(rig.buffer.reserve("encode", session.uid))
        path = rig.buffer.dir / str(session.uid) / "clip.mp4"
        images, pts, facts = decode(path)
        assert_playable(path, facts)
        assert len(images) == 15 * fps and facts["duration"] == pytest.approx(15.0, abs=1e-3)
        first = enters(k) - 3 * fps
        for n in (0, 3 * fps - 1, 3 * fps, 15 * fps - 1):
            assert has_box_small(images[n], box_at(k)) == (first + n >= enters(k)), (k, n)
            assert read_patch(images[n]) == pytest.approx(patch_level(first + n), abs=8)


def has_box_small(image, obj):
    band = image[int(obj.y1):int(obj.y1) + 2, int(obj.x1) + 1:int(obj.x2) - 1].astype(int)
    return band[..., 0].mean() - band[..., 2].mean() > 40


# --- P1-11 / P0-04: a failing encoder never holds back the alerts -------------------------------------

def test_failing_encoder_and_corrupt_evidence_do_not_block_alerts(tmp_path, http):
    server = FakeApi()
    http(server.replies())
    rig = Rig(tmp_path, fps=10)
    calls = []

    def broken(frames, out, **kw):
        calls.append(len(frames))
        raise BackendError("hardware encoder lost")

    rig.manager.encoder = broken
    uids = []
    for n in range(3):
        meta = rig.capture(coded(n), 0.1)
        frame = rig.fb.get_frame(timeout=0)
        session = rig.manager.confirm(1, rig.fb, [Frame(frame.id, None, [box_at(0)], frame.ts, meta=meta)])
        rig.fb.annotate(meta, [box_at(0)])
        rig.manager.finish(session)
        uids.append(session.uid)
    rig.mono.advance(10)
    rig.pump()
    emitter = EventEmitter(EdgeApi("http://proxy", KEY), rig.buffer, clock=rig.wall, rand=lambda: 1.0)
    assert rig.manager.encode_once()  # fails...
    assert emitter.run_once("alerts") and emitter.run_once("alerts") and emitter.run_once("alerts")
    assert sorted(server.created) == sorted(str(u) for u in uids)  # ...alerts are delivered anyway
    assert rig.manager.stats["encode_failures"] == 1 and calls
    failed = [u for u in uids if "encode" in rig.buffer.state(u)["errors"]]
    assert len(failed) == 1 and rig.buffer.state(failed[0])["recording"] == "closed"  # retried later
    assert rig.buffer.state(failed[0])["due"]["encode"] > rig.wall()
    assert not (rig.buffer.dir / str(failed[0]) / CLIP_PART).exists()

    # A corrupt persisted frame: the real encoder skips it and the clip is still made.
    rig.manager.encoder = EventManager(rig.buffer, Hb()).encoder
    target = rig.buffer.dir / str(uids[1])
    frames = sorted(target.glob("frame-*.jpg"))
    assert len(frames) >= 2
    frames[0].unlink()
    frames[0].write_bytes(b"corrupted on disk")  # a new file: hard-linked twins stay intact
    rig.wall.advance(60)
    while rig.manager.encode_once():
        pass
    state = rig.buffer.state(uids[1])
    assert state["recording"] == "ready"
    _, _, facts = decode(target / "clip.mp4")
    assert facts["frames"] == len(frames) - 1


# --- disk side: index, hard links, release, streamed upload ---------------------------------------------

def test_truncated_index_line_and_leftover_part_after_crash(tmp_path, clock):
    buffer = EventBuffer(tmp_path, clock=clock)
    uid = uuid.uuid4()
    buffer.begin(uid, {"camera_id": 1})
    buffer.append(uid, 0, jpeg(make_image(1)), {"t": 1.0, "boxes": None})
    buffer.append(uid, 1, jpeg(make_image(2)), {"t": 1.1, "boxes": [[1, 2, 3, 4]]})
    with (tmp_path / str(uid) / "frames.jsonl").open("ab") as f:
        f.write(b'{"id": 2, "t": 1.')  # cut by the crash
    (tmp_path / str(uid) / CLIP_PART).write_bytes(b"half an mp4")
    restarted = EventBuffer(tmp_path, clock=clock)
    assert not (tmp_path / str(uid) / CLIP_PART).exists()
    job = restarted.reserve("encode", uid)
    assert sorted(job.index()) == [0, 1] and job.index()[1]["boxes"] == [[1, 2, 3, 4]]
    assert restarted.state(uid)["interrupted"]
    assert restarted.release(job) and restarted.state(uid)["recording"] == "closed"
    assert restarted.state(uid)["attempts"]["encode"] == 0


def test_put_streams_the_clip_from_disk(tmp_path, clock, mp4, monkeypatch):
    buffer = EventBuffer(tmp_path, clock=clock)
    uid = uuid.uuid4()
    buffer.begin(uid, {"camera_id": 1})
    buffer.append(uid, 0, jpeg(make_image()))
    buffer.close(uid)
    buffer.publish(buffer.reserve("encode", uid), mp4)
    from conftest import event_ack
    buffer.complete(buffer.reserve("post", uid), event_ack(uid))
    api = EdgeApi("http://proxy", KEY)
    seen = {}

    def send(method, path, *, timeout, **kw):
        seen["streamed"] = hasattr(kw["data"], "read") and not isinstance(kw["data"], bytes)
        seen["body"] = kw["data"].read()
        from conftest import FakeResponse
        return FakeResponse(200, {"id": str(uid), "size_bytes": len(seen["body"])})

    monkeypatch.setattr(api, "send", send)
    assert EventEmitter(api, buffer, clock=clock).run_once("clips")
    assert seen == {"streamed": True, "body": mp4} and buffer.state(uid) is None


def test_hard_links_are_used_and_never_shared_with_a_rewritten_file(tmp_path, clock):
    buffer = EventBuffer(tmp_path, clock=clock)
    a, b = uuid.uuid4(), uuid.uuid4()
    for uid in (a, b):
        buffer.begin(uid, {"camera_id": 1})
    data = jpeg(make_image(5))
    buffer.append(a, 7, data, {"t": 1.0})
    assert buffer.append(b, 7, data, {"t": 1.0}, link=buffer.frame_path(a, 7))
    assert os.path.samefile(buffer.frame_path(a, 7), buffer.frame_path(b, 7))
    assert buffer.stats["linked_frames"] == 1
    # A link source that disappeared: the frame is written instead.
    c = uuid.uuid4()
    buffer.begin(c, {"camera_id": 1})
    assert buffer.append(c, 7, data, {"t": 1.0}, link=tmp_path / "gone.jpg")
    assert buffer.frame_path(c, 7).read_bytes() == data and buffer.stats["linked_frames"] == 1


# --- recording window closure rules ----------------------------------------------------------------

def test_post_empty_seals_while_the_stream_goes_on_and_the_episode_keeps_its_alert(tmp_path):
    rig = Rig(tmp_path, fps=4)
    fb, manager = rig.fb, rig.manager
    session = None
    for i in range(60):  # 15 s at 4 fps; the person is seen from 2 s to 4 s only
        meta = rig.capture(coded(i, 48, 64), 0.25)
        frame = fb.get_frame(timeout=0)
        objs = [box_at(0)] if 8 <= i < 16 else []
        if objs:
            hit = Frame(frame.id, None, objs, frame.ts, meta=meta)
            if session is None:
                session = manager.confirm(1, fb, [hit])
            else:
                manager.extend(session, hit)
        fb.annotate(meta, objs)
        rig.pump()
    window = rig.buffer.state(session.uid)["window"]
    assert manager.seals == {"post_empty": 1} and window["reason"] == "post_empty"
    assert window["first_t"] == pytest.approx(1000.0) and window["preroll_complete"] is False
    assert window["last_t"] == pytest.approx(1000 + 15 * 0.25 + 3)  # last hit + POST_EMPTY_SECONDS
    assert window["frames"] == 16 + 12 and window["unanalysed"] == 0
    # A later sighting of the same episode neither reopens the clip nor raises an alert.
    manager.extend(session, Frame(99, None, [box_at(0)], 0, meta=meta))
    assert manager.stats["alerts"] == 1 and manager.metrics()["open_windows"] == 0


def test_results_in_flight_are_awaited_for_a_bounded_time(tmp_path):
    rig = Rig(tmp_path, fps=10, manager_kw=dict(result_wait_s=1.0))
    fb, manager = rig.fb, rig.manager
    meta = rig.capture(coded(0, 48, 64), 0.1)
    frame = fb.get_frame(timeout=0)
    session = manager.confirm(1, fb, [Frame(frame.id, None, [box_at(0)], frame.ts, meta=meta)])
    fb.annotate(meta, [box_at(0)])
    late = rig.capture(coded(1, 48, 64), 0.1)
    fb.get_frame(timeout=0)                  # taken by inference, result never reported
    rig.pump()
    assert session.window.pending and session.window.frames == 1  # waiting for frame 1
    rig.mono.advance(1.0)
    rig.pump()
    assert not session.window.pending and session.window.frames == 2
    assert session.window.result_timeouts == 1 and session.window.unanalysed == 1
    assert fb.annotate(late, [box_at(0)])    # too late: the persisted frame keeps no box
    manager.stop(timeout=1)
    manager.process_queue()  # threads were never started: persist on this thread
    state = rig.buffer.state(session.uid)
    assert state["window"]["reason"] == "stop" and state["window"]["result_timeouts"] == 1
    index = rig.buffer.reserve("encode", session.uid).index()
    assert index[0]["boxes"] and index[1]["boxes"] is None


def test_stop_seals_open_windows_and_releases_every_reference(tmp_path):
    rig = Rig(tmp_path, fps=10)
    fb, manager = rig.fb, rig.manager
    sessions = []
    for i in range(20):
        meta = rig.capture(coded(i, 48, 64), 0.1)
        frame = fb.get_frame(timeout=0)
        if i in (5, 10):
            sessions.append(manager.confirm(1, fb, [Frame(frame.id, None, [box_at(i)], frame.ts, meta=meta)]))
        fb.annotate(meta, [box_at(i)] if i >= 5 else [])
        if i >= 5:
            for s in sessions:
                manager.extend(s, Frame(frame.id, None, [box_at(i)], frame.ts, meta=meta))
    rig.capture(coded(20, 48, 64), 0.1)       # still in the slot: never analysed
    assert fb.metrics()["pinned_refs"] > 0
    assert manager.stop(timeout=2)
    manager.process_queue()  # threads were never started: persist on this thread
    assert manager.seals == {"stop": 2} and fb.metrics()["pinned_refs"] == 0
    assert manager.metrics()["queued_items"] == 0
    for s in sessions:
        window = rig.buffer.state(s.uid)["window"]
        assert window["reason"] == "stop" and rig.buffer.state(s.uid)["recording"] == "closed"
        assert window["last_t"] == pytest.approx(1002.0)  # the unanalysed last frame is kept
    assert manager.confirm(1, fb, [Frame(0, None, [box_at(0)], 0, meta=meta)]).rejected


def test_threaded_stop_persists_the_sealed_window_within_its_budget(tmp_path):
    import time
    fb = FrameBuffer(10, 30, camera_id=1)
    buffer = EventBuffer(tmp_path / "buffer")
    manager = EventManager(buffer, Hb(), tick_s=0.01)
    manager.start()
    try:
        for i in range(5):
            meta = fb.set_frame(coded(i, 48, 64))
            frame = fb.get_frame(timeout=1)
            if i == 2:
                session = manager.confirm(1, fb, [Frame(frame.id, None, [box_at(0)], frame.ts, meta=meta)])
            fb.annotate(meta, [box_at(0)] if i >= 2 else [])
    finally:
        started = time.monotonic()
        assert manager.stop(timeout=3)
        assert time.monotonic() - started < 3
    assert session.accepted.is_set() and fb.metrics()["pinned_refs"] == 0
    state = buffer.state(session.uid)
    assert state["recording"] == "closed" and state["window"]["reason"] == "stop"
    assert state["window"]["frames"] == 5 and len(list((buffer.dir / str(session.uid)).glob("frame-*"))) == 5
