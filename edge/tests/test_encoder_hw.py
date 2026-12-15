"""3A: Hardware GStreamer NVENC backend unit tests on CPU (no GPU or GStreamer required).

Covers P1-11:
* Route resolution (auto prefers direct with h264parse+qtmux, falls back to remux when h264parse missing).
* Missing plugins, minimum dimension guard, FlowReturn error, bus ERROR, EOS timeout, and corrupt HW MP4
  all raise BackendError, clean up temporary files/pipelines, and fall back explicitly to libx264.
* ENCODER_BACKENDS=auto resolves [nvv4l2h264enc, libx264] and preserves libx264 as last resort.
* Stream-copy Annex-B remux preserves exact 1/90000 PTS, durations, and +faststart without re-encoding.
"""
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from conftest import make_image
import encoder
from encoder import (
    HARDWARE,
    SOFTWARE,
    BackendError,
    ClipFrame,
    GStreamerNVENCBackend,
    PyAVBackend,
    _GstNVENCWriter,
    _remux_annexb_to_mp4,
    default_backends,
    encode_clip,
    validate_mp4,
)


def _jpeg_frames(tmp_path, count=4, w=160, h=120):
    out = []
    for i in range(count):
        im = make_image((i * 25) % 256, h=h, w=w)
        p = tmp_path / f"f{i:03d}.jpg"
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        p.write_bytes(buf.tobytes())
        out.append(ClipFrame(p, i * 0.1))
    return out


class FakeElement:
    def __init__(self, factory, name=None, *, fail_push=None, fail_eos=False, eos_ready=True, samples=None):
        self.factory = factory
        self.name = name or factory
        self.props = {}
        self.linked_to = []
        self._fail_push = fail_push
        self._fail_eos = fail_eos
        self._eos_ready = eos_ready
        self._samples = list(samples or [])
        self.push_count = 0

    def get_name(self):
        return self.name

    def find_property(self, prop):
        return prop

    def set_property(self, prop, value):
        self.props[prop] = value

    def get_property(self, prop):
        if prop == "eos":
            return self._eos_ready and not self._samples
        return self.props.get(prop)

    def link(self, other):
        self.linked_to.append(other)
        return True

    def emit(self, signal, *args):
        if signal == "push-buffer":
            self.push_count += 1
            if self._fail_push is not None and self.push_count >= self._fail_push:
                return FakeGst.FlowReturn.ERROR
            return FakeGst.FlowReturn.OK
        if signal == "end-of-stream":
            return FakeGst.FlowReturn.ERROR if self._fail_eos else FakeGst.FlowReturn.OK
        if signal == "try-pull-sample":
            if self._samples:
                data = self._samples.pop(0)
                return _FakeSample(data)
            return None
        raise AssertionError(f"unexpected signal {signal}")


class _FakeSample:
    def __init__(self, data: bytes):
        self._data = data

    def get_buffer(self):
        data = self._data

        class _Buf:
            def map(self, flags):
                return True, SimpleNamespace(data=data)

            def unmap(self, info):
                pass

        return _Buf()


class FakeBus:
    def __init__(self, *, error_msg=None, eos_msg=True):
        self.error_msg = error_msg
        self.eos_msg = eos_msg

    def pop_filtered(self, mask):
        if self.error_msg and (mask & FakeGst.MessageType.ERROR):
            msg = self.error_msg
            self.error_msg = None
            return SimpleNamespace(type=FakeGst.MessageType.ERROR, parse_error=lambda: (msg, "dbg"))
        if self.eos_msg and (mask & FakeGst.MessageType.EOS):
            self.eos_msg = False
            return SimpleNamespace(type=FakeGst.MessageType.EOS)
        return None

    def timed_pop_filtered(self, timeout_ns, mask):
        return self.pop_filtered(mask)


class FakePipeline:
    def __init__(self, bus, *, fail_start=False):
        self.elements = {}
        self.bus = bus
        self.states = []
        self.fail_start = fail_start

    def add(self, elem):
        self.elements[elem.name] = elem

    def get_bus(self):
        return self.bus

    def set_state(self, state):
        self.states.append(state)
        if state == FakeGst.State.PLAYING and self.fail_start:
            return FakeGst.StateChangeReturn.FAILURE
        return FakeGst.StateChangeReturn.SUCCESS


class FakeGst:
    class Format:
        TIME = 3

    class State:
        NULL = 1
        PLAYING = 4

    class StateChangeReturn:
        FAILURE = 0
        SUCCESS = 1

    class FlowReturn:
        OK = 0
        ERROR = -5

    class MapFlags:
        READ = 1

    class MessageType:
        ERROR = 1
        EOS = 2

    class Caps:
        @staticmethod
        def from_string(s):
            return s

    class Buffer:
        def __init__(self, size):
            self.data = bytearray(size)
            self.pts = 0
            self.duration = 0

        @classmethod
        def new_allocate(cls, _alloc, size, _params):
            return cls(size)

        def fill(self, offset, raw):
            self.data[offset:offset + len(raw)] = raw


def make_fake_gst(available_plugins, *, bus=None, fail_start=False, fail_push=None,
                  fail_eos=False, eos_ready=True, samples=None):
    created = []
    bus = bus or FakeBus()

    class EF:
        @staticmethod
        def find(name):
            return object() if name in available_plugins else None

        @staticmethod
        def make(factory, name=None):
            if factory not in available_plugins:
                return None
            return FakeElement(factory, name, fail_push=fail_push, fail_eos=fail_eos,
                               eos_ready=eos_ready, samples=samples)

    class Pipe:
        @staticmethod
        def new(_name):
            p = FakePipeline(bus, fail_start=fail_start)
            created.append(p)
            return p

    ns = SimpleNamespace(
        Format=FakeGst.Format,
        State=FakeGst.State,
        StateChangeReturn=FakeGst.StateChangeReturn,
        FlowReturn=FakeGst.FlowReturn,
        MapFlags=FakeGst.MapFlags,
        MessageType=FakeGst.MessageType,
        Caps=FakeGst.Caps,
        Buffer=FakeGst.Buffer,
        ElementFactory=EF,
        Pipeline=Pipe,
        _created=created,
    )
    return ns


def test_default_backends_auto_and_explicit(monkeypatch):
    monkeypatch.setenv("ENCODER_BACKENDS", "auto")
    assert [b.name for b in default_backends()] == [HARDWARE, SOFTWARE]
    monkeypatch.setenv("ENCODER_BACKENDS", HARDWARE)
    assert [b.name for b in default_backends()] == [HARDWARE, SOFTWARE]
    monkeypatch.delenv("ENCODER_BACKENDS", raising=False)
    assert [b.name for b in default_backends()] == [SOFTWARE]


def test_resolve_mode_direct_vs_remux_and_missing_plugins():
    full = make_fake_gst({"appsrc", "nvvidconv", "nvv4l2h264enc", "h264parse", "qtmux", "appsink"})
    no_parse = make_fake_gst({"appsrc", "nvvidconv", "nvv4l2h264enc", "qtmux", "appsink"})
    no_enc = make_fake_gst({"appsrc", "nvvidconv", "appsink"})

    assert GStreamerNVENCBackend(mode="auto").resolve_mode(full) == "direct"
    assert GStreamerNVENCBackend(mode="auto").resolve_mode(no_parse) == "remux"
    assert GStreamerNVENCBackend(mode="remux").resolve_mode(full) == "remux"
    with pytest.raises(BackendError, match="h264parse"):
        GStreamerNVENCBackend(mode="direct").resolve_mode(no_parse)
    with pytest.raises(BackendError, match="nvv4l2h264enc"):
        GStreamerNVENCBackend(mode="auto").resolve_mode(no_enc)


def test_hw_unavailable_or_small_frame_falls_back_to_libx264(tmp_path):
    frames = _jpeg_frames(tmp_path, count=3, w=32, h=32)  # below MIN_HW_DIM=48
    gst = make_fake_gst({"appsrc", "nvvidconv", "nvv4l2h264enc", "appsink"})
    hw = GStreamerNVENCBackend(gst_loader=lambda: gst)
    stats = {}
    out = tmp_path / "small.mp4"
    res = encode_clip(frames, out, fps=10, backends=[hw, PyAVBackend()], stats=stats)
    assert res.backend == SOFTWARE and res.fallback_from == (HARDWARE,)
    assert stats["fallbacks"] == 1 and stats["backends"] == {SOFTWARE: 1}
    assert res.encode_ms > 0


def test_hw_midstream_error_tears_down_pipeline_cleans_temp_and_falls_back(tmp_path):
    frames = _jpeg_frames(tmp_path, count=4, w=160, h=120)
    gst = make_fake_gst({"appsrc", "nvvidconv", "nvv4l2h264enc", "appsink", "capsfilter"}, fail_push=2)
    hw = GStreamerNVENCBackend(mode="remux", gst_loader=lambda: gst)
    stats = {}
    out = tmp_path / "midfail.mp4"
    res = encode_clip(frames, out, fps=10, backends=[hw, PyAVBackend()], stats=stats)
    assert res.backend == SOFTWARE and res.fallback_from == (HARDWARE,)
    assert stats["fallbacks"] == 1
    assert gst._created[0].states[-1] == FakeGst.State.NULL
    assert not out.with_suffix(".mp4.h264.tmp").exists()


def test_hw_direct_bus_error_sets_faststart_file_and_falls_back(tmp_path):
    frames = _jpeg_frames(tmp_path, count=3, w=160, h=120)
    bus = FakeBus(error_msg="NVENC bus failure", eos_msg=False)
    gst = make_fake_gst(
        {"appsrc", "nvvidconv", "nvv4l2h264enc", "h264parse", "qtmux", "filesink", "capsfilter"},
        bus=bus,
    )
    hw = GStreamerNVENCBackend(mode="direct", gst_loader=lambda: gst)
    out = tmp_path / "direct_fail.mp4"
    res = encode_clip(frames, out, fps=10, backends=[hw, PyAVBackend()])
    assert res.backend == SOFTWARE and res.fallback_from == (HARDWARE,)
    pipe = gst._created[0]
    assert pipe.elements["mux"].props["faststart"] is True
    assert pipe.elements["mux"].props["faststart-file"] == str(out.with_suffix(".mp4.qtmux.tmp"))
    assert pipe.states[-1] == FakeGst.State.NULL
    assert not out.with_suffix(".mp4.qtmux.tmp").exists()


def test_hw_eos_timeout_falls_back_cleanly(tmp_path):
    frames = _jpeg_frames(tmp_path, count=2, w=160, h=120)
    bus = FakeBus(error_msg=None, eos_msg=False)
    gst = make_fake_gst(
        {"appsrc", "nvvidconv", "nvv4l2h264enc", "appsink", "capsfilter"},
        bus=bus, eos_ready=False,
    )
    hw = GStreamerNVENCBackend(mode="remux", timeout_s=0.05, gst_loader=lambda: gst)
    out = tmp_path / "timeout.mp4"
    res = encode_clip(frames, out, fps=10, backends=[hw, PyAVBackend()])
    assert res.backend == SOFTWARE and res.fallback_from == (HARDWARE,)
    assert gst._created[0].states[-1] == FakeGst.State.NULL


def test_corrupt_mp4_from_non_final_backend_falls_back_to_libx264(tmp_path):
    frames = _jpeg_frames(tmp_path, count=3, w=160, h=120)

    class CorruptBackend:
        name = "broken-hw"

        def open(self, path, width, height, rate):
            class W:
                def write(self, bgr, pts, dur):
                    pass

                def close(self):
                    Path(path).write_bytes(b"not a valid mp4")

                def abort(self):
                    pass

            return W()

    stats = {}
    out = tmp_path / "recover.mp4"
    res = encode_clip(frames, out, fps=10, backends=[CorruptBackend(), PyAVBackend()], stats=stats)
    assert res.backend == SOFTWARE and res.fallback_from == ("broken-hw",)
    assert stats["fallbacks"] == 1
    assert validate_mp4(out, expect_frames=3)["frames"] == 3


def test_remux_annexb_preserves_exact_vfr_pts_and_faststart(tmp_path):
    """Produce a real Annex-B H.264 bitstream via PyAV software codec and test _remux_annexb_to_mp4."""
    h264_path = tmp_path / "raw.h264"
    out_mp4 = tmp_path / "remuxed.mp4"
    with av.open(str(h264_path), mode="w", format="h264") as c:
        s = c.add_stream("libx264", rate=10, options={"preset": "ultrafast", "bf": "0"})
        s.width, s.height, s.pix_fmt = 160, 120, "yuv420p"
        for i in range(5):
            f = av.VideoFrame.from_ndarray(make_image(i * 40, 120, 160), format="bgr24")
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)

    ticks = [(0, 9000), (9000, 18000), (27000, 9000), (36000, 13500), (49500, 9000)]
    _remux_annexb_to_mp4(h264_path, out_mp4, ticks)
    info = validate_mp4(out_mp4, expect_frames=5)
    assert info["codec"] == "h264" and info["pix_fmt"] == "yuv420p"
    with av.open(str(out_mp4)) as c:
        got_pts = [int(round(float(f.pts * f.time_base) * 90000)) for f in c.decode(video=0)]
    assert got_pts == [t[0] for t in ticks]
    assert info["duration"] == pytest.approx(58500 / 90000, abs=2 / 90000)


def test_p1_a09_blocked_push_buffer_times_out_within_deadline_and_falls_back(tmp_path):
    """P1-A09: A hung appsrc push-buffer must time out within timeout_s, tear down the
    pipeline to NULL, and fall back cleanly to libx264."""
    import time
    frames = _jpeg_frames(tmp_path, count=2, w=160, h=120)
    gst = make_fake_gst({"appsrc", "nvvidconv", "nvv4l2h264enc", "appsink", "capsfilter"})
    orig_make = gst.ElementFactory.make

    def slow_make(factory, name=None):
        elem = orig_make(factory, name)
        if factory == "appsrc" and elem is not None:
            orig_emit = elem.emit

            def slow_emit(sig, *args):
                if sig == "push-buffer":
                    time.sleep(0.35)
                return orig_emit(sig, *args)

            elem.emit = slow_emit
        return elem

    gst.ElementFactory.make = slow_make
    hw = GStreamerNVENCBackend(mode="remux", timeout_s=0.05, gst_loader=lambda: gst)
    t0 = time.monotonic()
    out = tmp_path / "push_hang.mp4"
    res = encode_clip(frames, out, fps=10, backends=[hw, PyAVBackend()])
    elapsed = time.monotonic() - t0
    assert res.backend == SOFTWARE and res.fallback_from == (HARDWARE,)
    assert elapsed < 0.30  # timed out promptly well before 0.35s sleep!
    assert gst._created[0].states[-1] == FakeGst.State.NULL
    assert validate_mp4(out, expect_frames=2)["frames"] == 2


def test_p2_a01_failed_playing_transitions_to_null_and_init_runtime_error_falls_back(tmp_path):
    """P2-A01: Pipeline failing set_state(PLAYING) still transitions to NULL on abort, and
    unexpected GStreamer init RuntimeError wraps into BackendError triggering libx264 fallback."""
    frames = _jpeg_frames(tmp_path, count=2, w=160, h=120)
    for mode, plugins in (
        ("remux", {"appsrc", "nvvidconv", "nvv4l2h264enc", "appsink", "capsfilter"}),
        ("direct", {"appsrc", "nvvidconv", "nvv4l2h264enc", "h264parse", "qtmux", "filesink", "capsfilter"}),
    ):
        gst = make_fake_gst(plugins, fail_start=True)
        hw = GStreamerNVENCBackend(mode=mode, gst_loader=lambda g=gst: g)
        out = tmp_path / f"fail_start_{mode}.mp4"
        res = encode_clip(frames, out, fps=10, backends=[hw, PyAVBackend()])
        assert res.backend == SOFTWARE and res.fallback_from == (HARDWARE,)
        assert gst._created[0].states == [FakeGst.State.PLAYING, FakeGst.State.NULL]

    # Unexpected RuntimeError during GStreamer initialization still falls back to libx264
    def boom_gst():
        raise RuntimeError("gi init exploded")

    hw_boom = GStreamerNVENCBackend(mode="remux", gst_loader=boom_gst)
    out2 = tmp_path / "boom.mp4"
    res2 = encode_clip(frames, out2, fps=10, backends=[hw_boom, PyAVBackend()])
    assert res2.backend == SOFTWARE and res2.fallback_from == (HARDWARE,)


def test_p2_a02_validate_mp4_rejects_truncated_tail(tmp_path):
    """P2-A02: Truncating the final bytes/packet of an MP4 must be rejected by validate_mp4."""
    from encoder import EncodeError

    frames = _jpeg_frames(tmp_path, count=10, w=160, h=120)
    out = tmp_path / "good10.mp4"
    encode_clip(frames, out, fps=10, backends=[PyAVBackend()])
    assert validate_mp4(out, expect_frames=10)["frames"] == 10

    raw = out.read_bytes()
    trunc = tmp_path / "trunc.mp4"
    trunc.write_bytes(raw[:-20])  # clips last packet inside mdat
    with pytest.raises(EncodeError):
        validate_mp4(trunc, expect_frames=10)
    with pytest.raises(EncodeError):
        validate_mp4(trunc)


def test_p1_a09_slow_teardown_and_continuous_appsink_drain_respect_timeout(tmp_path):
    """P1-A09: A hanging pipe.set_state(NULL) and a continuous appsink sample stream
    during close() must both respect timeout_s and fall back promptly to libx264."""
    import time

    frames = _jpeg_frames(tmp_path, count=2, w=160, h=120)

    # 1) Slow set_state(NULL) (0.3s) during timeout teardown -> completes well under 0.2s
    gst1 = make_fake_gst({"appsrc", "nvvidconv", "nvv4l2h264enc", "appsink", "capsfilter"}, eos_ready=False)
    orig_new = gst1.Pipeline.new

    def slow_null_new(name):
        p = orig_new(name)
        orig_set = p.set_state

        def slow_set(state):
            if state == FakeGst.State.NULL:
                time.sleep(0.30)
            return orig_set(state)

        p.set_state = slow_set
        return p

    gst1.Pipeline.new = slow_null_new
    hw1 = GStreamerNVENCBackend(mode="remux", timeout_s=0.05, gst_loader=lambda: gst1)
    t0 = time.monotonic()
    res1 = encode_clip(frames, tmp_path / "slow_null.mp4", fps=10, backends=[hw1, PyAVBackend()])
    dt1 = time.monotonic() - t0
    assert res1.backend == SOFTWARE and res1.fallback_from == (HARDWARE,)
    assert dt1 < 0.25

    # 2) Continuous appsink samples never hitting EOS -> aborts promptly at timeout_s
    class _InfSample:
        def get_buffer(self):
            class _B:
                def map(self, _f):
                    return True, SimpleNamespace(data=b"\x00\x00\x00\x01")
                def unmap(self, _i):
                    pass
            return _B()

    gst2 = make_fake_gst({"appsrc", "nvvidconv", "nvv4l2h264enc", "appsink", "capsfilter"}, eos_ready=False)
    orig_make2 = gst2.ElementFactory.make

    def endless_make(factory, name=None):
        e = orig_make2(factory, name)
        if factory == "appsink" and e is not None:
            def endless_emit(sig, *a):
                if sig == "try-pull-sample":
                    time.sleep(0.01)
                    return _InfSample()
                return None
            e.emit = endless_emit
        return e

    gst2.ElementFactory.make = endless_make
    hw2 = GStreamerNVENCBackend(mode="remux", timeout_s=0.05, gst_loader=lambda: gst2)
    t1 = time.monotonic()
    w2 = hw2.open(tmp_path / "strict_endless.mp4", 160, 120, 10)
    try:
        w2.write(make_image(40, 120, 160), 0, 9000)
        w2.close()
        assert False
    except BackendError:
        w2.abort()
    assert (time.monotonic() - t1) < 0.05  # strictly < 50 ms even with 10ms samples!

    hw3 = GStreamerNVENCBackend(mode="remux", timeout_s=0.06, gst_loader=lambda: gst2)
    t2 = time.monotonic()
    res2 = encode_clip(frames, tmp_path / "endless_drain.mp4", fps=10, backends=[hw3, PyAVBackend()])
    dt2 = time.monotonic() - t2
    assert res2.backend == SOFTWARE and res2.fallback_from == (HARDWARE,)
    assert dt2 < 0.25
