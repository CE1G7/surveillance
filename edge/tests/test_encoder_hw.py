"""Unit tests for Jetson GStreamer NVENC remux backend (CPU-only doubles, no GPU required)."""
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import pytest

from conftest import make_image
from encoder import (
    HARDWARE,
    SOFTWARE,
    BackendError,
    ClipFrame,
    GStreamerNVENCBackend,
    PyAVBackend,
    _remux_annexb_to_mp4,
    default_backends,
    encode_clip,
)


def _frames(count=4, w=160, h=120):
    return [ClipFrame(cv2.imencode(".jpg", make_image(i * 30, h, w))[1].tobytes(), i * 0.1) for i in range(count)]


def _fake_gst(available, *, fail_push=False, bus_error=None):
    created = []

    class Elem:
        def __init__(self, f, n):
            self.factory, self.name, self.props = f, n or f, {}

        def get_name(self): return self.name
        def find_property(self, p): return p
        def set_property(self, p, v): self.props[p] = v
        def get_property(self, p): return True if p == "eos" else self.props.get(p)
        def link(self, _other): return True

        def emit(self, sig, *args):
            if sig == "push-buffer":
                return -5 if fail_push else 0
            if sig == "end-of-stream":
                return 0
            return None

    class Bus:
        def pop_filtered(self, mask):
            if bus_error and (mask & 1):
                return SimpleNamespace(type=1, parse_error=lambda: (bus_error, "dbg"))
            return SimpleNamespace(type=2) if (mask & 2) else None

    class Pipe:
        def __init__(self):
            self.states, self.elements = [], {}
        def add(self, e): self.elements[e.name] = e
        def get_bus(self): return Bus()
        def set_state(self, s):
            self.states.append(s)
            return 1

    class EF:
        @staticmethod
        def find(n): return object() if n in available else None
        @staticmethod
        def make(f, n=None): return Elem(f, n) if f in available else None

    def new_pipe(_):
        p = Pipe()
        created.append(p)
        return p

    return SimpleNamespace(
        Format=SimpleNamespace(TIME=3), State=SimpleNamespace(NULL=1, PLAYING=4),
        StateChangeReturn=SimpleNamespace(FAILURE=0, SUCCESS=1),
        FlowReturn=SimpleNamespace(OK=0, ERROR=-5), MapFlags=SimpleNamespace(READ=1),
        MessageType=SimpleNamespace(ERROR=1, EOS=2),
        Caps=SimpleNamespace(from_string=lambda s: s),
        Buffer=SimpleNamespace(new_allocate=lambda _a, sz, _p: SimpleNamespace(fill=lambda *a: None, pts=0, duration=0)),
        ElementFactory=EF, Pipeline=SimpleNamespace(new=new_pipe), _created=created,
    )


def test_default_backends_always_includes_libx264_fallback(monkeypatch):
    monkeypatch.setenv("ENCODER_BACKENDS", "auto")
    assert [b.name for b in default_backends()] == [HARDWARE, SOFTWARE]
    monkeypatch.setenv("ENCODER_BACKENDS", HARDWARE)
    assert [b.name for b in default_backends()] == [HARDWARE, SOFTWARE]
    monkeypatch.delenv("ENCODER_BACKENDS", raising=False)
    assert [b.name for b in default_backends()] == [SOFTWARE]


def test_nvenc_missing_plugin_or_small_frame_or_push_error_falls_back_to_libx264(tmp_path):
    # Missing nvv4l2h264enc
    gst_missing = _fake_gst({"appsrc", "nvvidconv", "appsink"})
    hw1 = GStreamerNVENCBackend(gst_loader=lambda: gst_missing)
    res1 = encode_clip(_frames(), tmp_path / "a.mp4", fps=10, backends=[hw1, PyAVBackend()])
    assert res1.backend == SOFTWARE and res1.fallback_from == (HARDWARE,)

    # Frame below MIN_HW_DIM (48px)
    gst_ok = _fake_gst({"appsrc", "nvvidconv", "capsfilter", "nvv4l2h264enc", "appsink"})
    hw2 = GStreamerNVENCBackend(gst_loader=lambda: gst_ok)
    res2 = encode_clip(_frames(w=32, h=32), tmp_path / "b.mp4", fps=10, backends=[hw2, PyAVBackend()])
    assert res2.backend == SOFTWARE and res2.fallback_from == (HARDWARE,)

    # Push failure tears down pipeline to NULL and falls back cleanly
    gst_fail = _fake_gst({"appsrc", "nvvidconv", "capsfilter", "nvv4l2h264enc", "appsink"}, fail_push=True)
    hw3 = GStreamerNVENCBackend(gst_loader=lambda: gst_fail)
    res3 = encode_clip(_frames(), tmp_path / "c.mp4", fps=10, backends=[hw3, PyAVBackend()])
    assert res3.backend == SOFTWARE and res3.fallback_from == (HARDWARE,)
    assert gst_fail._created[0].states[-1] == gst_fail.State.NULL
    assert not list(tmp_path.glob("*.h264.tmp"))


def test_remux_annexb_to_mp4_preserves_all_frames_and_pts(tmp_path):
    # Generate a real Annex-B H.264 stream with PyAV (CPU) and remux it into MP4
    h264 = tmp_path / "in.h264"
    with av.open(str(h264), mode="w", format="h264") as c:
        s = c.add_stream("libx264", rate=10, options={"bf": "0", "preset": "ultrafast"})
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for i in range(5):
            for pkt in s.encode(av.VideoFrame.from_ndarray(make_image(i * 40, 48, 64), format="bgr24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)

    out = tmp_path / "remuxed.mp4"
    ticks = [(i * 9000, 9000) for i in range(5)]
    _remux_annexb_to_mp4(h264, out, ticks)
    with av.open(str(out)) as c:
        decoded = list(c.decode(video=0))
        assert len(decoded) == 5
        assert [f.pts for f in decoded] == [0, 9000, 18000, 27000, 36000]
