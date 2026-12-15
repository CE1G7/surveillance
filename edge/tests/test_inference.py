"""1D detection engine on CPU: no weights, no TensorRT, no GPU.

Covers P0-07 (output layout raw [B,4+nc,N] vs final [B,K,6], including the
two-class [B,6,N] case, metadata cross-checks and exactly one NMS on the raw branch)
and P1-10 (batches 1-4, partial tails padded without ever producing a detection or a
track, splitting beyond the profile, mixed shapes, real execution counts) plus the
explicit fallback to the reference weights. Backends are injected doubles that see
exactly the tensors the engine would."""
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import inference  # noqa: E402
from inference import (FINAL, RAW, Detector, IncompatibleModel, Letterbox, Profile, classify_output,  # noqa: E402
                       decode, declared_final, expected_anchors, manifest_path, settings_from_env, sha256_file)
from tracking import CameraTracker, Detections  # noqa: E402

NAMES = {0: "person", 1: "car"}
COCO_LIKE = {i: ("person" if i == 0 else f"class{i}") for i in range(80)}


class FakeBackend:
    """Detection double. Each batch slot is read back from the tensor it receives: the
    centre pixel value ``v`` of a real image becomes a person at x-centre ``v + 30``
    (score 0.9) plus a car elsewhere; an all-zero padding slot *also* yields a person
    (at x-centre 30) so any leak of padding into the results is visible."""

    def __init__(self, profile, names=NAMES, layout=RAW, declared=False, fmt="engine", task="detect",
                 output_rows=None, metadata=None):
        self.profile = profile
        self.names = dict(names)
        self.layout = layout
        self.declared_final = declared
        self.format = fmt
        self.task = task
        self.device = "cpu"
        self.fp16 = False
        self.stride = 32
        self.metadata = metadata or {}
        self.output_rows = output_rows   # force a wrong batch dimension
        self.calls = []

    def prepare(self, batch):
        t = torch.from_numpy(batch).permute(0, 3, 1, 2).flip(1).float().div_(255)
        return t

    def synchronize(self):
        pass

    def __call__(self, x):
        b, _, h, w = x.shape
        self.calls.append(tuple(x.shape))
        nc = len(self.names)
        values = [round(float(x[i, :, h // 2, w // 2].mean()) * 255) for i in range(b)]
        rows = b if self.output_rows is None else self.output_rows
        if self.layout == FINAL:
            out = torch.zeros(rows, 10, 6)
            for i, v in enumerate(values[:rows]):
                out[i, 0] = torch.tensor([v + 20, 10, v + 40, 50, 0.9, 0])
                out[i, 1] = torch.tensor([2, 2, 12, 12, 0.8, 1])
            return out
        n = expected_anchors((h, w))
        out = torch.zeros(rows, 4 + nc, n)
        for i, v in enumerate(values[:rows]):
            out[i, :4, 0] = torch.tensor([v + 30, 30, 20, 40])   # xywh, person
            out[i, 4, 0] = 0.9
            out[i, :4, 1] = torch.tensor([v + 31, 30, 20, 40])   # duplicate person: NMS removes it
            out[i, 4, 1] = 0.6
            out[i, :4, 2] = torch.tensor([7, 7, 10, 10])         # car
            out[i, 5, 2] = 0.8
        return out


def loader_for(backends):
    """Loader returning a prepared backend per suffix; an Exception value is raised."""
    def load(path, device, half, batch_max):
        b = backends[Path(path).suffix]
        if isinstance(b, Exception):
            raise b
        return b
    return load


def model_files(tmp_path, engine_manifest=None):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"\x00engine-bytes")
    pt = tmp_path / "yolo26m.pt"
    pt.write_bytes(b"weights")
    if engine_manifest is not None:
        manifest_path(engine).write_text(json.dumps(engine_manifest(engine)))
    return engine, pt


def good_manifest(engine, layout=RAW):
    return dict(name="test", engine=dict(sha256=sha256_file(engine)), validation=dict(passed=True),
                output=dict(layout=layout), model=dict(nc=2), policy=dict(quantize=16, nms=None),
                input=dict(shape=[1, 3, 128, 128]))


def detector(backend, tmp_path, *, warmup=0, manifest=good_manifest, **kw):
    engine, pt = model_files(tmp_path, manifest)
    kw.setdefault("fallback", None)
    return Detector(engine if backend.format == "engine" else pt, device="cpu", warmup=warmup,
                    loader=loader_for({".engine": backend, ".pt": backend}), **kw)


def solid(value, h=128, w=128):
    return np.full((h, w, 3), value, dtype=np.uint8)


def person_x(dets):
    """x-centre of each person box in original pixels."""
    return [round(float((d.xyxy[0, 0] + d.xyxy[0, 2]) / 2)) for d in dets]


# --- P0-07: output layout ---------------------------------------------------------------------


@pytest.mark.parametrize("shape,nc,decl,hw,expected", [
    ((1, 84, 8400), 80, False, (640, 640), RAW),
    ((1, 84, 8400), 80, None, (640, 640), RAW),
    ((1, 300, 6), 80, True, (640, 640), FINAL),
    ((4, 300, 6), 80, None, None, FINAL),
    ((1, 6, 8400), 2, False, (640, 640), RAW),       # two classes: [B, 6, N] is raw, not final
    ((1, 6, 8400), 2, None, (640, 640), RAW),
    ((1, 300, 6), 2, True, (640, 640), FINAL),
    ((1, 6, 6), 2, True, None, FINAL),               # truly ambiguous: the metadata decides
    ((1, 6, 6), 2, False, None, RAW),
])
def test_output_layout_is_classified(shape, nc, decl, hw, expected):
    assert classify_output(shape, nc, declared_final=decl, input_hw=hw) == expected


@pytest.mark.parametrize("shape,nc,decl,hw,match", [
    ((1, 6, 8400), 2, True, (640, 640), "metadata declares"),   # raw output, header says final
    ((1, 300, 6), 2, False, (640, 640), "metadata declares"),   # final output, header says raw
    ((1, 84, 8400), 80, True, (640, 640), "metadata declares"),
    ((1, 6, 6), 2, None, None, "ambiguous"),
    ((1, 85, 8400), 80, None, (640, 640), "neither"),
    ((1, 84, 8000), 80, None, (640, 640), "neither"),            # anchors of another input size
    ((84, 8400), 80, None, None, "3-D"),
])
def test_incompatible_or_ambiguous_outputs_are_rejected(shape, nc, decl, hw, match):
    with pytest.raises(IncompatibleModel, match=match):
        classify_output(shape, nc, declared_final=decl, input_hw=hw)


def test_declared_policy_from_header():
    assert declared_final({}) is None
    assert declared_final({"end2end": False, "args": {"nms": None}}) is False
    assert declared_final({"end2end": True, "args": {"nms": False}}) is True
    assert declared_final({"end2end": False, "args": {"nms": True}}) is True   # embedded NMS: final too
    assert expected_anchors((640, 640)) == 8400 and expected_anchors((960, 960)) == 18900
    assert expected_anchors((1280, 1280)) == 33600


def counting(calls):
    from ultralytics.utils.nms import nms_boxes

    def nms(boxes, scores, iou):
        calls.append(len(scores))
        return nms_boxes(boxes, scores, iou)
    return nms


def test_raw_branch_applies_nms_exactly_once_per_image():
    out = FakeBackend(Profile.static(2, (128, 128)))(torch.zeros(2, 3, 128, 128))
    calls = []
    rows = decode(out, RAW, conf=0.10, iou=0.5, classes=[0], max_det=300, nc=2, nms=counting(calls))
    assert calls == [2, 2]                               # once per image, on the two person candidates
    assert [len(r) for r in rows] == [1, 1]              # the duplicate went, the car was filtered
    assert rows[0][0, 4] == pytest.approx(0.9) and rows[0][0, 5] == 0
    np.testing.assert_allclose(rows[0][0, :4], [20, 10, 40, 50])   # xywh -> xyxy
    calls.clear()
    everything = decode(out, RAW, conf=0.10, iou=0.5, classes=None, max_det=300, nc=2, nms=counting(calls))
    assert [len(r) for r in everything] == [2, 2] and len(calls) == 2
    assert decode(out, RAW, conf=0.9, iou=0.5, classes=[0], max_det=300, nc=2,
                  nms=counting(calls := []))[0].shape == (0, 6)   # strict: score > conf
    assert calls == []                                    # no candidate, no NMS


def test_final_branch_never_applies_a_second_nms():
    out = torch.zeros(1, 4, 6)
    out[0, 0] = torch.tensor([10, 10, 50, 50, 0.9, 0])
    out[0, 1] = torch.tensor([11, 11, 51, 51, 0.8, 0])   # overlapping person: an NMS would drop it
    out[0, 2] = torch.tensor([0, 0, 5, 5, 0.7, 1])
    out[0, 3] = torch.tensor([0, 0, 5, 5, 0.05, 0])
    calls = []
    rows = decode(out, FINAL, conf=0.10, iou=0.5, classes=[0], max_det=300, nc=2, nms=counting(calls))
    assert calls == [] and len(rows[0]) == 2
    assert decode(out, FINAL, conf=0.10, iou=0.5, classes=[0], max_det=1, nc=2)[0].shape == (1, 6)


def test_letterbox_and_unscaling_match_ultralytics():
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.ops import scale_boxes
    rng = np.random.default_rng(0)
    for (h, w), new, auto in [((720, 1280), 640, True), ((720, 1280), 960, False), ((2160, 3840), 1280, False),
                              ((432, 768), 640, True), ((480, 640), 640, False), ((101, 37), 128, True)]:
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        plan = Letterbox.plan((h, w), (new, new), auto=auto)
        ours = plan.apply(img)
        ref = LetterBox((new, new), auto=auto, stride=32)(image=img)
        assert ours.shape == ref.shape and plan.input_hw == ref.shape[:2]
        np.testing.assert_array_equal(ours, ref)
        boxes = np.array([[3.0, 5.0, 60.0, 90.0, 0.5, 0], [0.0, 0.0, ref.shape[1], ref.shape[0], 0.5, 0]],
                         dtype=np.float32)
        expected = scale_boxes(ref.shape[:2], boxes[:, :4].copy(), (h, w))
        np.testing.assert_allclose(plan.to_original(boxes)[:, :4], expected, atol=1e-3)


# --- P1-10: batches, padding, splitting, shapes -----------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_static_batch_one_runs_once_per_image_in_order(tmp_path, n):
    backend = FakeBackend(Profile.static(1, (128, 128)))
    det = detector(backend, tmp_path)
    values = [10 + 7 * i for i in range(n)]
    out = det.predict_batch([solid(v) for v in values])
    assert person_x(out) == [v + 30 for v in values]
    m = det.metrics()
    assert (m["gpu_executions"], m["padded_slots"], m["warmup_executions"]) == (n, 0, 1)
    assert m["nms_calls"] == n and len(backend.calls) == n + 1


@pytest.mark.parametrize("n,executions,pad", [(1, 1, 3), (2, 1, 2), (3, 1, 1), (4, 1, 0), (6, 2, 2), (9, 3, 3)])
def test_fixed_batch_pads_tails_without_detections(tmp_path, n, executions, pad):
    backend = FakeBackend(Profile.static(4, (128, 128)))
    det = detector(backend, tmp_path)
    values = [20 + 5 * i for i in range(n)]
    out = det.predict_batch([solid(v) for v in values])
    assert len(out) == n and all(len(d) == 1 for d in out)     # padding slots yielded a person each: all cut off
    assert person_x(out) == [v + 30 for v in values]
    assert 30 not in person_x(out)                             # the padding person (value 0) never appears
    m = det.metrics()
    assert (m["gpu_executions"], m["padded_slots"], m["detections"]) == (executions, pad, n)
    assert all(shape == (4, 3, 128, 128) for shape in backend.calls)


def test_padding_never_creates_a_track(tmp_path):
    backend = FakeBackend(Profile.static(4, (128, 128)))
    det = detector(backend, tmp_path)
    trackers = {cam: CameraTracker(cam, "fixed") for cam in (1, 2)}
    keys = {1: set(), 2: set()}
    for frame_id in range(1, 6):
        out = det.predict_batch([solid(40), solid(60)])        # two cameras, two padded slots per execution
        for cam, dets in zip((1, 2), out):
            result = trackers[cam].update(cam, 0, frame_id, frame_id * 0.1, dets, solid(0), (128, 128))
            assert len(result.tracked) == 1
            keys[cam].update(t.key for t in result.tracked if t.key is not None)
    for cam, t in trackers.items():
        assert len(keys[cam]) == 1                             # one identity per camera, none from padding
        assert len(t.tracker.tracked_stracks) == 1
    assert det.metrics()["padded_slots"] == 10


def test_batches_larger_than_the_profile_are_split(tmp_path):
    backend = FakeBackend(Profile.static(2, (128, 128)))
    det = detector(backend, tmp_path)
    out = det.predict_batch([solid(10 + i) for i in range(5)])
    assert person_x(out) == [40, 41, 42, 43, 44]
    assert det.metrics()["gpu_executions"] == 3 and det.metrics()["padded_slots"] == 1


def test_dynamic_profile_runs_between_min_and_max(tmp_path):
    backend = FakeBackend(Profile.dynamic(2, 2, 3, (32, 32), (256, 256)))
    det = detector(backend, tmp_path, imgsz=128)
    out = det.predict_batch([solid(10 + i) for i in range(4)])
    assert person_x(out) == [40, 41, 42, 43]
    assert [s[0] for s in backend.calls[1:]] == [3, 2]          # 3 real, then 1 real + 1 pad up to min
    assert det.metrics()["padded_slots"] == 1


def test_mixed_shapes_are_grouped_and_mapped_back(tmp_path):
    backend = FakeBackend(Profile.dynamic(1, 1, 4), fmt="pt")
    det = detector(backend, tmp_path, imgsz=128, manifest=None)
    images = [solid(10, 128, 64), solid(20, 128, 128), solid(30, 128, 64), solid(40, 64, 128)]
    out = det.predict_batch(images)
    m = det.metrics()
    assert m["gpu_executions"] == 3                            # three geometries, never one mixed tensor
    shapes = sorted(c[2:] for c in backend.calls[1:])
    assert shapes == [(64, 128), (128, 64), (128, 128)]        # minimum rectangles (rect), as YOLO.predict
    for img, d, v in zip(images, out, (10, 20, 30, 40)):
        h, w = img.shape[:2]
        assert len(d) == 1 and (d.xyxy[:, [0, 2]] <= w).all() and (d.xyxy[:, [1, 3]] <= h).all()
    # the same geometry and order come back, in original pixels
    assert person_x(out)[1] == 50 and person_x(out)[3] == 70


def test_static_engine_letterboxes_every_shape_to_its_input(tmp_path):
    backend = FakeBackend(Profile.static(4, (128, 128)))
    det = detector(backend, tmp_path)
    out = det.predict_batch([solid(10, 64, 128), solid(20, 256, 128), solid(30)])
    assert det.metrics()["gpu_executions"] == 1 and backend.calls[-1] == (4, 3, 128, 128)
    assert [len(d) for d in out] == [1, 1, 1]
    # 256x128 -> scale 0.5, 32 px of left padding: input box [40,10,60,50] back to original pixels
    np.testing.assert_allclose(out[1].xyxy[0], [16, 20, 56, 100])
    with pytest.raises(ValueError, match="uint8"):
        det.predict_batch([np.zeros((10, 10), np.uint8)])
    assert det.predict_batch([]) == []


def test_final_engine_uses_no_external_nms(tmp_path):
    backend = FakeBackend(Profile.static(1, (128, 128)), layout=FINAL, declared=True)
    det = detector(backend, tmp_path, manifest=lambda e: good_manifest(e, FINAL))
    out = det.predict_batch([solid(50)])
    assert det.layout == FINAL and det.metrics()["nms_calls"] == 0
    assert len(out[0]) == 1 and out[0].cls[0] == 0


def test_backend_returning_wrong_batch_is_an_error(tmp_path):
    backend = FakeBackend(Profile.static(2, (128, 128)))
    det = detector(backend, tmp_path)
    backend.output_rows = 1
    with pytest.raises(RuntimeError, match="rows"):
        det.predict_batch([solid(10)])


def test_warmup_is_counted_apart(tmp_path):
    backend = FakeBackend(Profile.static(1, (128, 128)))
    det = detector(backend, tmp_path, warmup=3)
    assert det.metrics()["warmup_executions"] == 3 and det.metrics()["gpu_executions"] == 0
    det.recognize(solid(10))
    assert det.metrics()["gpu_executions"] == 1
    assert isinstance(det.run(solid(10)), Detections)


def test_legacy_run_async_keeps_frames(tmp_path):
    from data import Frame
    det = detector(FakeBackend(Profile.static(1, (128, 128))), tmp_path)
    frames = [Frame(i, solid(10 + i), ts=float(i)) for i in range(3)]
    out = det.run_async(frames)
    assert [f.id for f in out] == [0, 1, 2] and all(len(f.objs) == 1 and f.objs[0].type == 0 for f in out)


# --- load checks and explicit fallback ---------------------------------------------------------


def fallback_detector(tmp_path, engine_backend, *, manifest=good_manifest, **kw):
    engine, pt = model_files(tmp_path, manifest)
    reference = FakeBackend(Profile.dynamic(1, 1, 4), fmt="pt")
    return Detector(engine, device="cpu", warmup=0, fallback=pt,
                    loader=loader_for({".engine": engine_backend, ".pt": reference}), **kw), reference


@pytest.mark.parametrize("case,reason", [
    ("corrupt", "does not match its manifest"),
    ("no_manifest", "no published manifest"),
    ("load_error", "deserialise"),
    ("contradiction", "metadata declares"),
    ("imgsz", "EDGE_IMGSZ"),
    ("classes", "not 'person'"),
    ("task", "not detection"),
])
def test_incompatible_engine_falls_back_explicitly(tmp_path, caplog, case, reason):
    backend = FakeBackend(Profile.static(1, (128, 128)))
    kw, manifest = {}, good_manifest
    if case == "corrupt":
        manifest = lambda e: dict(good_manifest(e), engine=dict(sha256="0" * 64))  # noqa: E731
    elif case == "no_manifest":
        manifest = None
    elif case == "load_error":
        backend = RuntimeError("TensorRT could not deserialise the engine")
    elif case == "contradiction":
        backend.declared_final = True                          # header says final, output is raw
    elif case == "imgsz":
        kw["imgsz"] = 960
    elif case == "classes":
        backend.names = {0: "car", 1: "person"}
    elif case == "task":
        backend.task = "segment"
    with caplog.at_level(logging.ERROR, logger="inference"):
        det, reference = fallback_detector(tmp_path, backend, manifest=manifest, **kw)
    assert det.fallback["active"] and reason in det.fallback["reason"]
    assert det.metrics()["fallback"] is True and det.info()["fallback"]["imgsz"] == 640
    assert det.backend is reference and det.imgsz == (640, 640)
    assert any("FALLBACK" in r.getMessage() for r in caplog.records)    # never silent
    assert len(det.predict_batch([solid(10)])[0]) == 1


def test_valid_engine_is_used_without_fallback(tmp_path):
    det, _ = fallback_detector(tmp_path, FakeBackend(Profile.static(1, (128, 128))))
    assert det.fallback is None and det.layout == RAW and det.manifest["name"] == "test"


def test_no_fallback_configured_propagates_the_error(tmp_path):
    engine, _ = model_files(tmp_path, None)
    with pytest.raises(IncompatibleModel, match="manifest"):
        Detector(engine, device="cpu", warmup=0, fallback=None,
                 loader=loader_for({".engine": FakeBackend(Profile.static(1, (128, 128)))}))


def test_missing_model_falls_back(tmp_path, caplog):
    _, pt = model_files(tmp_path, None)
    reference = FakeBackend(Profile.dynamic(1, 1, 4), fmt="pt")
    with caplog.at_level(logging.ERROR, logger="inference"):
        det = Detector(tmp_path / "missing.engine", device="cpu", warmup=0, fallback=pt,
                       loader=loader_for({".pt": reference}))
    assert "does not exist" in det.fallback["reason"]


def test_manifest_must_record_a_passed_validation(tmp_path):
    engine, _ = model_files(tmp_path, lambda e: dict(good_manifest(e), validation=dict(passed=False)))
    with pytest.raises(IncompatibleModel, match="passed validation"):
        inference.verify_manifest(engine)


def test_settings_from_environment():
    s = settings_from_env({})
    assert s["conf"] == pytest.approx(0.10) and s["warmup"] == 3 and s["fallback"] == str(inference.MODEL_PATH)
    assert s["model_path"] == str(inference.MODEL_PATH) and s["imgsz"] is None and s["require_manifest"]
    assert inference.MODEL_PATH.parts[-3:] == ("src", "models", "yolo26m.pt")
    s = settings_from_env({"EDGE_MODEL_PATH": "/x.engine", "EDGE_IMGSZ": "960", "EDGE_CONF_LOW": "0.2",
                           "EDGE_MODEL_FALLBACK": "none", "EDGE_WARMUP_ITERS": "0", "EDGE_DEVICE": "0",
                           "EDGE_RECT": "0"})
    assert (s["model_path"], s["imgsz"], s["conf"], s["fallback"], s["warmup"], s["device"], s["rect"]) == \
        ("/x.engine", 960, 0.2, None, 0, "0", False)


def test_import_needs_neither_tensorrt_nor_cuda():
    src = Path(inference.__file__).parent
    code = ("import sys; import inference; "
            "assert 'tensorrt' not in sys.modules; "
            "t = sys.modules.get('torch'); assert t is None or not t.cuda.is_initialized(); print('ok')")
    out = subprocess.run([sys.executable, "-c", code], cwd=src, capture_output=True, text=True,
                         env={"PYTHONPATH": str(src) + ":" + ":".join(p for p in sys.path if p),
                              "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "", "YOLO_AUTOINSTALL": "False",
                              "HOME": str(Path.home())})
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_worker_consumes_detector_results(tmp_path):
    from conftest import make_image
    from framebuffer import FrameBuffer
    from worker import Worker, default_runtime

    class Manager:
        def __init__(self):
            self.alerts = 0

        def confirm(self, *a, **k):
            self.alerts += 1
            return object()

        def extend(self, *a):
            pass

        def finish(self, *a):
            pass

    backend = FakeBackend(Profile.static(1, (128, 128)))
    det = detector(backend, tmp_path)
    em = Manager()
    fb = FrameBuffer(camera_id=1)
    w = Worker(em, 1, recognizer=det, framebuffer=fb, runtime=default_runtime(1, min_frames=1))
    for _ in range(2):
        fb.set_frame(make_image(50, 128, 128))
        w.process(fb.get_frame(timeout=0))
    assert em.alerts == 1 and det.metrics()["gpu_executions"] == 2


def test_p1_a05_torchvision_nms_failure_degrades_explicitly_to_torchnms(tmp_path, monkeypatch, caplog):
    """P1-A05: If torchvision.ops.nms raises NotImplementedError/RuntimeError at load OR
    at runtime, Detector selects TorchNMS.nms explicitly (never calling broken nms_boxes)
    and continues returning valid detections."""
    import types

    broken_tv = types.ModuleType("torchvision")
    broken_ops = types.SimpleNamespace(
        nms=lambda *a, **k: (_ for _ in ()).throw(NotImplementedError("no torchvision CUDA nms"))
    )
    broken_tv.ops = broken_ops
    monkeypatch.setitem(sys.modules, "torchvision", broken_tv)

    backend = FakeBackend(Profile.static(1, (128, 128)))
    with caplog.at_level("WARNING"):
        det = detector(backend, tmp_path)
    assert det.nms_backend == "torchnms"
    assert det.info()["nms_backend"] == "torchnms"
    assert any("TorchNMS.nms" in r.getMessage() for r in caplog.records)
    out = det.predict_batch([solid(20)])
    assert person_x(out) == [50]

    # Also test runtime failure even if probe succeeded at load time:
    det._nms_backend_orig = det.nms_backend
    det.nms_backend = "torchvision"
    det._nms_fn = broken_ops.nms
    out2 = det.predict_batch([solid(30)])
    assert det.nms_backend == "torchnms"
    assert person_x(out2) == [60]


def test_p2_a05_invalid_profile_ranges_rejected():
    with pytest.raises(ValueError, match="invalid batch profile"):
        Profile.dynamic(5, 2, 4)
    with pytest.raises(ValueError, match="invalid batch profile"):
        Profile.dynamic(0, 1, 4)
    with pytest.raises(ValueError, match="invalid spatial range"):
        Profile.dynamic(1, 2, 4, (640, 640), (320, 320))
