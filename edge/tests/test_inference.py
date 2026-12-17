"""Unit tests for the Ultralytics YOLO.predict()-based Detector (CPU-only, no weights/GPU)."""
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from data import Frame
from inference import REFERENCE_IMGSZ, Detector, Recognize
from tracking import Detections


class FakeYOLO:
    """Minimal stand-in for ``ultralytics.YOLO`` recording every ``predict()`` call."""

    def __init__(self, path, *, eng_batch=4, eng_imgsz=(1280, 1280), delay_s=0.0, fail_on_predict=None):
        self.path = Path(path)
        self._eng_batch = eng_batch
        self._eng_imgsz = eng_imgsz
        self._delay_s = delay_s
        self._fail = fail_on_predict
        self.calls = []
        self.active = 0
        self.max_concurrent = 0
        self.predictor = None

    def predict(self, *, source, **kwargs):
        self.active += 1
        self.max_concurrent = max(self.max_concurrent, self.active)
        try:
            if self._delay_s:
                time.sleep(self._delay_s)
            if self._fail is not None:
                raise self._fail
            self.calls.append((len(source), dict(kwargs)))
            if self.predictor is None:
                self.predictor = SimpleNamespace(
                    imgsz=list(self._eng_imgsz),
                    model=SimpleNamespace(batch=self._eng_batch),
                )
            results = []
            for img in source:
                val = float(img[0, 0, 0])
                if val > 0:
                    boxes = SimpleNamespace(
                        xyxy=np.array([[val, 10.0, val + 20.0, 50.0]], dtype=np.float32),
                        conf=np.array([0.85], dtype=np.float32),
                        cls=np.array([0.0], dtype=np.float32),
                    )
                else:
                    boxes = SimpleNamespace(
                        xyxy=np.zeros((0, 4), dtype=np.float32),
                        conf=np.zeros((0,), dtype=np.float32),
                        cls=np.zeros((0,), dtype=np.float32),
                    )
                results.append(SimpleNamespace(boxes=boxes))
            return results
        finally:
            self.active -= 1


def _img(val, h=48, w=64):
    return np.full((h, w, 3), val, dtype=np.uint8)


def test_pt_load_sets_rect_true_and_optional_quantize(tmp_path):
    pt = tmp_path / "model.pt"
    pt.write_bytes(b"weights")
    created = {}

    def factory(p):
        m = FakeYOLO(p)
        created["m"] = m
        return m

    det = Detector(pt, device="cpu", half=True, batch_max=3, fallback=None, model_factory=factory)
    assert Recognize is Detector
    assert det.is_engine is False
    assert det.imgsz == REFERENCE_IMGSZ
    assert det.batch_max == 3
    assert det.info() == {"model": str(pt), "imgsz": 640, "batch_max": 3, "fallback": None}

    warmup_n, warmup_kw = created["m"].calls[0]
    assert warmup_n == 1
    assert warmup_kw["rect"] is True
    assert warmup_kw["imgsz"] == 640
    assert warmup_kw["quantize"] == 16
    assert "half" not in warmup_kw


def test_engine_load_sets_rect_false_reads_header_and_chunks_by_batch_max(tmp_path):
    eng = tmp_path / "model.engine"
    eng.write_bytes(b"trt")
    created = {}

    def factory(p):
        m = FakeYOLO(p, eng_batch=4, eng_imgsz=(1280, 1280))
        created["m"] = m
        return m

    det = Detector(eng, device="0", half=True, fallback=None, model_factory=factory)
    assert det.is_engine is True
    assert det.batch_max == 4
    assert det.imgsz == [1280, 1280]
    assert "quantize" not in created["m"].calls[0][1]
    assert "half" not in created["m"].calls[0][1]
    assert "imgsz" not in created["m"].calls[0][1]
    assert created["m"].calls[0][1]["rect"] is False

    imgs = [_img(10 + i) for i in range(5)]
    out = det.predict_batch(imgs)
    assert len(out) == 5
    assert [n for n, _ in created["m"].calls[1:]] == [4, 1]
    assert all(isinstance(d, Detections) and len(d) == 1 for d in out)
    assert [float(d.xyxy[0, 0]) for d in out] == [10.0, 11.0, 12.0, 13.0, 14.0]
    assert det.predict_batch([]) == []


def test_recognize_run_async_and_thread_safety(tmp_path):
    pt = tmp_path / "model.pt"
    pt.write_bytes(b"weights")
    fake = FakeYOLO(pt, delay_s=0.03)
    det = Detector(pt, device="cpu", fallback=None, model_factory=lambda p: fake)

    single = det.recognize(_img(25))
    assert len(single) == 1 and float(single.xyxy[0, 0]) == 25.0

    frames = [Frame(1, _img(5)), Frame(2, _img(0))]
    async_out = det.run_async(frames)
    assert len(async_out) == 2
    assert len(async_out[0].objs) == 1 and len(async_out[1].objs) == 0

    threads = [threading.Thread(target=det.recognize, args=(_img(i + 1),)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert fake.max_concurrent == 1


def test_explicit_fallback_and_fail_fast_without_fallback(tmp_path, caplog):
    bad_eng = tmp_path / "broken.engine"
    bad_eng.write_bytes(b"corrupt")
    fb_pt = tmp_path / "yolo26m.pt"
    fb_pt.write_bytes(b"weights")

    def factory(p):
        if Path(p).suffix == ".engine":
            raise RuntimeError("engine deserialize failed")
        return FakeYOLO(p)

    with caplog.at_level(logging.ERROR):
        det = Detector(bad_eng, device="cpu", imgsz=1280, half=True, fallback=fb_pt, model_factory=factory)
    assert det.path == fb_pt
    assert det.imgsz == REFERENCE_IMGSZ
    assert det.half is False
    assert det.fallback["active"] is True
    assert det.fallback["rejected"] == str(bad_eng)
    assert "engine deserialize failed" in det.fallback["reason"]
    assert any("FALLBACK" in r.message for r in caplog.records)

    with pytest.raises(FileNotFoundError):
        Detector(tmp_path / "missing.engine", device="cpu", fallback=None, model_factory=factory)


def test_import_inference_does_not_import_tensorrt_or_ultralytics():
    src_dir = Path(__file__).resolve().parent.parent / "src"
    code = (
        f"import sys; sys.path.insert(0, {str(src_dir)!r}); import inference; "
        "assert 'tensorrt' not in sys.modules; assert 'ultralytics' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
