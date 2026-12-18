from types import SimpleNamespace

import numpy as np

import inference
from data import Frame


class FakeTensor:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return self._values


class FakeBox:
    def __init__(self, cls_id, conf, xyxy):
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [FakeTensor(xyxy)]


class FakeYOLO:
    def __init__(self, path):
        self.path = path
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [SimpleNamespace(boxes=[
            FakeBox(0, 0.91, [10.0, 20.0, 30.0, 40.0]),
            FakeBox(2, 0.85, [1.0, 2.0, 3.0, 4.0]),
        ])]


def test_default_model_path_points_to_fine_tuned_weights():
    assert inference.MODEL_PATH.name == "yolo26m_aerial.pt"
    assert inference.MODEL_PATH.is_file()


def test_recognize_uses_fp16_on_cuda_and_fp32_on_cpu(monkeypatch):
    created = []

    def fake_yolo(path):
        inst = FakeYOLO(path)
        created.append(inst)
        return inst

    monkeypatch.setattr(inference, "YOLO", fake_yolo)
    monkeypatch.delenv("EDGE_MODEL_PATH", raising=False)

    monkeypatch.setattr(inference.torch.cuda, "is_available", lambda: True)
    gpu_rec = inference.Recognize(device=0)
    gpu_rec.recognize(np.zeros((16, 16, 3), dtype=np.uint8), confidence_threshold=0.35)
    assert created[0].path == str(inference.MODEL_PATH)
    assert created[0].calls[0]["device"] == 0
    assert created[0].calls[0]["quantize"] == 16
    assert created[0].calls[0]["conf"] == 0.35
    assert "half" not in created[0].calls[0]

    cpu_rec = inference.Recognize(device="cpu")
    cpu_rec.recognize(np.zeros((16, 16, 3), dtype=np.uint8))
    assert created[1].calls[0]["device"] == "cpu"
    assert "quantize" not in created[1].calls[0]
    assert "conf" not in created[1].calls[0]


def test_recognize_respects_env_model_override_and_filters_person(monkeypatch):
    created = []
    monkeypatch.setattr(inference, "YOLO", lambda path: created.append(FakeYOLO(path)) or created[-1])
    monkeypatch.setattr(inference.torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("EDGE_MODEL_PATH", "/custom/model.pt")

    rec = inference.Recognize(device="cpu")
    assert created[0].path == "/custom/model.pt"

    frames = [Frame(1, np.zeros((16, 16, 3), dtype=np.uint8), ts=123.0)]
    out = rec.run_async(frames)
    assert len(out) == 1
    assert len(out[0].objs) == 1
    assert out[0].objs[0].type == inference.PERSON
    assert out[0].objs[0].conf == 0.91
