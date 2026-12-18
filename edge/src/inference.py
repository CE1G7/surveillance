import os
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from data import Frame, Obj

MODEL_PATH = Path(__file__).resolve().parent / "models" / "yolo26m_aerial.pt"

PERSON = 0
DEFAULT_IMGSZ = 1280


def _default_device():
    return os.environ.get("EDGE_DEVICE") or (0 if torch.cuda.is_available() else "cpu")


def _configured_imgsz() -> int | None:
    raw = os.environ.get("EDGE_IMGSZ")
    return int(raw) if raw else None


def _use_fp16(device) -> bool:
    return str(device).strip().lower() != "cpu" and torch.cuda.is_available()


def _load_model(model_path: Path, device, *, imgsz: int) -> tuple[YOLO, bool]:
    """Return ``(model, is_pytorch)``.

    ``EDGE_ENGINE`` selects any Ultralytics export format (``engine`` = TensorRT,
    ``onnx``, ``openvino``, ...); unset or ``pytorch`` runs the ``.pt`` directly.
    If ``model_path`` already points to a non-``.pt`` artifact (e.g. a prebuilt
    ``.engine``), load it directly without re-exporting.
    """
    if model_path.suffix.lower() != ".pt":
        return YOLO(str(model_path), task="detect"), False

    fmt = os.environ.get("EDGE_ENGINE", "pytorch").strip().lower() or "pytorch"
    if fmt == "pytorch":
        return YOLO(str(model_path)), True

    # Reuse a cached export matching the requested resolution; TensorRT engines are tied
    # to the GPU + TensorRT version, so they are built on the device (takes minutes).
    cached = next(model_path.parent.glob(f"{model_path.stem}_{imgsz}*{fmt}*"), None)
    if cached is not None:
        return YOLO(str(cached), task="detect"), False

    export_kwargs = {"format": fmt, "device": device, "imgsz": imgsz}
    if fmt == "engine":
        export_kwargs.update({"quantize": 16, "nms": None})
    exported = Path(YOLO(str(model_path)).export(**export_kwargs))
    if exported.exists() and exported.name.startswith(model_path.stem):
        tail = exported.name.removeprefix(model_path.stem)
        target = exported.with_name(f"{model_path.stem}_{imgsz}{tail}")
        if exported != target and not target.exists():
            exported.rename(target)
            exported = target
    return YOLO(str(exported), task="detect"), False


class Recognize:
    def __init__(self, device=None, model_path=None, *, imgsz: int | None = None):
        resolved = Path(model_path or os.environ.get("EDGE_MODEL_PATH") or MODEL_PATH)
        self.device = device if device is not None else _default_device()
        self._explicit_imgsz = _configured_imgsz() if imgsz is None else int(imgsz)
        export_imgsz = self._explicit_imgsz or DEFAULT_IMGSZ
        self.model, self.is_pytorch = _load_model(resolved, self.device, imgsz=export_imgsz)
        self.use_fp16 = self.is_pytorch and _use_fp16(self.device)

    def recognize(self, frame: np.ndarray, *, confidence_threshold: float | None = None):
        options = {} if confidence_threshold is None else {"conf": confidence_threshold}
        if self.use_fp16:
            options["quantize"] = 16
        if self.is_pytorch and self._explicit_imgsz is not None:
            options["imgsz"] = self._explicit_imgsz
        return self.model.predict(source=frame, device=self.device, save=False, **options)

    def run_async(self, frames: list[Frame], classes=(PERSON,), *, confidence_threshold: float | None = None):
        detections = []
        for frame in frames:
            res = self.recognize(frame.image, confidence_threshold=confidence_threshold)
            for r in res:
                objs = []
                for box in r.boxes:
                    class_id = int(box.cls[0])
                    if class_id not in classes:
                        continue
                    x1,y1,x2,y2 = box.xyxy[0].tolist()
                    objs.append(Obj(x1,y1,x2,y2,class_id,float(box.conf[0])))
                detections.append(Frame(frame.id,frame.image,objs,frame.ts))
        return detections
