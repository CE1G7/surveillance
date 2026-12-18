import os
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from data import Frame, Obj

MODEL_PATH = Path(__file__).resolve().parent / "models" / "yolo26m_aerial.pt"

PERSON = 0


def _default_device():
    return os.environ.get("EDGE_DEVICE") or (0 if torch.cuda.is_available() else "cpu")


def _use_fp16(device) -> bool:
    return str(device).strip().lower() != "cpu" and torch.cuda.is_available()


class Recognize:
    def __init__(self, device=None, model_path=None):
        resolved = model_path or os.environ.get("EDGE_MODEL_PATH") or str(MODEL_PATH)
        self.model = YOLO(str(resolved))
        self.device = device if device is not None else _default_device()
        self.use_fp16 = _use_fp16(self.device)

    def recognize(self, frame: np.ndarray, *, confidence_threshold: float | None = None):
        options = {} if confidence_threshold is None else {"conf": confidence_threshold}
        if self.use_fp16:
            options["quantize"] = 16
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
