import os
import threading
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"  # before the first Ultralytics import

import numpy as np  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from data import Frame, Obj  # noqa: E402
from tracking import CONF_LOW, PERSON  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent / "models" / "yolo26m.pt"


def _default_device():
    return os.environ.get("EDGE_DEVICE") or (0 if torch.cuda.is_available() else "cpu")


class Recognize:
    """One detector per process, shared by every camera worker. Its input threshold
    is ``EDGE_CONF_LOW`` (0.10): the weak band feeds the trackers' second
    association; the alert threshold is applied later, from the configuration."""

    def __init__(self, device=None, conf: float = CONF_LOW, classes=(PERSON,)):
        self.model = YOLO(str(MODEL_PATH))
        self.device = device if device is not None else _default_device()
        self.conf = float(conf)
        self.classes = list(classes) if classes is not None else None
        self._lock = threading.Lock()  # one predictor: calls from several workers queue up

    def recognize(self, frame: np.ndarray):
        with self._lock:
            return self.model.predict(source=frame, device=self.device, save=False, half=False,
                                      conf=self.conf, classes=self.classes, verbose=False)

    def run_async(self, frames: list[Frame], classes=(PERSON,)):
        detections = []
        for frame in frames:
            res = self.recognize(frame.image)
            for r in res:
                objs = []
                for box in r.boxes:
                    class_id = int(box.cls[0])
                    if class_id not in classes:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    objs.append(Obj(x1, y1, x2, y2, class_id, float(box.conf[0])))
                detections.append(Frame(frame.id, frame.image, objs, frame.ts))
        return detections
