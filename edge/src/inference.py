"""Process-wide YOLO person detector built on ``ultralytics.YOLO.predict()``."""
import logging
import os
import threading
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"  # must be set before importing Ultralytics

import numpy as np  # noqa: E402

from tracking import CONF_LOW, PERSON, Detections  # noqa: E402

log = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "yolo26m.pt"
REFERENCE_IMGSZ, NMS_IOU, MAX_DET = 640, 0.5, 300


def _default_factory(path: Path):
    from ultralytics import YOLO
    return YOLO(str(path), task="detect")


class Detector:
    """Thread-safe wrapper around ``YOLO.predict()`` for ``.pt`` and ``.engine`` models."""

    def __init__(self, model_path=None, *, device=None, imgsz=None, conf=None, classes=(PERSON,),
                 half=None, fallback="env", model_factory=None, environ=None):
        env = os.environ if environ is None else environ
        self.device = (device if device is not None else env.get("EDGE_DEVICE")) or None
        self.conf = float(conf if conf is not None else (env.get("EDGE_CONF_LOW") or CONF_LOW))
        self.classes = None if classes is None else [int(c) for c in classes]
        half_cfg = bool(half) if half is not None else env.get("EDGE_HALF", "0").strip().lower() in ("1", "true", "yes")
        raw_imgsz = env.get("EDGE_IMGSZ") if imgsz is None else imgsz
        imgsz_cfg = None if raw_imgsz in (None, "") else int(raw_imgsz)
        self._factory, self._lock, self.fallback = model_factory or _default_factory, threading.Lock(), None

        primary = Path(model_path or env.get("EDGE_MODEL_PATH") or MODEL_PATH)
        if fallback == "env":
            fb = env.get("EDGE_MODEL_FALLBACK")
            fb = str(MODEL_PATH) if fb is None else (None if fb.strip().lower() in ("", "none", "off", "0") else fb)
        else:
            fb = fallback
        fb_path = Path(fb) if fb else None

        try:
            self._load(primary, imgsz_cfg, half_cfg)
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
            if fb_path is None or fb_path.resolve() == primary.resolve():
                log.error("inference: model %s failed (%s); no fallback configured", primary, reason)
                raise
            log.error("inference: model %s failed (%s); FALLBACK to %s (FP32 at %d)", primary, reason, fb_path, REFERENCE_IMGSZ)
            self.fallback = {"active": True, "rejected": str(primary), "reason": reason, "model": str(fb_path)}
            self._load(fb_path, REFERENCE_IMGSZ, False)

    def _predict(self, model, image, is_engine: bool, extra: dict):
        return model.predict(source=[image], device=self.device, conf=self.conf, iou=NMS_IOU,
                             classes=self.classes, max_det=MAX_DET, rect=not is_engine, verbose=False, **extra)

    def _load(self, path: Path, imgsz, half: bool) -> None:
        if not path.exists():
            raise FileNotFoundError(f"model file does not exist: {path}")
        is_engine, model = path.suffix == ".engine", self._factory(path)
        extra = {}
        if not is_engine:
            extra["imgsz"] = int(imgsz) if imgsz is not None else REFERENCE_IMGSZ
            if half:
                extra["quantize"] = 16
        elif imgsz is not None:
            extra["imgsz"] = int(imgsz)
        self._predict(model, np.zeros((64, 64, 3), dtype=np.uint8), is_engine, extra)
        pred_imgsz = getattr(getattr(model, "predictor", None), "imgsz", None)
        self.imgsz = (extra["imgsz"] if not is_engine
                      else int(imgsz) if imgsz is not None
                      else [int(v) for v in pred_imgsz] if isinstance(pred_imgsz, (list, tuple))
                      else int(pred_imgsz) if pred_imgsz is not None else None)
        self.path, self.model, self.is_engine, self.half, self._extra = path, model, is_engine, bool(half and not is_engine), extra

    def recognize(self, image) -> Detections:
        with self._lock:
            results = self._predict(self.model, image, self.is_engine, self._extra)
        return Detections.from_boxes(getattr(results[0], "boxes", None)) if results else Detections.empty()

    def info(self) -> dict:
        return {"model": str(self.path), "imgsz": self.imgsz, "fallback": self.fallback}
