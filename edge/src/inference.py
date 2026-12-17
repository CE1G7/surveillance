"""Process-wide YOLO person detector built on ``ultralytics.YOLO.predict()``."""
import logging
import os
import threading
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"  # must be set before importing Ultralytics

import numpy as np  # noqa: E402

from data import Frame  # noqa: E402
from tracking import CONF_LOW, PERSON, Detections  # noqa: E402

log = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "yolo26m.pt"
REFERENCE_IMGSZ = 640


def _default_factory(path: Path):
    from ultralytics import YOLO

    return YOLO(str(path), task="detect")


class Detector:
    """Thread-safe wrapper around ``YOLO.predict()`` for ``.pt`` and ``.engine`` models."""

    def __init__(self, model_path=None, *, device=None, imgsz=None, conf=None, iou=None, max_det=None,
                 classes=(PERSON,), half=None, fallback="env", batch_max=None, model_factory=None,
                 environ=None):
        env = os.environ if environ is None else environ
        self.device = (device if device is not None else env.get("EDGE_DEVICE")) or None
        self.conf = float(conf if conf is not None else (env.get("EDGE_CONF_LOW") or CONF_LOW))
        self.iou = float(iou if iou is not None else (env.get("EDGE_NMS_IOU") or 0.5))
        self.max_det = max(1, int(max_det if max_det is not None else (env.get("EDGE_MAX_DET") or 300)))
        self.classes = None if classes is None else [int(c) for c in classes]
        self._half_cfg = bool(half) if half is not None else env.get("EDGE_HALF", "0").strip().lower() in ("1", "true", "yes")
        self._batch_cfg = max(1, int(batch_max if batch_max is not None else (env.get("EDGE_BATCH_MAX") or 4)))
        raw_imgsz = env.get("EDGE_IMGSZ") if imgsz is None else imgsz
        self._imgsz_cfg = None if raw_imgsz in (None, "") else int(raw_imgsz)
        self._factory = model_factory or _default_factory
        self._lock = threading.Lock()
        self.fallback = None

        primary = Path(model_path or env.get("EDGE_MODEL_PATH") or MODEL_PATH)
        if fallback == "env":
            fb = env.get("EDGE_MODEL_FALLBACK")
            fb = str(MODEL_PATH) if fb is None else (None if fb.strip().lower() in ("", "none", "off", "0") else fb)
        else:
            fb = fallback
        fb_path = Path(fb) if fb else None

        try:
            self._load(primary, self._imgsz_cfg, self._half_cfg)
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
            if fb_path is None or fb_path.resolve() == primary.resolve():
                log.error("inference: model %s failed (%s); no fallback configured", primary, reason)
                raise
            log.error("inference: model %s failed (%s); FALLBACK to %s (FP32 at %d)",
                      primary, reason, fb_path, REFERENCE_IMGSZ)
            self.fallback = {"active": True, "rejected": str(primary), "reason": reason, "model": str(fb_path)}
            self._load(fb_path, REFERENCE_IMGSZ, False)

    def _run_predict(self, model, chunk, is_engine: bool, extra: dict):
        return model.predict(
            source=chunk, device=self.device, conf=self.conf, iou=self.iou,
            classes=self.classes, max_det=self.max_det, rect=not is_engine,
            verbose=False, **extra,
        )

    def _load(self, path: Path, imgsz, half: bool) -> None:
        if not path.exists():
            raise FileNotFoundError(f"model file does not exist: {path}")
        is_engine = path.suffix == ".engine"
        model = self._factory(path)
        extra = {}
        if not is_engine:
            extra["imgsz"] = int(imgsz) if imgsz is not None else REFERENCE_IMGSZ
            if half:
                extra["quantize"] = 16
        elif imgsz is not None:
            extra["imgsz"] = int(imgsz)

        self._run_predict(model, [np.zeros((64, 64, 3), dtype=np.uint8)], is_engine, extra)

        pred = getattr(model, "predictor", None)
        if is_engine:
            eng_batch = getattr(getattr(pred, "model", None), "batch", None)
            self.batch_max = int(eng_batch) if isinstance(eng_batch, int) and eng_batch > 0 else self._batch_cfg
            pred_imgsz = getattr(pred, "imgsz", None)
            self.imgsz = (int(imgsz) if imgsz is not None
                          else [int(v) for v in pred_imgsz] if isinstance(pred_imgsz, (list, tuple))
                          else int(pred_imgsz) if pred_imgsz is not None else None)
        else:
            self.batch_max, self.imgsz = self._batch_cfg, extra["imgsz"]

        self.path, self.model, self.is_engine = path, model, is_engine
        self.half, self._extra = bool(half and not is_engine), extra

    def predict_batch(self, images) -> list[Detections]:
        images = list(images)
        if not images:
            return []
        with self._lock:
            out: list[Detections] = []
            for start in range(0, len(images), self.batch_max):
                results = self._run_predict(self.model, images[start:start + self.batch_max], self.is_engine, self._extra)
                out.extend(Detections.from_boxes(getattr(r, "boxes", None)) for r in results)
            return out

    def recognize(self, image) -> Detections:
        return self.predict_batch([image])[0]

    run = recognize

    def run_async(self, frames: list, classes=(PERSON,)) -> list[Frame]:
        dets = self.predict_batch([f.image for f in frames])
        return [
            Frame(f.id, f.image, [d.obj(i) for i in range(len(d)) if int(d.cls[i]) in classes], f.ts)
            for f, d in zip(frames, dets)
        ]

    def info(self) -> dict:
        return {"model": str(self.path), "imgsz": self.imgsz, "batch_max": self.batch_max, "fallback": self.fallback}


Recognize = Detector
