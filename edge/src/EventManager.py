import base64
import logging
import uuid
from datetime import datetime, timezone

import cv2

from data import Frame, Obj
from detection_config import AppliedConfig
from eventemitter import EventEmitter
from framebuffer import FrameBuffer
from heartbeat import Heartbeat

log = logging.getLogger(__name__)


class EventManager:
    def __init__(self, eventemitter: EventEmitter, heartbeat: Heartbeat):
        self.eventemitter = eventemitter
        self.heartbeat = heartbeat  

    def event_detection(self, detections: list[Frame], framebuffer: FrameBuffer, camera_id: int,
                        *, config: AppliedConfig | None = None):
        try:
            self.send_event(detections, framebuffer, camera_id, config=config)
        except Exception:
            ids = f"{detections[0].id}-{detections[-1].id}" if detections else "empty"
            log.exception("event for frames %s failed and was not sent", ids)

    #Build the clip in memory and send it with the event to the API
    def send_event(self, detections: list[Frame], framebuffer: FrameBuffer, camera_id: int,
                   *, config: AppliedConfig | None = None):
        best_frame, best = _best_detection(detections)
        threshold = config.detection.confidence_threshold if config is not None else None
        options = {} if threshold is None else {"confidence_threshold": threshold}
        clip, _ = framebuffer.get_clip(detections=detections, **options)
        event = {
            "camera_id": camera_id,
            "detected_at": _iso(detections[0].ts),
            "confidence": _clamp(best.conf if best.conf is not None else 0.0),
            "bbox": _normalised_bbox(best, best_frame.image),
            "zone_id": None,  # the edge does no zone test yet
            "config_version": config.version if config is not None else self.heartbeat.config_version,
            "snapshot_base64": _snapshot(best_frame, best),
        }
        self.eventemitter.emit(uuid.uuid4(), event, clip)


def _best_detection(detections: list[Frame]) -> tuple[Frame, Obj]:
    """The most confident box across the event, and the frame it is in."""
    pairs = [(f, o) for f in detections for o in (f.objs or [])]
    if not pairs:
        raise ValueError("event has no detections")
    return max(pairs, key=lambda p: p[1].conf if p[1].conf is not None else -1)


def _iso(ts: float | None) -> str:
    moment = datetime.fromtimestamp(ts, timezone.utc) if ts is not None else datetime.now(timezone.utc)
    return moment.isoformat()


def _clamp(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


def _normalised_bbox(obj: Obj, image) -> dict:
    """Pixels -> 0..1 of the frame, top-left origin, as x/y/w/h."""
    h, w = image.shape[:2]
    x1, y1 = _clamp(obj.x1 / w), _clamp(obj.y1 / h)
    x2, y2 = _clamp(obj.x2 / w), _clamp(obj.y2 / h)
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}


def _snapshot(frame: Frame, obj: Obj) -> str:
    """JPEG of the best frame with its box drawn, base64 for the JSON body."""
    image = frame.image.copy()
    cv2.rectangle(image, (int(obj.x1), int(obj.y1)), (int(obj.x2), int(obj.y2)), color=(0, 0, 255), thickness=2)
    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("could not encode snapshot")
    return base64.b64encode(jpg.tobytes()).decode("ascii")
