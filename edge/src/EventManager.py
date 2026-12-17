import base64
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import cv2

from data import Frame, Obj
from detection_config import AppliedConfig
from eventemitter import EventEmitter
from framebuffer import FrameBuffer
from heartbeat import Heartbeat

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StartedEvent:
    """An event already handed to the emitter; its clip follows when the episode ends."""
    id: uuid.UUID
    body: dict  # kept so the clip can be buffered together with its event if the API is down


class EventManager:
    """Two phases per event: the alert with a snapshot as soon as a person is confirmed,
    then the clip for the same event id once the person has gone."""

    def __init__(self, eventemitter: EventEmitter, heartbeat: Heartbeat):
        self.eventemitter = eventemitter
        self.heartbeat = heartbeat

    def event_started(self, detections: list[Frame], camera_id: int,
                      *, config: AppliedConfig | None = None) -> StartedEvent | None:
        """Queue the alert for the frames seen so far. None if it could not be built."""
        try:
            best_frame, best = _best_detection(detections)
            event = {
                "camera_id": camera_id,
                "detected_at": _iso(detections[0].ts),
                "confidence": _clamp(best.conf if best.conf is not None else 0.0),
                "bbox": _normalised_bbox(best, best_frame.image),
                "zone_id": None,  # the edge does no zone test yet
                "config_version": config.version if config is not None else self.heartbeat.config_version,
                "snapshot_base64": _snapshot(best_frame, best),
            }
            started = StartedEvent(uuid.uuid4(), event)
            self.eventemitter.submit_event(started.id, started.body)
            return started
        except Exception:
            log.exception("alert for frames %s failed and was not sent", _frame_ids(detections))
            return None

    def event_finished(self, started: StartedEvent, detections: list[Frame], framebuffer: FrameBuffer,
                       *, config: AppliedConfig | None = None):
        """Build the clip of the whole episode and queue it for the event sent earlier."""
        try:
            threshold = config.detection.confidence_threshold if config is not None else None
            options = {} if threshold is None else {"confidence_threshold": threshold}
            clip, _ = framebuffer.get_clip(detections=detections, **options)
            self.eventemitter.submit_clip(started.id, started.body, clip)
        except Exception:
            log.exception("clip for event %s (frames %s) failed and was not sent", started.id, _frame_ids(detections))


def _frame_ids(detections: list[Frame]) -> str:
    return f"{detections[0].id}-{detections[-1].id}" if detections else "empty"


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
