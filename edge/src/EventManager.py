from data import Frame
from framebuffer import FrameBuffer
from eventemitter import EventEmitter
import logging

log = logging.getLogger(__name__)


class EventManager:
    def __init__(self, framebuffer: FrameBuffer, eventemitter: EventEmitter):
        self.framebuffer = framebuffer
        self.eventemitter = eventemitter

    def event_detection(self, detections: list[Frame]):
        try:
            self.send_event(detections)
        except Exception:
            ids = f"{detections[0].id}-{detections[-1].id}" if detections else "empty"
            log.exception("event for frames %s failed and was not sent", ids)

    def send_event(self, detections: list[Frame]):
        clip, frames = self.framebuffer.get_clip(detections=detections)
        data = {
            "type": "person",
            "start_frame": frames[0].id,
            "end_frame": frames[-1].id,
            "fps": self.framebuffer.fps,
            "frames": [f.to_dict() for f in frames],
        }
        self.eventemitter.emit(data, clip)
