from data import Frame
from framebuffer import FrameBuffer
from eventemitter import EventEmitter


class EventManager:
    def __init__(self, framebuffer: FrameBuffer, eventemitter: EventEmitter):
        self.framebuffer = framebuffer
        self.eventemitter = eventemitter

    #Build the clip in memory and send it with the event metadata
    def event_detection(self, detections: list[Frame]):
        #frames includes the gap-filled frames, so it matches the clip 1:1
        clip, frames = self.framebuffer.get_clip(detections=detections)
        data = {
            "type": "person",
            "start_frame": frames[0].id,
            "end_frame": frames[-1].id,
            "fps": self.framebuffer.fps,
            "frames": [f.to_dict() for f in frames],
        }
        self.eventemitter.emit(data, clip)
