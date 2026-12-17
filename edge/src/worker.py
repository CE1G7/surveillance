from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING
import numpy as np
from data import Camera, Frame, Obj
from detection_config import AppliedConfig
from framebuffer import FrameBuffer
from streaming import RTMPServer, RTSPClient
import cv2
if TYPE_CHECKING:
    from EventManager import EventManager
    from inference import Recognize

MAX_FRAMES_WITHOUT_PERSON = 20
MAX_STALE_TIMEOUTS = 10
DEFAULT_CONFIG = AppliedConfig()
IOU_THRESHOLD = 0.05

class Worker:
    def __init__(self, eventmanager: EventManager, camera: Camera,
                 recognizer: Recognize | None = None, framebuffer: FrameBuffer | None = None,
                 get_config: Callable[[], AppliedConfig] | None = None):
        if recognizer is None or framebuffer is None:
            from inference import Recognize

            recognizer = recognizer if recognizer is not None else Recognize()
            framebuffer = framebuffer if framebuffer is not None else FrameBuffer(24, 30, Recognize())
        self.recognizer = recognizer
        self.framebuffer = framebuffer
        self.camera = camera
        self.source = (RTSPClient(framebuffer, camera.rtsp_url) if camera.rtsp_url else
                       RTMPServer(framebuffer, "rtmp://0.0.0.0:1935/live/stream"))
        self.source.camera_name = camera.name
        self.eventmanager = eventmanager
        self.thread = threading.Thread(target=self._run)
        self._stop = threading.Event()
        self.detections = []
        self.steps_since_valid_detection = 0
        self.stale_count = 0
        self.get_config = get_config
        self.event_config = DEFAULT_CONFIG
        self.event_started_at = 0.0
        self.last_event_started_at = float("-inf")

    def update_camera(self, camera: Camera):
        """Swap in new settings for the same stream; a changed rtsp_url needs a new Worker."""
        self.camera = camera
        self.source.camera_name = camera.name

    def start(self):
        self.thread.start()
        self.source.start()

    def stop(self):
        self._stop.set()
        self.source.stop()
        self.thread.join()
        self.flush(background=False)

    def _should_flush(self) -> bool:
        if not self.detections:
            return False
        return (self.steps_since_valid_detection > MAX_FRAMES_WITHOUT_PERSON
                or self.stale_count > MAX_STALE_TIMEOUTS)

    def _run(self):
        while not self._stop.is_set():
            if self._should_flush():
                self.flush()
            try:
                frame = self.framebuffer.get_frame(timeout=1)
            except queue.Empty:
                self.stale_count += 1
                continue
            self.stale_count = 0
            self.process(frame)

    def process(self, frame: Frame):
        config = self.get_config() if self.get_config is not None else DEFAULT_CONFIG
        if self.detections and config.detection != self.event_config.detection:
            self.flush()
        threshold = config.detection.confidence_threshold
        options = {"zone":self.camera.zones[0]} if threshold is None else {"confidence_threshold": threshold, "zone":self.camera.zones[0]}
        objs = []
        for r in self.recognizer.recognize(frame.image, **options) or []:
            for box in r.boxes:
                bcls = int(box.cls[0])
                confidence = float(box.conf[0])
                xn1,yn1,xn2,yn2 = box.xyxyn[0].tolist()
                if bcls == 0 and (threshold is None or confidence >= threshold) and self.within_roi(xn1,yn1,xn2,yn2,self.camera.zones.polygon):
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    objs.append(Obj(x1, y1, x2, y2, bcls, confidence))
        if objs:
            if not self.detections:
                self.event_started_at = time.monotonic()
                self.event_config = config
            self.steps_since_valid_detection = 0
            self.detections.append(Frame(frame.id, frame.image, objs, frame.ts))
        else:
            self.steps_since_valid_detection += 1

    # is the subject within the roi:
    def within_roi(self,xn1: float, yn1: float, xn2: float, yn2: float, zone: list[float]):
        # define the subj polygon as np array
        subj_polygon = np.array([xn1,yn1],[xn2,yn1],[xn2,yn2],[xn1,yn2],dtype=np.float32)
        # define the zone polygon as np array
        zone_polygon = np.array(zone,dtype=np.ndarray) 
        # use opencv to find the intersection between the two polygons
        intersection, _ = cv2.intersectConvexConvex(subj_polygon,zone_polygon)
        # find the area of the zone
        zone_area = cv2.contourArea(zone_polygon)
        #find the area of the subject
        subj_area = cv2.contourArea(subj_polygon)

        union = zone_area + subj_area - intersection

        return (intersection / union) > IOU_THRESHOLD


    def flush(self, *, background: bool = True):
        detections, self.detections = self.detections, []
        self.steps_since_valid_detection = 0
        self.stale_count = 0
        config = self.event_config
        if len(detections) < config.detection.min_frames:
            return
        if self.event_started_at - self.last_event_started_at < config.detection.cooldown_seconds:
            return
        self.last_event_started_at = self.event_started_at
        args = (detections, self.framebuffer, self.camera.id)
        if background:
            threading.Thread(target=self.eventmanager.event_detection, args=args, kwargs={"config": config}, daemon=True).start()
        else:
            self.eventmanager.event_detection(*args, config=config)
