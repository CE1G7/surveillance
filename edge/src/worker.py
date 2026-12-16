from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from data import Frame, Obj
from detection_config import AppliedConfig
from framebuffer import FrameBuffer
from streaming import RTMPServer, RTSPClient

if TYPE_CHECKING:
    from EventManager import EventManager
    from inference import Recognize

MAX_FRAMES_WITHOUT_PERSON = 20
MAX_STALE_TIMEOUTS = 10
DEFAULT_CONFIG = AppliedConfig()


class Worker:
    def __init__(self, eventmanager: EventManager, camera_id: int, rtsp_url: str | None,
                 recognizer: Recognize | None = None, framebuffer: FrameBuffer | None = None,
                 get_config: Callable[[], AppliedConfig] | None = None):
        if recognizer is None or framebuffer is None:
            from inference import Recognize

            recognizer = recognizer if recognizer is not None else Recognize()
            framebuffer = framebuffer if framebuffer is not None else FrameBuffer(24, 30, Recognize())
        self.recognizer = recognizer
        self.framebuffer = framebuffer
        self.rtsp_url = rtsp_url
        self.source = (RTSPClient(framebuffer, rtsp_url) if rtsp_url else
                       RTMPServer(framebuffer, "rtmp://0.0.0.0:1935/live/stream"))
        self.eventmanager = eventmanager
        self.thread = threading.Thread(target=self._run)
        self._stop = threading.Event()
        self.detections = []
        self.steps_since_valid_detection = 0
        self.stale_count = 0
        self.camera_id = camera_id
        self.get_config = get_config
        self.event_config = DEFAULT_CONFIG
        self.event_started_at = 0.0
        self.last_event_started_at = float("-inf")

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
        options = {} if threshold is None else {"confidence_threshold": threshold}
        objs = []
        for r in self.recognizer.recognize(frame.image, **options) or []:
            for box in r.boxes:
                bcls = int(box.cls[0])
                confidence = float(box.conf[0])
                if bcls == 0 and (threshold is None or confidence >= threshold):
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
        args = (detections, self.framebuffer, self.camera_id)
        if background:
            threading.Thread(target=self.eventmanager.event_detection, args=args, kwargs={"config": config}, daemon=True).start()
        else:
            self.eventmanager.event_detection(*args, config=config)
