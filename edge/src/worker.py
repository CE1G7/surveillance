from inference import Recognize
from framebuffer import FrameBuffer
from framebuffer import Frame, Obj
from EventManager import EventManager
import threading
import queue
import requests
import time
import cv2

MAX_FRAMES_WITHOUT_PERSON = 20
MAX_STALE_TIMEOUTS = 10


class Worker:
    def __init__(self,recognizer: Recognize, framebuffer: FrameBuffer, eventmanager: EventManager):
        self.recognizer = recognizer
        self.framebuffer = framebuffer
        self.eventmanager = eventmanager
        self.thread = threading.Thread(target=self._run)
        self._stop = threading.Event()
        self.detections = []
        self.steps_since_valid_detection = 0
        self.stale_count = 0

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join()
        if self.detections:
            detections, self.detections = self.detections, []
            self.eventmanager.event_detection(detections)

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
                print("stale frame...")
                print(len(self.detections))
                continue
            self.stale_count = 0
            self.process(frame)

    def process(self, frame: Frame):
        objs = []
        for r in self.recognizer.recognize(frame.image) or []:
            for box in r.boxes:
                bcls = int(box.cls[0])
                if bcls == 0:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    objs.append(Obj(x1, y1, x2, y2, bcls, float(box.conf[0])))
        if objs:
            self.steps_since_valid_detection = 0
            self.detections.append(Frame(frame.id, frame.image, objs, frame.ts))
        else:
            self.steps_since_valid_detection += 1


    def flush(self):
        threading.Thread(target=self.eventmanager.event_detection, args=(self.detections,),daemon=True).start()
        self.detections = []
        self.steps_since_valid_detection = 0
        self.stale_count = 0