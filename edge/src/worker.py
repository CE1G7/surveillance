from inference import Recognize
from framebuffer import FrameBuffer
from framebuffer import Frame, Obj
from EventManager import EventManager
from streaming import RTMPServer
import threading
import queue

MAX_FRAMES_WITHOUT_PERSON = 20
MAX_STALE_TIMEOUTS = 10


class Worker:
    def __init__(self, eventmanager: EventManager, camera_id: int, rtmp_url: str,
                 recognizer: Recognize | None = None, framebuffer: FrameBuffer | None = None):
        self.recognizer = recognizer or Recognize()
        self.framebuffer = framebuffer or FrameBuffer(24,30,Recognize())
        self.rtmp_server = RTMPServer(self.framebuffer,rtmp_url)
        self.eventmanager = eventmanager
        self.thread = threading.Thread(target=self._run)
        self._stop = threading.Event()
        self.detections = []
        self.steps_since_valid_detection = 0
        self.stale_count = 0
        self.camera_id = camera_id

    def start(self):
        self.thread.start()
        self.rtmp_server.start()

    def stop(self):
        self._stop.set()
        self.rtmp_server.stop()
        self.thread.join()
        if self.detections:
            detections, self.detections = self.detections, []
            self.eventmanager.event_detection(detections,self.framebuffer,self.camera_id)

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
        threading.Thread(target=self.eventmanager.event_detection, args=(self.detections,self.framebuffer,self.camera_id),daemon=True).start()
        self.detections = []
        self.steps_since_valid_detection = 0
        self.stale_count = 0