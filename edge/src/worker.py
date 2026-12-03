from inference import Recognize
from framebuffer import FrameBuffer
from framebuffer import Frame, Obj
from EventManager import EventManager
import threading
import queue
import requests
import time
import cv2
class Worker:
    def __init__(self,recognizer: Recognize, framebuffer: FrameBuffer, eventmanager: EventManager):
        self.recognizer = recognizer
        self.framebuffer = framebuffer
        self.eventmanager = eventmanager
        self.thread = threading.Thread(target=self._run)
        self._stop = threading.Event()
        self.detections = []
        self.steps_since_valid_detection = 0

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join()

    def _run(self):
        stale_count = 0
        while not self._stop.is_set():
            if(self.steps_since_valid_detection>20 and len(self.detections)>1 or stale_count>10 and len(self.detections)>1):
                self.flush()
            try:
                frame = self.framebuffer.get_frame(timeout=1)
            except queue.Empty:
                stale_count+=1
                print("stale frame...")
                print(len(self.detections))
                continue
            results = self.recognizer.recognize(frame.image)
            if(results):
                for r in results:
                    objs = []
                    for box in r.boxes:
                        bcls = int(box.cls[0])
                        if(bcls == 0):
                            x1,y1,x2,y2 = box.xyxy[0].tolist()
                            objs.append(Obj(x1,y1,x2,y2,bcls))
                    if(len(objs)==0):
                        self.steps_since_valid_detection +=1
                        continue
                    self.detections.append(Frame(frame.id,frame.image,objs))


    def flush(self):
        threading.Thread(target=self.eventmanager.event_detection, args=(self.detections,),daemon=True).start()
        self.detections = []
        self.steps_since_valid_detection = 0