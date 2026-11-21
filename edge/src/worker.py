from inference import Recognize
from framebuffer import FrameBuffer
from framebuffer import Frame, Obj
import threading
import requests
import cv2
class Worker:
    def __init__(self,recognizer: Recognize, framebuffer: FrameBuffer):
        self.recognizer = recognizer
        self.framebuffer = framebuffer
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
        prev_frame = -1
        while not self._stop.is_set():
            frame = self.framebuffer.get_frame()
            if frame is None:
                print("No frame in buffer. Sleeping for 3...")
                self._stop.wait(3)
                continue
            if(self.steps_since_valid_detection>10 and len(self.detections)>0 or prev_frame == frame.id and len(self.detections)>0):
                self.flush()
            if frame.id == prev_frame:
                print("Stale frame. Sleeping for 10...")
                self._stop.wait(10)
                continue
            prev_frame = frame.id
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
        threading.Thread(target=self.framebuffer.get_clip, args=(self.detections,),daemon=True).start()
        self.detections = []
        self.steps_since_valid_detection = 0