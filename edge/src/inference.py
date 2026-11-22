from ultralytics import YOLO
import cv2
import numpy as np
from data import Frame, Obj
class Recognize:
    def __init__(self):
        self.model = YOLO("models/yolo26m.pt") #model fetched from huggingface

    def recognize(self,frame: np.ndarray):
        results = self.model.predict(source=frame,device=0,save=True,half=False)
        return results

    def run_async(self, frames: list[Frame]):
            detections = []
            for frame in frames:
                res = self.recognize(frame.image)
                for r in res:
                    objs = []
                    for box in r.boxes:
                        x1,y1,x2,y2 = box.xyxy[0].tolist()
                        class_id = int(box.cls[0])
                        objs.append(Obj(x1,y1,x2,y2,class_id))
                    det_frame = Frame(frame.id,frame.image,objs)
                    detections.append(det_frame)
            return detections
