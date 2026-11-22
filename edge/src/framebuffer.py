import numpy as np
import cv2
from collections import deque
from itertools import islice
import uuid
import threading
from inference import Recognize
from data import Frame, Obj
from concurrent.futures import Future
import queue

class FrameBuffer:
    def __init__(self,fps,queue_len_s,recognizer):
        self.current_frame = queue.Queue(maxsize=1)
        self.buffer = deque(maxlen=fps*queue_len_s)
        self.ite = -1
        self.fps = fps
        self.lock = threading.Lock()
        self.recognizer = recognizer

    #Set the newest frame from the video source and add to queue
    def set_frame(self,frame_in: np.ndarray,fps):
        with self.lock:
            self.fps = int(fps)
            self.ite +=1
            try:
                self.current_frame.get_nowait()
            except queue.Empty:
                pass
            self.current_frame.put(Frame(self.ite,frame_in))
            self.buffer.appendleft(cv2.imencode(".jpg",frame_in)[1])

    #Get the newest frame from the video source
    def get_frame(self,timeout):
        return self.current_frame.get(timeout=timeout)

    #Generate clip from frames 
    def get_clip(self,detections: list[Frame]):
        print("running get_clip...")
        clip_start = detections[0]
        clip_end = detections[len(detections)-1]
        total_frames_received = clip_end.id - clip_start.id + 1
        total_frames_processed = len(detections)
        missing = total_frames_received - total_frames_processed
        print(f"Missed {missing} frames..")
        detections_post_missing = detections
        #If frame are missing, frab them from deque and run the model on each frame
        if(missing > 0):
            detections_post_missing = self.get_missing(detections)
        self.decode(detections_post_missing)
        print("finished running get_clip")
        return True


    #Get missing frames from buffer and run model on these to fill the gaps
    def get_missing(self,detections: list[Frame]):
        clip_start_id = detections[0].id
        clip_end_id = detections[len(detections)-1].id
        missing_ids = []
        expected_id = clip_start_id
        for det in detections:
            if(expected_id==det.id):
                expected_id+=1
            else:
                diff = det.id-expected_id
                if(diff>1):
                    for i in range(expected_id,det.id):
                        missing_ids.append(i)
                    expected_id = det.id+1
                else:
                    missing_ids.append(expected_id)
                    expected_id=det.id+1

        with self.lock:
            clip_index_end_on_queue = self.ite - clip_end_id
            frames = []
            for m in missing_ids:
                missing_index_on_queue = clip_end_id - m + clip_index_end_on_queue
                frames.append(Frame(m,self.buffer[missing_index_on_queue]))

        decoded_frames = []
        for f in frames:
            decoded_frames.append(Frame(f.id,cv2.imdecode(f.image,cv2.IMREAD_COLOR)))
        
        additional_detections = self.recognizer.run_async(decoded_frames)

        combined = sorted(detections+additional_detections, key=lambda f: f.id)

        return combined

    def decode(self,frames: list[Frame]):
        h, w = frames[0].image.shape[:2]
        clip_name = uuid.uuid4()
        out = cv2.VideoWriter(f"out-{clip_name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        frames_painted = self.paint_objs(frames)
        for f in frames_painted:
            out.write(f.image)
        out.release()
        return True

    def paint_objs(self,frames: list[Frame]):
        painted_frames = []
        for frame in frames:
            im = frame.image.copy()
            for obj in frame.objs:
                cv2.rectangle(im,(int(obj.x1),int(obj.y1)),(int(obj.x2),int(obj.y2)), color=(255,0,0),thickness=1)
            painted_frames.append(Frame(frame.id,im,frame.objs))
        return painted_frames
