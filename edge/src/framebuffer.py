import numpy as np
import cv2
from collections import deque
from itertools import islice
import io
import av
import threading
from inference import Recognize
from data import Frame, Obj
from concurrent.futures import Future
import queue
import time
from fractions import Fraction

MIN_FPS, MAX_FPS = 1, 120

class FrameBuffer:
    def __init__(self,fps,queue_len_s,recognizer):
        self.current_frame = queue.Queue(maxsize=1)
        self.buffer = deque(maxlen=fps*queue_len_s)
        self.ite = -1
        self.fps = fps
        self.lock = threading.Lock()
        self.recognizer = recognizer
        self.last_frame_at = None  # time.monotonic() of the newest frame

    #Set the newest frame from the video source and add to queue
    def set_frame(self,frame_in: np.ndarray,fps):
        with self.lock:
            if fps and MIN_FPS <= fps <= MAX_FPS:
                self.fps = float(fps)
            self.ite +=1
            try:
                self.current_frame.get_nowait()
            except queue.Empty:
                pass
            self.last_frame_at = time.monotonic()
            self.current_frame.put(Frame(self.ite,frame_in,ts=time.time()))
            self.buffer.appendleft(cv2.imencode(".jpg",frame_in)[1])

    #Get the newest frame from the video source
    def get_frame(self,timeout):
        return self.current_frame.get(timeout=timeout)

    #Encoded frames first..last (inclusive) still held by the ring, oldest first
    def jpegs(self, first, last):
        with self.lock:
            oldest = self.ite - len(self.buffer) + 1
            return [(i, self.buffer[self.ite - i]) for i in range(max(first, oldest), min(last, self.ite) + 1)]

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
        clip = self.decode(detections_post_missing)
        print(f"finished running get_clip ({len(clip)} bytes)")
        return clip, detections_post_missing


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
            frames = []
            evicted = 0
            for m in missing_ids:
                index = self.ite - m
                if 0 <= index < len(self.buffer):
                    frames.append(Frame(m,self.buffer[index]))
                else:
                    evicted += 1
        if evicted:
            print(f"{evicted} missing frames already dropped from the buffer, clip will skip them")

        decoded_frames = []
        for f in frames:
            decoded_frames.append(Frame(f.id,cv2.imdecode(f.image,cv2.IMREAD_COLOR)))
        
        additional_detections = self.recognizer.run_async(decoded_frames)

        combined = sorted(detections+additional_detections, key=lambda f: f.id)

        return combined

    #Encode frames into an in-memory H.264 mp4 and return its bytes
    def decode(self,frames: list[Frame]) -> bytes:
        h, w = frames[0].image.shape[:2]
        buf = io.BytesIO()
        with av.open(buf, mode="w", format="mp4") as container:
            stream = container.add_stream("h264", rate=Fraction(self.fps).limit_denominator(1001))
            stream.width = w - (w % 2)  #yuv420p requires even dimensions
            stream.height = h - (h % 2)
            stream.pix_fmt = "yuv420p"
            for f in self.paint_objs(frames):
                img = f.image[:stream.height, :stream.width]
                vf = av.VideoFrame.from_ndarray(img, format="bgr24")
                for packet in stream.encode(vf):
                    container.mux(packet)
            #Flush remaining packets from the encoder
            for packet in stream.encode():
                container.mux(packet)
        return buf.getvalue()

    def paint_objs(self,frames: list[Frame]):
        painted_frames = []
        for frame in frames:
            im = frame.image.copy()
            for obj in frame.objs:
                cv2.rectangle(im,(int(obj.x1),int(obj.y1)),(int(obj.x2),int(obj.y2)), color=(255,0,0),thickness=1)
            painted_frames.append(Frame(frame.id,im,frame.objs))
        return painted_frames
