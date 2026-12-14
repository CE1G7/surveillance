import os
import threading

import cv2

from framebuffer import FrameBuffer

# Makes OpenCV's FFmpeg backend act as the RTMP server instead of a client.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "listen;1"


# shortcut: FFmpeg listen mode accepts one publisher at a time; run mediamtx/nginx-rtmp if multiple drones must stream at once.
class RTMPServer:
    def __init__(self, framebuffer: FrameBuffer, url: str = "rtmp://0.0.0.0:1935/live/stream"):
        self.framebuffer = framebuffer
        self.url = url
        self.fps = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self._stop = threading.Event()

    def start(self):
        self.thread.start()

    def stop(self, timeout=None):
        # A blocked open/read cannot be interrupted: wait at most `timeout`, the thread is a daemon.
        self._stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout)

    def run(self):
        # Re-listen after a publisher disconnects or the open times out (~30s with no publisher).
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            self.fps = cap.get(cv2.CAP_PROP_FPS)
            if cap.isOpened():
                # A new publisher is a new stream epoch: open recordings of the
                # previous connection are sealed instead of spanning the cut.
                self.framebuffer.new_epoch()
            while cap.isOpened() and not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                pos = cap.get(cv2.CAP_PROP_POS_MSEC)
                self.framebuffer.set_frame(frame, self.fps, pts=pos / 1000 if pos and pos > 0 else None)
            cap.release()
