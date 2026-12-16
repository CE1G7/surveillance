import logging
import os
import threading
from urllib.parse import urlsplit

import av
import cv2

from framebuffer import FrameBuffer

# Makes OpenCV's FFmpeg backend act as the RTMP server instead of a client.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "listen;1"
log = logging.getLogger(__name__)


class VideoSource:
    retry_delays = (2,)

    def __init__(self, framebuffer: FrameBuffer, url: str):
        self.camera_name = ""
        self.framebuffer = framebuffer
        self.url = url
        parsed = urlsplit(url)
        self.log_url = parsed._replace(netloc=parsed.netloc.rsplit("@", 1)[-1], query="", fragment="").geturl()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self._stop = threading.Event()
        self._retry_index = 0

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join()

    def run(self):
        while not self._stop.is_set():
            try:
                self.receive()
            except (av.error.FFmpegError, OSError, ValueError, cv2.error) as error:
                # FFmpeg errors can include the camera's credentials.
                log.warning("Camera %r unavailable at %s (%s); retrying in %ds",
                            self.camera_name, self.log_url, type(error).__name__,
                            self.retry_delays[self._retry_index])
            if self._stop.wait(self.retry_delays[self._retry_index]):
                break
            self._retry_index = min(self._retry_index + 1, len(self.retry_delays) - 1)


class RTSPClient(VideoSource):
    retry_delays = (5, 10, 30, 60)

    def receive(self):
        # PyAV keeps the pull connection independent of OpenCV's RTMP listen mode.
        with av.open(self.url, format="rtsp", options={"rtsp_transport": "tcp"}, timeout=(5, 5)) as stream:
            if not stream.streams.video:
                raise ValueError("no video stream")
            fps = stream.streams.video[0].average_rate
            for frame in stream.decode(video=0):
                if self._stop.is_set():
                    break
                self.framebuffer.set_frame(frame.to_ndarray(format="bgr24"), fps)
                self._retry_index = 0


class RTMPServer(VideoSource):
    def receive(self):
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            while cap.isOpened() and not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                self.framebuffer.set_frame(frame, fps)
        finally:
            cap.release()
