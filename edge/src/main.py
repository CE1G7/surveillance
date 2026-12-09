import logging
import os
import sys

from framebuffer import FrameBuffer
from inference import Recognize
from worker import Worker
from streaming import RTMPServer
from eventemitter import EdgeApi, EventEmitter
from heartbeat import Heartbeat
from EventManager import EventManager


def require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"{name} is not set (see .env.example)")
    return value


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    api = EdgeApi(require("API_URL"), require("EDGE_API_KEY"))
    camera_id = os.environ.get("CAMERA_ID")

    recognizer = Recognize()
    gap_recognizer = Recognize()
    frame_buffer = FrameBuffer(24,30,gap_recognizer)
    heartbeat = Heartbeat(api, frame_buffer,
                          camera_id=int(camera_id) if camera_id else None,
                          interval_s=float(os.environ.get("HEARTBEAT_SECONDS", 30)))
    event_manager = EventManager(frame_buffer, EventEmitter(api), heartbeat)
    rtmp_server = RTMPServer(frame_buffer)
    worker = Worker(recognizer=recognizer,framebuffer=frame_buffer,eventmanager=event_manager)
    heartbeat.start()
    rtmp_server.start()
    worker.start()


if __name__ == "__main__":
    main()
