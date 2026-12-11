import logging
import os
import sys

from framebuffer import FrameBuffer
from inference import Recognize
from worker import Worker
from streaming import RTMPServer
from eventbuffer import EventBuffer
from eventemitter import EdgeApi, EventEmitter
from heartbeat import Heartbeat
from EventManager import EventManager
from utils import require


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    edgeApi = EdgeApi(require("API_URL"),require("EDGE_API_KEY"))
    heartbeat = Heartbeat(edgeApi,{})
    event_buffer = EventBuffer(os.environ.get("EVENT_BUFFER_DIR", "event_buffer"), max_events=int(os.environ.get("EVENT_BUFFER_MAX", "200")))
    event_emitter = EventEmitter(edgeApi, event_buffer)
    event_emitter.start()
    event_manager = EventManager(event_emitter,heartbeat)
    drone_worker = Worker(eventmanager=event_manager, camera_id=2,rtmp_url="rtmp://0.0.0.0:1935/live/stream")
    #camera1_worker = Worker(eventmanager=event_manager, camera_id="cam1")
    #camera2_worker = Worker(eventmanager=event_manager, camera_id="cam2")
    workers = [drone_worker]
    heartbeat.cameras = {w.camera_id: w.framebuffer for w in workers}
    heartbeat.start()
    for w in workers:
        w.start()

if __name__ == "__main__":
    main()
