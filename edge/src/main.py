import logging
import os

from camera_workers import CameraWorkers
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
    workers = CameraWorkers(event_manager)
    heartbeat.apply_cameras = workers.apply
    try:
        heartbeat.run()
    finally:
        workers.stop()
        event_emitter.close()  # deliver queued alerts and clips before exiting


if __name__ == "__main__":
    main()
