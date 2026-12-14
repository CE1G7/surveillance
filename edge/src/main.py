import logging
import os
import signal
import threading

from framebuffer import FrameBuffer
from inference import Recognize
from worker import Worker
from streaming import RTMPServer
from eventbuffer import EventBuffer
from eventemitter import EdgeApi, EventEmitter
from heartbeat import Heartbeat
from EventManager import EventManager
from utils import require

log = logging.getLogger("edge")

# Docker sends SIGKILL 10 s after SIGTERM by default: stay below that in total.
STOP_TIMEOUT_S = float(os.environ.get("EDGE_STOP_TIMEOUT_S", "8"))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    edgeApi = EdgeApi(require("API_URL"),require("EDGE_API_KEY"))
    heartbeat = Heartbeat(edgeApi,{})
    # EVENT_BUFFER_MAX / EVENT_BUFFER_MAX_BYTES bound entries and bytes on disk.
    event_buffer = EventBuffer(os.environ.get("EVENT_BUFFER_DIR", "event_buffer"))
    event_emitter = EventEmitter(edgeApi, event_buffer)
    event_manager = EventManager(event_buffer, heartbeat)
    event_manager.start()
    event_emitter.start()
    drone_worker = Worker(eventmanager=event_manager, camera_id=2,rtmp_url="rtmp://0.0.0.0:1935/live/stream")
    #camera1_worker = Worker(eventmanager=event_manager, camera_id="cam1")
    #camera2_worker = Worker(eventmanager=event_manager, camera_id="cam2")
    workers = [drone_worker]
    heartbeat.cameras = {w.camera_id: w.framebuffer for w in workers}
    heartbeat.start()
    for w in workers:
        w.start()

    stopping = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.set())
    stopping.wait()
    shutdown(workers, event_manager, event_emitter, STOP_TIMEOUT_S)


def shutdown(workers, event_manager, event_emitter, timeout):
    """Stop admission and capture, seal open episodes, persist what is queued and
    drain encoder and network within ``timeout``. The rest resumes on restart."""
    budget = timeout / 4
    log.info("stopping (budget %.1fs)", timeout)
    for w in workers:
        w.stop(timeout=budget)
    event_manager.stop(timeout=budget)
    event_emitter.stop(timeout=budget)
    log.info("stopped")


if __name__ == "__main__":
    main()
