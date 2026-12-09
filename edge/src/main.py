import os
from framebuffer import FrameBuffer
from inference import Recognize
from worker import Worker
from streaming import RTMPServer
from eventemitter import EventEmitter
from EventManager import EventManager
def main():
    recognizer = Recognize()
    gap_recognizer = Recognize()
    frame_buffer = FrameBuffer(24,30,gap_recognizer)
    event_emitter = EventEmitter(os.environ.get("EVENT_URL", "https://webhook.site/bb5cf43a-7966-43d2-9e7f-634e9a80f878"))
    event_manager = EventManager(frame_buffer, event_emitter)
    rtmp_server = RTMPServer(frame_buffer)
    worker = Worker(recognizer=recognizer,framebuffer=frame_buffer,eventmanager=event_manager)
    rtmp_server.start()
    worker.start()


if __name__ == "__main__":
    main()
