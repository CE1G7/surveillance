import time
from unittest.mock import MagicMock, Mock

import av
import numpy as np

from camera_workers import CameraWorkers
from conftest import make_image
from framebuffer import FrameBuffer
from heartbeat import Heartbeat
from streaming import RTMPServer, RTSPClient
from worker import Worker


def test_config_updates_reconcile_camera_streams(monkeypatch, recognizer):
    def create(manager, cid, url, get_config):
        worker = Worker(manager, cid, url, recognizer, FrameBuffer(24, 1, recognizer), get_config)
        worker.start = Mock()
        worker.stop = Mock()
        return worker

    monkeypatch.setattr("camera_workers.Worker", create)
    api = Mock()
    hb = Heartbeat(api, {})
    pool = CameraWorkers(None)
    hb.apply_cameras = pool.apply
    gate = dict(id=5, name="Gate", kind="fixed", enabled=True, rtsp_url="rtsp://gate/live")
    yard = dict(gate, id=6, name="Yard", rtsp_url="rtsp://yard/live")
    drone = dict(id=9, name="Drone", kind="drone", enabled=True, rtsp_url=None)
    body = dict(version=1, detection=dict(confidence_threshold=0.5, cooldown_seconds=0, min_frames=1),
                cameras=[gate, yard, drone, dict(gate, id=7, rtsp_url=None), dict(drone, id=8)])
    api.get_config.return_value = body
    hb.sync_config()
    assert set(hb.cameras) == {5, 6, 9}
    fixed, other, listener = (pool.workers[cid] for cid in (5, 6, 9))
    assert isinstance(listener.source, RTMPServer)
    assert listener.source.url == "rtmp://0.0.0.0:1935/live/stream"
    assert isinstance(fixed.source, RTSPClient)
    assert fixed.source.camera_name == "Gate"
    fixed.framebuffer.last_frame_at = time.monotonic()

    api.heartbeat.return_value = {"latest_config_version": 2}
    body.update(version=2, cameras=[dict(gate, name="North Gate"), dict(yard, enabled=False),
                                    dict(drone, rtsp_url="rtsp://air/live")])
    hb.beat()
    assert api.heartbeat.call_args.args[2] == [
        {"camera_id": 5, "streaming": True}, {"camera_id": 6, "streaming": False},
        {"camera_id": 9, "streaming": False},
    ]
    assert pool.workers[5] is fixed and fixed.get_config().version == 2
    assert fixed.source.camera_name == "North Gate"
    fixed.start.assert_called_once()
    other.stop.assert_called_once()
    listener.stop.assert_called_once()
    assert isinstance(pool.workers[9].source, RTSPClient)
    assert set(hb.cameras) == {5, 9}

    body.update(version=3, cameras=[dict(gate, rtsp_url="rtsp://gate/new")])
    hb.sync_config()
    fixed.stop.assert_called_once()
    assert pool.workers[5].source.url == "rtsp://gate/new"
    assert set(hb.cameras) == {5}
    del body["cameras"]
    body["version"] = 4
    hb.sync_config()
    assert hb.config_version == 3 and set(hb.cameras) == {5}
    body["cameras"] = []
    hb.sync_config()
    assert not pool.workers and not hb.cameras


def test_rtsp_reconnects_and_feeds_bgr_frames(monkeypatch, recognizer, caplog):
    fb = FrameBuffer(24, 1, recognizer)
    client = RTSPClient(fb, "rtsp://user:secret@camera:8554/live?token=abc#private")
    client.camera_name = "North Gate"
    image = make_image()
    image[:, :, 0] = 200
    stream = MagicMock()
    stream.__enter__.return_value = stream
    stream.streams.video = [Mock(average_rate=15)]
    stream.decode.return_value = [av.VideoFrame.from_ndarray(image, format="bgr24")]
    connect = Mock(side_effect=[OSError(client.url)] * 5 + [stream, OSError(client.url)])
    monkeypatch.setattr(av, "open", connect)
    waits = []

    def wait(seconds):
        waits.append(seconds)
        return len(waits) == 7

    monkeypatch.setattr(client._stop, "wait", wait)
    client.run()
    assert waits == [5, 10, 30, 60, 60, 5, 10]
    assert "Camera 'North Gate' unavailable at rtsp://camera:8554/live (OSError); retrying in 60s" in caplog.text
    assert all(value not in caplog.text for value in ("user:", "secret", "token=abc", "private"))
    assert connect.call_args.args[0] == client.url
    stream.__exit__.assert_called_once()
    assert fb.fps == 15
    np.testing.assert_array_equal(fb.get_frame(timeout=0).image, image)


def test_rtmp_keeps_short_retry_delay(monkeypatch):
    server = RTMPServer(Mock(), "rtmp://0.0.0.0:1935/live/stream")
    server.camera_name = "Drone"
    monkeypatch.setattr(server, "receive", Mock(side_effect=OSError()))
    wait = Mock(side_effect=[False, False, True])
    monkeypatch.setattr(server._stop, "wait", wait)
    server.run()
    assert [call.args[0] for call in wait.call_args_list] == [2, 2, 2]
