"""Per-camera adapter tests on real Ultralytics trackers (Option 1A: BOTSORT+GMC / BYTETracker, Option 2A)."""
import importlib.metadata
import os

import numpy as np
import pytest

from tracking import CONF_LOW, NEW_TRACK, TRACK_HIGH, TRACK_LOW, CameraTracker, Detections, make_tracker

SIZE = (320, 240)


def image(seed=0):
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(rng.integers(0, 255, (SIZE[1], SIZE[0], 3), dtype=np.uint8))


def dets(*rows):
    if not rows:
        return Detections.empty()
    arr = np.asarray([list(r) + [0] * (6 - len(r)) for r in rows], dtype=np.float32)
    return Detections(arr[:, :4], arr[:, 4], arr[:, 5])


def keys(result):
    return [t.key for t in result.tracked if t.key is not None]


def test_thresholds_and_no_autoinstall():
    assert (CONF_LOW, TRACK_LOW, TRACK_HIGH, NEW_TRACK) == (0.10, 0.10, 0.25, 0.25)
    assert os.environ["YOLO_AUTOINSTALL"] == "False"
    assert importlib.metadata.version("lap") >= "0.5.12"


@pytest.mark.parametrize("kind, cls", [("drone", "BOTSORT"), ("fixed", "BYTETracker")])
def test_real_tracker_per_kind_without_reid(kind, cls):
    tracker = make_tracker(kind, track_buffer=30)
    assert type(tracker).__name__ == cls
    assert tracker.args.track_low_thresh == 0.10 and tracker.args.track_high_thresh == 0.25
    assert tracker.args.new_track_thresh == 0.25
    if kind == "drone":
        assert tracker.gmc.method == "sparseOptFlow" and tracker.args.with_reid is False
        assert make_tracker("drone", gmc_method="none").gmc.method is None


@pytest.mark.parametrize("kind", ["drone", "fixed"])
def test_two_interleaved_cameras_keep_independent_trackers_and_idx(kind):
    a, b = CameraTracker(1, kind), CameraTracker(2, kind)
    for f in range(6):
        da = dets((40 + 4 * f, 50, 70 + 4 * f, 120, 0.9), (200, 20, 230, 60, 0.05), (150, 150, 200, 200, 0.9, 2))
        db = dets((10, 10, 40, 90, 0.8), (250, 100, 290, 200, 0.7))
        ra = a.update(1, 0, f, 10 + f * 0.1, da, image(1), SIZE)
        rb = b.update(2, 0, f, 10 + f * 0.1, db, image(2), SIZE)
        for r, d in ((ra, da), (rb, db)):
            for t in r.tracked:
                assert (t.obj.x1, t.obj.y1, t.obj.x2, t.obj.y2) == tuple(float(v) for v in d.xyxy[t.index])
                assert t.obj.conf == pytest.approx(float(d.conf[t.index]))
        assert [t.index for t in ra.tracked] == [0]
        assert sorted(t.index for t in rb.tracked) == [0, 1]
    assert keys(ra) == [(1, 1)]
    assert sorted(keys(rb)) == [(1, 1), (1, 2)]
    assert a.tracker is not b.tracker
    with pytest.raises(ValueError):
        a.update(2, 0, 9, 11, dets(), image(), SIZE)
    if kind == "drone":
        assert a.tracker.gmc.prevFrame is not None


@pytest.mark.parametrize("kind", ["drone", "fixed"])
def test_empty_frames_advance_and_normalise(kind):
    t = CameraTracker(1, kind)
    r = t.update(1, 0, 0, 0.0, dets(), image(), SIZE)
    assert r.tracked == [] and t.tracker.frame_id == 1
    t.update(1, 0, 1, 0.1, dets((10, 10, 40, 80, 0.9)), image(1), SIZE)
    r = t.update(1, 0, 2, 0.2, dets(), image(2), SIZE)
    assert r.tracked == [] and t.tracker.frame_id == 3 and t.stats["empty"] == 2


def test_repeated_and_late_frames_never_advance():
    t = CameraTracker(1, "fixed")
    t.update(1, 0, 5, 0.0, dets((10, 10, 40, 80, 0.9)), image(), SIZE)
    assert t.update(1, 0, 5, 0.1, dets((10, 10, 40, 80, 0.9)), image(), SIZE) is None
    assert t.update(1, 0, 4, 0.1, dets((10, 10, 40, 80, 0.9)), image(), SIZE) is None
    assert t.tracker.frame_id == 1 and t.stats["repeated"] == 2
    assert not t.accepts(0, 5) and t.accepts(0, 6) and t.accepts(1, 0)


def test_new_epoch_resets_tracker_and_gmc_and_drops_late_results():
    t = CameraTracker(1, "drone")
    for f in range(3):
        r = t.update(1, 0, f, f * 0.1, dets((10, 10, 40, 80, 0.9)), image(), SIZE)
    old_tracker, old_key = t.tracker, keys(r)[0]
    r = t.update(1, 1, 0, 0.3, dets((12, 10, 42, 80, 0.9)), image(9), SIZE)
    assert t.tracker is not old_tracker and t.tracker.gmc.prevFrame is not None
    assert keys(r) == [(2, 1)] and old_key == (1, 1)
    assert t.update(1, 0, 3, 0.4, dets((10, 10, 40, 80, 0.9)), image(), SIZE) is None
    assert t.stats["stale"] == 1 and t.stats["epochs"] == 1


def test_track_buffer_follows_the_measured_cadence_and_expires_in_time():
    t = CameraTracker(1, "fixed", buffer_s=3.0)
    for f in range(10):
        t.update(1, 0, f, f * 0.1, dets((10, 10, 40, 80, 0.9)), image(), SIZE)
    assert t.tracker.max_frames_lost == pytest.approx(30, abs=1)
    slow = CameraTracker(1, "fixed", buffer_s=3.0)
    for f in range(10):
        slow.update(1, 0, f, f * 1.0, dets((10, 10, 40, 80, 0.9)), image(), SIZE)
    assert slow.tracker.max_frames_lost == 3
    gen = slow.generation
    slow.update(1, 0, 10, 9.0 + 3.5, dets((10, 10, 40, 80, 0.9)), image(), SIZE)
    assert slow.generation == gen + 1 and slow.stats["gaps"] == 1


@pytest.mark.parametrize("kind", ["drone", "fixed"])
def test_score_bands_around_010_025_050(kind):
    t = CameraTracker(1, kind)
    box = (60, 40, 100, 150)
    t.update(1, 0, 0, 0.0, dets(), image(), SIZE)
    # 0.09 < EDGE_CONF_LOW: filtered out
    assert t.update(1, 0, 1, 0.1, dets((*box, 0.09)), image(), SIZE).tracked == []
    # 0.11 and 0.24: weak band, no new track created
    assert [x.key for x in t.update(1, 0, 2, 0.2, dets((*box, 0.11)), image(), SIZE).tracked] == [None]
    assert [x.key for x in t.update(1, 0, 3, 0.3, dets((*box, 0.24)), image(), SIZE).tracked] == [None]
    # 0.26 >= new_track_thresh creates track (Option 2A: unactivated first frame has key=None); 0.49 activates it
    assert [x.key for x in t.update(1, 0, 4, 0.4, dets((*box, 0.26)), image(), SIZE).tracked] == [None]
    r = t.update(1, 0, 5, 0.5, dets((*box, 0.49)), image(), SIZE)
    key = keys(r)[0]
    # Second association keeps identity down to 0.10
    for f, conf in ((6, 0.11), (7, 0.24), (8, 0.51)):
        r = t.update(1, 0, f, f * 0.1, dets((*box, conf)), image(), SIZE)
        assert keys(r) == [key], conf
        assert r.tracked[0].obj.conf == pytest.approx(conf)
    assert keys(t.update(1, 0, 9, 0.9, dets((*box, 0.09)), image(), SIZE)) == []


def test_detections_from_ultralytics_boxes_and_light_objects():
    torch = pytest.importorskip("torch")
    from ultralytics.engine.results import Boxes

    data = torch.tensor([[10, 20, 50, 90, 0.8, 0], [5, 5, 6, 6, 0.3, 2], [0, 0, float("nan"), 9, 0.9, 0]])
    boxes = Boxes(data, (240, 320)).cpu().numpy()
    d = Detections.from_boxes(boxes)
    assert len(d) == 3 and d.xywh.shape == (3, 4)
    kept = d.keep(size=SIZE)
    assert len(kept) == 1 and list(kept.source) == [0]
    assert len(d[np.array([True, False, True])]) == 2
    assert len(Detections.from_results([])) == 0 and Detections.empty().xyxy.shape == (0, 4)
    clipped = dets((-10, -5, 400, 300, 0.9)).keep(size=SIZE)
    assert clipped.xyxy.tolist() == [[0, 0, 320, 240]]
