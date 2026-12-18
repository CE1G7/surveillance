"""Per-camera multi-object tracker: BOTSORT (GMC, no ReID) for drone, BYTETracker for fixed."""
import math
import os
from dataclasses import dataclass, field

os.environ["YOLO_AUTOINSTALL"] = "False"  # never pip-install at import time (lap)

import numpy as np  # noqa: E402

from data import Obj  # noqa: E402

PERSON, TRACK_LOW, TRACK_HIGH, NEW_TRACK = 0, 0.10, 0.25, 0.25
CONF_LOW = float(os.environ.get("EDGE_CONF_LOW", "0.10"))
TRACK_BUFFER_SECONDS = float(os.environ.get("TRACK_BUFFER_SECONDS", "3"))
DRONE_GMC, MAX_BUFFER_FRAMES = "sparseOptFlow", 900


class Detections:
    """NumPy detections matching Ultralytics trackers (``conf``, ``cls``, ``xywh``, ``xyxy``)."""

    def __init__(self, xyxy, conf, cls, source=None):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        if len(self.conf) != len(self.xyxy) or len(self.cls) != len(self.xyxy):
            raise ValueError("xyxy, conf and cls differ in length")
        self.source = np.arange(len(self.xyxy)) if source is None else np.asarray(source, dtype=np.int64).reshape(-1)

    @property
    def xywh(self):
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1).astype(np.float32)

    def __len__(self): return len(self.conf)
    def __getitem__(self, i): return Detections(self.xyxy[i], self.conf[i], self.cls[i], self.source[i])

    @classmethod
    def empty(cls): return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0))

    @classmethod
    def from_boxes(cls, boxes):
        if boxes is None:
            return cls.empty()
        to_np = lambda v: v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)
        return cls(to_np(boxes.xyxy), to_np(boxes.conf), to_np(boxes.cls))

    @classmethod
    def from_results(cls, results):
        parts = [cls.from_boxes(getattr(r, "boxes", None)) for r in results or []]
        if not parts:
            return cls.empty()
        return cls(np.concatenate([p.xyxy for p in parts]), np.concatenate([p.conf for p in parts]),
                   np.concatenate([p.cls for p in parts]))

    def keep(self, classes=(PERSON,), conf_low=CONF_LOW, size=None):
        ok = np.isfinite(self.xyxy).all(axis=1) & np.isfinite(self.conf) & (self.conf >= conf_low)
        if classes is not None:
            ok &= np.isin(self.cls.astype(np.int64), np.asarray(classes, dtype=np.int64))
        out = self[ok]
        if size is not None and len(out):
            out.xyxy[:, [0, 2]] = out.xyxy[:, [0, 2]].clip(0, size[0])
            out.xyxy[:, [1, 3]] = out.xyxy[:, [1, 3]].clip(0, size[1])
        wh = out.xyxy[:, 2:] - out.xyxy[:, :2]
        return out[(wh[:, 0] > 1e-3) & (wh[:, 1] > 1e-3)]

    def obj(self, i) -> Obj:
        x1, y1, x2, y2 = (float(v) for v in self.xyxy[i])
        return Obj(x1, y1, x2, y2, int(self.cls[i]), float(self.conf[i]))


@dataclass(frozen=True)
class Tracked:
    key: tuple | None
    index: int
    obj: Obj


@dataclass
class TrackResult:
    camera_id: int
    epoch: int
    frame_id: int
    generation: int
    tracked: list = field(default_factory=list)


def tracker_args(kind: str, *, gmc_method=DRONE_GMC, track_buffer: int = 30):
    from ultralytics.utils import ROOT, YAML, IterableSimpleNamespace
    cfg = dict(YAML.load(ROOT / "cfg" / "trackers" / ("botsort.yaml" if kind == "drone" else "bytetrack.yaml")))
    cfg.update(track_low_thresh=TRACK_LOW, track_high_thresh=TRACK_HIGH,
               new_track_thresh=NEW_TRACK, track_buffer=int(track_buffer))
    if cfg["tracker_type"] == "botsort":
        cfg.update(gmc_method=gmc_method, with_reid=False)
    return IterableSimpleNamespace(**cfg)


def make_tracker(kind: str, **kwargs):
    """``BOTSORT`` for the drone, ``BYTETracker`` for fixed cameras (no ReID)."""
    args = tracker_args(kind, **kwargs)
    if args.tracker_type == "botsort":
        from ultralytics.trackers.bot_sort import BOTSORT
        if str(args.gmc_method).lower() == "none":
            args.gmc_method = None
        return BOTSORT(args=args)
    from ultralytics.trackers.byte_tracker import BYTETracker
    return BYTETracker(args=args)


class CameraTracker:
    def __init__(self, camera_id: int, kind: str, *, epoch: int = 0, factory=None, gmc_method=DRONE_GMC,
                 buffer_s: float = TRACK_BUFFER_SECONDS, conf_low: float = CONF_LOW, classes=(PERSON,)):
        if kind not in ("drone", "fixed"):
            raise ValueError(f"unknown camera kind {kind!r}")
        self.camera_id, self.kind = camera_id, kind
        self.factory = factory or (lambda k, buf: make_tracker(k, gmc_method=gmc_method, track_buffer=buf))
        self.buffer_s, self.conf_low, self.classes = float(buffer_s), float(conf_low), classes
        self.epoch, self.generation = epoch, 0
        self.last_frame_id = self.last_mono = self.fps = self.tracker = None
        self.stats = dict(updates=0, empty=0, repeated=0, stale=0, resets=0, starts=0, epochs=0, gaps=0)

    def _buffer_frames(self) -> int:
        return max(1, min(MAX_BUFFER_FRAMES, int(math.ceil(self.buffer_s * (self.fps or 1.0)))))

    def accepts(self, epoch: int, frame_id: int) -> bool:
        return epoch > self.epoch if epoch != self.epoch else (self.last_frame_id is None or frame_id > self.last_frame_id)

    def update(self, camera_id, epoch, frame_id, mono, detections: Detections, image=None,
               size=None) -> TrackResult | None:
        if camera_id != self.camera_id:
            raise ValueError(f"camera {camera_id} handed to the tracker of camera {self.camera_id}")
        if epoch < self.epoch:
            self.stats["stale"] += 1
            return None
        reason = "starts" if self.tracker is None else None
        if epoch > self.epoch:
            self.epoch, self.tracker, reason, self.last_mono = epoch, None, "epochs", None
        elif self.last_frame_id is not None and frame_id <= self.last_frame_id:
            self.stats["repeated"] += 1
            return None
        if self.last_mono is not None:
            dt = mono - self.last_mono
            if dt > self.buffer_s:
                self.tracker, reason = None, "gaps"
            elif dt > 0:
                self.fps = (1.0 / dt) if self.fps is None else (0.7 * self.fps + 0.3 / dt)
        if self.tracker is None:
            self.tracker = self.factory(self.kind, self._buffer_frames())
            self.generation, self.last_frame_id = self.generation + 1, None
            self.stats["resets"] += 1
            self.stats[reason or "starts"] += 1
        self.tracker.max_frames_lost = self._buffer_frames()
        if hasattr(self.tracker, "max_time_lost"):
            self.tracker.max_time_lost = self.tracker.max_frames_lost
        self.last_frame_id, self.last_mono = frame_id, mono

        dets = detections.keep(self.classes, self.conf_low, size)
        rows = np.asarray(self.tracker.update(dets, image), dtype=np.float32)
        rows = rows.reshape(0, 8) if rows.size == 0 else rows.reshape(len(rows), -1)
        self.stats["updates"] += 1
        self.stats["empty"] += len(dets) == 0
        result, seen = TrackResult(camera_id, epoch, frame_id, self.generation), set()
        for row in rows:
            i = int(row[-1])
            if 0 <= i < len(dets) and i not in seen:
                seen.add(i)
                result.tracked.append(Tracked((self.generation, int(row[4])), int(dets.source[i]), dets.obj(i)))
        for i in range(len(dets)):
            if i not in seen:
                result.tracked.append(Tracked(None, int(dets.source[i]), dets.obj(i)))
        return result
