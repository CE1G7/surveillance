"""One multi-object tracker per camera and stream epoch.

Never ``model.track(persist=True)``: its trackers live in the shared predictor and
would mix cameras. Each :class:`CameraTracker` owns its Ultralytics tracker
(``BOTSORT`` with GMC for the drone, ``BYTETracker`` for fixed cameras), built from
the namespaces of their YAML files without ReID, and fed with the post-processed
boxes of exactly one analysed frame plus its original BGR image (for GMC).

* The tracker advances once per *new* analysed frame, also with zero detections.
  A repeated frame (same or older ``frame_id``) and a late result of a previous
  epoch never advance it.
* Its output rows ``[x1, y1, x2, y2, track_id, score, cls, idx]`` are mapped back
  through ``idx`` to the original detection, so the box and score stay those of
  the detector, in pixels of the original image. Tracks not yet activated (one
  sighting after the first frame) are reported too, flagged, so a first hit can be
  attributed to its identity unambiguously.
* Thresholds are separate: the detector input (``EDGE_CONF_LOW``), the two
  association bands, new-track creation and, outside this module, the alert.
* Track persistence is real time: ``track_buffer`` is recomputed in frames from the
  measured cadence, and a gap longer than ``TRACK_BUFFER_SECONDS`` starts a fresh
  tracker (and GMC). A new epoch does too. Identities are ``(generation, id)``
  because Ultralytics restarts ids at 1 after a reset.
"""
import math
import os
from dataclasses import dataclass, field

os.environ["YOLO_AUTOINSTALL"] = "False"  # never pip-install at import time (lap)

import numpy as np  # noqa: E402

from data import Obj  # noqa: E402

PERSON = 0
CONF_LOW = float(os.environ.get("EDGE_CONF_LOW", "0.10"))
TRACK_LOW = float(os.environ.get("TRACK_LOW_THRESH", "0.10"))
TRACK_HIGH = float(os.environ.get("TRACK_HIGH_THRESH", "0.25"))
NEW_TRACK = float(os.environ.get("NEW_TRACK_THRESH", "0.25"))
TRACK_BUFFER_SECONDS = float(os.environ.get("TRACK_BUFFER_SECONDS", "3"))
DRONE_GMC = os.environ.get("DRONE_GMC_METHOD", "sparseOptFlow")
MAX_BUFFER_FRAMES = 900


class Detections:
    """NumPy detections in the shape Ultralytics trackers read (``conf``, ``cls``,
    ``xywh``, ``xyxy`` and boolean indexing). ``source`` keeps, for each row, its
    index in the set the caller handed in."""

    def __init__(self, xyxy, conf, cls, source=None):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        n = len(self.xyxy)
        if len(self.conf) != n or len(self.cls) != n:
            raise ValueError("xyxy, conf and cls differ in length")
        self.source = np.arange(n) if source is None else np.asarray(source, dtype=np.int64).reshape(-1)

    @property
    def xywh(self):
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1).astype(np.float32)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        return Detections(self.xyxy[index], self.conf[index], self.cls[index], self.source[index])

    @classmethod
    def empty(cls):
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0))

    @classmethod
    def from_boxes(cls, boxes):
        """From ``result.boxes.cpu().numpy()`` or anything with ``xyxy/conf/cls``."""
        if boxes is None:
            return cls.empty()
        xyxy, conf, kind = (getattr(boxes, a) for a in ("xyxy", "conf", "cls"))
        to_np = (lambda v: v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v))
        return cls(to_np(xyxy), to_np(conf), to_np(kind))

    @classmethod
    def from_results(cls, results):
        """Concatenate the boxes of an Ultralytics result list (one image)."""
        parts = [cls.from_boxes(getattr(r, "boxes", None)) for r in results or []]
        if not parts:
            return cls.empty()
        return cls(np.concatenate([p.xyxy for p in parts]), np.concatenate([p.conf for p in parts]),
                   np.concatenate([p.cls for p in parts]))

    def keep(self, classes=(PERSON,), conf_low=CONF_LOW, size=None):
        """Persons at or above the detector input threshold, finite and non-degenerate
        (clipped to the frame when its size is known). ``source`` keeps the link."""
        ok = np.isfinite(self.xyxy).all(axis=1) & np.isfinite(self.conf) & (self.conf >= conf_low)
        if classes is not None:
            ok &= np.isin(self.cls.astype(np.int64), np.asarray(classes, dtype=np.int64))
        out = self[ok]
        if size is not None and len(out):
            w, h = size
            out.xyxy[:, [0, 2]] = out.xyxy[:, [0, 2]].clip(0, w)
            out.xyxy[:, [1, 3]] = out.xyxy[:, [1, 3]].clip(0, h)
        wh = out.xyxy[:, 2:] - out.xyxy[:, :2]
        return out[(wh[:, 0] > 1e-3) & (wh[:, 1] > 1e-3)]

    def obj(self, i) -> Obj:
        x1, y1, x2, y2 = (float(v) for v in self.xyxy[i])
        return Obj(x1, y1, x2, y2, int(self.cls[i]), float(self.conf[i]))


@dataclass(frozen=True)
class Tracked:
    """One detection of an analysed frame and the identity it was associated with."""
    key: tuple | None        # (generation, track_id); None: no track (weak and unmatched)
    index: int               # row of the detections handed to ``update``
    obj: Obj                 # the detector's own box and score
    activated: bool          # False: a new track not confirmed by the tracker yet


@dataclass
class TrackResult:
    camera_id: int
    epoch: int
    frame_id: int
    generation: int
    tracked: list = field(default_factory=list)

    @property
    def objs(self):
        return [t.obj for t in self.tracked]


def tracker_args(kind: str, *, gmc_method=None, track_buffer=30, low=TRACK_LOW, high=TRACK_HIGH,
                 new=NEW_TRACK):
    """The namespace of Ultralytics' ``botsort.yaml``/``bytetrack.yaml`` with ours on top."""
    from ultralytics.utils import ROOT, YAML, IterableSimpleNamespace
    name = "botsort.yaml" if kind == "drone" else "bytetrack.yaml"
    cfg = dict(YAML.load(ROOT / "cfg" / "trackers" / name))
    cfg.update(track_low_thresh=low, track_high_thresh=high, new_track_thresh=new, track_buffer=int(track_buffer))
    if cfg["tracker_type"] == "botsort":
        cfg.update(gmc_method=DRONE_GMC if gmc_method is None else gmc_method, with_reid=False)
    return IterableSimpleNamespace(**cfg)


def make_tracker(kind: str, **kwargs):
    """``BOTSORT`` for the drone, ``BYTETracker`` for fixed cameras (no ReID)."""
    args = tracker_args(kind, **kwargs)
    if args.tracker_type == "botsort":
        from ultralytics.trackers.bot_sort import BOTSORT
        if str(args.gmc_method).lower() == "none":
            args.gmc_method = None  # GMC ablation: identity warp
        return BOTSORT(args=args)
    from ultralytics.trackers.byte_tracker import BYTETracker
    return BYTETracker(args=args)


class CameraTracker:
    def __init__(self, camera_id: int, kind: str, *, epoch: int = 0, factory=None, gmc_method=None,
                 buffer_s: float = TRACK_BUFFER_SECONDS, conf_low: float = CONF_LOW, classes=(PERSON,)):
        if kind not in ("drone", "fixed"):
            raise ValueError(f"unknown camera kind {kind!r}")
        self.camera_id = camera_id
        self.kind = kind
        self.gmc_method = gmc_method
        self.factory = factory or (lambda k, buffer: make_tracker(k, gmc_method=gmc_method, track_buffer=buffer))
        self.buffer_s = float(buffer_s)
        self.conf_low = float(conf_low)
        self.classes = classes
        self.epoch = epoch
        self.generation = 0
        self.last_frame_id = None
        self.last_mono = None
        self.fps = None
        self.tracker = None
        self.stats = dict(updates=0, empty=0, repeated=0, stale=0, resets=0, starts=0, epochs=0, gaps=0,
                          unactivated=0)

    def _buffer_frames(self):
        fps = self.fps or 1.0
        return max(1, min(MAX_BUFFER_FRAMES, int(math.ceil(self.buffer_s * fps))))

    def _reset(self, reason):
        self.tracker = self.factory(self.kind, self._buffer_frames())
        self.generation += 1
        self.last_frame_id = None
        self.stats["resets"] += 1
        self.stats[reason] += 1

    def accepts(self, epoch: int, frame_id: int) -> bool:
        """Whether a frame would advance the tracker (new epoch or newer frame)."""
        if epoch != self.epoch:
            return epoch > self.epoch
        return self.last_frame_id is None or frame_id > self.last_frame_id

    def update(self, camera_id, epoch, frame_id, mono, detections: Detections, image=None,
               size=None) -> TrackResult | None:
        """Advance with one new analysed frame. None for a repeated frame or a late
        result of a previous epoch: nothing advances and nothing is reported."""
        if camera_id != self.camera_id:
            raise ValueError(f"camera {camera_id} handed to the tracker of camera {self.camera_id}")
        if epoch < self.epoch:
            self.stats["stale"] += 1
            return None
        reason = "starts" if self.tracker is None else None
        if epoch > self.epoch:
            self.epoch = epoch
            self.tracker, reason = None, "epochs"  # a reconnection: fresh tracker and GMC, ids restart
            self.last_mono = None
        elif self.last_frame_id is not None and frame_id <= self.last_frame_id:
            self.stats["repeated"] += 1
            return None
        if self.last_mono is not None:
            dt = mono - self.last_mono
            if dt > self.buffer_s:
                self.tracker, reason = None, "gaps"  # every lost track has expired in real time
            elif dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps is None else 0.7 * self.fps + 0.3 * inst
        if self.tracker is None:
            self._reset(reason or "starts")
        self.tracker.max_frames_lost = self._buffer_frames()
        if hasattr(self.tracker, "max_time_lost"):
            self.tracker.max_time_lost = self.tracker.max_frames_lost
        self.last_frame_id, self.last_mono = frame_id, mono

        dets = detections.keep(self.classes, self.conf_low, size)
        rows = self.tracker.update(dets, image)
        rows = np.asarray(rows, dtype=np.float32)
        rows = rows.reshape(0, 8) if rows.size == 0 else rows.reshape(len(rows), -1)
        self.stats["updates"] += 1
        self.stats["empty"] += len(dets) == 0
        result = TrackResult(camera_id, epoch, frame_id, self.generation)
        seen = set()
        for row in rows:
            i = int(row[-1])
            if 0 <= i < len(dets) and i not in seen:
                seen.add(i)
                result.tracked.append(Tracked((self.generation, int(row[4])), int(dets.source[i]), dets.obj(i), True))
        frame = getattr(self.tracker, "frame_id", None)
        for t in getattr(self.tracker, "tracked_stracks", ()):
            if getattr(t, "is_activated", True) or getattr(t, "frame_id", None) != frame:
                continue
            i = int(t.idx)
            if 0 <= i < len(dets) and i not in seen:
                seen.add(i)
                self.stats["unactivated"] += 1
                result.tracked.append(Tracked((self.generation, int(t.track_id)), int(dets.source[i]),
                                              dets.obj(i), False))
        for i in range(len(dets)):
            if i not in seen:  # weak and unmatched: kept for the recording, no identity
                result.tracked.append(Tracked(None, int(dets.source[i]), dets.obj(i), False))
        return result
