from dataclasses import dataclass


@dataclass
class Obj:
    x1: float
    y1: float
    x2: float
    y2: float
    type: int
    conf: float | None = None

    def to_dict(self):
        return {"x1": float(self.x1), "y1": float(self.y1),
                "x2": float(self.x2), "y2": float(self.y2), "type": int(self.type)}


@dataclass(frozen=True)
class FrameMeta:
    camera_id: int
    stream_epoch: int
    frame_id: int
    captured_mono: float
    captured_utc: float
    width: int
    height: int
    pts: float | None = None

    @property
    def key(self): return (self.camera_id, self.stream_epoch, self.frame_id)
    @property
    def size(self): return (self.width, self.height)


@dataclass(frozen=True, eq=False)
class JpegRef:
    meta: FrameMeta
    data: bytes

    @property
    def key(self): return self.meta.key
    @property
    def nbytes(self): return len(self.data)


@dataclass
class Frame:
    id: int
    image: object
    objs: list | None = None
    ts: float | None = None
    meta: FrameMeta | None = None
    jpeg: JpegRef | None = None

    def to_dict(self):
        return {"id": int(self.id), "objs": [o.to_dict() for o in (self.objs or [])]}
