from dataclasses import dataclass


class Obj:
    def __init__(self,x1,y1,x2,y2,type,conf=None):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.type = type
        self.conf = conf  # model confidence 0..1, None if unknown

    def to_dict(self):
        return {
            "x1": float(self.x1),
            "y1": float(self.y1),
            "x2": float(self.x2),
            "y2": float(self.y2),
            "type": int(self.type),
        }


@dataclass(frozen=True)
class FrameMeta:
    """Edge-only identity and timing of one captured frame. Never serialised to the API.

    ``(camera_id, stream_epoch, frame_id)`` identifies a capture exactly: inference
    results and boxes are only ever associated with the JPEG of the same key.
    ``captured_mono`` (time.monotonic) orders and spaces frames; ``captured_utc`` is
    informative only, so a wall clock jump never corrupts durations or PTS."""
    camera_id: int
    stream_epoch: int
    frame_id: int
    captured_mono: float
    captured_utc: float
    width: int
    height: int
    pts: float | None = None  # source PTS in seconds, when the source gives a reliable one
    # Unique per FrameBuffer instance (one capture session). Epoch and frame id restart
    # when a worker is recreated, so ``key`` alone is not unique across sessions:
    # caches that outlive a FrameBuffer (hard-link sources) use ``identity``.
    capture: str | None = None

    @property
    def key(self):
        return (self.camera_id, self.stream_epoch, self.frame_id)

    @property
    def identity(self):
        """``key`` qualified by the capture instance: never repeats across sessions."""
        return (self.capture, self.camera_id, self.stream_epoch, self.frame_id)

    @property
    def size(self):
        return (self.width, self.height)


@dataclass(frozen=True, eq=False)
class JpegRef:
    """An immutable encoded capture. One object per frame, shared by every recording
    that includes it: overlapping sessions hold references, never copies."""
    meta: FrameMeta
    data: bytes

    @property
    def key(self):
        return self.meta.key

    @property
    def identity(self):
        return self.meta.identity

    @property
    def nbytes(self):
        return len(self.data)


class Frame:
    def __init__(self,id,image, objs=None, ts=None, meta=None, jpeg=None):
        self.id = id
        self.image = image
        self.objs = objs
        self.ts = ts  # timestamp
        self.meta = meta  # FrameMeta of the capture (edge only)
        self.jpeg = jpeg  # JpegRef of the same capture, if it was compressed

    #Metadata only; the image is sent separately as the encoded clip
    def to_dict(self):
        return {
            "id": int(self.id),
            "objs": [o.to_dict() for o in (self.objs or [])],
        }
