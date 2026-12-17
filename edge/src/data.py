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

class Frame:
    def __init__(self,id,image, objs=None, ts=None):
        self.id = id
        self.image = image
        self.objs = objs
        self.ts = ts  # timestamp

    #Metadata only; the image is sent separately as the encoded clip
    def to_dict(self):
        return {
            "id": int(self.id),
            "objs": [o.to_dict() for o in (self.objs or [])],
        }

@dataclass(frozen=True)
class Zone:
    id: str
    name: str
    polygon: tuple[tuple[float, float], ...]  # [x, y] points, normalised 0..1

    @classmethod
    def from_dict(cls, zone: dict) -> "Zone":
        return cls(zone["id"], zone["name"], tuple((float(x), float(y)) for x, y in zone["polygon"]))


@dataclass(frozen=True)
class Camera:
    id: int
    name: str
    kind: str  # "fixed" or "drone"
    rtsp_url: str | None  # None: the drone pushes to the RTMP listener instead
    area_id: int | None = None
    stream_path: str | None = None
    zones: tuple[Zone, ...] = ()

    @classmethod
    def from_dict(cls, camera: dict) -> "Camera":
        return cls(
            id=camera["id"],
            name=camera["name"],
            kind=camera["kind"],
            rtsp_url=camera.get("rtsp_url") or None,
            area_id=camera.get("area_id"),
            stream_path=camera.get("stream_path"),
            zones=tuple(Zone.from_dict(z) for z in camera.get("zones") or ()),
        )
