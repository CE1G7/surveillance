"""Restricted zones of one camera: polygon validation, ray-casting and border hysteresis."""
import math
import os
from dataclasses import dataclass

EPS = 1e-9
WHOLE_FRAME = None
DEFAULT_REFERENCE = os.environ.get("ZONE_REFERENCE", "bottom")
DEFAULT_HYSTERESIS = float(os.environ.get("ZONE_HYSTERESIS", "0.01"))


class ZoneError(ValueError):
    """The zone list of a camera is invalid or ambiguous."""


def _edges(poly):
    n = len(poly)
    return [(poly[i], poly[(i + 1) % n]) for i in range(n)]


def _segment_distance(px: float, py: float, a, b) -> float:
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    t = 0.0 if length <= 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_in_polygon(x: float, y: float, poly) -> bool:
    """Ray-casting (even-odd) with boundary inclusion."""
    inside = False
    for a, b in _edges(poly):
        if _segment_distance(x, y, a, b) <= EPS:
            return True
        (x1, y1), (x2, y2) = a, b
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


@dataclass(frozen=True)
class Zone:
    id: str
    name: str
    polygon: tuple  # ((x, y), ...) normalised in [0, 1]

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon(x, y, self.polygon)

    def distance(self, x: float, y: float) -> float:
        return 0.0 if self.contains(x, y) else min(_segment_distance(x, y, a, b) for a, b in _edges(self.polygon))


def _coord(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ZoneError(f"coordinate {v!r} is not a number")
    f = float(v)
    if not math.isfinite(f) or not (0.0 <= f <= 1.0):
        raise ZoneError(f"coordinate {v!r} outside 0..1")
    return f


def parse_zone(raw) -> Zone:
    if not isinstance(raw, dict):
        raise ZoneError("zone is not an object")
    zid, name, pts = raw.get("id"), raw.get("name"), raw.get("polygon")
    if not isinstance(zid, str) or not zid.strip():
        raise ZoneError("zone without a usable id")
    if not isinstance(name, str):
        raise ZoneError(f"zone {zid}: name is not a string")
    if not isinstance(pts, (list, tuple)):
        raise ZoneError(f"zone {zid}: polygon is not a list")
    ring = []
    for p in pts:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ZoneError(f"zone {zid}: vertex {p!r} is not a pair")
        pt = (_coord(p[0]), _coord(p[1]))
        if not ring or abs(pt[0] - ring[-1][0]) > EPS or abs(pt[1] - ring[-1][1]) > EPS:
            ring.append(pt)
    if len(ring) > 1 and abs(ring[0][0] - ring[-1][0]) <= EPS and abs(ring[0][1] - ring[-1][1]) <= EPS:
        ring.pop()
    if len({(round(x, 12), round(y, 12)) for x, y in ring}) < 3:
        raise ZoneError(f"zone {zid}: fewer than 3 distinct vertices")
    area = 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in _edges(ring))
    if abs(area) <= EPS:
        raise ZoneError(f"zone {zid}: zero area")
    return Zone(zid, name, tuple(ring))


def validate_zones(raw) -> tuple[Zone, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ZoneError("zones is not a list")
    zones = tuple(parse_zone(z) for z in raw)
    if len({z.id for z in zones}) != len(zones):
        raise ZoneError("duplicate zone id")
    return zones


def valid_box(x1, y1, x2, y2, width, height):
    try:
        vals = [float(v) for v in (x1, y1, x2, y2, width, height)]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals) or vals[4] <= 0 or vals[5] <= 0:
        return None
    x1, y1, x2, y2, w, h = vals
    x1, x2 = max(0.0, x1), min(w, x2)
    y1, y2 = max(0.0, y1), min(h, y2)
    return (x1, y1, x2, y2) if (x2 - x1 >= 1e-6 and y2 - y1 >= 1e-6) else None


def reference_point(x1, y1, x2, y2, width, height, mode: str = "bottom") -> tuple[float, float]:
    return ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height)) if mode == "center" else ((x1 + x2) / (2 * width), y2 / height)


class ZoneMap:
    """Assigns a box to a zone (or whole frame for a drone without zones)."""

    def __init__(self, kind: str, zones, *, reference: str = DEFAULT_REFERENCE, hysteresis: float = DEFAULT_HYSTERESIS):
        if reference not in ("bottom", "center"):
            raise ValueError("reference must be 'bottom' or 'center'")
        if not (0.0 <= hysteresis < 0.5):
            raise ValueError("invalid zone hysteresis")
        self.kind = kind
        self.zones = None if zones is None else tuple(zones)
        self.reference, self.hysteresis = reference, float(hysteresis)
        self._by_id = {z.id: z for z in (self.zones or ())}
        if self.zones is None:
            self.active, self.warning = False, "zones unavailable: intrusion alerts suspended"
        elif not self.zones and kind != "drone":
            self.active, self.warning = False, "fixed camera without zones: intrusion alerts suspended"
        else:
            self.active, self.warning = True, None

    @property
    def whole_frame(self) -> bool:
        return self.active and not self.zones

    def zone(self, zone_id):
        return self._by_id.get(zone_id)

    def box(self, obj, size):
        if size is None:
            return None, "no_size"
        b = valid_box(obj.x1, obj.y1, obj.x2, obj.y2, size[0], size[1])
        return (b, None) if b is not None else (None, "degenerate")

    def assign(self, box, size, previous=None):
        if not self.active:
            return False, None
        if not self.zones:
            return True, WHOLE_FRAME
        px, py = reference_point(*box, size[0], size[1], self.reference)
        if previous is not None and (z := self._by_id.get(previous)) is not None:
            if (z.distance(px, py) <= self.hysteresis) if self.hysteresis > 0 else z.contains(px, py):
                return True, z.id
        for z in self.zones:
            if z.contains(px, py):
                return True, z.id
        return False, None
