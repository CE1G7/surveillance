"""Restricted zones of one camera: minimal validation, ray-casting and box assignment."""
import math
import os
from dataclasses import dataclass

EPS, WHOLE_FRAME = 1e-9, None
DEFAULT_REFERENCE = os.environ.get("ZONE_REFERENCE", "bottom")


class ZoneError(ValueError):
    pass


def point_in_polygon(x: float, y: float, poly) -> bool:
    """Ray-casting (even-odd) with boundary inclusion."""
    inside, n = False, len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (min(x1, x2) - EPS <= x <= max(x1, x2) + EPS and min(y1, y2) - EPS <= y <= max(y1, y2) + EPS
                and abs((x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)) <= EPS):
            return True
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


@dataclass(frozen=True)
class Zone:
    id: str
    name: str
    polygon: tuple

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon(x, y, self.polygon)


def parse_zone(raw) -> Zone:
    if not isinstance(raw, dict):
        raise ZoneError("zone is not an object")
    zid, name, pts = raw.get("id"), raw.get("name"), raw.get("polygon")
    if not isinstance(zid, str) or not zid.strip() or not isinstance(name, str) or not isinstance(pts, (list, tuple)) or len(pts) < 3:
        raise ZoneError("zone requires id, name and >= 3 polygon vertices")
    try:
        ring = tuple((float(p[0]), float(p[1])) for p in pts if len(p) == 2 and not any(isinstance(v, bool) for v in p))
    except (TypeError, ValueError):
        raise ZoneError(f"zone {zid}: invalid vertex") from None
    if len(ring) != len(pts) or not all(math.isfinite(x) and math.isfinite(y) for x, y in ring):
        raise ZoneError(f"zone {zid}: invalid vertex")
    return Zone(zid, name, ring)


def validate_zones(raw) -> tuple[Zone, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ZoneError("zones is not a list")
    zones = tuple(parse_zone(z) for z in raw)
    if len({z.id for z in zones}) != len(zones):
        raise ZoneError("duplicate zone id")
    return zones


def valid_box(x1, y1, x2, y2, width, height):
    vals = (float(x1), float(y1), float(x2), float(y2), float(width), float(height))
    if not all(math.isfinite(v) for v in vals) or vals[4] <= 0 or vals[5] <= 0:
        return None
    ax1, ax2, ay1, ay2 = max(0.0, vals[0]), min(vals[4], vals[2]), max(0.0, vals[1]), min(vals[5], vals[3])
    return (ax1, ay1, ax2, ay2) if (ax2 - ax1 >= 1e-6 and ay2 - ay1 >= 1e-6) else None


def reference_point(x1, y1, x2, y2, width, height, mode: str = "bottom") -> tuple[float, float]:
    return ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height) if mode == "center" else y2 / height)


class ZoneMap:
    """Assigns a box to a zone (or whole frame for a drone without zones)."""

    def __init__(self, kind: str, zones, *, reference: str = DEFAULT_REFERENCE):
        if reference not in ("bottom", "center"):
            raise ValueError("reference must be 'bottom' or 'center'")
        self.kind, self.reference, self.zones = kind, reference, (None if zones is None else tuple(zones))
        self.active = self.zones is not None and (bool(self.zones) or kind == "drone")
        self.warning = (None if self.active else
                        "zones unavailable: intrusion alerts suspended" if self.zones is None
                        else "fixed camera without zones: intrusion alerts suspended")

    @property
    def whole_frame(self) -> bool:
        return self.active and not self.zones

    def box(self, obj, size):
        b = None if size is None else valid_box(obj.x1, obj.y1, obj.x2, obj.y2, size[0], size[1])
        return (b, None) if b is not None else (None, "no_size" if size is None else "degenerate")

    def assign(self, box, size):
        if not self.active:
            return False, None
        if not self.zones:
            return True, WHOLE_FRAME
        px, py = reference_point(*box, size[0], size[1], self.reference)
        return next(((True, z.id) for z in self.zones if z.contains(px, py)), (False, None))
