"""Restricted zones of one camera and the geometric checks applied to every box.

A zone is a simple polygon in coordinates normalised to the original frame
(``0..1``, top-left origin). Validation is strict: an invalid or ambiguous zone
list is *rejected* and the caller keeps the last valid one. An error never turns
into ``zones == []``, because an empty list is a policy, not a fallback:

* drone with ``zones == []`` -> the whole frame is monitored, ``zone_id=None``;
* fixed camera with ``zones == []`` -> intrusion alerts are suspended (capture
  goes on) until an explicit polygon exists. Full coverage of a fixed camera is a
  polygon that covers the frame (decision frozen provisionally in 0A).

The reference point of a box is the bottom centre ``((x1+x2)/(2W), y2/H)`` by
default (the feet in an oblique view). ``center`` and ``overlap`` exist to compare
zenithal views and truncated boxes. Boundaries are inside; a box already assigned
to a zone stays there while its point is within ``hysteresis`` of that polygon,
and overlapping zones are resolved by configured order.
"""
import math
import os
from dataclasses import dataclass

EPS = 1e-9
REFERENCE_MODES = ("bottom", "center", "overlap")
WHOLE_FRAME = None  # zone_id of a drone without zones

DEFAULT_REFERENCE = os.environ.get("ZONE_REFERENCE", "bottom")
DEFAULT_HYSTERESIS = float(os.environ.get("ZONE_HYSTERESIS", "0.01"))
DEFAULT_MIN_OVERLAP = float(os.environ.get("ZONE_MIN_OVERLAP", "0.25"))


class ZoneError(ValueError):
    """The zone list of a camera is invalid or ambiguous."""


@dataclass(frozen=True)
class Zone:
    id: str
    name: str
    polygon: tuple  # ((x, y), ...) normalised, without a repeated closing vertex

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon(x, y, self.polygon)

    def distance(self, x: float, y: float) -> float:
        """0 inside or on the boundary, else the distance to the nearest edge."""
        if self.contains(x, y):
            return 0.0
        return min(_segment_distance(x, y, a, b) for a, b in _edges(self.polygon))


# --- validation ------------------------------------------------------------------

def _finite_unit(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ZoneError(f"coordinate {v!r} is not a number")
    v = float(v)
    if not math.isfinite(v) or v < 0.0 or v > 1.0:
        raise ZoneError(f"coordinate {v!r} outside 0..1")
    return v


def parse_zone(raw) -> Zone:
    if not isinstance(raw, dict):
        raise ZoneError("zone is not an object")
    zid = raw.get("id")
    if not isinstance(zid, str) or not zid.strip():
        raise ZoneError("zone without a usable id")  # alerts must name their zone
    name = raw.get("name")
    if not isinstance(name, str):
        raise ZoneError(f"zone {zid}: name is not a string")
    points = raw.get("polygon")
    if not isinstance(points, (list, tuple)):
        raise ZoneError(f"zone {zid}: polygon is not a list")
    poly = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ZoneError(f"zone {zid}: vertex {p!r} is not a pair")
        poly.append((_finite_unit(p[0]), _finite_unit(p[1])))
    if len(poly) > 1 and _same(poly[0], poly[-1]):
        poly.pop()  # an explicitly closed ring
    # consecutive duplicates add nothing; any other repeat is a self-touching ring
    ring = [p for i, p in enumerate(poly) if i == 0 or not _same(p, poly[i - 1])]
    if len(ring) > 1 and _same(ring[0], ring[-1]):
        ring.pop()
    if len({(round(x, 12), round(y, 12)) for x, y in ring}) < 3:
        raise ZoneError(f"zone {zid}: fewer than 3 distinct vertices")
    if len({(round(x, 12), round(y, 12)) for x, y in ring}) != len(ring):
        raise ZoneError(f"zone {zid}: repeated vertex (self-touching polygon)")
    if not is_simple(ring):
        raise ZoneError(f"zone {zid}: polygon intersects itself")
    if abs(signed_area(ring)) <= EPS:
        raise ZoneError(f"zone {zid}: zero area")
    return Zone(zid, name, tuple(ring))


def validate_zones(raw) -> tuple:
    """Every zone valid and every id unique, or ZoneError. Order is kept: it
    resolves overlaps."""
    if not isinstance(raw, (list, tuple)):
        raise ZoneError("zones is not a list")
    zones = tuple(parse_zone(z) for z in raw)
    ids = [z.id for z in zones]
    if len(set(ids)) != len(ids):
        raise ZoneError("duplicate zone id")
    return zones


def _same(a, b) -> bool:
    return abs(a[0] - b[0]) <= EPS and abs(a[1] - b[1]) <= EPS


def signed_area(poly) -> float:
    return 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in _edges(poly))


def _edges(poly):
    n = len(poly)
    return [(poly[i], poly[(i + 1) % n]) for i in range(n)]


def _orient(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p) -> bool:
    return (min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS
            and min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS)


def _segments_touch(p1, p2, q1, q2) -> bool:
    d1, d2 = _orient(q1, q2, p1), _orient(q1, q2, p2)
    d3, d4 = _orient(p1, p2, q1), _orient(p1, p2, q2)
    if ((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and \
            ((d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS)):
        return True
    return ((abs(d1) <= EPS and _on_segment(q1, q2, p1)) or (abs(d2) <= EPS and _on_segment(q1, q2, p2))
            or (abs(d3) <= EPS and _on_segment(p1, p2, q1)) or (abs(d4) <= EPS and _on_segment(p1, p2, q2)))


def is_simple(poly) -> bool:
    """No two non-adjacent edges touch, and adjacent edges do not fold back."""
    edges = _edges(poly)
    n = len(edges)
    for i in range(n):
        for j in range(i + 1, n):
            a1, a2 = edges[i]
            b1, b2 = edges[j]
            adjacent = j == i + 1 or (i == 0 and j == n - 1)
            if adjacent:
                # share one vertex; collinear and overlapping means a fold
                shared = a2 if j == i + 1 else a1
                other_a = a1 if j == i + 1 else a2
                other_b = b2 if j == i + 1 else b1
                if abs(_orient(other_a, shared, other_b)) <= EPS:
                    da = (other_a[0] - shared[0], other_a[1] - shared[1])
                    db = (other_b[0] - shared[0], other_b[1] - shared[1])
                    if da[0] * db[0] + da[1] * db[1] > 0:
                        return False
                continue
            if _segments_touch(a1, a2, b1, b2):
                return False
    return True


def _segment_distance(px, py, a, b) -> float:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    t = 0.0 if length <= 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_in_polygon(x: float, y: float, poly) -> bool:
    """Even-odd rule for concave polygons; a point on an edge is inside."""
    inside = False
    for a, b in _edges(poly):
        if abs(_orient(a, b, (x, y))) <= EPS and _on_segment(a, b, (x, y)):
            return True
        (x1, y1), (x2, y2) = a, b
        if (y1 > y) != (y2 > y):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xi:
                inside = not inside
    return inside


# --- boxes ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BoxFilters:
    """Experimental geometric filters on normalised boxes. Off unless enabled: each
    one must be measured in replay before it is trusted (recall lost by size)."""
    enabled: bool = False
    min_area: float = 0.00015
    max_area: float = 0.65
    max_h_over_w: float = 6.0
    max_w_over_h: float = 4.5

    def reject(self, w: float, h: float) -> str | None:
        if not self.enabled:
            return None
        area = w * h
        if area < self.min_area:
            return "tiny"
        if area > self.max_area:
            return "huge"
        if h / w > self.max_h_over_w:
            return "tall"
        if w / h > self.max_w_over_h:
            return "wide"
        return None


def default_filters(kind: str) -> BoxFilters:
    """Disabled by default on the drone (perspective and altitude change apparent
    size); a fixed camera only enables them explicitly."""
    flag = os.environ.get("EDGE_BOX_FILTERS_DRONE" if kind == "drone" else "EDGE_BOX_FILTERS_FIXED", "0")
    return BoxFilters(enabled=flag.strip().lower() in ("1", "true", "yes", "on"))


def valid_box(x1, y1, x2, y2, width, height):
    """A finite box with positive size inside the frame, clipped to it, or None."""
    try:
        vals = [float(v) for v in (x1, y1, x2, y2)]
        width, height = float(width), float(height)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals + [width, height]) or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = vals
    x1, x2 = max(0.0, x1), min(width, x2)
    y1, y2 = max(0.0, y1), min(height, y2)
    if x2 - x1 < 1e-6 or y2 - y1 < 1e-6:
        return None
    return x1, y1, x2, y2


def reference_point(x1, y1, x2, y2, width, height, mode="bottom"):
    if mode == "center":
        return (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
    return (x1 + x2) / (2 * width), y2 / height


def overlap_fraction(zone: Zone, x1, y1, x2, y2, width, height, samples=6) -> float:
    """Share of the box inside the polygon, sampled on a fixed grid (deterministic)."""
    inside = 0
    for i in range(samples):
        for j in range(samples):
            px = (x1 + (i + 0.5) * (x2 - x1) / samples) / width
            py = (y1 + (j + 0.5) * (y2 - y1) / samples) / height
            inside += zone.contains(px, py)
    return inside / (samples * samples)


# --- assignment ---------------------------------------------------------------------

class ZoneMap:
    """Which zone (if any) a box of one camera belongs to, under one configuration.

    ``assign`` returns ``(True, zone_id)`` inside a zone (``zone_id`` None for the
    drone's whole frame) or ``(False, None)``; ``active`` is False when alerts are
    suspended (fixed camera without zones, or zones unavailable)."""

    def __init__(self, kind: str, zones, *, reference: str = DEFAULT_REFERENCE,
                 hysteresis: float = DEFAULT_HYSTERESIS, min_overlap: float = DEFAULT_MIN_OVERLAP,
                 filters: BoxFilters | None = None):
        if reference not in REFERENCE_MODES:
            raise ValueError(f"reference must be one of {REFERENCE_MODES}")
        if not (0 <= hysteresis < 0.5) or not (0 < min_overlap <= 1):
            raise ValueError("invalid zone hysteresis or overlap")
        self.kind = kind
        self.zones = None if zones is None else tuple(zones)
        self.reference = reference
        self.hysteresis = float(hysteresis)
        self.min_overlap = float(min_overlap)
        self.filters = filters if filters is not None else default_filters(kind)
        self._by_id = {z.id: z for z in self.zones or ()}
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
        """The clipped box, or None with the reason it is not considered."""
        if size is None:
            return None, "no_size"
        width, height = size
        box = valid_box(obj.x1, obj.y1, obj.x2, obj.y2, width, height)
        if box is None:
            return None, "degenerate"
        x1, y1, x2, y2 = box
        reason = self.filters.reject((x2 - x1) / width, (y2 - y1) / height)
        if reason:
            return None, reason
        return box, None

    def _inside(self, zone, box, size, margin=0.0):
        x1, y1, x2, y2 = box
        width, height = size
        if self.reference == "overlap":
            f = overlap_fraction(zone, x1, y1, x2, y2, width, height)
            return f >= self.min_overlap or (margin > 0 and f > 0)
        px, py = reference_point(x1, y1, x2, y2, width, height, self.reference)
        return zone.distance(px, py) <= margin if margin > 0 else zone.contains(px, py)

    def assign(self, box, size, previous=None):
        """``box`` already validated by ``box()``. ``previous`` is the zone this
        track was in: kept while still valid within the hysteresis margin."""
        if not self.active:
            return False, None
        if not self.zones:
            return True, WHOLE_FRAME
        if previous is not None:
            zone = self._by_id.get(previous)
            if zone is not None and self._inside(zone, box, size, self.hysteresis):
                return True, zone.id
        for zone in self.zones:  # configured order resolves overlaps
            if self._inside(zone, box, size):
                return True, zone.id
        return False, None

    def point(self, box, size):
        x1, y1, x2, y2 = box
        return reference_point(x1, y1, x2, y2, size[0], size[1], "center" if self.reference == "overlap"
                               else self.reference)
