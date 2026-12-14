"""P1-06: zone validation, membership, reference points, overlaps and box filters."""
import math

import pytest

from config import parse_camera
from data import Obj
from zones import BoxFilters, ZoneError, ZoneMap, parse_zone, point_in_polygon, valid_box, validate_zones

SQUARE = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]
# a "U": the notch between the arms (x 0.4..0.6, y < 0.6) is outside
U = [[0.2, 0.2], [0.4, 0.2], [0.4, 0.6], [0.6, 0.6], [0.6, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
SIZE = (1000, 1000)


def zone(zid, poly, name="z"):
    return {"id": zid, "name": name, "polygon": poly}


def box(cx, bottom, w=0.04, h=0.1):
    """A box whose bottom centre is at (cx, bottom), in pixels of SIZE."""
    return (1000 * (cx - w / 2), 1000 * (bottom - h), 1000 * (cx + w / 2), 1000 * bottom)


def test_concave_polygon_and_boundary_inclusion():
    (u,) = validate_zones([zone("u", U)])
    assert u.contains(0.3, 0.5) and u.contains(0.7, 0.5) and u.contains(0.5, 0.7)
    assert not u.contains(0.5, 0.4)                  # inside the notch
    assert u.contains(0.4, 0.4) and u.contains(0.5, 0.6)   # on the edges
    assert u.contains(0.2, 0.2) and u.contains(0.8, 0.8)   # on vertices
    assert not u.contains(0.1, 0.5) and not u.contains(0.9, 0.9)
    assert point_in_polygon(0.3, 0.3, u.polygon)


@pytest.mark.parametrize("raw, why", [
    (zone("x", [[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]]), "intersects"),     # bow tie
    (zone("x", [[0.1, 0.1], [0.5, 0.1], [0.3, 0.1]]), "zero area|intersects"),         # collinear fold
    (zone("x", [[0.1, 0.1], [0.5, 0.1], [0.5, 0.1], [0.1, 0.1]]), "fewer than 3"),
    (zone("x", [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.3, 0.1], [0.1, 0.5]]), "intersects|repeated"),
    (zone("x", [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]]), "repeated|intersects"),
    (zone("x", [[0.1, 0.1], [1.2, 0.1], [0.5, 0.5]]), "outside"),
    (zone("x", [[0.1, 0.1], [math.nan, 0.1], [0.5, 0.5]]), "outside"),
    (zone("x", [[0.1, 0.1], [math.inf, 0.1], [0.5, 0.5]]), "outside"),
    (zone("x", [[0.1, 0.1], [True, 0.1], [0.5, 0.5]]), "not a number"),
    (zone("x", [[0.1, 0.1], [0.5], [0.5, 0.5]]), "pair"),
    (zone(None, SQUARE), "usable id"),
    (zone("  ", SQUARE), "usable id"),
    ({"id": "x", "polygon": SQUARE}, "name"),
])
def test_invalid_zones_are_rejected(raw, why):
    with pytest.raises(ZoneError, match=why):
        parse_zone(raw)


def test_duplicate_ids_and_closed_rings():
    with pytest.raises(ZoneError, match="duplicate"):
        validate_zones([zone("a", SQUARE), zone("a", U)])
    closed = parse_zone(zone("a", SQUARE + [SQUARE[0]]))
    assert len(closed.polygon) == 4
    assert validate_zones([]) == ()
    with pytest.raises(ZoneError):
        validate_zones("not a list")


def test_empty_zones_policy_drone_versus_fixed():
    drone = ZoneMap("drone", ())
    assert drone.active and drone.whole_frame and drone.assign(box(0.5, 0.5), SIZE) == (True, None)
    fixed = ZoneMap("fixed", ())
    assert not fixed.active and "without zones" in fixed.warning
    assert fixed.assign(box(0.5, 0.5), SIZE) == (False, None)
    unknown = ZoneMap("drone", None)  # no valid zone list: suspended, never "whole frame"
    assert not unknown.active and unknown.assign(box(0.5, 0.5), SIZE) == (False, None)


def test_invalid_zone_update_keeps_the_last_valid_zones():
    raw = {"id": 3, "name": "Fence", "kind": "fixed", "area_id": 1, "enabled": True,
           "rtsp_url": "rtsp://cam/3", "stream_path": "camera-3", "zones": [zone("fence", SQUARE)]}
    good = parse_camera(raw)
    bad = parse_camera(dict(raw, zones=[zone("fence", [[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]])]), good)
    assert bad.zones == good.zones and "intersects" in bad.zones_error
    first = parse_camera(dict(raw, zones=[zone("fence", [[0, 0], [1, 1]])]))
    assert first.zones is None and first.zones_error  # never [] after an error
    assert not ZoneMap("fixed", first.zones).active


def test_reference_points_bottom_centre_versus_overlap():
    zs = validate_zones([zone("ground", [[0.0, 0.6], [1.0, 0.6], [1.0, 1.0], [0.0, 1.0]])])
    feet_in = box(0.5, 0.65, h=0.3)  # feet inside, centre (y 0.5) outside
    assert ZoneMap("fixed", zs).assign(feet_in, SIZE) == (True, "ground")
    assert ZoneMap("fixed", zs, reference="center").assign(feet_in, SIZE) == (False, None)
    assert ZoneMap("fixed", zs, reference="overlap", min_overlap=0.1).assign(feet_in, SIZE) == (True, "ground")
    assert ZoneMap("fixed", zs, reference="overlap", min_overlap=0.5).assign(feet_in, SIZE) == (False, None)
    with pytest.raises(ValueError):
        ZoneMap("fixed", zs, reference="top")


def test_overlaps_follow_configured_order_and_keep_the_previous_zone():
    a = [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6], [0.1, 0.6]]
    b = [[0.4, 0.1], [0.9, 0.1], [0.9, 0.6], [0.4, 0.6]]
    zm = ZoneMap("fixed", validate_zones([zone("a", a), zone("b", b)]), hysteresis=0.02)
    both = box(0.5, 0.5)
    assert zm.assign(both, SIZE) == (True, "a")                    # order resolves the overlap
    assert zm.assign(both, SIZE, previous="b") == (True, "b")      # already in b: stays in b
    # just outside b (0.01 below its lower edge) but within the hysteresis: still b
    assert zm.assign(box(0.7, 0.61), SIZE, previous="b") == (True, "b")
    assert zm.assign(box(0.7, 0.61), SIZE) == (False, None)
    assert zm.assign(box(0.7, 0.65), SIZE, previous="b") == (False, None)
    # leaving b towards a: a takes over once outside b's margin
    assert zm.assign(box(0.2, 0.5), SIZE, previous="b") == (True, "a")
    assert zm.assign(box(0.5, 0.5), SIZE, previous="gone") == (True, "a")


def test_degenerate_and_non_finite_boxes():
    assert valid_box(0, 0, 0, 10, 100, 100) is None
    assert valid_box(5, 5, 4, 10, 100, 100) is None
    assert valid_box(math.nan, 0, 10, 10, 100, 100) is None
    assert valid_box(0, 0, math.inf, 10, 100, 100) is None
    assert valid_box(200, 0, 300, 10, 100, 100) is None             # wholly outside the frame
    assert valid_box(-5, -5, 50, 50, 100, 100) == (0, 0, 50, 50)    # clipped
    zm = ZoneMap("drone", ())
    assert zm.box(Obj(1, 1, 1, 9, 0, 0.9), SIZE) == (None, "degenerate")
    assert zm.box(Obj(1, 1, 5, 9, 0, 0.9), None) == (None, "no_size")


def test_experimental_filters_are_off_on_the_drone_and_reject_when_enabled():
    tiny = Obj(100, 100, 110, 120, 0, 0.9)  # 10 x 20 px in 1920x1080: area 0.0000965
    size = (1920, 1080)
    assert ZoneMap("drone", ()).filters.enabled is False
    assert ZoneMap("drone", ()).box(tiny, size)[0] is not None          # a far person is kept
    zm = ZoneMap("fixed", validate_zones([zone("a", SQUARE)]), filters=BoxFilters(enabled=True))
    assert zm.box(tiny, size) == (None, "tiny")
    assert zm.box(Obj(0, 0, 1900, 1000, 0, 0.9), size) == (None, "huge")
    assert zm.box(Obj(0, 0, 20, 400, 0, 0.9), size) == (None, "tall")
    assert zm.box(Obj(0, 0, 400, 50, 0, 0.9), size) == (None, "wide")
    assert zm.box(Obj(100, 100, 160, 260, 0, 0.9), size)[1] is None
