"""Unit tests for zone validation, ray-casting, reference points and border hysteresis."""
import math

import pytest

from config import parse_camera
from data import Obj
from zones import ZoneError, ZoneMap, parse_zone, point_in_polygon, valid_box, validate_zones

SQUARE = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]
U = [[0.2, 0.2], [0.4, 0.2], [0.4, 0.6], [0.6, 0.6], [0.6, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
SIZE = (1000, 1000)


def _z(zid, poly, name="z"):
    return {"id": zid, "name": name, "polygon": poly}


def _box(cx, bottom, w=0.04, h=0.1):
    return (1000 * (cx - w / 2), 1000 * (bottom - h), 1000 * (cx + w / 2), 1000 * bottom)


def test_concave_polygon_and_boundary_inclusion():
    (u,) = validate_zones([_z("u", U)])
    assert u.contains(0.3, 0.5) and u.contains(0.7, 0.5) and u.contains(0.5, 0.7)
    assert not u.contains(0.5, 0.4)
    assert u.contains(0.4, 0.4) and u.contains(0.2, 0.2)
    assert point_in_polygon(0.3, 0.3, u.polygon)


@pytest.mark.parametrize("raw, why", [
    (_z("x", [[0.1, 0.1], [0.5, 0.1], [0.3, 0.1]]), "zero area"),
    (_z("x", [[0.1, 0.1], [0.5, 0.1], [0.5, 0.1], [0.1, 0.1]]), "fewer than 3"),
    (_z("x", [[0.1, 0.1], [1.2, 0.1], [0.5, 0.5]]), "outside"),
    (_z("x", [[0.1, 0.1], [math.nan, 0.1], [0.5, 0.5]]), "outside"),
    (_z("x", [[0.1, 0.1], [True, 0.1], [0.5, 0.5]]), "not a number"),
    (_z("x", [[0.1, 0.1], [0.5], [0.5, 0.5]]), "pair"),
    (_z(None, SQUARE), "usable id"),
    ({"id": "x", "polygon": SQUARE}, "name"),
])
def test_invalid_zones_are_rejected(raw, why):
    with pytest.raises(ZoneError, match=why):
        parse_zone(raw)


def test_duplicate_ids_closed_rings_and_empty_policy():
    with pytest.raises(ZoneError, match="duplicate"):
        validate_zones([_z("a", SQUARE), _z("a", U)])
    assert len(parse_zone(_z("a", SQUARE + [SQUARE[0]])).polygon) == 4
    assert ZoneMap("drone", ()).whole_frame is True
    assert ZoneMap("drone", ()).assign(_box(0.5, 0.5), SIZE) == (True, None)
    fixed = ZoneMap("fixed", ())
    assert not fixed.active and "without zones" in fixed.warning and fixed.assign(_box(0.5, 0.5), SIZE) == (False, None)
    assert not ZoneMap("drone", None).active


def test_invalid_zone_update_keeps_previous_valid_zones():
    raw = {"id": 3, "name": "Fence", "kind": "fixed", "area_id": 1, "enabled": True,
           "rtsp_url": "rtsp://cam/3", "stream_path": "camera-3", "zones": [_z("fence", SQUARE)]}
    good = parse_camera(raw)
    bad = parse_camera(dict(raw, zones=[_z("fence", [[0.1, 0.1], [0.5, 0.1]])]), good)
    assert bad.zones == good.zones and bad.zones_error
    first_bad = parse_camera(dict(raw, zones=[_z("fence", [[0, 0], [1, 1]])]))
    assert first_bad.zones is None and not ZoneMap("fixed", first_bad.zones).active


def test_reference_points_hysteresis_and_valid_box():
    a, b = [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6], [0.1, 0.6]], [[0.4, 0.1], [0.9, 0.1], [0.9, 0.6], [0.4, 0.6]]
    zm = ZoneMap("fixed", validate_zones([_z("a", a), _z("b", b)]), hysteresis=0.02)
    assert zm.assign(_box(0.5, 0.5), SIZE) == (True, "a")
    assert zm.assign(_box(0.5, 0.5), SIZE, previous="b") == (True, "b")
    assert zm.assign(_box(0.7, 0.61), SIZE, previous="b") == (True, "b")
    assert zm.assign(_box(0.7, 0.61), SIZE) == (False, None)

    ground = validate_zones([_z("g", [[0, 0.6], [1, 0.6], [1, 1], [0, 1]])])
    feet_in = _box(0.5, 0.65, h=0.3)
    assert ZoneMap("fixed", ground, reference="bottom").assign(feet_in, SIZE) == (True, "g")
    assert ZoneMap("fixed", ground, reference="center").assign(feet_in, SIZE) == (False, None)
    assert valid_box(-5, -5, 50, 50, 100, 100) == (0, 0, 50, 50)
    assert valid_box(0, 0, 0, 10, 100, 100) is None
    assert zm.box(Obj(1, 1, 1, 9, 0, 0.9), SIZE) == (None, "degenerate")
