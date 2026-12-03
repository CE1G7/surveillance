import json

import numpy as np

from data import Frame, Obj


def test_obj_to_dict_converts_types():
    obj = Obj(np.float32(1.5), 2, 3, 4, np.int64(0))
    d = obj.to_dict()

    assert d == {"x1": 1.5, "y1": 2.0, "x2": 3.0, "y2": 4.0, "type": 0}
    assert type(d["x1"]) is float
    assert type(d["type"]) is int
    json.dumps(d)  # numpy types would make this fail


def test_frame_to_dict_without_objs():
    frame = Frame(7, image=None)
    assert frame.to_dict() == {"id": 7, "objs": []}


def test_frame_to_dict_excludes_image():
    frame = Frame(3, np.zeros((2, 2, 3)), [Obj(0, 0, 1, 1, 0)])
    d = frame.to_dict()

    assert "image" not in d
    assert d["id"] == 3
    assert len(d["objs"]) == 1
