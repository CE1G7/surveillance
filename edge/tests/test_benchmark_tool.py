"""CPU checks for the 0B protocol. No model loads or CUDA calls."""
import importlib.util
import json
from pathlib import Path

import pytest

tool = Path(__file__).resolve().parents[1] / "tools" / "benchmark.py"
spec = importlib.util.spec_from_file_location("benchmark_tool", tool)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def row(line, x=0, h=10, category=1, score=1):
    return dict(line=line, category=category, score=score,
                status="person", xywh=[x, 0, 10, h])


def test_union_neutralizes_only_unmatched_predictions():
    box = [0, 0, 10, 10]
    assert bench.ious([box], [[0, 0, 5, 10]])[0, 0] == .5
    assert bench.ignored(box, [[0, 0, 3, 10], [3, 0, 5, 10]])
    assert not bench.ignored(box, [[0, 0, 3, 10], [1, 0, 4, 10]])
    rows = [row(1), row(2, category=0), row(3, x=20, score=0), row(4, x=40, category=11)]
    boxes = [[x, 0, x+10, 10, s] for x, s in [(0, .8), (0, .9), (20, .7), (40, .6)]]
    tags, outcomes = bench.match(boxes, rows)
    assert len(tags) == 1
    assert [s[0] for _, s in outcomes] == [0, -1, -2, -2]


def test_ap_thresholds_original_height_and_json():
    records = {"a": {"rows": [row(1), row(2, x=20, h=16, category=2)]}}
    frames = [{"id": "a", "boxes": [[0, 0, 10, 10, .8], [20, 0, 25, 16, .5]]}]
    m = bench.evaluate(frames, records, .25)
    assert m["ap50"] == 1
    assert m["ap50_95"] == pytest.approx((1 + 9 * 51 / 101) / 10)
    assert m["points"]["0.25"]["strata"]["small"]["recall"] == 1
    point = m["points"]["0.5"]
    assert (point["tp"], point["fn"], point["fp"]) == (1, 1, 0)
    assert point["strata"]["tiny"]["recall"] == 1
    assert point["strata"]["people"]["recall"] == 0
    report = bench.make_report("detector", {"git": "test"}, [{"rss_MB": 1}], {"metrics": m})
    parsed = json.loads(json.dumps(report, allow_nan=False))
    assert parsed["schema_version"] == 1
    assert parsed["resources"]["summary"]["rss_MB"] == {"n": 1, "p50": 1, "p95": 1, "max": 1}
    assert parsed["metrics"]["pr50"]["recall"] == [.5, 1]
    assert bench.evaluate([{"id": "a", "boxes": []}], records, .25)["ap50"] == 0


def test_ties_use_line_order_and_each_gt_once():
    rows = [row(2, x=2, category=2), row(1)]
    tags, result = bench.match([[1, 0, 11, 10, .9]]*3, rows)
    assert "pedestrian" in tags[0]
    assert [s[0] for _, s in result] == [0, 1, -1]


def test_negative_ranges_and_frame_votes():
    frames = [dict(id=i, repeat=False, boxes=[[0, 0, 5, 5, .8]]*2) for i in range(4)]
    filtered = bench.votes(frames, 10, .5, "off", "3of5")
    assert [bool(f["boxes"]) for f in filtered] == [False, False, True, True]
    meta = dict(negative_ranges_inclusive=[[0, 1]], fps="10/1")
    neg = bench.negative_report(meta, filtered, [{"first": 2}])
    assert neg["verified_frames"] == neg["analyzed"] == 2
    assert neg["false_events_by_first_hit"] == neg["boxes"] == 0
    assert neg["unique_analyzed_hours"] == pytest.approx(.2 / 3600)


def test_historical_boundaries_and_pending_event_at_eof():
    assert bench.closure_probe() == {"empty_frames": 21, "timeouts": 11}
    rows = [dict(id=i, boxes=[[0, 0, 10, 10, .8]] if i in (0, 21, 43) else [])
            for i in range(44)]
    events = bench.TraceSource(rows, [], 10).play()
    assert [(e["first"], e["last"], e["hits"]) for e in events] == [(0, 21, 2), (43, 43, 1)]
    assert events[0]["close_s"] == pytest.approx(4.2)
    assert events[1]["close_s"] == pytest.approx(4.3)
    split = bench.TraceSource([rows[0], rows[21]], [1] * 11, 10).play()
    assert len(split) == 2 and split[0]["close_s"] == 11
