"""Small public-format fixtures. No network, weights or external dataset required."""

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

# CI invokes pytest from edge/, while local CPU runs start at the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from edge.tools import aerial_sanity as sanity
    from edge.tools import build_aerial_dataset as data
finally:
    sys.path.pop(0)


def test_original_visdrone_columns_ignored_and_duplicates():
    text = "\n".join(f"{i},1,2,4,1,{i},0,2" for i in range(12))
    rows, person, both = data.convert_annotations(text + "\n1,1,2,4,0,1,0,0\n1,1,2,4,1,2,0,0", 20, 10)
    assert [r["status"] for r in rows] == [
        "ignored", "person", "person", *(["vehicle"] * 8), "others", "score_zero", "duplicate"]
    assert rows[-1]["duplicate_of"] == 2
    assert rows[1]["occlusion"] == 2
    assert person.splitlines()[0] == "0 0.1000000000 0.3000000000 0.1000000000 0.4000000000"
    assert len(person.splitlines()) == 2 and len(both.splitlines()) == 10


@pytest.mark.parametrize("line", ["", "0,0,1,2,1,12,0,0", "0,0,1,2,2,1,0,0",
                                  "0,0,0,1,1,1,0,0", "9,0,2,1,1,1,0,0", "1 .5 .5 .1 .1"])
def test_original_rejects_bad_rows_and_converted_input(line):
    with pytest.raises(ValueError):
        data.convert_annotations(line, 10, 10)


@pytest.mark.parametrize("source,limit,people,vehicles", [
    ("visdrone_ultralytics", 10, [0, 1], list(range(2, 10))),
    ("coco_yolo80", 80, [0], [1, 2, 3, 5, 7]),
])
def test_zero_based_inputs_no_second_shift(source, limit, people, vehicles):
    text = "\n".join(f"{i} {(i+1)/100} .5 .01 .2" for i in range(limit))
    rows, one, two = data.convert_yolo(text, 100, 50, source)
    assert [r["category"] for r in rows if r["status"] == "person"] == people
    assert [r["category"] for r in rows if r["status"] == "vehicle"] == vehicles
    assert len(one.splitlines()) == len(people)
    assert len(two.splitlines()) == len(people) + len(vehicles)
    for cls in (-1, limit):
        with pytest.raises(ValueError):
            data.convert_yolo(f"{cls} .5 .5 .1 .1", 10, 10, source)
    with pytest.raises(ValueError):
        data.convert_yolo("0,0,1,1,1,2,0,1", 10, 10, source)


def test_coco_official_ids_and_crowd():
    names = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck"]
    categories = [dict(id=i, name=n) for i, n in enumerate(names, 1)]
    anns = [dict(id=i, category_id=i, iscrowd=0, bbox=[i, 1, 2, 5]) for i in range(1, 9)]
    anns.append(dict(id=9, category_id=1, iscrowd=1, bbox=[0, 0, 10, 10]))
    rows, one, two = data.convert_coco(anns, 10, 10, categories)
    assert rows[-1]["status"] == "iscrowd"
    assert [r["category"] for r in rows if r["status"] == "vehicle"] == [2, 3, 4, 6, 8]
    assert len(one.splitlines()) == 1 and len(two.splitlines()) == 6
    categories[0]["name"] = "car"
    with pytest.raises(ValueError, match="category table"):
        data.convert_coco(anns, 10, 10, categories)


@pytest.mark.parametrize("coords", ["nan .5 .1 .1", ".5 inf .1 .1", ".5 .5 0 .1",
                                    ".5 .5 .1 -1", ".5 .5 .2 1.1", "0 .5 .2 .1", "1.1 .5 .1 .1"])
def test_invalid_coordinates(coords):
    with pytest.raises(ValueError):
        data.convert_yolo("0 " + coords, 50, 20, "coco_yolo80")


def fixture_record(tmp_path, name, split, labels):
    path = tmp_path / (name + ".jpg")
    Image.new("RGB", (100, 50), (100, 70, 50)).save(path)
    rows, _, _ = data.convert_yolo(labels, 100, 50, "coco_yolo80")
    return dict(id=name, source="coco", split=split, path=str(path), width=100, height=50, rows=rows)


def test_variants_keep_vehicles_share_images_and_generate_montage(tmp_path):
    records = [fixture_record(tmp_path, "street", "train", "2 .5 .5 .4 .4\n7 .2 .2 .1 .1"),
               fixture_record(tmp_path, "empty", "calibration", "4 .5 .5 .4 .4"),
               fixture_record(tmp_path, "person", "val", "0 .5 .5 .4 .4")]
    root = tmp_path / "output"
    data.write_dataset(root, root, records)
    for variant, counts in [("1class", [0, 0, 1]), ("2class", [2, 0, 1])]:
        config = yaml.safe_load((root / f"dataset_{variant}.yaml").read_text())
        calibrate = yaml.safe_load((root / f"calibration_{variant}.yaml").read_text())
        assert calibrate["train"] == calibrate["val"] == "calibration.txt"
        assert config["train"] == "train.txt" and config["val"] == "val.txt"
        for r, count in zip(records, counts):
            view = Path(config["path"])
            path = view / (view / (r["split"] + ".txt")).read_text().strip()
            assert path.samefile(r["path"])
            labels = (view / "labels" / r["split"] / (r["id"] + ".txt")).read_text()
            assert len(labels.splitlines()) == count
            if count == 2:
                assert all(line.startswith("1 ") for line in labels.splitlines())
    with pytest.raises(ValueError):
        data.verify_labels(records[0], "", 2)
    assert data.summarize(records)["empty_labels"] == {"1class": 2, "2class": 1}
    name = "sanity_check_samples.jpg"
    sanity.sheet(root, name, [(r, None) for r in records], 3, (840, 420))
    image = cv2.imread(str(root / name))
    assert image.shape == (504, 2520, 3)
    assert image[84+126, 2*840+420, 1] > 170  # person at top edge of its box


@pytest.mark.parametrize("distance,exact", [(0, True), (6, False), (7, False)])
def test_leakage_across_splits(distance, exact):
    items = [dict(id="a", sequence="a", split="train", image_sha256="a", pixel_sha256="1", phash=0),
             dict(id="b", sequence="b", split="calibration", image_sha256="b",
                  pixel_sha256="1" if exact else "2", phash=(1 << distance)-1)]
    pairs = list(data.matches(items))
    if distance <= 6:
        with pytest.raises(ValueError, match="leakage"):
            data.check_leakage(items, pairs)
    else:
        data.check_leakage(items, pairs)
    for field in ("sequence", "image_sha256"):
        with pytest.raises(ValueError, match="leakage"):
            data.check_leakage([items[0], dict(items[1], **{field: items[0][field]})], [])


def test_letterbox_alignment_and_odd_padding():
    image = np.zeros((51, 100, 3), np.uint8)
    image[10:30, 20:40] = 255
    canvas, boxes = sanity.letterbox(image, [[20, 10, 40, 30]])
    assert canvas.shape == (1280, 1280, 3)
    np.testing.assert_allclose(boxes[0], [256, 441, 512, 697])
    y, x = np.where(canvas[:, :, 0] > 127)
    np.testing.assert_allclose([x.min(), y.min(), x.max()+1, y.max()+1], boxes[0], atol=1)


def test_legacy_0a_records_and_comparable_index(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "converted"
    (source / "images").mkdir(parents=True)
    (source / "annotations").mkdir()
    for i in (1, 2):
        Image.new("RGB", (16, 16)).save(source / f"images/{i}.jpg")
        (source / f"annotations/{i}.txt").write_text(f"0,0,4,8,1,{i},0,0")
    summary = data.build(source, output, 2)
    assert summary["excluded_ids"] == ["1", "2"]
    assert (output / "comparable.txt").read_text() == ""
    assert json.loads((output / "records.jsonl").read_text().splitlines()[0])["rows"][0]["category"] == 1


def test_coco_sampling_reproducible_excludes_crowd_only_and_unannotated(monkeypatch):
    monkeypatch.setitem(data.sources.QUOTAS, "test", (1, 1, 1, 1))
    categories = [dict(id=i, name=n) for i, n in {**data.sources.COCO_NAMES, 5: "airplane"}.items()]
    labels = [(1, 2), (1,), (2,), (5,), (1, 5), ()]
    inputs = dict(categories=categories, images=[dict(id=i) for i in range(len(labels))],
                  annotations=[dict(image_id=i, category_id=c, iscrowd=int(i == 4 and c == 1))
                               for i, cats in enumerate(labels) for c in cats])
    selected = data.sources.select_coco(inputs, "test")
    assert [image["id"] for image, _ in selected] == [0, 1, 2, 3]
    inputs["images"].reverse()
    assert data.sources.select_coco(inputs, "test") == selected


def test_partition_reserves_connected_groups_and_all_video_matches():
    rng = random.Random(42)

    def sample(i, sequence, source="visdrone", split="train", status="person"):
        return dict(id=str(i), source=source, sequence=sequence, original_split=split,
                    image_sha256=str(i), pixel_sha256=str(i), phash=rng.getrandbits(63),
                    rows=[dict(status=status)])

    records = [sample(i, f"coco_{i}", "coco", status="person" if i < 100 else
                      "vehicle" if i < 130 else "other") for i in range(150)]
    records.extend(sample(i, "visdrone_0000042") for i in range(150, 400))
    linked = sample(400, "visdrone_0000043")
    neighbour = sample(401, "independent")
    neighbour["phash"] = linked["phash"] ^ 7
    reserved = sample(402, "visdrone_0000081", split="val")
    conflict = sample(403, "visdrone_0000084")
    video_match = sample(404, "different")
    frame = dict(sample(405, "video"), phash=video_match["phash"] ^ 1, split="val")
    unrelated = sample(406, "independent_train")
    records.extend([linked, neighbour, reserved, conflict, video_match, unrelated])
    kept, audit = data.partition(records, [frame])
    assert linked["split"] == neighbour["split"] == "calibration"
    assert unrelated["split"] == "train" and reserved["split"] == "val"
    assert conflict not in kept and video_match not in kept
    assert len(kept) == 404 and audit["leakage"] == 0


def test_original_pixel_height_bins_and_unique_image_counts():
    record = dict(rows=[dict(status="person", category=1, xywh=[0, 0, 1, h])
                        for h in (15.99, 16, 31.99, 32, 95.99, 96)])
    sizes = data.summarize([record])["strata"]["person"]["height_px"]
    assert {k: v["instances"] for k, v in sizes.items()} == {"tiny": 1, "small": 2, "medium": 2, "large": 1}
    assert all(v["images"] == 1 for v in sizes.values())
