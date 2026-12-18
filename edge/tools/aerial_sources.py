"""Public inputs for build_aerial_dataset --phase2a. No implicit network access."""

import hashlib
import json
import random
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = Path("/mnt/data/surveillance_yolo")
VIS = "VisDrone2019-DET-"
VIS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
COCO_URL = "http://images.cocodataset.org/"
COCO_NAMES = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}
# person + vehicle, person only, vehicle only, neither. Exclude unannotated
# scenes and crowd-only targets from negative pools.
QUOTAS = {"train2017": (1250, 1250, 600, 400), "val2017": (100, 100, 60, 40)}
SEED = 42

# Conservative links from visual review of the public DET contact sheets.
# A sequence prefix alone misses changes in angle, flight or time of day.
SCENES = {
    "truck_yards": [7, 8, 10],
    "river_walk": [13, 16, 21, 22, 23, 24],
    "dance_square": [30, 31, 36, 37, 39, 40],
    "circular_plaza": [42, 43, 45, 46, 47, 48, 50],
    "night_stage": [55, 56],
    "court_plaza": [68, 69],
    "red_blue_courts": [81, 84, 85, 86],
    "park_paths": [98, 99, 100, 101, 102],
    "evening_street": [106, 107, 115, 116],
    "night_highway": [109, 110, 111, 112, 113, 114],
    "blue_roofs": [129, 130, 132, 133],
    "shop_avenue": [153, 154, 155, 156, 157],
    "tree_avenue": [165, 166, 167],
    "market_crossing": [193, 194, 195, 196, 197],
    "divided_road": [198, 199, 200, 201],
    "residential_road": [213, 214],
    "courts_road": [220, 221, 222],
    "blue_signs": [223, 224, 225, 226],
    "warehouses": [235, 236, 237, 238, 239, 240, 242],
    "yellow_facade": [244, 249],
    "red_roofs": [247, 248, 251, 252, 253, 254],
    "tree_median": [269, 270],
    "sunset_junction": [276, 277, 279, 280, 281],
    "motorway": [283, 284],
    "bus_junction": [295, 296, 297],
    "diagonal_crossing": [301, 303, 304, 305],
    "green_bus": [308, 309],
    "median_crossing": [325, 326, 327, 329, 330, 331, 333, 334],
    "shop_fronts": [335, 338],
    "sunlit_avenue": [339, 342],
    "junction": [343, 345, 346, 349],
    "crosswalks": [356, 357, 358, 359, 360, 361],
    "market": [363, 364],
    "night_streets": [9999945],
    "night_lights": [9999948, 9999950],
    "campus": [9999987, 9999989],
    "autumn_roads": [9999994, 9999997],
}
# Reserve whole reviewed groups: daylight, dense pedestrians, night and negatives.
CALIBRATION_SCENES = ("truck_yards", "dance_square", "circular_plaza", "campus", "night_streets")



def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_categories(categories):
    mapping = {row["id"]: row["name"] for row in categories}
    if len(mapping) != len(categories) or any(mapping.get(i) != name for i, name in COCO_NAMES.items()):
        raise ValueError("unexpected COCO category table")
    return mapping


def select_coco(data, split):
    """Sample sorted identities, independent of JSON image order and download timing."""
    categories = validate_categories(data["categories"])
    annotations = defaultdict(list)
    for row in data["annotations"]:
        if row["category_id"] not in categories or row["iscrowd"] not in (0, 1):
            raise ValueError(f"invalid COCO annotation {row['id']}")
        annotations[row["image_id"]].append(row)
    pools = [[] for _ in range(4)]
    for image in sorted(data["images"], key=lambda item: item["id"]):
        rows = annotations.get(image["id"])
        if not rows:
            continue
        targets = {int(r["category_id"] != 1) for r in rows if r["category_id"] in COCO_NAMES}
        positives = {int(r["category_id"] != 1) for r in rows
                     if r["category_id"] in COCO_NAMES and not r["iscrowd"]}
        if targets != positives:
            continue
        pools[2 * (0 not in targets) + (1 not in targets)].append((image, rows))
    rng = random.Random(SEED)
    return [pair for pool, count in zip(pools, QUOTAS[split]) for pair in rng.sample(pool, count)]


def check_space():
    for path, minimum in [(Path("/"), 5), (ROOT, 20)]:
        if shutil.disk_usage(path).free < minimum * 2**30:
            raise OSError(f"{path}: less than {minimum} GiB free")


def fetch(url, path, verify):
    """Publish only complete, verified downloads. Resume at file granularity."""
    import requests

    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    for attempt in range(5):
        check_space()
        try:
            with requests.get(url, timeout=(10, 60), stream=True) as response:
                response.raise_for_status()
                with part.open("wb") as stream:
                    for block in response.iter_content(256 * 1024):
                        stream.write(block)
            verify(part)
            part.replace(path)
            return
        except (requests.RequestException, OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)
        finally:
            part.unlink(missing_ok=True)


def coco_image(split, image):
    name = f"{image['id']:012d}.jpg"
    if image["file_name"] != name:
        raise ValueError("invalid COCO file name")
    return ROOT / "raw/coco/images" / split / name, f"{COCO_URL}{split}/{name}"


def download_image(item):
    split, image = item
    path, url = coco_image(split, image)

    def verify(file):
        with Image.open(file) as im:
            if im.format != "JPEG" or im.size != (image["width"], image["height"]):
                raise ValueError(f"unexpected JPEG: {file}")
            im.load()
        with file.open("rb") as stream:
            stream.seek(-2, 2)
            if stream.read() != b"\xff\xd9":
                raise ValueError(f"missing JPEG end marker: {file}")

    fetch(url, path, verify)


def coco_selection():
    selected, tables = {}, {}
    for split in QUOTAS:
        path = ROOT / f"raw/coco/annotations/instances_{split}.json"
        data = json.loads(path.read_bytes())
        selected[split] = select_coco(data, split)
        tables[split] = dict(categories=data["categories"], licenses=data["licenses"], sha256=sha256(path))
        del data
    return selected, tables


def download_coco(selected):
    items = [(split, image) for split, pairs in selected.items() for image, _ in pairs]
    with ThreadPoolExecutor(max_workers=16) as workers:
        for i, _ in enumerate(workers.map(download_image, items), 1):
            if i % 200 == 0:
                print(f"Verified {i}/{len(items)} COCO JPEGs", flush=True)


def archives(download):
    """Pin the three public archives. Check each extracted input against its archive."""
    sources = {
        "visdrone/VisDrone2019-DET-train.zip": (
            VIS_URL + VIS + "train.zip", "86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84"),
        "visdrone/VisDrone2019-DET-val.zip": (
            VIS_URL + VIS + "val.zip", "abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9"),
        "coco/annotations_trainval2017.zip": (
            COCO_URL + "annotations/annotations_trainval2017.zip",
            "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"),
    }
    result = {}
    for name, (url, digest) in sources.items():
        path = ROOT / "raw" / name

        def verify(file):
            if sha256(file) != digest:
                raise ValueError(f"source hash mismatch: {file}")

        if download:
            fetch(url, path, verify)
        else:
            verify(path)
        with ZipFile(path) as archive:
            for member in archive.namelist():
                if name.startswith("coco/"):
                    if not member.startswith("annotations/instances_"):
                        continue
                elif not member.endswith((".jpg", ".txt")) or "/._" in member:
                    continue
                extracted = path.parent / member
                if download and not extracted.exists():
                    check_space()
                    archive.extract(member, path.parent)
                with archive.open(member) as original, extracted.open("rb") as local:
                    for block in iter(lambda: original.read(1024 * 1024), b""):
                        if block != local.read(len(block)):
                            raise ValueError(f"source mismatch: {member}")
                    if local.read(1):
                        raise ValueError(f"trailing bytes: {member}")
        result[name] = dict(url=url, sha256=digest)
    return result
