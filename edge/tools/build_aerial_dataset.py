"""Build the frozen public comparison set with --phase2a [--download].

Uses /mnt/data/surveillance_yolo, the pinned 0A manifests, eval/visdrone_val
and work/*.hashes. --download fetches only missing public sources. The
dataset directory must be absent or empty. Read the resulting records.jsonl
alongside the YOLO labels for ignored regions and source metadata.

Legacy 0A: convert original VisDrone2019-DET pairs, never preconverted labels.

Run with an extracted source (images/ and annotations/) and an empty output
directory. labels/ is person-only. labels_two_class/ adds vehicles. Both
share the original images. Evaluation must consult records.jsonl for ignored
regions, source categories, truncation and occlusion. Line numbers start at 1.
"""

import argparse
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

if __package__:
    from . import aerial_sources as sources
else:
    import aerial_sources as sources

ROOT = sources.ROOT
sha256 = sources.sha256
CLASSES = ("person", "vehicle")
SPLITS = ("train", "calibration", "val")
VARIANTS = ("1class", "2class")


def parse_row(line, width, height):
    """The eight original columns are integers, so NaN and infinity are invalid."""
    fields = line.rstrip().removesuffix(",").split(",")
    if len(fields) != 8:
        raise ValueError("expected eight original VisDrone columns")
    x, y, w, h, score, category, truncation, occlusion = map(int, fields)
    if category not in range(12):
        raise ValueError(f"unexpected category {category}")
    if score not in (0, 1) or truncation not in (0, 1) or occlusion not in (0, 1, 2):
        raise ValueError("invalid score, truncation or occlusion flag")
    if w <= 0 or h <= 0:
        raise ValueError("degenerate box")
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError("box outside image")

    if score == 0 or category in (0, 11):
        status = {0: "ignored", 11: "others"}.get(category, "score_zero")
    else:
        status = "person" if category in (1, 2) else "vehicle"
    return dict(xywh=[x, y, w, h], score=score, category=category,
                truncation=truncation, occlusion=occlusion, status=status)


def convert_annotations(text, width, height):
    """Retain every source row, deduplicating only the remapped positives."""
    rows = []
    if not text.strip():
        raise ValueError("empty annotation requires review")
    for number, line in enumerate(text.splitlines(), 1):
        try:
            row = parse_row(line, width, height)
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from exc
        row["line"] = number
        rows.append(row)
    return render_labels(rows, width, height)


def render_labels(rows, width, height):
    persons, combined = [], []
    seen = {}
    for number, row in enumerate(rows, 1):
        if row["status"] not in ("person", "vehicle"):
            continue
        cls = 0 if row["status"] == "person" else 1
        x, y, w, h = row["xywh"]
        key = (cls, x, y, w, h)
        if key in seen:
            row.update(status="duplicate", duplicate_of=seen[key])
            continue
        seen[key] = number
        coords = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
        label = f"{cls} " + " ".join(f"{v:.10f}" for v in coords) + "\n"
        combined.append(label)
        if cls == 0:
            persons.append(label)
    return rows, "".join(persons), "".join(combined)


def build(source, output, expected=548):
    """Validate all pairs before publishing a new directory. Never merge runs."""
    source, output = source.resolve(), output.resolve()
    images = {p.stem: p for p in (source / "images").glob("*.jpg")}
    annotations = {p.stem: p for p in (source / "annotations").glob("*.txt")}
    if images.keys() != annotations.keys() or not images or len(images) != expected:
        raise ValueError(f"expected {expected} matched pairs, got "
                         f"{len(images)} images and {len(annotations)} annotations")
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("source and output must be separate")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"nonempty output: {output}")

    counts = Counter()
    categories = Counter()
    scores = Counter()
    by_image = Counter()
    hashes = {}
    duplicate_images = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        for folder in ("images", "labels", "labels_two_class"):
            (stage / folder).mkdir(parents=True)
        with (stage / "records.jsonl").open("w", encoding="utf-8") as records:
            for stem, image in sorted(images.items()):
                annotation = annotations[stem]
                digest = sha256(image)
                annotation_hash = sha256(annotation)
                if digest in hashes:
                    first, first_hash = hashes[digest]
                    duplicate_images.append(dict(first=first, duplicate=stem,
                                                 conflicting_annotations=first_hash != annotation_hash))
                else:
                    hashes[digest] = stem, annotation_hash
                with Image.open(image) as im:
                    im.load()
                    width, height = im.size
                try:
                    rows, people, both = convert_annotations(
                        annotation.read_text(encoding="utf-8"), width, height
                    )
                except ValueError as exc:
                    raise ValueError(f"{annotation}: {exc}") from exc
                counts.update(row["status"] for row in rows)
                categories.update(row["category"] for row in rows)
                scores.update(row["score"] for row in rows)
                by_image.update({row["status"] for row in rows})
                shutil.copyfile(image, stage / "images" / image.name)
                (stage / "labels" / annotation.name).write_text(people, encoding="ascii")
                (stage / "labels_two_class" / annotation.name).write_text(both, encoding="ascii")
                record = dict(id=stem, width=width, height=height, image_sha256=digest,
                              annotation_sha256=annotation_hash, rows=rows)
                records.write(json.dumps(record, separators=(",", ":")) + "\n")

        # Keep all originals for auditing. Neither annotation wins a conflict.
        excluded = {pair["duplicate"] for pair in duplicate_images}
        excluded.update(pair["first"] for pair in duplicate_images if pair["conflicting_annotations"])
        with (stage / "comparable.txt").open("w", encoding="utf-8") as index:
            for stem in sorted(images.keys() - excluded):
                index.write(f"./images/{stem}.jpg\n")
        summary = dict(
            format="VisDrone2019-DET original -> YOLO xywh normalized v1",
            source=str(source), pairs=len(images), rows=counts.total(),
            unique_image_hashes=len(hashes), duplicate_images=duplicate_images,
            comparable_images=len(images) - len(excluded), excluded_ids=sorted(excluded),
            categories=dict(categories), scores=dict(scores), statuses=dict(counts),
            images_with_status=dict(by_image), person_only_labels=counts["person"],
            two_class_labels=counts["person"] + counts["vehicle"],
            ignore_statuses=["ignored", "others", "score_zero"],
            duplicates="First positive per mapped class and pixel box retained",
            records_sha256=sha256(stage / "records.jsonl"),
            converter_sha256=sha256(Path(__file__)),
        )
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(output)
    return summary


def validate_xywh(coords):
    """Check normalized centers, extents and corners (allow 10-decimal rounding)."""
    x, y, w, h = coords
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in coords) or w <= 0 or h <= 0:
        raise ValueError(f"invalid normalized box {coords}")
    if min(x - w/2, y - h/2, 1 - x - w/2, 1 - y - h/2) < -1e-10:
        raise ValueError(f"box outside image {coords}")


def yolo_rows(text, classes):
    for line in text.splitlines():
        category, *values = line.split()
        category = int(category)
        if category not in range(classes):
            raise ValueError(f"unexpected class {category}")
        coords = tuple(map(float, values))
        validate_xywh(coords)
        yield category, coords


def convert_yolo(text, width, height, source):
    """Already zero-based inputs only. The caller must specify the source space."""
    limit, persons, vehicles = {
        "visdrone_ultralytics": (10, {0, 1}, set(range(2, 10))),
        "coco_yolo80": (80, {0}, {1, 2, 3, 5, 7}),
    }[source]
    rows = []
    for i, (category, (x, y, w, h)) in enumerate(yolo_rows(text, limit), 1):
        status = "person" if category in persons else "vehicle" if category in vehicles else "other"
        rows.append(dict(line=i, category=category, status=status,
                         xywh=[(x-w/2)*width, (y-h/2)*height, w*width, h*height]))
    return render_labels(rows, width, height)


def convert_coco(annotations, width, height, categories):
    mapping = sources.validate_categories(categories)
    rows = []
    if not annotations:
        raise ValueError("unannotated COCO image requires review")
    for annotation in annotations:
        category, crowd = annotation["category_id"], annotation["iscrowd"]
        if category not in mapping or crowd not in (0, 1):
            raise ValueError("invalid COCO category or iscrowd")
        x, y, w, h = annotation["bbox"]
        validate_xywh(((x+w/2)/width, (y+h/2)/height, w/width, h/height))
        status = "other"
        if crowd:
            status = "iscrowd"
        elif category in sources.COCO_NAMES:
            status = "person" if category == 1 else "vehicle"
        rows.append(dict(annotation_id=annotation["id"], category=category, iscrowd=crowd,
                         status=status, xywh=[x, y, w, h]))
    return render_labels(rows, width, height)


def fingerprint(path):
    """Match the 0A BGR pixel digest and 63-bit DCT hash exactly."""
    import cv2
    import numpy as np

    raw = path.read_bytes()
    if not raw.endswith(b"\xff\xd9"):
        raise ValueError(f"truncated JPEG: {path}")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode {path}")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    ac = cv2.dct(gray.astype(np.float32))[:8, :8].ravel()[1:]
    phash = int("".join(map(str, (ac > np.median(ac)).astype(int))), 2)
    return dict(width=w, height=h, image_sha256=hashlib.sha256(raw).hexdigest(),
                pixel_sha256=hashlib.sha256(img).hexdigest(), phash=phash)
def frozen_inputs():
    manifests = ROOT / "manifests"
    protocol = manifests / "protocol_0a.json"
    manifest = manifests / "sources_manifest_0a.json"
    if (sha256(protocol) != "f80d5cf644b30f6bdd882acc9f5c1f99f07ee8ca7d57dbded4fc79fb5b83ce64"
            or sha256(manifest) != json.loads(protocol.read_text())["manifest_sha256"][manifest.name]):
        raise ValueError("changed 0A protocol or source manifest")
    data = json.loads(manifest.read_text())
    summary = data["datasets"][0]["summary"]
    eval_dir = ROOT / "eval/visdrone_val"
    if sha256(eval_dir / "records.jsonl") != summary["records_sha256"]:
        raise ValueError("changed 0A records")
    comparable = {Path(p).stem for p in (eval_dir / "comparable.txt").read_text().splitlines()}
    frames, hashes = [], {}
    for video in data["videos"]:
        name = Path(video["id"]).stem
        path = ROOT / "work" / (name + ".hashes")
        fingerprints = json.loads(path.read_text())
        if len(fingerprints) != video["decoded_frames"]:
            raise ValueError(f"incomplete 0A frame hashes: {name}")
        hashes[name] = sha256(path)
        frames.extend(dict(id=f"{name}:{i}", pixel_sha256=digest, phash=phash,
                           split="val", sequence=video["scene_group"])
                      for i, (digest, phash) in enumerate(fingerprints))
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != (
            "374ddab4d1037861186b77fd4eecd70cb7699b9e03c27df0a76b5b983c1c613a"):
        raise ValueError("changed 0A video fingerprints")
    evidence = dict(protocol_sha256=sha256(protocol), manifest_sha256=sha256(manifest),
                    frame_hashes_sha256=hashes, frames=len(frames),
                    comparable_sha256=sha256(eval_dir / "comparable.txt"))
    return summary, comparable, frames, evidence


def read_visdrone(split, summary, comparable):
    directory = ROOT / "raw/visdrone" / (sources.VIS + split)
    files = sorted((directory / "images").glob("*.jpg"))
    ids = {file.stem for file in files}
    if len(files) != (548 if split == "val" else 6471) or ids != {
            p.stem for p in (directory / "annotations").glob("*.txt")}:
        raise ValueError(f"incomplete VisDrone {split}")
    if split == "val" and ids - set(summary["excluded_ids"]) != comparable:
        raise ValueError("changed 0A split")
    with ThreadPoolExecutor(8) as pool:
        for path, fp in zip(files, pool.map(fingerprint, files)):
            annotation = directory / "annotations" / (path.stem + ".txt")
            record = dict(id=path.stem, path=str(path), source="visdrone", domain="aerial",
                          sequence="visdrone_" + path.stem.split("_")[0], original_split=split,
                          annotation_sha256=sha256(annotation), **fp)
            try:
                rows, one, two = convert_annotations(annotation.read_text(), fp["width"], fp["height"])
            except ValueError as exc:
                # Quarantine the whole image. Never turn partial GT into a negative.
                if split == "val" or "degenerate box" not in str(exc):
                    raise ValueError(f"{path}: {exc}") from exc
                record["discard"] = str(exc)
                rows = []
            if split == "val":
                for folder, labels in (("labels", one), ("labels_two_class", two)):
                    if (ROOT / "eval/visdrone_val" / folder / annotation.name).read_text() != labels:
                        raise ValueError(f"0A conversion drift: {path}")
                if path.stem not in comparable:
                    record["discard"] = "0A conflicting annotations"
            record["rows"] = rows
            yield record


def read_coco(selected, tables):
    for split, pairs in selected.items():
        paths = [sources.coco_image(split, image) for image, _ in pairs]
        with ThreadPoolExecutor(8) as pool:
            for (image, annotations), (path, url), fp in zip(
                    pairs, paths, pool.map(fingerprint, [p for p, _ in paths])):
                if (fp["width"], fp["height"]) != (image["width"], image["height"]):
                    raise ValueError(f"COCO image size mismatch: {path}")
                rows, _, _ = convert_coco(annotations, fp["width"], fp["height"], tables[split]["categories"])
                key = "coco_" + path.stem
                yield dict(id=key, path=str(path), url=url, source="coco", domain="general",
                           license=image["license"], flickr_url=image["flickr_url"],
                           sequence=key, original_split=split.removesuffix("2017"), rows=rows, **fp)


def matches(records, frames=()):
    """All image-image and image-frame matches. Frames aren't compared with each other."""
    hashes = [r["phash"] for r in records] + [r["phash"] for r in frames]
    items = records + list(frames)
    for i, record in enumerate(records):
        for j in range(i + 1, len(items)):
            distance = (hashes[i] ^ hashes[j]).bit_count()
            if distance <= 6:
                other = items[j]
                exact = record["pixel_sha256"] == other["pixel_sha256"]
                yield record, other, distance, exact


def check_leakage(records, pairs):
    """Fail closed on identity, sequence, bytes, decoded pixels and near matches."""
    seen = {}
    for record in records:
        for field in ("id", "sequence", "image_sha256", "pixel_sha256"):
            key = field, record[field]
            if seen.setdefault(key, record["split"]) != record["split"]:
                raise ValueError(f"leakage: {key}")
    for left, right, _, exact in pairs:
        if left.get("discard") or right.get("discard"):
            continue
        if left["split"] != right["split"]:
            raise ValueError(f"leakage: {left['id']} / {right['id']}")
        if exact:
            raise ValueError(f"unresolved duplicate: {left['id']} / {right['id']}")


def partition(records, frames):
    """Connect sequences via perceptual matches before reserving entire groups."""
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate source identity")
    pairs = list(matches(records, frames))
    links = defaultdict(set)
    reserved = {r["sequence"] for r in records if r["original_split"] == "val"}
    reserved.update(r["sequence"] for r in frames)
    aerial_calibration = set()
    for scene, prefixes in sources.SCENES.items():
        sequences = {f"visdrone_{prefix:07d}" for prefix in prefixes}
        if scene in sources.CALIBRATION_SCENES:
            aerial_calibration.update(sequences)
        for sequence in sequences:
            links[sequence].update(sequences)
    for left, right, _, exact in pairs:
        a, b = left["sequence"], right["sequence"]
        links[a].add(b)
        links[b].add(a)
        if exact:
            for record in (left, right):
                if record.get("original_split") == "train":
                    record.setdefault("discard", "exact duplicate")
    groups = defaultdict(list)
    for r in records:
        if "discard" in r:
            continue
        if r["original_split"] == "val":
            r["split"] = "val"
        else:
            groups[r["sequence"]].append(r)

    pools = defaultdict(list)
    visited = set()
    for seq in sorted(groups):
        if seq in visited:
            continue
        component, pending = set(), {seq}
        while pending:
            key = pending.pop()
            component.add(key)
            pending.update(links[key] - component)
        visited.update(component)
        group = [r for key in sorted(component) for r in groups.get(key, ())]
        if component & reserved:
            for r in group:
                r["discard"] = "sequence, scene or near match reserved for dev_val"
            continue
        for r in group:
            r["split"] = "calibration" if component & aerial_calibration else "train"
        if group[0]["source"] == "coco":
            statuses = {row["status"] for row in group[0]["rows"]}
            pool = "person" if "person" in statuses else "vehicle" if "vehicle" in statuses else "empty"
            pools[pool].append(group)

    rng = random.Random(sources.SEED)
    for pool, goal in (("person", 100), ("vehicle", 30), ("empty", 20)):
        rng.shuffle(pools[pool])
        for group in pools[pool]:
            if len(group) <= goal:
                for r in group:
                    r["split"] = "calibration"
                goal -= len(group)
        if goal:
            raise ValueError(f"insufficient calibration groups: {pool} short by {goal}")

    kept = [r for r in records if not r.get("discard")]
    check_leakage(kept, pairs)
    for scene, prefixes in sources.SCENES.items():
        sequences = {f"visdrone_{prefix:07d}" for prefix in prefixes}
        if len({r["split"] for r in kept if r["sequence"] in sequences}) > 1:
            raise ValueError(f"scene leakage: {scene}")
    if not 400 <= sum(r["split"] == "calibration" for r in kept) <= 500:
        raise ValueError("unexpected calibration size")
    audit = dict(reviewed_scenes=sources.SCENES, calibration_scenes=sources.CALIBRATION_SCENES,
                 leakage=0, exact_duplicates_retained=0, invalid_boxes_retained=0, degenerate_boxes_retained=0,
                 limits="Visual groups and fingerprints do not prove absence of all crops or alternate views.",
                 comparisons=len(records) * (len(records)-1) // 2 + len(records) * len(frames),
                 method="0A: SHA256 bytes and BGR, DCT 63 AC Hamming <=6, sequence prefix + connected components",
                 pairs=[dict(a=a["id"], b=b["id"], distance=d, exact=exact,
                             retained=not (a.get("discard") or b.get("discard")))
                        for a, b, d, exact in pairs])
    return kept, audit


def summarize(records):
    """Count instances and distinct images for each class and stratum."""
    counts = Counter()
    strata = {c: {key: defaultdict(Counter) for key in ("height_px", "occlusion", "category")}
              for c in CLASSES}
    images = Counter()
    for r in records:
        present = set()
        for row in r["rows"]:
            cls = row["status"]
            counts[cls] += 1
            if cls not in CLASSES:
                continue
            h = row["xywh"][3]
            size = "tiny" if h < 16 else "small" if h < 32 else "medium" if h < 96 else "large"
            for key, value in (("height_px", size), ("occlusion", str(row.get("occlusion", "unknown"))),
                               ("category", str(row["category"]))):
                strata[cls][key][value]["instances"] += 1
                present.add((cls, key, value))
        for cls, key, value in present:
            strata[cls][key][value]["images"] += 1
        images.update({cls for cls, _, _ in present})
        images["empty"] += not present
    return dict(images=len(records), instances={c: counts[c] for c in CLASSES},
                images_with={c: images[c] for c in CLASSES},
                negatives={c: len(records)-images[c] for c in CLASSES},
                empty_labels={"1class": len(records)-images["person"], "2class": images["empty"]},
                excluded_rows={k: v for k, v in counts.items() if k not in CLASSES}, strata=strata)


def statistics(records):
    result = {}
    for split in (*SPLITS, "total"):
        group = [r for r in records if split == "total" or r["split"] == split]
        summary = summarize(group)
        summary["by_source"] = {}
        for source in ("visdrone", "coco"):
            subset = [r for r in group if r["source"] == source]
            summary["by_source"][source] = dict(domain=subset[0]["domain"], **summarize(subset))
        result[split] = summary
    sequences = defaultdict(list)
    for r in records:
        if r["source"] == "visdrone":
            sequences[r["sequence"]].append(r)
    result["visdrone_sequences"] = {k: dict(split=v[0]["split"], **summarize(v)) for k, v in sequences.items()}
    return result


def verify_labels(record, text, nc):
    targets = [row for row in record["rows"] if row["status"] in CLASSES[:nc]]
    w, h = record["width"], record["height"]
    for row, (cls, (x, y, a, b)) in zip(targets, yolo_rows(text, nc), strict=True):
        pixels = ((x-a/2)*w, (y-b/2)*h, a*w, b*h)
        if CLASSES[cls] != row["status"] or any(
                abs(u-v) > 1e-5 for u, v in zip(pixels, row["xywh"])):
            raise ValueError(f"label mismatch: {record['id']}")


def write_dataset(stage, output, records):
    import yaml

    for split in SPLITS:
        (stage / "images" / split).mkdir(parents=True)
        for variant in VARIANTS:
            (stage / f"labels_{variant}" / split).mkdir(parents=True)
    # Ultralytics resolves YAML directories, but preserves ./images paths
    # inside lists. Each view thus maps /images/ to its own /labels/ tree.
    for nc, variant in enumerate(VARIANTS, 1):
        view = stage / variant
        view.mkdir()
        (view / "images").symlink_to("../images")
        (view / "labels").symlink_to(f"../labels_{variant}")
        for split in SPLITS:
            lines = [f"./images/{split}/{r['id']}.jpg\n" for r in records if r["split"] == split]
            (view / f"{split}.txt").write_text("".join(lines))
        for mode in ("dataset", "calibration"):
            config = dict(path=str(output / variant), names=list(CLASSES[:nc]),
                          train="train.txt" if mode == "dataset" else "calibration.txt",
                          val="val.txt" if mode == "dataset" else "calibration.txt")
            (stage / f"{mode}_{variant}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    with (stage / "records.jsonl").open("w") as stream:
        for record in records:
            name, split = record["id"], record["split"]
            image = stage / "images" / split / (name + ".jpg")
            image.hardlink_to(record["path"])
            _, one, two = render_labels(record["rows"], record["width"], record["height"])
            record["label_sha256"] = {}
            for nc, (variant, labels) in enumerate(zip(VARIANTS, (one, two)), 1):
                view = stage / variant
                if not (view / "images" / split / image.name).samefile(record["path"]):
                    raise ValueError(f"image path mismatch: {image}")
                file = stage / f"labels_{variant}" / split / (name + ".txt")
                file.write_text(labels)
                verify_labels(record, (view / "labels" / split / file.name).read_text(), nc)
                record["label_sha256"][variant] = sha256(file)
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def build_phase2a(download=False):
    import cv2
    if __package__:
        from . import aerial_sanity
    else:
        import aerial_sanity

    cv2.setNumThreads(1)
    output = ROOT / "datasets/aerial_person_dataset"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"nonempty output: {output}")
    summary, comparable, frames, evidence = frozen_inputs()
    print("Checking public archives and COCO selection", flush=True)
    archives = sources.archives(download)
    selected, tables = sources.coco_selection()
    if download:
        sources.download_coco(selected)
    records = list(read_coco(selected, tables))
    inventory = sorted(f"{Path(r['path']).parent.name}/{Path(r['path']).name} {r['image_sha256']}\n"
                       for r in records)
    coco_sha256 = hashlib.sha256("".join(inventory).encode()).hexdigest()
    if coco_sha256 != "390c410cdf2e3e36050f64a9fc80c758de93a34881253efeb2c7379277648054":
        raise ValueError("COCO public JPEG selection or content changed")
    for split in ("train", "val"):
        print(f"Checking VisDrone {split}", flush=True)
        records.extend(read_visdrone(split, summary, comparable))
    print("Checking sequences, duplicates and calibration groups", flush=True)
    kept, audit = partition(records, frames)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        write_dataset(stage, output, kept)
        samples = aerial_sanity.montages(stage, kept)
        manifest = dict(
            schema_version=1, phase="2A", seed=sources.SEED, archives=archives, frozen_0a=evidence,
            policy="Public VisDrone DET and COCO 2017 only. No private, production or starred data.",
            split_policy="Whole train groups reserved for calibration. Val frozen to 0A comparable + COCO val.",
            negatives="No positive for the class after crowd/ignore policy. COCO requires annotated images.",
            coco_tables=tables, coco_inventory_sha256=coco_sha256, coco_quotas=sources.QUOTAS,
            quota_order=["person+vehicle", "person only", "vehicle only", "neither"],
            mapping=dict(visdrone="raw 1,2 person; 3..10 vehicle; ignore score=0, 0, 11",
                         coco="JSON 1 person; 2,3,4,6,8 vehicle; ignore iscrowd",
                         variants={"1class": ["person"], "2class": list(CLASSES)}),
            height_original_px={"tiny": "[0,16)", "small": "[16,32)", "medium": "[32,96)", "large": "[96,inf)"},
            records="records.jsonl", records_sha256=sha256(stage / "records.jsonl"),
            tools_sha256={p.name: sha256(p) for p in map(Path, (__file__, sources.__file__, aerial_sanity.__file__))},
            stats=statistics(kept), audit=audit, samples=samples,
            discarded=[{k: v for k, v in r.items() if k != "rows"} for r in records if r.get("discard")],
            files_sha256={str(p.relative_to(stage)): sha256(p) for pattern in ("*.yaml", "*/*.txt", "*.jpg")
                          for p in stage.glob(pattern)})
        (stage / "dataset_manifest_2a.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    return {s: manifest["stats"][s]["images"] for s in SPLITS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--expected", type=int, default=548)
    parser.add_argument("--phase2a", action="store_true", help="build both variants from public inputs and 0A")
    parser.add_argument("--download", action="store_true", help="fetch missing public archives and COCO JPEGs")
    args = parser.parse_args()
    if args.phase2a and not args.source and not args.output:
        result = build_phase2a(args.download)
    elif args.source and args.output and not (args.phase2a or args.download):
        result = build(args.source, args.output, args.expected)
    else:
        parser.error("use SOURCE OUTPUT for 0A, or --phase2a [--download]")
    print(json.dumps(result, indent=2))
