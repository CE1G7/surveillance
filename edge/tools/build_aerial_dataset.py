"""Convert original VisDrone2019-DET pairs, never preconverted YOLO labels.

Run with an extracted source (images/ and annotations/) and an empty output
directory. labels/ is person-only. labels_two_class/ adds vehicles. Both
share the original images. Evaluation must consult records.jsonl for ignored
regions, source categories, truncation and occlusion. Line numbers start at 1.
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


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
    rows, persons, combined = [], [], []
    seen = {}
    if not text.strip():
        raise ValueError("empty annotation requires review")
    for number, line in enumerate(text.splitlines(), 1):
        try:
            row = parse_row(line, width, height)
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from exc
        row["line"] = number
        rows.append(row)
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


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected", type=int, default=548)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output, args.expected), indent=2))
