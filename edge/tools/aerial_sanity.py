"""Visual checks drawn from published YOLO coordinates, in BGR."""

from collections import Counter

import cv2
import numpy as np

PERSON = (74, 255, 66)
VEHICLE = (255, 145, 22)
IGNORE = (106, 106, 255)
INK = (29, 23, 18)
TARGETS = ("person", "vehicle")
IGNORED = ("ignored", "others", "score_zero", "iscrowd")


def letterbox(image, boxes, size=1280):
    """Ultralytics centered LetterBox, auto=False, scaleup=True. Boxes are xyxy."""
    h, w = image.shape[:2]
    ratio = size / max(w, h)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    x, y = (size-nw)//2, (size-nh)//2
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = cv2.copyMakeBorder(resized, y, size-nh-y, x, size-nw-x, cv2.BORDER_CONSTANT,
                                value=(114, 114, 114))
    return canvas, np.asarray(boxes).reshape(-1, 4) * ratio + [x, y, x, y]


def read_boxes(stage, record):
    path = stage / "labels_2class" / record["split"] / (record["id"] + ".txt")
    w, h = record["width"], record["height"]
    boxes, statuses = [], []
    for line in path.read_text().splitlines():
        c, x, y, a, b = map(float, line.split())
        boxes.append([(x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h])
        statuses.append(TARGETS[int(c)])
    for row in record["rows"]:
        if row["status"] in IGNORED:
            x, y, a, b = row["xywh"]
            boxes.append([x, y, x+a, y+b])
            statuses.append("ignore")
    return np.asarray(boxes).reshape(-1, 4), statuses


def draw_boxes(image, boxes, statuses):
    h, w = image.shape[:2]
    for (x, y, u, v), status in zip(np.rint(boxes).astype(int), statuses):
        if x >= w or y >= h or u < 0 or v < 0:
            continue
        if status == "ignore":
            for i in range(x, u, 12):
                for j in (y, v):
                    cv2.line(image, (i, j), (min(i+6, u), j), IGNORE, 2)
            for i in range(y, v, 12):
                for j in (x, u):
                    cv2.line(image, (j, i), (j, min(i+6, v)), IGNORE, 2)
        else:
            color = PERSON if status == "person" else VEHICLE
            thickness = 1 if min(u-x, v-y) < 14 else 2
            cv2.rectangle(image, (x, y), (u, v), color, thickness)


def panel(stage, record, size, mode, focus=None):
    image = cv2.imread(str(stage / "images" / record["split"] / (record["id"] + ".jpg")))
    boxes, statuses = read_boxes(stage, record)
    w, h = size
    detail = record["id"]
    if mode == "letterbox":
        image, boxes = letterbox(image, boxes)
        detail += "   1280 x 1280"
    else:
        if focus:
            x, y, a, b = focus
            left = max(0, min(image.shape[1] - w//5, round(x+a/2-w/10)))
            top = max(0, min(image.shape[0] - h//5, round(y+b/2-h/10)))
            image = image[top:top+h//5, left:left+w//5]
            boxes -= [left, top, left, top]
            detail += f"   5x   h={b}px"
        ratio = min(w/image.shape[1], h/image.shape[0])
        nw, nh = round(image.shape[1]*ratio), round(image.shape[0]*ratio)
        left, top = (w-nw)//2, (h-nh)//2
        canvas = np.full((h, w, 3), INK, np.uint8)
        canvas[top:top+nh, left:left+nw] = cv2.resize(
            image, (nw, nh), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_CUBIC)
        boxes = boxes * ratio + [left, top, left, top]
        image = canvas
    draw_boxes(image, boxes, statuses)
    header = np.full((84, w, 3), INK, np.uint8)
    if focus:
        statuses = [s for s, (x, y, u, v) in zip(statuses, boxes) if x < w and y < h and u >= 0 and v >= 0]
    counts = Counter(statuses)
    title = f"{record['source'].upper()}  /  {record['split']}"
    for label, x, y, color, scale in (
            (title, 16, 33, (255, 255, 255), .78), (detail, 16, 67, (195, 190, 181), .65),
            (f"person {counts['person']}", w-444, 33, PERSON, .7),
            (f"vehicle {counts['vehicle']}", w-300, 33, VEHICLE, .7),
            (f"ignore {counts['ignore']}", w-142, 33, IGNORE, .7)):
        cv2.putText(header, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    return np.vstack((header, image))


def sheet(stage, name, samples, columns, size, mode="full"):
    cells = [panel(stage, record, size, mode, focus) for record, focus in samples]
    grid = np.vstack([np.hstack(cells[i:i+columns]) for i in range(0, len(cells), columns)])
    if not cv2.imwrite(str(stage / name), grid, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError(f"could not write {name}")
    return [dict(id=r["id"], focus_xywh=focus) for r, focus in samples]


def montages(stage, records):
    used = set()

    # Reviewed examples include a street with cars, no-person backgrounds,
    # border boxes and a crowd. Freeze their identities for future comparisons.
    examples = {
        ("train", "mixed"): 97434, ("train", "person"): 417332,
        ("train", "vehicles"): 517674, ("train", "empty"): 148239,
        ("val", "mixed"): 458325, ("val", "vehicles"): 368335, ("val", "empty"): 552612,
        ("calibration", "border"): 367409, ("calibration", "vehicles"): 232031,
    }

    def pick(source, split, kind):
        chosen = examples.get((split, kind)) if source == "coco" else None
        for r in records:
            if chosen and r["id"] != f"coco_{chosen:012d}":
                continue
            if r["source"] != source or r["split"] != split or r["sequence"] in used:
                continue
            counts = Counter(row["status"] for row in r["rows"])
            p, v = counts["person"], counts["vehicle"]
            focus = None
            if kind in ("tiny", "small"):
                focus = next((row["xywh"] for row in r["rows"] if row["category"] == 1
                              and row["status"] == "person" and not row["occlusion"]
                              and (12 <= row["xywh"][3] < 16 if kind == "tiny"
                                   else 20 <= row["xywh"][3] < 32)), None)
                if not focus:
                    continue
            elif not {"mixed": 1 <= p <= 15 and 1 <= v <= 22,
                      "person": 1 <= p <= 5 and not v,
                      "vehicles": not p and 1 <= v <= 12,
                      "empty": not p and not v,
                      "ignored": counts["ignored"] and 1 <= p <= 18 and v <= 35,
                      "crowd": counts["iscrowd"] and 1 <= p <= 12,
                      "border": 1 <= p <= 8 and any(row["status"] == "person" and
                               min(row["xywh"][:2]) == 0 for row in r["rows"])}[kind]:
                continue
            used.add(r["sequence"])
            return r, focus
        raise ValueError(f"no sanity sample: {source} {split} {kind}")

    drone = [pick("visdrone", split, kind) for split in ("train", "val")
             for kind in ("mixed", "ignored", "vehicles")]
    coco = [pick("coco", split, kind) for split in ("train", "val")
            for kind in ("mixed", "person", "vehicles", "empty")]
    small = [pick("visdrone", split, kind) for split in ("train", "calibration", "val")
             for kind in ("tiny", "small", "small")]
    extra = [pick("coco", "calibration", k) for k in ("crowd", "border", "vehicles", "empty")]
    overview = [*drone[:2], (small[0][0], None), drone[2], *drone[3:5], (small[6][0], None),
                drone[5], *coco]
    transformed = [drone[0], drone[4], extra[1], coco[4], coco[6], extra[0]]
    return {
        "sanity_check_samples.jpg": sheet(stage, "sanity_check_samples.jpg", overview, 4, (960, 600)),
        "sanity_visdrone_small.jpg": sheet(stage, "sanity_visdrone_small.jpg", small, 3, (900, 600), "crop"),
        "sanity_coco_and_negatives.jpg": sheet(stage, "sanity_coco_and_negatives.jpg", coco + extra, 4, (840, 620)),
        "sanity_transformed_letterbox.jpg": sheet(stage, "sanity_transformed_letterbox.jpg", transformed, 2,
                                                  (1280, 1280), "letterbox"),
    }
