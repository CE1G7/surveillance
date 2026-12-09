#!/usr/bin/env python3
"""
Offline person detection -> per-frame JSON for the operator console.

Runs a detector over a video file once and writes normalised bounding boxes.
The dashboard replays the JSON in sync with the video, so what the operator
sees are REAL detections, not animation. This is the honest stand-in for the
Jetson: same data shape, same coordinate convention, different hardware.

  --detector hog    OpenCV HOG+SVM pedestrian detector. No download, CPU only.
  --detector yolo   Ultralytics YOLOv8n, COCO class 0 (person).

Output JSON matches DetectionFrame in frontend/src/types.ts:
bbox is [x, y, w, h] normalised 0..1 against the ORIGINAL frame.
"""
import argparse, json, sys
import cv2
import numpy as np


def detect_hog(frames, conf_floor):
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    out = []
    for img in frames:
        rects, weights = hog.detectMultiScale(
            img, winStride=(4, 4), padding=(8, 8), scale=1.05
        )
        dets = []
        for (x, y, w, h), score in zip(rects, weights.ravel() if len(weights) else []):
            # HOG returns an SVM decision value, not a probability. Squash it to
            # 0..1 so the UI's confidence slider means something -- and say so,
            # rather than passing it off as a calibrated confidence.
            conf = float(1 / (1 + np.exp(-(score - 0.3) * 2.5)))
            if conf < conf_floor:
                continue
            dets.append(((x, y, w, h), conf))
        out.append(dets)
    return out, "hog-svm-opencv"


def detect_yolo(frames, conf_floor):
    """YOLOv8n + ByteTrack. Tracking is what gives each person a STABLE id
    across frames. Without it the overlay flickers and no duration-based rule
    ("present in the zone for 10 s") can be expressed at all."""
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    out = []
    for img in frames:
        r = model.track(img, classes=[0], conf=conf_floor, persist=True,
                        tracker="bytetrack.yaml", verbose=False)[0]
        dets = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            tid = int(b.id[0]) if b.id is not None else None
            dets.append(((x1, y1, x2 - x1, y2 - y1), float(b.conf[0]), tid))
        out.append(dets)
    return out, "yolov8n+bytetrack"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--detector", choices=["hog", "yolo"], default="hog")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--out", default="detections.json")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    print(f"{len(frames)} frames, {W}x{H}, {fps:.1f} fps", file=sys.stderr)

    runner = detect_hog if a.detector == "hog" else detect_yolo
    per_frame, model_name = runner(frames, a.conf)
    # HOG has no tracker; normalise both shapes to (box, conf, track_id)
    per_frame = [[(d if len(d) == 3 else (d[0], d[1], None)) for d in f] for f in per_frame]

    out_frames = []
    total = 0
    for i, dets in enumerate(per_frame):
        items = []
        for (x, y, w, h), conf, tid in dets:
            item = {
                "bbox": [round(x / W, 4), round(y / H, 4), round(w / W, 4), round(h / H, 4)],
                "conf": round(conf, 3),
                "cls": "person",
            }
            if tid is not None:
                item["track_id"] = tid
            items.append(item)
        total += len(items)
        out_frames.append({"frame": i, "t": round(i / fps, 4), "dets": items})

    doc = {
        "source": a.video,
        "model": model_name,
        "note": "Offline detection on a laptop CPU. Not the Jetson, not TensorRT, "
                "not measured for latency. Coordinates are normalised 0..1.",
        "width": W, "height": H, "fps": fps,
        "duration": round(len(frames) / fps, 3),
        "frame_count": len(frames),
        "detection_count": total,
        "frames": out_frames,
    }
    with open(a.out, "w") as f:
        json.dump(doc, f)
    print(f"{total} detections across {len(frames)} frames -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
