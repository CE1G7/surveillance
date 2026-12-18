"""Orin 0B. Use the frozen 0A environment and run one profile per process.

baseline_prod pulls original frames on demand, or feeds the live one-slot
queue at --replay-fps (no transcoding). pipeline consumes its JSON via --trace.
Detector records are [x1,y1,x2,y2,confidence] in original pixels. AP is for
the remapped person class only. All durations in *_ms are milliseconds.
"""
import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import psutil

os.environ["YOLO_AUTOINSTALL"] = "False"
os.environ["YOLO_OFFLINE"] = "true"
EDGE = Path(__file__).resolve().parents[1]
# baseline_prod reproduces the frozen c16a24c pipeline (get_clip -> emit). From 1A on,
# point EDGE_BENCH_SRC at an export of it: git archive c16a24c edge/src | tar -x -C DIR
SRC = Path(os.environ.get("EDGE_BENCH_SRC") or EDGE / "src")
MODEL = EDGE / "src" / "models/yolo26m.pt"
ROOT = Path("/mnt/data/surveillance_yolo")
DEST = ROOT / "benchmarks"
CLOCK = time.perf_counter
LOW = 0.001
GROUPS = ("tiny", "small", "medium", "large", "under32", "pedestrian", "people")


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", required=True, choices=["baseline_prod", "detector", "pipeline"])
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp32")
    p.add_argument("--nms", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5, help="NMS only. GT matching starts at 0.50")
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--tracker", choices=["off", "iou"], default="off", help="pipeline diagnostic only")
    p.add_argument("--temporal", choices=["historical", "3of5"], default="historical")
    p.add_argument("--split", choices=["dev_val"], default="dev_val")
    p.add_argument("--videos", nargs="+", help="0A video names in desired order")
    p.add_argument("--negatives", action="store_true", help="also report verified intervals separately")
    p.add_argument("--replay-fps", type=float, help="wall clock capture rate, default pull on demand")
    p.add_argument("--delivery-ms", type=float, default=0, help="pipeline simulated handoff delay after flush")
    p.add_argument("--trace", type=Path, help="baseline_prod JSON for pipeline")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output = a.output.resolve()
    a.model = a.model.resolve(strict=True)
    if not a.output.is_relative_to(DEST.resolve()) or a.output.suffix != ".json":
        p.error(f"write a JSON under {DEST}")
    if min(a.imgsz, a.batch, a.max_det) < 1 or a.imgsz % 32 or not LOW <= a.conf <= 1 or not 0 <= a.iou <= 1:
        p.error("invalid size (stride 32), batch, max-det, confidence or IoU")
    if a.replay_fps is not None and not 1 <= a.replay_fps <= 120:
        p.error("replay rate must be in [1,120]")
    if a.profile != "detector" and (a.model, a.precision, a.imgsz, a.batch, a.iou, a.max_det, a.nms) != (
            MODEL, "fp32", 640, 1, 0.5, 300, "auto"):
        p.error("historical video traces require the frozen model and predict settings")
    if a.profile == "baseline_prod" and a.conf != 0.25:
        p.error("production confidence is fixed at 0.25")
    if a.profile == "pipeline":
        if not math.isfinite(a.delivery_ms) or a.delivery_ms < 0:
            p.error("invalid handoff delay")
        if not a.trace or a.trace.resolve() == a.output or a.conf < 0.25:
            p.error("provide a separate --trace and conf >= 0.25")
    elif a.delivery_ms or a.trace or a.tracker != "off" or a.temporal != "historical":
        p.error("trace, optional tracking and temporal changes require pipeline")
    if a.profile == "detector" and (a.model.suffix not in (".pt", ".engine") or a.batch > 546):
        p.error("use PyTorch weights or a published engine and a batch no larger than the split")
    if a.model.suffix == ".engine":
        side = engine_manifest(a.model)
        if side is None:
            p.error("an engine needs its export_trt.py manifest (model.engine.json)")
        quantize = side["policy"]["quantize"]
        if {16: "fp16", 8: "int8"}.get(quantize) != a.precision or side["profile"].get("shape", [a.batch])[0] != a.batch \
                or side["input"]["shape"][2:] != [a.imgsz, a.imgsz]:
            p.error("precision, batch and imgsz must match the engine manifest")
    if a.profile == "detector" and (a.videos or a.negatives or a.replay_fps):
        p.error("detector uses only frozen VisDrone stills")
    if a.precision == "int8" and a.model.suffix != ".engine":
        p.error("0B PyTorch has no calibrated INT8 backend. Refusing to report a fallback as INT8")
    return a


def engine_manifest(path):
    """Sidecar manifest written by export_trt.py, or None."""
    side = Path(str(path) + ".json")
    return json.loads(side.read_text()) if side.exists() else None


def digest(path, expected=None):
    value = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected and value != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return value


def stats(values):
    if not len(values):
        return dict(n=0, p50=None, p95=None, max=None)
    median, p95 = np.percentile(values, [50, 95])
    return dict(n=len(values), p50=float(median), p95=float(p95), max=float(max(values)))


def stages(samples):
    return {k: stats([row[k] for row in samples if k in row])
            for k in sorted({k for row in samples for k in row})}


def memory():
    vm = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss
    data = dict(rss_MB=rss / 1e6, ram_available_MB=vm.available / 1e6,
                ram_used_MB=(vm.total - vm.available) / 1e6)
    torch = sys.modules.get("torch")
    if torch and hasattr(torch, "cuda") and torch.cuda.is_initialized():
        data.update(cuda_allocated_MB=torch.cuda.memory_allocated() / 1e6,
                    cuda_reserved_MB=torch.cuda.memory_reserved() / 1e6,
                    cuda_peak_MB=torch.cuda.max_memory_allocated() / 1e6)
    return data


def resources():
    row = memory()
    row["cpu_pct"] = psutil.cpu_percent()
    try:
        row["gpu_pct"] = int(Path("/sys/devices/platform/17000000.gpu/load").read_text()) / 10
    except OSError:
        pass
    for path in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            row[path.joinpath("type").read_text().strip() + "_C"] = int((path / "temp").read_text()) / 1000
        except OSError:
            pass
    for mount in ("/", "/mnt/data"):
        row[f"free_GiB_{mount}"] = shutil.disk_usage(mount).free / 2**30
    return row


class Monitor:
    def __init__(self):
        self.done = threading.Event()
        self.rows = []
        self.thread = threading.Thread(target=self.sample)

    def sample(self):
        psutil.cpu_percent()
        while not self.done.wait(0.5):
            self.rows.append(dict(t_s=CLOCK() - self.start, **resources()))

    def __enter__(self):
        self.start = CLOCK()
        self.rows.append(dict(t_s=0, **resources()))
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()
        self.rows.append(dict(t_s=CLOCK() - self.start, **resources()))


def manifest(a):
    frozen = {}
    for line in (ROOT / "manifests/freeze.sha256").read_text().splitlines():
        sha, name = line.split()
        frozen[name] = digest(ROOT / name, sha)
    protocol, sequences, sources = (json.loads((ROOT / f"manifests/{key}_0a.json").read_text())
                                    for key in ("protocol", "eval_sequences", "sources_manifest"))
    ref = protocol["reference"]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=EDGE, text=True).strip()
    if a.profile == "baseline_prod":
        if head != ref["git"]:
            raise ValueError("wrong production revision")
        subprocess.run(["git", "diff", "--exit-code", head, "--", "src"], cwd=EDGE, check=True)
    info = dict(git=head, started_utc=datetime.now(timezone.utc).isoformat(),
                script_sha256=digest(Path(__file__)), frozen=frozen,
                model_sha256=digest(a.model, ref["weights_sha256"] if a.model == MODEL else None),
                engine_manifest=engine_manifest(a.model) if a.model.suffix == ".engine" else None,
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                python=sys.version, autoinstall=os.environ["YOLO_AUTOINSTALL"])
    return info, sequences, sources


def effective(model):
    p = model.predictor
    return dict(conf=p.args.conf, iou=p.args.iou, max_det=p.args.max_det,
                nms="off" if p.model.end2end else "on", rect=p.args.rect,
                half=p.model.fp16, imgsz=p.imgsz, device=str(p.device))


def ious(boxes, targets):
    """Continuous xyxy pairwise IoU, including empty matrices."""
    a = np.asarray(boxes, dtype=float).reshape(-1, 1, 4)
    b = np.asarray(targets, dtype=float).reshape(1, -1, 4)
    wh = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    inter = np.maximum(wh, 0).prod(axis=-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - inter
    return inter / np.maximum(union, 1e-12)


def ignored(box, regions):
    """Exact intersection with a union, never double count overlapping regions."""
    x, y, r, b = box
    pieces = [(max(x, a), max(y, c), min(r, d), min(b, e))
              for a, c, d, e in regions if a < r and c < b and d > x and e > y]
    if not pieces or x >= r or y >= b:
        return False
    xs = sorted({v for piece in pieces for v in piece[::2]})
    area = 0
    for left, right in zip(xs, xs[1:]):
        end = y
        for top, bottom in sorted((c, e) for a, c, d, e in pieces if a < right and d > left):
            area += (right - left) * max(0, bottom - max(top, end))
            end = max(end, bottom)
    return area >= 0.5 * (r - x) * (b - y)


def labels(rows):
    boxes, tags, regions = [], [], []
    for row in sorted(rows, key=lambda x: x["line"]):
        x, y, w, h = row["xywh"]
        box = [x, y, x + w, y + h]
        if not row["score"] or row["category"] in (0, 11) or row["status"] == "ignored":
            regions.append(box)
        elif row["status"] == "person":
            boxes.append(box)
            group = GROUPS[sum(h >= cutoff for cutoff in (16, 32, 64))]
            tags.append([group, "pedestrian" if row["category"] == 1 else "people"]
                        + (["under32"] if h < 32 else []))
    return boxes, tags, regions


def match(predictions, rows):
    """Return GT tags and per-prediction outcomes for IoUs .50:.05:.95."""
    boxes, tags, regions = labels(rows)
    preds = sorted(predictions, key=lambda row: -row[4])
    matrix = ious([p[:4] for p in preds], boxes)
    taken = [set() for _ in range(10)]
    outcomes = []
    for p, overlaps in zip(preds, matrix):
        candidates = [i for i in np.argsort(-overlaps, kind="stable") if overlaps[i] >= 0.5]
        neutral = ignored(p[:4], regions)
        scores = []
        for j, used in enumerate(taken):
            threshold = (50 + 5 * j) / 100
            eligible = False
            outcome = -1
            for i in candidates:
                if overlaps[i] < threshold:
                    break
                eligible = True
                if i not in used:
                    used.add(i)
                    outcome = int(i)
                    break
            scores.append(-2 if neutral and not eligible else outcome)
        outcomes.append((p[4], scores))
    return tags, outcomes


def average_precision(tp, total):
    """101-point interpolated precision envelope, including unreached recall."""
    if not total:
        return None
    if not len(tp):
        return 0.0
    hits = np.cumsum(tp)
    precision = hits / np.arange(1, len(tp) + 1)
    envelope = np.r_[np.maximum.accumulate(precision[::-1])[::-1], 0]
    return float(envelope[np.searchsorted(hits * 100, np.arange(101) * total)].mean())


def evaluate(frames, records, conf):
    counts, matched, ranked = Counter(), {}, []
    thresholds = sorted({0.25, 0.5, conf})
    for t in thresholds:
        matched[t] = Counter()
    for frame in frames:
        tags, outcomes = match(frame["boxes"], records[frame["id"]]["rows"])
        counts["all"] += len(tags)
        for group in tags:
            counts.update(group)
        for score, indices in outcomes:
            ranked.append((score, indices))
            for t in thresholds:
                if score > t:
                    i = indices[0]
                    if i >= 0:
                        matched[t].update(tags[i])
                    matched[t]["tp" if i >= 0 else "ignored" if i == -2 else "fp"] += 1
    ranked.sort(key=lambda item: -item[0])
    scores = np.array([s for s, _ in ranked])
    status = np.array([v for _, v in ranked], dtype=int).reshape(-1, 10)
    ap, pr = {}, {}
    for j in range(10):
        column = status[:, j]
        keep = column != -2
        hits = column[keep] >= 0
        key = f"{(50 + 5*j)/100:.2f}"
        ap[key] = average_precision(hits, counts["all"])
        if j == 0:
            s = scores[keep]
            cum = np.cumsum(hits)
            ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True]) if len(s) else []
            pr = dict(conf=s[ends].tolist(), precision=(cum[ends] / (np.asarray(ends) + 1)).tolist(),
                      recall=(cum[ends] / max(1, counts["all"])).tolist())
    points = {}
    for t, c in matched.items():
        tp, fp, n = c["tp"], c["fp"], counts["all"]
        points[f"{t:g}"] = dict(tp=tp, fp=fp, fn=n-tp, ignored=c["ignored"],
                                precision=tp/(tp+fp) if tp+fp else None, recall=tp/n if n else None,
                                strata={g: dict(gt=counts[g], tp=c[g],
                                                recall=c[g]/counts[g] if counts[g] else None)
                                        for g in GROUPS})
    return dict(gt=counts["all"], ap50=ap["0.50"], ap50_95=float(np.mean(list(ap.values()))) if counts["all"] else None,
                ap_by_iou=ap, points=points, pr50=pr)


def detector(a, seq, sources):
    import cv2
    import torch
    from ultralytics import YOLO

    base = ROOT / "eval/visdrone_val"
    vis = seq["visdrone"]
    digest(base / "comparable.txt", vis["comparable_index_sha256"])
    sha = digest(base / "records.jsonl", sources["datasets"][0]["summary"]["records_sha256"])
    records = {r["id"]: r for r in map(json.loads, (base / "records.jsonl").read_text().splitlines())}
    ids = vis["comparable_ids"]
    if [Path(s).stem for s in (base / "comparable.txt").read_text().splitlines()] != ids or len(set(ids)) != 546:
        raise ValueError("wrong 0A subset or order")
    files = [base / "images" / f"{stem}.jpg" for stem in ids]
    for stem, path in zip(ids, files):
        digest(path, records[stem]["image_sha256"])
    sync = torch.cuda.synchronize
    sync()
    start = CLOCK()
    model = YOLO(str(a.model))
    load = (CLOCK() - start) * 1000
    predictions, batches, shapes = [], [], []

    def shape_hook(module, args):
        shapes.append(list(args[0].shape))

    for offset in range(0, len(ids), a.batch):
        tick = CLOCK()
        images = [cv2.imread(str(path)) for path in files[offset:offset+a.batch]]
        n = len(images)
        sync()
        before = CLOCK()
        results = model.predict(images, device=0, verbose=False, save=False, rect=True,
                                imgsz=a.imgsz, batch=a.batch, conf=LOW, iou=a.iou, max_det=a.max_det,
                                nms={"auto": None, "on": True, "off": False}[a.nms],
                                quantize=16 if a.precision == "fp16" else None)
        sync()
        copy = CLOCK()
        for i, result in enumerate(results):
            boxes = result.boxes.data.float().cpu().numpy()
            persons = boxes[boxes[:, 5] == 0, :5]
            predictions.append(dict(id=ids[offset+i], boxes=persons.tolist()))
        sync()
        end = CLOCK()
        if offset == 0:
            settings = effective(model)
            # A TensorRT engine has FP32 I/O and its precision baked in (checked against its manifest in cli)
            half = False if a.model.suffix == ".engine" else a.precision == "fp16"
            if settings["half"] != half or a.nms not in ("auto", settings["nms"]):
                raise ValueError(settings)
            model.predictor.model.register_forward_pre_hook(shape_hook)
            service_start = CLOCK()
        times = {key: value * n for key, value in results[0].speed.items()}
        batches.append(dict(n=n, decode_ms=(before-tick)*1000, predict_ms=(copy-before)*1000,
                            cpu_copy_filter_ms=(end-copy)*1000, batch_ms=(end-before)*1000,
                            **{k+"_ms": v for k,v in times.items()}))
        if offset % 100 == 0:
            print("images", len(predictions), settings, flush=True)
    elapsed = CLOCK() - service_start
    if len(predictions) != len(ids):
        raise ValueError("incomplete predictions")
    warm = batches[1:]
    count = sum(b["n"] for b in warm)
    full = [b for b in warm if b["n"] == a.batch]
    perf = dict(model_load_ms=load, cold_batch=batches[0], steady_full_batches=stages(full),
                batch1_latency_ms=stats([b["batch_ms"] for b in full]) if a.batch == 1 else None,
                steady_images_s=count/elapsed, steady_predict_copy_images_s=count*1000/sum(
                    b["batch_ms"] for b in warm) if warm else None,
                batches=batches, steady_shapes_nchw=shapes)
    return dict(domain="VisDrone2019-DET val, remapped person, not official AP",
                images=len(ids), records_sha256=sha, effective=settings,
                evaluation="0A greedy match, ignore union IoA >= .5, AP101, points score > threshold, PR >= score",
                height_px="[0,16), [16,32), [32,64), [64,inf). under32 combines tiny and small",
                performance=perf, metrics=evaluate(predictions, records, a.conf), frames=predictions)


def make_report(profile, info, samples, result):
    return dict(schema_version=1, profile=profile, manifest=info,
                resources=dict(summary=stages(samples), samples=samples), **result)


def main():
    a = cli()
    a.output.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage("/").free < 5*2**30 or shutil.disk_usage(ROOT).free < 20*2**30:
        raise RuntimeError("insufficient free disk")
    info, seq, sources = manifest(a)
    sys.path.insert(0, str(SRC))
    with Monitor() as monitor:
        if a.profile != "pipeline":
            import torch
            import ultralytics
            info.update(torch=torch.__version__, gpu=torch.cuda.get_device_name(), ultralytics=ultralytics.__version__)
        if a.profile == "detector":
            result = detector(a, seq, sources)
        elif a.profile == "baseline_prod":
            result = baseline(a, seq, sources)
        else:
            result = pipeline(a, seq)
    report = make_report(a.profile, info, monitor.rows, result)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(a.output)
    print(a.output, flush=True)


def selection(a, seq):
    videos = {v["id"]: v for v in seq["sequences"]}
    names = [Path(name).name for name in a.videos] if a.videos else list(videos)
    if len(set(names)) != len(names) or not set(names) <= videos.keys():
        raise ValueError("use distinct frozen video names")
    return [videos[name] for name in names]


def negative_report(meta, frames, events):
    ranges = meta["negative_ranges_inclusive"]
    ids = {i for start, end in ranges for i in range(start, end+1)}
    subset = [f for f in frames if f["id"] in ids]
    unique = [f for f in subset if not f.get("repeat")]
    hours = len(unique) / float(Fraction(meta["fps"])) / 3600
    fp = sum(e["first"] in ids for e in events)
    return dict(ranges_inclusive=ranges, verified_frames=len(ids), analyzed=len(subset),
                positive_frames=sum(bool(f["boxes"]) for f in subset),
                boxes=sum(len(f["boxes"]) for f in subset), false_events_by_first_hit=fp,
                unique_analyzed_hours=hours, diagnostic_fp_h=fp/hours if hours else None,
                poisson_upper95_zero_fp_h=-math.log(.05)/hours if fp == 0 and hours else None)


def people(frame):
    return [[o.x1, o.y1, o.x2, o.y2, o.conf] for o in frame.objs]


class Recorder:
    """EventEmitter double. Retain metadata only, never transmit media."""
    def __init__(self):
        self.events = []
        self.local = threading.local()

    def emit(self, uid, event, clip):
        import av
        from io import BytesIO

        sent = time.time()
        frames = self.local.frames
        row = dict(uuid=str(uid), first=frames[0].id, last=frames[-1].id, hits=len(frames),
                   emitted_at=sent, capture_to_emit_ms=(sent-frames[0].ts)*1000,
                   clip_bytes=len(clip), snapshot_chars=len(event["snapshot_base64"]),
                   payload={k: v for k, v in event.items() if k != "snapshot_base64"})
        with av.open(BytesIO(clip)) as container:
            row["clip_frames"] = container.streams.video[0].frames
            row["first_frame_readable"] = next(container.decode(video=0), None) is not None
        self.events.append(row)


def historical_source():
    import EventManager
    if not hasattr(EventManager.EventManager, "send_event"):
        raise RuntimeError("baseline_prod needs the c16a24c pipeline: set EDGE_BENCH_SRC to an export "
                           "of c16a24c:edge/src (git archive c16a24c edge/src | tar -x -C DIR)")


MAX_FRAMES_WITHOUT_PERSON = 20  # c16a24c worker: the episode closed on the 21st empty frame
MAX_STALE_TIMEOUTS = 10         # ... or on the 11th 1 s wait without a frame


class HistoricalWorker:
    """The c16a24c/1B episode rule, frozen for the 0B reference: every analysed frame
    with a person is a hit, ``min_frames`` hits confirm, and the episode closes after
    more than 20 analysed frames without a person or more than 10 empty 1 s waits.
    The live worker (1C tracking, zones and N-of-M) is deliberately not used here, so
    the historical replay stays reproducible."""

    def __init__(self, eventmanager, framebuffer, recognizer, min_frames=1):
        self.eventmanager = eventmanager
        self.framebuffer = framebuffer
        self.recognizer = recognizer
        self.min_frames = max(1, int(min_frames))
        self._stop = threading.Event()
        self.detections = []
        self.session = None
        self.steps_since_valid_detection = 0
        self.stale_count = 0

    def _should_flush(self):
        if not self.detections and self.session is None:
            return False
        return (self.steps_since_valid_detection > MAX_FRAMES_WITHOUT_PERSON
                or self.stale_count > MAX_STALE_TIMEOUTS)

    def _run(self):
        try:
            while not self._stop.is_set():
                if self._should_flush():
                    self.flush()
                try:
                    frame = self.framebuffer.get_frame(timeout=1)
                except queue.Empty:
                    self.stale_count += 1
                    continue
                self.stale_count = 0
                self.process(frame)
        finally:
            self._end_episode()

    def process(self, frame):
        from data import Frame, Obj

        objs = []
        for r in self.recognizer.recognize(frame.image) or []:
            for box in r.boxes:
                if int(box.cls[0]) == 0:
                    x1, y1, x2, y2 = np.asarray(box.xyxy).reshape(-1, 4)[0].tolist()
                    objs.append(Obj(x1, y1, x2, y2, 0, float(box.conf[0])))
        if not objs:
            self.steps_since_valid_detection += 1
            return
        self.steps_since_valid_detection = 0
        hit = Frame(frame.id, None, objs, frame.ts)
        if self.session is not None:
            self.eventmanager.extend(self.session, hit)
            return
        self.detections.append(hit)
        if len(self.detections) >= self.min_frames:
            candidates, self.detections = self.detections, []
            self.session = self.eventmanager.confirm(1, self.framebuffer, candidates)

    def flush(self):
        self._end_episode()
        self.steps_since_valid_detection = 0
        self.stale_count = 0

    def _end_episode(self):
        session, self.session = self.session, None
        self.detections = []
        if session is not None:
            self.eventmanager.finish(session)


def closure_probe():
    """Exercise the historical loop with queue.Empty, recording the first flush boundary."""
    from data import Frame, Obj

    results = {}
    for kind, expected in (("empty_frames", 21), ("timeouts", 11)):
        count = 0

        def get_frame(timeout):
            nonlocal count
            count += 1
            if count > expected + 1:
                raise RuntimeError("no flush at expected boundary")
            if kind == "timeouts":
                raise queue.Empty
            return Frame(count, None)

        def flush():
            results[kind] = count
            w._stop.set()

        w = HistoricalWorker(None, SimpleNamespace(get_frame=get_frame), SimpleNamespace(recognize=lambda im: []))
        w.detections.append(Frame(0, None, [Obj(0, 0, 1, 1, 0, .9)]))
        w.flush = flush
        w._run()
        if results[kind] != expected:
            raise RuntimeError(results)
    return results


def instance_probe():
    """Fresh process. Pause the default Worker constructor after each real model."""
    import torch
    import worker
    from inference import Recognize
    from ultralytics.utils import LOGGER

    LOGGER.setLevel("ERROR")
    torch.cuda.synchronize()
    image = np.zeros((432, 768, 3), dtype=np.uint8)
    result = {"before": memory()}
    instances = []

    def measure():
        instance = Recognize()
        instances.append(instance)
        key = str(len(instances))
        result[key + "_loaded"] = memory()
        instance.recognize(image)
        torch.cuda.synchronize()
        result[key + "_active"] = memory()
        return instance

    historical_source()
    with patch.object(worker, "Recognize", measure):
        w = worker.Worker(None, 0, "")
    if instances != [w.recognizer, w.framebuffer.recognizer]:
        raise RuntimeError("Worker no longer constructs two instances")
    return result


class VideoRun:
    """Drive the original queue, worker loop, asynchronous flush and EOF stop."""
    def __init__(self, a, meta, camera, source):
        import torch
        from EventManager import EventManager
        from worker import Worker

        historical_source()
        self.a, self.meta = a, meta
        self.path = ROOT / "videos" / meta["id"]
        digest(self.path, meta["sha256"])
        hashes = ROOT / "work" / (self.path.stem + ".hashes")
        self.hash_sha = digest(hashes)
        self.hashes = [item[0] for item in json.loads(hashes.read_text())]
        self.bitrate = int(source["ffprobe"]["bit_rate"])
        packets = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "packet=pts_time,flags", "-of", "json", str(self.path)
        ]))["packets"]
        self.keyframes = [float(p["pts_time"]) for p in packets if "K" in p["flags"]]
        self.fps = a.replay_fps or float(Fraction(meta["fps"]))
        self.recorder = Recorder()
        self.manager = EventManager(self.recorder, SimpleNamespace(config_version=0))
        self.sync = torch.cuda.synchronize
        self.sync()
        load = CLOCK()
        self.worker = Worker(self.manager, camera, "")
        self.load_ms = (CLOCK()-load)*1000
        self.fb = self.worker.framebuffer
        self.frames, self.captures, self.gaps, self.encoding = [], [], [], []
        self.after_init = memory()
        self.threads, self.errors, self.timeouts = [], [], []
        self.ready = threading.Event()
        self.ready.set()

    def instrument(self):
        w, fb = self.worker, self.fb
        recognize, process, get_frame = w.recognizer.recognize, w.process, fb.get_frame
        get_missing, decode, send = fb.get_missing, fb.decode, self.manager.send_event

        def predict(image):
            result = recognize(image)
            self.sync()
            self.predicted = CLOCK()
            self.speed = dict(result[0].speed)
            return result

        def analyze(frame):
            self.sync()
            start = CLOCK()
            process(frame)
            self.sync()
            end = CLOCK()
            boxes = people(w.detections[-1]) if w.detections and w.detections[-1].id == frame.id else []
            row = dict(id=frame.id, boxes=boxes, capture_ts=frame.ts, analyzed_ts=time.time(),
                       timing=dict(process=(end-start)*1000, predict=(self.predicted-start)*1000,
                                   cpu_filter_copy=(end-self.predicted)*1000,
                                   capture_to_analysis=(time.time()-frame.ts)*1000, **self.speed))
            self.frames.append(row)
            self.ready.set()

        def take(timeout):
            if self.frames and self.frames[-1]["id"] == self.meta["frames"]-1:
                w._stop.set()
                raise queue.Empty
            try:
                return get_frame(timeout)
            except queue.Empty:
                self.timeouts.append(len(self.frames))
                raise

        def fill(detections):
            start = CLOCK()
            filled = get_missing(detections)
            self.sync()
            original = {f.id for f in detections}
            extra = [dict(id=f.id, boxes=people(f)) for f in filled if f.id not in original]
            self.gaps.append(dict(first=detections[0].id, last=detections[-1].id,
                                  requested=detections[-1].id-detections[0].id+1-len(original),
                                  filled=extra, ms=(CLOCK()-start)*1000))
            return filled

        def encode(frames):
            start = CLOCK()
            clip = decode(frames)
            self.encoding.append(dict(first=frames[0].id, frames=len(frames), ms=(CLOCK()-start)*1000))
            return clip

        def deliver(detections, framebuffer, camera_id):
            self.recorder.local.frames = detections
            try:
                send(detections, framebuffer, camera_id)
            except Exception as exc:
                self.errors.append(exc)
                raise
            finally:
                del self.recorder.local.frames

        def thread(*args, **kwargs):
            t = threading.Thread(*args, **kwargs)
            self.threads.append(t)
            return t

        w.process, w.recognizer.recognize, fb.get_frame = analyze, predict, take
        fb.get_missing, fb.decode, self.manager.send_event = fill, encode, deliver
        # Only the RTMP source is replaced. Track and join every real flush thread.
        w.rtmp_server = SimpleNamespace(stop=lambda: None)
        return patch("worker.threading", SimpleNamespace(Thread=thread))

    def capture(self, cap):
        seen = set()
        for i, sha in enumerate(self.hashes):
            if not self.a.replay_fps:
                while not self.ready.wait(.2):
                    if not self.worker.thread.is_alive():
                        raise RuntimeError("worker failed")
                self.ready.clear()
            before = CLOCK()
            ok, image = cap.read()
            if not ok or image.shape[:2] != (self.meta["height"], self.meta["width"]):
                raise ValueError(f"invalid source frame {i}")
            decoded = CLOCK()
            due = self.start + i/self.fps if self.a.replay_fps else decoded
            if due > decoded:
                time.sleep(due-decoded)
            tick = CLOCK()
            self.fb.set_frame(image, self.fps)
            self.captures.append(dict(id=i, t_s=tick-self.start, repeat=sha in seen,
                                      decode_ms=(decoded-before)*1000, set_frame_ms=(CLOCK()-tick)*1000,
                                      clock_lag_ms=(tick-due)*1000))
            seen.add(sha)
        if len(self.captures) != self.meta["frames"] or cap.read()[0]:
            raise RuntimeError("incomplete or unexpected input")
        self.last_capture = CLOCK()

    def run(self):
        import cv2
        cap = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        w = self.worker
        with self.instrument():
            self.start = CLOCK()
            w.thread.start()
            try:
                self.capture(cap)
                w.thread.join()
                self.analyzed = CLOCK()
            finally:
                cap.release()
                w.stop()
                for thread in self.threads:
                    thread.join()
        self.end = CLOCK()
        if self.errors:
            raise self.errors[0]
        if not self.frames or self.frames[-1]["id"] != len(self.captures)-1:
            raise RuntimeError("worker terminated early")
        return self.report()

    def report(self):
        w, fb, frames = self.worker, self.fb, self.frames
        events = sorted(self.recorder.events, key=lambda e: e["first"])
        settings = effective(w.recognizer.model)
        if settings != dict(conf=.25, iou=.5, max_det=300, nms="on", rect=True, half=False,
                            imgsz=[640,640], device="cuda:0"):
            raise ValueError(settings)
        analyzed = {f["id"] for f in frames}
        for f in frames:
            f["repeat"] = self.captures[f["id"]]["repeat"]
        filled = [f["id"] for gap in self.gaps for f in gap["filled"]]
        n, m = len(self.captures), len(frames)
        positives = sum(bool(f["boxes"]) for f in frames)
        if sum(e["hits"] for e in events) != positives:
            raise RuntimeError("lost event")
        counters = dict(captured=n, analyzed=m, overload_skipped=n-m,
                        repeated=sum(c["repeat"] for c in self.captures),
                        analyzed_empty=m-positives, positive_frames=positives,
                        person_boxes=sum(len(f["boxes"]) for f in frames),
                        ring_evicted=n-len(fb.buffer), gap_requested=sum(g["requested"] for g in self.gaps),
                        gap_filled=len(filled), gap_from_analyzed_empty=sum(i in analyzed for i in filled),
                        gap_from_skipped=sum(i not in analyzed for i in filled),
                        timeouts=len(self.timeouts), events=len(events))
        counters["gap_unavailable"] = counters["gap_requested"]-len(filled)
        times = dict(worker_init_ms=self.load_ms, first_process_ms=frames[0]["timing"],
                     warm_ms=stages([f["timing"] for f in frames[1:]]),
                     gap_fill_ms=stats([g["ms"] for g in self.gaps]),
                     encoding_ms=stats([e["ms"] for e in self.encoding]),
                     input_fps=n/(self.last_capture-self.start), analyzed_fps=m/(self.analyzed-self.start),
                     including_delivery_fps=m/(self.end-self.start),
                     capture_s=self.last_capture-self.start, analysis_s=self.analyzed-self.start,
                     complete_s=self.end-self.start)
        print(self.path.name, counters, times["analyzed_fps"], flush=True)
        return dict(id=self.path.name, camera=w.camera_id, source=self.meta, effective=settings,
                    memory_loaded=self.after_init, memory_after_delivery=memory(),
                    bgr_hashes_sha256=self.hash_sha, bitrate=self.bitrate, keyframes_s=self.keyframes, fps=self.fps,
                    ring_bytes=sum(jpg.nbytes for jpg in fb.buffer), counts=counters, performance=times,
                    negative=negative_report(self.meta, frames, events) if self.a.negatives else None,
                    frames=frames, captures=self.captures, events=events, gaps=self.gaps,
                    encoding=self.encoding, timeouts_before_index=self.timeouts)


def baseline(a, seq, sources):
    import gc
    from ultralytics.utils import LOGGER
    LOGGER.setLevel("ERROR")
    videos = []
    for camera, meta in enumerate(selection(a, seq), 1):
        source = next(s for s in sources["videos"] if s["id"] == meta["id"])
        videos.append(VideoRun(a, meta, camera, source).run())
        gc.collect()
    first = [v["frames"][0]["timing"] for v in videos]
    steady = [f["timing"] for v in videos for f in v["frames"][1:]]
    nt = sum(v["counts"]["captured"] for v in videos)
    na = sum(v["counts"]["analyzed"] for v in videos)
    perf = dict(first_per_worker_ms=stages(first), steady_ms=stages(steady),
                input_fps=nt/sum(v["performance"]["capture_s"] for v in videos),
                analyzed_fps=na/sum(v["performance"]["analysis_s"] for v in videos),
                including_delivery_fps=na/sum(v["performance"]["complete_s"] for v in videos),
                steady_process_fps=1000*len(steady)/sum(t["process"] for t in steady) if steady else None,
                gap_fill_ms=stats([g["ms"] for v in videos for g in v["gaps"]]),
                encoding_ms=stats([e["ms"] for v in videos for e in v["encoding"]]))
    code = ("import sys,json; sys.path[:0]=" + repr([str(EDGE / "tools"), str(SRC)]) +
            "; import benchmark; print(json.dumps(benchmark.instance_probe()))")
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    return dict(mode="paced_queue" if a.replay_fps else "direct_pull", performance=perf,
                transport="local file BGR, original dimensions and frame order, no re-encode or network",
                closure=closure_probe(), videos=videos, memory_probe=json.loads(out.splitlines()[-1]),
                memory_method="fresh process, Worker default constructor, each instance warmed before next load")


def votes(frames, fps, conf, tracker, temporal):
    """Optional trace-only diagnostics. IDs are local, never ground truth."""
    active, next_id = {}, 1
    window = deque(maxlen=5)
    result = []
    for frame in frames:
        boxes = sorted((b for b in frame["boxes"] if b[4] > conf), key=lambda b: -b[4])
        now = frame["id"] / fps
        ids = []
        if tracker == "iou":
            active = {k: v for k, v in active.items() if now - v[0] <= 2}
            for box in boxes:
                candidates = [k for k in active if k not in ids]
                overlaps = ious([box[:4]], [active[k][1] for k in candidates])[0]
                if len(overlaps) and overlaps.max() >= .5:
                    key = candidates[int(overlaps.argmax())]
                else:
                    key = next_id
                    next_id += 1
                ids.append(key)
                active[key] = (now, box[:4])
        else:
            ids = [0] * len(boxes)  # one vote per camera and frame
        if temporal == "3of5":
            if not frame["repeat"]:
                window.append((now, set(ids)))
            confirmed = {k for k in ids if sum(k in keys for t, keys in window if now-t <= 2) >= 3}
            boxes = [box for k, box in zip(ids, boxes) if k in confirmed]
            ids = [k for k in ids if k in confirmed]
        result.append(dict(id=frame["id"], repeat=frame["repeat"], boxes=boxes, ids=ids))
    return result


class TraceSource:
    """Supply recorded results to Worker.process. No model or image decoding."""
    def __init__(self, frames, timeouts, fps):
        self.frames = frames
        self.timeouts = Counter(timeouts)
        self.index = 0
        self.now = 0
        self.fps = fps
        self.events = []

    def get_frame(self, timeout):
        from data import Frame

        if self.timeouts[self.index]:
            self.timeouts[self.index] -= 1
            self.now += timeout
            raise queue.Empty
        if self.index == len(self.frames):
            self.worker._stop.set()
            raise queue.Empty
        frame = self.frames[self.index]
        self.index += 1
        self.now = max(self.now, frame["id"]/self.fps)
        return Frame(frame["id"], frame["boxes"], ts=self.now)

    def recognize(self, boxes):
        return [SimpleNamespace(boxes=[SimpleNamespace(cls=[0], conf=[b[4]], xyxy=np.array([b[:4]]))
                                       for b in boxes])]

    # EventManager double: the real Worker hands over confirmation, hits and closure.
    def confirm(self, camera_id, framebuffer, detections):
        event = dict(first=detections[0].id, last=detections[-1].id, hits=len(detections),
                     close_s=None, first_s=detections[0].ts)
        self.events.append(event)
        return event

    def extend(self, event, frame):
        event["last"] = frame.id
        event["hits"] += 1

    def finish(self, event):
        event["close_s"] = self.now

    def play(self):
        # Historical rule: one hit confirms; the episode closes at the original boundaries.
        self.worker = HistoricalWorker(self, self, self, min_frames=1)
        self.worker._run()
        if self.index != len(self.frames) or not self.worker._stop.is_set():
            raise RuntimeError("trace replay failed")
        if sum(e["hits"] for e in self.events) != sum(bool(f["boxes"]) for f in self.frames):
            raise RuntimeError("trace hits lost")
        return self.events


def pipeline(a, seq):
    data = json.loads(a.trace.read_text())
    if data["schema_version"] != 1 or data["profile"] != "baseline_prod":
        raise ValueError("expected baseline_prod schema 1")
    if data["manifest"]["model_sha256"] != digest(a.model):
        raise ValueError("trace model mismatch")
    videos = []
    by_name = {v["id"]: v for v in data["videos"]}
    for meta in selection(a, seq):
        if not a.videos and meta["id"] not in by_name:
            continue
        v = by_name[meta["id"]]
        if v["source"] != meta:
            raise ValueError("source changed since recording")
        fps = a.replay_fps or v["fps"]
        start = CLOCK()
        frames = votes(v["frames"], fps, a.conf, a.tracker, a.temporal)
        tracking_ms = (CLOCK()-start)*1000
        events = TraceSource(frames, v["timeouts_before_index"], fps).play()
        reference = {(e["first"], e["last"], e["hits"]) for e in v["events"]}
        identical = reference == {(e["first"], e["last"], e["hits"]) for e in events}
        if a.conf == .25 and a.temporal == "historical" and not identical:
            raise ValueError("historical replay diverged")
        for e in events:
            e["delivery_s"] = e["close_s"] + a.delivery_ms/1000
            e["first_to_delivery_ms"] = (e["delivery_s"] - e["first_s"])*1000
        videos.append(dict(id=v["id"], camera=v["camera"], fps=fps, frames=len(frames),
                           observed_episodes=len(events), event_count=len(events), events=events,
                           matched_original_boundaries=identical, queue_skipped=v["counts"]["overload_skipped"],
                           track_ids=len({i for f in frames for i in f["ids"] if i}) if a.tracker != "off" else None,
                           filter_tracking_ms=tracking_ms, runtime_ms=(CLOCK()-start)*1000,
                           negative=negative_report(meta, frames, events) if a.negatives else None))
    events = [e for v in videos for e in v["events"]]
    return dict(trace_sha256=digest(a.trace), trace_mode=data["mode"], videos=videos,
                event_count=len(events), observed_episodes=len(events),
                gt_episodes=None, misses=None, duplicates=None, id_switches=None, fragmentations=None,
                limitations="No dense episode, identity or zone GT in 0A. Observed episodes are Worker groups only.",
                simulation="virtual frame id / fps, recorded timeouts, constant handoff after close, no API or render",
                first_to_delivery_ms=stats([e["first_to_delivery_ms"] for e in events]),
                negative_fp=sum(v["negative"]["false_events_by_first_hit"] for v in videos) if a.negatives else None)


if __name__ == "__main__":
    main()
