"""Controlled YOLO26 detection runs on the frozen 2A splits (Ultralytics 8.4.210).

D=/mnt/data/surveillance_yolo
PYTHONPATH=$D/pydeps/phase2a:$D/pydeps/runtime python3 -B edge/tools/train_aerial.py \
    --arch yolo26m-p2 --name pilot --epochs 2

Use --dry-run to build and verify the actual target on CPU without training.
Supply a local standard COCO checkpoint via --weights for scales missing in src/models.
Each invocation reserves a fresh directory. Redirect console logs outside the repo.
"""
import argparse
import hashlib
import json
import math
import os
import resource
import shutil
import time
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"

REPO = Path(__file__).resolve().parents[2]
ROOT = Path("/mnt/data/surveillance_yolo")
PROJECT = ROOT / "runs/train_aerial"
DATA = ROOT / "datasets/aerial_person_dataset/dataset_1class.yaml"
ARCHS = ("yolo26m-p2", "yolo26m", "yolo26s-p2", "yolo26s")
AUGMENTATIONS = dict(mosaic=1.0, scale=0.5, degrees=10.0, fliplr=0.5,
                     hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1,
                     flipud=0.0, copy_paste=0.0, erasing=0.0, mixup=0.0,
                     cutmix=0.0, shear=0.0, perspective=0.0, bgr=0.0)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=ARCHS, default=ARCHS[0])
    p.add_argument("--weights", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--project", type=Path, default=PROJECT)
    p.add_argument("--name")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, choices=(4, 8), default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--optimizer", default="MuSGD")
    p.add_argument("--lr0", type=float, default=0.0004)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--close-mosaic", type=int, default=15)
    p.add_argument("--patience", type=int, default=20)
    a = p.parse_args(argv)
    if not 1 <= a.epochs <= 80 or a.imgsz < 32 or a.imgsz % 32:
        p.error("require 1–80 epochs and a positive multiple of 32 for imgsz")
    if min(a.workers, a.close_mosaic, a.patience) < 0 or not 0 < a.lr0 < math.inf:
        p.error("require nonnegative workers, close-mosaic, patience and a finite positive lr0")
    return a


def output_dir(project, name):
    project = project.expanduser().resolve()
    if project.is_relative_to(REPO) or any((p / ".git").exists() for p in (project, *project.parents)):
        raise ValueError(f"project inside Git repository: {project}")
    if not name or Path(name).name != name or name == "..":
        raise ValueError("name must be a single directory name")
    run = project / name
    if run.is_symlink() or run.exists():
        raise FileExistsError(run)
    return run


def train_options(a, run):
    return dict(model=a.arch + ".yaml", pretrained=str(a.weights), data=str(a.data),
                project=str(run.parent), name=run.name, exist_ok=True, device=0,
                imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, amp=a.amp, workers=a.workers,
                seed=a.seed, deterministic=True, optimizer=a.optimizer, lr0=a.lr0,
                cos_lr=a.cos_lr, patience=a.patience, cls_remap=False, save=True,
                val=True, plots=False, cache=False, compile=False,
                # Keep mosaic active throughout short pilots.
                close_mosaic=0 if a.epochs < a.close_mosaic else a.close_mosaic,
                **AUGMENTATIONS)


def finite(values):
    result = {key: float(value) for key, value in values.items()}
    for key, value in result.items():
        if not math.isfinite(value):
            raise FloatingPointError(f"{key}={value}")
    return result


def estimate_80(epoch):
    """Wall times already include blocked loader time. Do not count prefetch twice."""
    train, val = epoch["train_s"], epoch["val_s"]
    overhead = epoch.get("overhead_s", 0)
    wait = epoch.get("train_wait_s", 0) + epoch.get("val_wait_s", 0)
    factor = 80 / 3600
    hours = (train + val + overhead) * factor
    return finite(dict(train_h=train * factor, val_h=val * factor, overhead_h=overhead * factor,
                       included_wait_h=wait * factor, one_arm_h=hours, two_equal_cost_arms_h=2 * hours))


def verify_arch(model, arch, nc):
    strides = model.stride.tolist()
    expected = [4, 8, 16, 32] if arch.endswith("-p2") else [8, 16, 32]
    if model.yaml["scale"] != arch.removesuffix("-p2")[-1] or strides != expected or model.model[-1].nc != nc:
        raise ValueError(f"unexpected scale, strides or classes for {arch}: {model.yaml['scale']}, "
                         f"{strides}, {model.model[-1].nc}")
    return dict(arch=arch, scale=model.yaml["scale"], strides=strides, nc=nc,
                parameters=sum(p.numel() for p in model.parameters()))


def transfer(model, source, p2):
    """Load exact key/shape matches, excluding unrelated BN counters after the P2 fork."""
    src, dst = source.state_dict(), model.state_dict()
    matches = {k: v for k, v in src.items() if k in dst and dst[k].shape == v.shape}
    # Both official graphs share layers 0..16. Later identical indices describe
    # different pyramid levels. Even scalar num_batches_tracked keys can match.
    selected = {k: v for k, v in matches.items() if not p2 or int(k.split(".")[1]) <= 16}
    if not selected:
        raise ValueError("no compatible tensors")
    result = model.load_state_dict(selected, strict=False)
    actual = model.state_dict()
    if result.unexpected_keys or any(not actual[k].equal(v) for k, v in selected.items()):
        raise RuntimeError("checkpoint copy verification failed")
    learned = sum(k in selected for k, p in model.named_parameters() if p.requires_grad)
    return dict(transferred=len(selected), target_total=len(dst), source_total=len(src),
                shape_matches=len(matches), trainable_tensors_transferred=learned,
                policy="shared layers 0..16" if p2 else "exact key and shape", cls_remap=False)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_model(a, names):
    import ultralytics
    from ultralytics.nn.tasks import DetectionModel, load_checkpoint
    from ultralytics.utils.torch_utils import init_seeds

    yaml = Path(ultralytics.__file__).parent / "cfg/models/26" / (a.arch + ".yaml")
    init_seeds(a.seed, deterministic=True)
    model = DetectionModel(str(yaml), nc=len(names), verbose=False)
    info = verify_arch(model, a.arch, len(names))
    source, _ = load_checkpoint(str(a.weights), device="cpu")
    if source.yaml.get("scale") != info["scale"] or source.stride.tolist() != [8, 16, 32] or (
        Path(source.yaml["yaml_file"]).stem != a.arch.removesuffix("-p2")
    ):
        raise ValueError("expected a standard YOLO26 checkpoint of the same scale")
    base = yaml.with_name("yolo26-p2.yaml" if a.arch.endswith("-p2") else "yolo26.yaml")
    info.update(weights=str(a.weights), sha256=sha256(a.weights), source_nc=source.model[-1].nc,
                yaml=str(base), yaml_sha256=sha256(base), names=names, reg_max=model.model[-1].reg_max,
                **transfer(model, source, a.arch.endswith("-p2")))
    return model, info


class TimedLoader:
    """Measure exposed iterator wait including worker startup, excluding overlapping work."""
    def __init__(self, loader):
        self.loader = loader

    def __getattr__(self, key):
        return getattr(self.loader, key)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        self.wait_s = 0.0
        self.images = 0
        start = time.perf_counter()
        for batch in self.loader:
            self.wait_s += time.perf_counter() - start
            self.images += len(batch["img"])
            yield batch
            start = time.perf_counter()


def person_metrics(metrics):
    index = list(metrics.ap_class_index).index(0)
    return finite(dict(zip(("precision", "recall", "ap50", "ap50_95"), metrics.class_result(index), strict=True)))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sample_hardware(peaks):
    """Sample Orin sysfs sensors. The GPU zone can be offline when idle."""
    sensors = {
        "cpu_c": ("/sys/class/thermal/thermal_zone0/temp", 1000),
        "gpu_c": ("/sys/class/thermal/thermal_zone1/temp", 1000),
        "cpu0_mhz": ("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", 1000),
        "gpu_mhz": ("/sys/class/devfreq/17000000.gpu/cur_freq", 1e6),
    }
    for key, (path, factor) in sensors.items():
        try:
            peaks[key] = max(peaks.get(key, 0), int(Path(path).read_text()) / factor)
        except OSError:
            pass
    for hwmon in Path("/sys/bus/i2c/drivers/ina3221/1-0040/hwmon").glob("hwmon*"):
        try:
            watts = sum(int((hwmon / f"in{i}_input").read_text()) *
                        int((hwmon / f"curr{i}_input").read_text()) for i in (1, 2, 3)) / 1e6
            peaks["rails_w"] = max(peaks.get("rails_w", 0), watts)
        except OSError:
            pass
    peaks["rss_hwm_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def train(model, manifest, run):
    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    records = []
    start = time.perf_counter()

    class Trainer(DetectionTrainer):
        def get_dataloader(self, *args, **kwargs):
            return TimedLoader(super().get_dataloader(*args, **kwargs))

        def validate(self):
            before = now()
            metrics, fitness = super().validate()
            self.row.update(val_s=now() - before, val_wait_s=self.test_loader.wait_s,
                            val_images=self.test_loader.images, metrics=finite(metrics),
                            person=person_metrics(self.validator.metrics),
                            **finite(dict(fitness=fitness)))
            return metrics, fitness

    def ready(t):
        if t.amp != manifest["options"]["amp"] or t.save_dir != run:
            raise RuntimeError("AMP or output directory mismatch")
        if t.data["nc"] != manifest["model"]["nc"] or t.data["names"][0] != "person":
            raise ValueError("unexpected training classes")
        effective = {k: getattr(t.args, k) for k in AUGMENTATIONS}
        if effective != AUGMENTATIONS:
            raise ValueError(f"unexpected augmentations: {effective}")
        manifest.update(augmentations=effective, device=torch.cuda.get_device_name(), max_det=t.args.max_det,
                        setup_s=now() - start, amp=t.amp, warmup_steps=t._get_warmup_iterations(len(t.train_loader)),
                        nominal_accumulation=t.accumulate, optimizer=type(t.optimizer).__name__,
                        lr_groups=[g.get("param_group") for g in t.optimizer.param_groups],
                        workers=[t.train_loader.num_workers, t.test_loader.num_workers])
        write_json(run / "manifest.json", manifest)

    def epoch_start(t):
        if t.batch_size != manifest["options"]["batch"]:
            raise RuntimeError("automatic batch reduction would invalidate comparison")
        t.started = now()
        torch.cuda.reset_peak_memory_stats()
        t.row = dict(epoch=t.epoch + 1, peaks={}, train_batches=0, val_batches=0)
        sample_hardware(t.row["peaks"])

    def batch_end(t):
        finite({**t.loss_items, "total": t.loss.detach()})
        t.row["train_batches"] += 1
        if t.row["train_batches"] == 1:
            t.row["lr_start"] = finite({f"lr/pg{i}": g["lr"] for i, g in enumerate(t.optimizer.param_groups)})
        if t.row["train_batches"] % 10 == 0:
            sample_hardware(t.row["peaks"])

    def val_batch_end(v):
        if v.training:
            finite(v.loss)  # running sums retain any non-finite batch
            trainer.row["val_batches"] += 1
            sample_hardware(trainer.row["peaks"])

    def train_end(t):
        elapsed = now() - t.started
        t.row.update(train_s=elapsed, train_wait_s=t.train_loader.wait_s,
                     train_images=t.train_loader.images, images_s=t.train_loader.images / elapsed,
                     lr_end=finite(t.lr), losses=finite(t.tloss))
        print(json.dumps(t.row), flush=True)

    def fit_end(t):
        if not t.validator.training:  # standalone best.pt revalidation is not another epoch
            manifest["final_best_metrics"] = finite(t.metrics)
            return
        row = t.row
        row["elapsed_s"] = now() - t.started
        row["overhead_s"] = row["elapsed_s"] - row["train_s"] - row["val_s"]
        for split in ("train", "val"):
            if row[split + "_images"] != manifest["splits"][split]["images"]:
                raise RuntimeError(f"incomplete {split} split")
        row["peaks"].update(cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                            cuda_reserved_bytes=torch.cuda.max_memory_reserved())
        sample_hardware(row["peaks"])
        row.update(nan_count=0, inf_count=0, selected_best=t.fitness == t.best_fitness)
        records.append(row)
        write_json(run / "epochs.json", records)
        print(json.dumps(row), flush=True)

    trainer = Trainer(overrides=manifest["options"].copy())
    trainer.model = model  # setup_model keeps this exact verified instance
    for event, callback in (
        ("on_train_start", ready), ("on_train_epoch_start", epoch_start),
        ("on_train_batch_end", batch_end), ("on_train_epoch_end", train_end),
        ("on_val_batch_end", val_batch_end), ("on_fit_epoch_end", fit_end),
    ):
        trainer.add_callback(event, callback)
    trainer.train()
    manifest.update(total_s=now() - start, epochs_completed=len(records),
                    best_epoch=max(r["epoch"] for r in records if r["selected_best"]))
    if len(records) >= 2:
        manifest["estimate_80_from_epoch_2"] = estimate_80(records[1])
    write_json(run / "manifest.json", manifest)


def main(argv=None):
    a = parse_args(argv)
    run = output_dir(a.project, a.name or f"{a.arch}-{'dry' if a.dry_run else 'train'}-{time.time_ns()}")
    for path, minimum in (("/", 5), ("/mnt/data", 20)):
        if shutil.disk_usage(path).free < minimum * 2**30:
            raise OSError(f"need {minimum} GiB free on {path}")
    for key, folder in dict(YOLO_CONFIG_DIR="ultralytics", TORCH_HOME="torch", PIP_CACHE_DIR="pip",
                            MPLCONFIGDIR="matplotlib", CUDA_CACHE_PATH="cuda", XDG_CACHE_HOME="").items():
        os.environ[key] = str(ROOT / "cache" / folder)
    a.data = a.data.resolve(strict=True)
    default = REPO / "edge/src/models" / (a.arch.removesuffix("-p2") + ".pt")
    a.weights = (a.weights or default).resolve(strict=True)
    run.mkdir(parents=True)
    os.chdir(run)  # contain any relative Ultralytics outputs
    import torch
    import ultralytics
    import yaml

    if ultralytics.__version__ != "8.4.210":
        raise RuntimeError("this training/telemetry profile requires Ultralytics 8.4.210")
    cfg = yaml.safe_load(a.data.read_text())
    if cfg["names"] not in (["person"], ["person", "vehicle"]):
        raise ValueError("expected 2A person or person/vehicle classes")
    splits = {}
    for key in ("train", "val"):
        path = Path(cfg["path"]) / cfg[key]
        splits[key] = dict(path=str(path), sha256=sha256(path), images=len(path.read_text().splitlines()))
    model, info = build_model(a, cfg["names"])
    manifest = dict(model=info, options=train_options(a, run), dry_run=a.dry_run,
                    ultralytics=ultralytics.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                    data_sha256=sha256(a.data), splits=splits, augmentations=AUGMENTATIONS,
                    close_mosaic_requested=a.close_mosaic,
                    selection="Ultralytics detection fitness = all-class mAP50-95 (5 decimals, latest tie)")
    write_json(run / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    if not a.dry_run:
        train(model, manifest, run)


if __name__ == "__main__":
    main()
