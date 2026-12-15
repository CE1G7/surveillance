"""TensorRT export, verification and atomic publication of detection engines (1D).

Run with the Jetson *export* profile (ONNX, onnxslim, TensorRT); nothing here is a
dependency of the edge runtime or of its CPU CI::

    PYTHONPATH=$D/pydeps/export:$D/pydeps/runtime YOLO_AUTOINSTALL=False \\
        python3 edge/tools/export_trt.py --weights edge/src/models/yolo26m.pt --imgsz 960

Precision/NMS matrix for JetPack 6 / TensorRT 10.3.0 / Ultralytics 8.4.210 (§1D, P0-07):

=========  ========  =====================================================================
quantize   nms       result
=========  ========  =====================================================================
16         None      one-to-many raw ``[B, 4+nc, N]`` + external NMS (FP16 reference)
16         False     one-to-one NMS-free ``[B, K, 6]`` if the head supports it (experiment)
8          None      one-to-many raw + external NMS; needs a *calibration-only* ``--data``
8          False     the exporter disables ``end2end`` on JP6: raw, never labelled NMS-free
8          True      rejected here, before any work (TensorRT 10.3 cannot build it)
16         True      embedded NMS ``[B, K, 6]``: outside the matrix, allowed with a warning
=========  ========  =====================================================================

Every build runs in its own fresh directory under ``--work-dir`` with a *copy* of the
weights, so Ultralytics' ``.onnx``/``.engine`` named after the weights can never land
next to ``edge/src/models/yolo26m.pt`` nor overwrite another job (P1-10). The engine is
then inspected (I/O names, dtypes, shapes, profile, header, classes), classified raw vs
final, loaded and run once through ``edge/src/inference.py``, and only then published
atomically to ``--output-dir/<name>/`` with a sidecar ``model.engine.json`` manifest
(weights SHA-256, Ultralytics, L4T, TensorRT/CUDA, shapes, profile, quantize, nms,
effective ``end2end``, calibration hash). ``--adopt-engine`` publishes an engine that
was already compiled (e.g. the 0C probes) through the same checks; ``--verify-only``
checks an engine and publishes nothing.
"""
import argparse
import contextlib
import errno
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"  # before any Ultralytics import

EDGE = Path(__file__).resolve().parents[1]
REPO = EDGE.parent
SRC = EDGE / "src"
ROOT = Path(os.environ.get("SURVEILLANCE_YOLO_ROOT", "/mnt/data/surveillance_yolo"))
DEFAULT_OUTPUT = ROOT / "engines" / "published"
DEFAULT_WORK = ROOT / "work" / "export"
VALIDATION_DATA = (ROOT / "eval", ROOT / "manifests")  # never calibration sources
MIN_FREE_ROOT = 5 * 2**30
MIN_FREE_DATA = 20 * 2**30
NMS_CHOICES = {"none": None, "false": False, "true": True}
UNSET = object()

log = logging.getLogger("export_trt")


class PolicyError(ValueError):
    """A combination rejected before any export work starts."""


# --- precision / NMS matrix (P0-07) ---------------------------------------------------------


def resolve_policy(quantize, nms, *, jetpack6_trt103=True, data=None) -> dict:
    """What a (quantize, nms) request produces on this platform. Raises PolicyError
    for combinations that must not even start (quantize=8 with nms=True, INT8 without
    calibration data)."""
    if quantize not in (16, 8):
        raise PolicyError(f"quantize must be 16 or 8, got {quantize!r}")
    if nms not in (None, False, True):
        raise PolicyError(f"nms must be None, False or True, got {nms!r}")
    warnings = []
    if quantize == 8 and nms is True:
        raise PolicyError("quantize=8 with nms=True: TensorRT 10.3.0 on JetPack 6 cannot build INT8 exports with "
                          "embedded NMS (Ultralytics raises ValueError). Use nms=None (external NMS).")
    if quantize == 8 and not data:
        raise PolicyError("quantize=8 needs --data with a calibration-only dataset YAML")
    if nms is None:
        layout, end2end, nms_external = "raw", False, True
    elif nms is False:
        if quantize == 8 and jetpack6_trt103:
            layout, end2end, nms_external = "raw", False, True
            warnings.append("quantize=8 with nms=False: the exporter disables end2end on JetPack 6 / TensorRT 10.3; "
                            "the engine is raw one-to-many with external NMS and is NOT classified as NMS-free")
        else:
            layout, end2end, nms_external = "final", True, False
            warnings.append("nms=False: one-to-one NMS-free head, a separate experiment from the FP16 reference")
    else:
        layout, end2end, nms_external = "final", False, False
        warnings.append("nms=True embeds NMS in the engine: outside the §1D matrix, experimental only")
    return dict(quantize=quantize, nms=nms, expected_layout=layout, expected_end2end=end2end,
                nms_external=nms_external, nms_free=layout == "final" and end2end, warnings=warnings)


def parse_nms(value):
    try:
        return NMS_CHOICES[str(value).strip().lower()]
    except KeyError:
        raise argparse.ArgumentTypeError("nms must be none, false or true") from None


# --- calibration data -----------------------------------------------------------------------


def _split_entries(spec, base: Path) -> list[Path]:
    raw = [spec] if isinstance(spec, str) else list(spec)
    return [(Path(s) if Path(s).is_absolute() else (base / s)).resolve() for s in raw]


def _expand_images(roots: list[Path], base: Path) -> list[Path]:
    """Expand directories or Ultralytics .txt image lists into concrete image paths."""
    items: list[Path] = []
    for r in roots:
        if r.is_dir():
            items.extend(sorted(p.resolve() for p in r.rglob("*") if p.is_file()))
        elif r.suffix.lower() == ".txt" and r.is_file():
            for line in r.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                p = Path(line)
                items.append((p if p.is_absolute() else (base / p)).resolve())
        elif r.is_file():
            items.append(r.resolve())
    return sorted(dict.fromkeys(items))


def _looks_like_validation_root(path: Path) -> bool:
    name = path.name.lower()
    stem = path.stem.lower()
    return name in {"val", "val.txt", "validation", "validation.txt", "test", "test.txt"} or stem in {
        "val", "validation", "test"
    }


_SEQ_VISDRONE_RE = re.compile(r"^(\d{7})_\d{5}_[a-z]_\d{7}$", re.IGNORECASE)


def _sequence_id(path: Path) -> str | None:
    m = _SEQ_VISDRONE_RE.match(path.stem)
    return m.group(1) if m else None


def _file_identity(path: Path) -> tuple[int, int]:
    st = path.stat()
    return (int(st.st_dev), int(st.st_ino))


def calibration_hash(data, forbidden=VALIDATION_DATA) -> dict:
    """SHA-256 of the calibration YAML and of the image set it references (paths +
    content SHA-256). Enforces §2C / P1-17 / P1-A08:
    * refuses a YAML, root or listed image inside ``forbidden`` (validation/evaluation);
    * audits the effective split Ultralytics uses for INT8 calibration (``val`` first);
    * refuses a split pointing to generic ``val`` / ``val.txt`` / ``test`` / ``test.txt``;
    * allows ``train == val`` only when both explicitly point to a calibration split;
    * checks disjointness (resolved path, inode/hardlink, content SHA-256 and VisDrone
      sequence ID) against sibling validation AND test splits (never skipping symlinks)."""
    import yaml
    data = Path(data).resolve(strict=True)
    forbidden_resolved = [Path(f).resolve() for f in forbidden]
    if any(data.is_relative_to(f) for f in forbidden_resolved):
        raise PolicyError(f"{data} lies in the validation area; calibration must use its own partition")
    cfg = yaml.safe_load(data.read_text()) or {}
    base = Path(cfg.get("path") or data.parent)
    if not base.is_absolute():
        base = (data.parent / base).resolve()
    split_key = "val" if cfg.get("val") is not None else ("train" if cfg.get("train") is not None else None)
    if split_key is None:
        raise PolicyError(f"{data} names no image split")
    roots = _split_entries(cfg[split_key], base)
    for r in roots:
        if any(r.is_relative_to(f) for f in forbidden_resolved):
            raise PolicyError(f"calibration images {r} lie in the validation area")
        if _looks_like_validation_root(r):
            raise PolicyError(f"calibration split {split_key!r} points to validation data ({r})")
    if cfg.get("train") is not None and cfg.get("val") is not None:
        train_roots = _split_entries(cfg["train"], base)
        val_roots = _split_entries(cfg["val"], base)
        if set(train_roots) & set(val_roots):
            all_calib = all("calib" in r.name.lower() for r in val_roots)
            if not all_calib:
                raise PolicyError("calibration 'train' and 'val' are the same images")
    items = _expand_images(roots, base)
    if not items:
        raise PolicyError(f"calibration split {split_key!r} resolved to 0 images ({roots})")
    for p in items:
        if not p.is_file():
            raise PolicyError(f"calibration image missing: {p}")
        if any(p.is_relative_to(f) for f in forbidden_resolved):
            raise PolicyError(f"calibration image {p} lies in the validation area")

    item_set = set(items)
    cal_inodes = {_file_identity(p) for p in items}
    cal_hashes = {p: sha256_file(p) for p in items}
    cal_hash_set = set(cal_hashes.values())
    cal_seqs = {s for p in items if (s := _sequence_id(p)) is not None}

    # Check disjointness against declared test split, sibling dataset YAMLs (.yaml/.yml) using
    # each YAML's own base path, and sibling validation/test/holdout splits (P1-A08).
    candidate_splits: list[tuple[Path, Path]] = [
        (base / "val.txt", base),
        (base / "images" / "val", base),
        (base / "test.txt", base),
        (base / "images" / "test", base),
        (base / "holdout.txt", base),
        (base / "images" / "holdout", base),
    ]
    if cfg.get("test") is not None:
        for entry in _split_entries(cfg["test"], base):
            candidate_splits.append((entry, base))
    sib_yamls = sorted(list(data.parent.glob("*.yaml")) + list(data.parent.glob("*.yml")))
    for sib_yaml in sib_yamls:
        if sib_yaml.resolve() == data or "calib" in sib_yaml.name.lower():
            continue
        with contextlib.suppress(Exception):
            scfg = yaml.safe_load(sib_yaml.read_text()) or {}
            sbase = Path(scfg.get("path") or sib_yaml.parent)
            if not sbase.is_absolute():
                sbase = (sib_yaml.parent / sbase).resolve()
            for key in ("val", "test"):
                if scfg.get(key) is not None:
                    for entry in _split_entries(scfg[key], sbase):
                        candidate_splits.append((entry, sbase))
    for r in roots:
        if r.parent.is_dir():
            for sib in ("val.txt", "validation.txt", "test.txt", "holdout.txt"):
                candidate_splits.append((r.parent / sib, base))
    seen_candidates: set[tuple[Path, Path]] = set()
    disjoint_checked = []
    for cand, cand_base in candidate_splits:
        if not cand.exists():
            continue
        cand_resolved = cand.resolve()
        if cand_resolved in roots:
            raise PolicyError(f"calibration root matches validation/test split {cand} -> {cand_resolved}")
        cand_key = (cand_resolved, cand_base.resolve())
        if cand_key in seen_candidates:
            continue
        seen_candidates.add(cand_key)
        val_items = _expand_images([cand_resolved], cand_base)
        val_set = set(val_items)
        path_overlap = val_set & item_set
        if path_overlap:
            raise PolicyError(f"calibration overlaps {len(path_overlap)} validation/test images from {cand}")
        val_inodes = {_file_identity(p) for p in val_items if p.is_file()}
        inode_overlap = val_inodes & cal_inodes
        if inode_overlap:
            raise PolicyError(f"calibration hardlinks {len(inode_overlap)} validation/test files from {cand}")
        val_hashes = {sha256_file(p) for p in val_items if p.is_file()}
        hash_overlap = val_hashes & cal_hash_set
        if hash_overlap:
            raise PolicyError(
                f"calibration contains {len(hash_overlap)} byte-identical copies of validation/test images from {cand}"
            )
        if cal_seqs:
            val_seqs = {s for p in val_items if (s := _sequence_id(p)) is not None}
            seq_overlap = val_seqs & cal_seqs
            if seq_overlap:
                raise PolicyError(
                    f"calibration shares {len(seq_overlap)} sequence(s) with validation/test split {cand}"
                )
        disjoint_checked.append(dict(path=str(cand_resolved), validation_images=len(val_set), overlap=0))

    h = hashlib.sha256(data.read_bytes())
    ph = hashlib.sha256()
    ch = hashlib.sha256()
    for p in items:
        try:
            rel = str(p.relative_to(base))
        except ValueError:
            rel = str(p)
        digest = cal_hashes[p]
        h.update(f"{rel}\0{p.stat().st_size}\0{digest}\n".encode())
        ph.update(f"{p}\n".encode())
    for digest in sorted(cal_hash_set):
        ch.update(f"{digest}\n".encode())
    return dict(yaml=str(data), split=split_key, sha256=h.hexdigest(), paths_sha256=ph.hexdigest(),
                content_sha256=ch.hexdigest(), files=len(items), roots=[str(r) for r in roots],
                expected_paths=[str(p) for p in items], disjoint_checked=disjoint_checked)


def validate_calibration_audit(calibration: dict, audit: dict, *, batch_size: int = 1) -> None:
    """Verify the INT8 calibrator actually consumed images from ``calibration`` only,
    accounting for ``drop_last`` when ``batch_size > 1`` (P1-A08)."""
    if not audit:
        raise RuntimeError("INT8 calibration audit missing")
    if audit.get("dataset_paths_sha256") != calibration.get("paths_sha256"):
        raise RuntimeError(f"INT8 calibrator dataset mismatch: {audit}")
    consumed = audit.get("consumed_paths")
    if not isinstance(consumed, (list, tuple, set)) or len(consumed) == 0:
        raise RuntimeError(f"INT8 calibrator audit missing consumed_paths: {audit}")
    actual_unique = sorted({str(Path(p).resolve()) for p in consumed})
    declared_unique = int(audit.get("unique_images_consumed") or 0)
    if declared_unique != len(actual_unique):
        raise RuntimeError(
            f"INT8 calibrator audit count mismatch: declared {declared_unique}, "
            f"actual unique paths {len(actual_unique)}"
        )
    h = hashlib.sha256()
    for p in actual_unique:
        h.update(f"{p}\n".encode())
    actual_hash = h.hexdigest()
    if "consumed_paths_sha256" in audit and audit.get("consumed_paths_sha256") != actual_hash:
        raise RuntimeError("INT8 calibrator audit consumed_paths_sha256 does not match consumed_paths")
    expected_paths = set(calibration.get("expected_paths") or [])
    if expected_paths:
        foreign = set(actual_unique) - expected_paths
        if foreign:
            raise RuntimeError(f"INT8 calibrator consumed {len(foreign)} unexpected image(s): {sorted(foreign)[:3]}")
    bs = max(1, int(audit.get("batch_size") or batch_size or 1))
    frac = float(audit.get("fraction") if audit.get("fraction") is not None else 1.0)
    total = int(calibration.get("files") or len(expected_paths))
    effective = max(1, int(round(total * frac))) if total > 0 else 0
    # Account for DataLoader(drop_last=True) when effective >= bs.
    expected_min = (effective // bs) * bs if effective >= bs else effective
    if len(actual_unique) < expected_min:
        raise RuntimeError(
            f"INT8 calibrator consumed {len(actual_unique)} unique images, expected at least {expected_min} "
            f"(total={total}, batch_size={bs}, fraction={frac})"
        )
    if bs == 1 and abs(frac - 1.0) < 1e-6:
        if actual_hash != calibration.get("paths_sha256"):
            raise RuntimeError(f"INT8 calibrator consumed paths hash mismatch: {audit}")


# --- environment ----------------------------------------------------------------------------


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def check_space(paths=("/", str(ROOT))):
    free = {p: shutil.disk_usage(p).free for p in paths if Path(p).exists()}
    need = {"/": MIN_FREE_ROOT}
    for p, f in free.items():
        if f < need.get(p, MIN_FREE_DATA):
            raise RuntimeError(f"not enough free space on {p}: {f / 2**30:.1f} GiB")
    return {p: round(f / 2**30, 2) for p, f in free.items()}


def outside_repo(path: Path, what: str) -> Path:
    path = Path(path).resolve()
    if path.is_relative_to(REPO.resolve()):
        raise PolicyError(f"{what} {path} is inside the Git repository; engines and builds live outside it")
    return path


def platform_info() -> dict:
    info = dict(python=platform.python_version(), machine=platform.machine(), kernel=platform.release())
    with contextlib.suppress(OSError):
        info["l4t"] = Path("/etc/nv_tegra_release").read_text().split("\n")[0].strip()
    for mod in ("ultralytics", "torch", "tensorrt", "onnx", "onnxslim", "numpy"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    torch = sys.modules.get("torch")
    if torch is not None:
        info["cuda"] = torch.version.cuda
        with contextlib.suppress(Exception):
            if torch.cuda.is_available():
                info["gpu"] = torch.cuda.get_device_name(0)
    return info


def jetpack6_trt103(info=None) -> bool:
    info = info or platform_info()
    trt = str(info.get("tensorrt") or "")
    return trt.startswith("10.3.") and "R36" in str(info.get("l4t") or "")


# --- isolated build (P1-10) ---------------------------------------------------------------


def make_job(work_dir: Path, weights: Path, tag: str) -> tuple[Path, Path]:
    """A fresh directory with a copy of the weights: the exporter writes beside the copy."""
    work_dir = outside_repo(work_dir, "--work-dir")
    work_dir.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix=f"{tag}-{datetime.now():%Y%m%d-%H%M%S}-", dir=work_dir))
    copy = job / weights.name
    shutil.copy2(weights, copy)
    return job, copy


_EXPORT_LOCK = threading.RLock()  # serialises global monkey-patches and os.chdir (P2-A04)


class _AuditedDataLoader:
    """Wrap Ultralytics' calibration dataloader to count batches and record every image path consumed."""

    def __init__(self, inner, audit: dict):
        self._inner = inner
        self._audit = audit
        self.batch_size = getattr(inner, "batch_size", None)
        self.dataset = getattr(inner, "dataset", None)

    def __len__(self):
        return len(self._inner)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __iter__(self):
        batches = 0
        consumed: list[str] = []
        try:
            for batch in self._inner:
                batches += 1
                im_files = batch.get("im_file") if isinstance(batch, dict) else None
                if im_files:
                    consumed.extend(str(Path(p).resolve()) for p in im_files)
                yield batch
        finally:
            unique = sorted(set(consumed))
            self._audit["batches_consumed"] = batches
            self._audit["images_consumed"] = len(consumed)
            self._audit["unique_images_consumed"] = len(unique)
            h = hashlib.sha256()
            for p in unique:
                h.update(f"{p}\n".encode())
            self._audit["consumed_paths_sha256"] = h.hexdigest()
            self._audit["consumed_paths"] = unique
            self._audit["sample_consumed"] = consumed[:5]


def ultralytics_export(weights: Path, *, _calib_audit: dict | None = None,
                       _dynamic_batch_only: bool = False, **kwargs) -> Path:
    from ultralytics import YOLO
    from ultralytics.engine.exporter import Exporter
    from ultralytics.utils.export import engine as export_eng

    with _EXPORT_LOCK:
        orig_loader = Exporter.get_int8_calibration_dataloader
        orig_t2o = export_eng.torch2onnx

        if _dynamic_batch_only and kwargs.get("dynamic"):
            def batch_only_torch2onnx(model, im, output_file, opset=14, input_names=None,
                                      output_names=None, dynamic=None):
                if isinstance(dynamic, dict):
                    dynamic = {k: {0: "batch"} for k in dynamic}
                return orig_t2o(model, im, output_file, opset=opset, input_names=input_names,
                                output_names=output_names, dynamic=dynamic)

            export_eng.torch2onnx = batch_only_torch2onnx

        if _calib_audit is not None and kwargs.get("quantize") == 8:
            def audited_loader(self, prefix=""):
                loader = orig_loader(self, prefix=prefix)
                ds = getattr(loader, "dataset", None)
                im_files = [str(Path(p).resolve()) for p in getattr(ds, "im_files", [])]
                h = hashlib.sha256()
                for p in sorted(set(im_files)):
                    h.update(f"{p}\n".encode())
                _calib_audit.update(
                    data=str(getattr(self.args, "data", "")),
                    split=str(getattr(self.args, "split", "") or "val"),
                    fraction=getattr(self.args, "fraction", 1.0),
                    imgsz=list(self.imgsz) if hasattr(self, "imgsz") else None,
                    batch_size=getattr(loader, "batch_size", None),
                    dataset_images=len(im_files),
                    dataset_paths_sha256=h.hexdigest(),
                    sample_dataset_paths=im_files[:5],
                )
                return _AuditedDataLoader(loader, _calib_audit)

            Exporter.get_int8_calibration_dataloader = audited_loader

        try:
            return Path(YOLO(str(weights)).export(format="engine", **kwargs))
        finally:
            Exporter.get_int8_calibration_dataloader = orig_loader
            export_eng.torch2onnx = orig_t2o


@contextlib.contextmanager
def cwd(path):
    with _EXPORT_LOCK:
        old = Path.cwd()
        os.chdir(path)
        try:
            yield
        finally:
            os.chdir(old)


def build(weights: Path, job: Path, export_args: dict, export_fn=ultralytics_export,
          calib_audit: dict | None = None, dynamic_batch_only: bool = False) -> dict:
    """Export inside ``job`` and capture Ultralytics' log lines."""
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Capture(level=logging.INFO)
    ul = logging.getLogger("ultralytics")
    with _EXPORT_LOCK:
        ul.addHandler(handler)
        start = time.monotonic()
        try:
            with cwd(job):
                if export_fn is ultralytics_export and (calib_audit is not None or dynamic_batch_only):
                    produced = Path(export_fn(weights, _calib_audit=calib_audit,
                                              _dynamic_batch_only=dynamic_batch_only, **export_args))
                else:
                    produced = Path(export_fn(weights, **export_args))
        finally:
            ul.removeHandler(handler)
        elapsed_s = time.monotonic() - start
    produced = (job / produced).resolve() if not produced.is_absolute() else produced.resolve()
    if not produced.is_relative_to(job.resolve()):
        raise RuntimeError(f"exporter wrote {produced} outside its job directory {job}")
    return dict(engine=produced, elapsed_s=elapsed_s,
                warnings=[r for r in records if "WARNING" in r or "warning" in r.lower()], log_tail=records[-40:])


# --- inspection and validation (P0-07) ----------------------------------------------------


def inspect_engine(path: Path) -> dict:
    """Ultralytics header + TensorRT I/O of a serialised engine (needs TensorRT)."""
    import tensorrt as trt
    from ultralytics.nn.backends.base import BaseBackend
    sys.path.insert(0, str(SRC))
    from inference import engine_io
    offset, header = BaseBackend.engine_header(path)
    logger = trt.Logger(trt.Logger.ERROR)
    with open(path, "rb") as f:
        f.seek(offset)
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"TensorRT could not deserialise {path}")
    io = engine_io(engine)
    del engine
    return dict(header_bytes=offset, header=header, io=io, tensorrt=trt.__version__)


def validate_inspection(insp: dict, *, policy: dict | None = None, imgsz=None, batch=None, dynamic=None,
                        dynamic_batch_only: bool = False) -> dict:
    """Pure checks of an inspection (CPU-testable): one image input, one detection
    output, classes, shapes vs the request, and the layout vs header and policy."""
    sys.path.insert(0, str(SRC))
    from inference import classify_output, declared_final, expected_anchors
    header, io = insp.get("header") or {}, insp["io"]
    problems = []
    if not header:
        problems.append("no Ultralytics metadata header")
    names = header.get("names") or {}
    nc = len(names)
    if header.get("task", "detect") != "detect":
        problems.append(f"task {header.get('task')!r} is not detect")
    if str(names.get(0, names.get("0", ""))).lower() != "person":
        problems.append("class 0 is not 'person'")
    if len(io["inputs"]) != 1 or len(io["outputs"]) != 1:
        problems.append(f"expected 1 input and 1 output, got {len(io['inputs'])}/{len(io['outputs'])}")
    if problems:
        raise ValueError("; ".join(problems))
    inp, out = io["inputs"][0], io["outputs"][0]
    if inp["name"] != "images" or inp["dtype"] not in ("FLOAT", "HALF"):
        problems.append(f"input {inp['name']} {inp['dtype']} (expected images FLOAT/HALF)")
    is_dynamic = bool(inp["dynamic"])
    if is_dynamic:
        lo, opt, hi = inp["profile"]
        profile = dict(kind="dynamic", min=lo, opt=opt, max=hi)
        probe_in = opt
        if not (1 <= lo[0] <= opt[0] <= hi[0]):
            problems.append(f"invalid dynamic batch profile {lo[0]}/{opt[0]}/{hi[0]}")
        if not (1 <= lo[2] <= opt[2] <= hi[2] and 1 <= lo[3] <= opt[3] <= hi[3]):
            problems.append(f"invalid dynamic spatial profile {lo[2:]}/{opt[2:]}/{hi[2:]}")
        if dynamic_batch_only:
            if not (list(lo[2:]) == list(opt[2:]) == list(hi[2:])):
                problems.append(
                    f"requested --dynamic-batch-only (locked spatial HxW), got min={lo[2:]} opt={opt[2:]} max={hi[2:]}"
                )
            elif imgsz is not None and list(lo[2:]) != [imgsz, imgsz]:
                problems.append(f"requested locked imgsz {imgsz}, engine spatial profile {lo[2:]}")
    else:
        profile = dict(kind="static", shape=inp["shape"])
        probe_in = inp["shape"]
        if len(probe_in) == 4 and (probe_in[0] < 1 or probe_in[2] < 1 or probe_in[3] < 1):
            problems.append(f"invalid static input shape {probe_in}")
    if len(probe_in) != 4 or probe_in[1] != 3:
        problems.append(f"input shape {probe_in} is not [B,3,H,W]")
    if dynamic is not None and dynamic != is_dynamic:
        problems.append(f"requested dynamic={dynamic}, engine is {'dynamic' if is_dynamic else 'static'}")
    if imgsz is not None and not is_dynamic and list(probe_in[2:]) != [imgsz, imgsz]:
        problems.append(f"requested imgsz {imgsz}, engine input {probe_in[2:]}")
    if batch is not None and not is_dynamic and probe_in[0] != batch:
        problems.append(f"requested batch {batch}, engine batch {probe_in[0]}")
    if batch is not None and is_dynamic and profile["max"][0] != batch:
        problems.append(f"requested max batch {batch}, profile max {profile['max'][0]}")
    hw = tuple(probe_in[2:])
    out_shape = list(out["shape"])
    if -1 in out_shape:  # dynamic output: resolved at the opt profile
        out_shape = [probe_in[0]] + out_shape[1:]
        if out_shape[2] == -1:
            out_shape[2] = expected_anchors(hw)
    final = declared_final(header)
    layout = None
    try:
        layout = classify_output(out_shape, nc, declared_final=final, input_hw=hw)
    except Exception as e:
        problems.append(str(e))
    hdr_args = header.get("args") or {}
    effective_end2end = bool(header.get("end2end"))
    if policy is not None and layout is not None:
        if hdr_args.get("quantize", policy["quantize"]) != policy["quantize"]:
            problems.append(f"header quantize {hdr_args.get('quantize')} != requested {policy['quantize']}")
        if hdr_args.get("nms", policy["nms"]) != policy["nms"]:
            problems.append(f"header nms {hdr_args.get('nms')} != requested {policy['nms']}")
        if policy["nms"] is False and policy["quantize"] == 16 and layout == "raw":
            policy = dict(policy, nms_free=False, warnings=list(policy.get("warnings", [])))
            policy["warnings"].append("nms=False requested but the head exported raw one-to-many: "
                                                     "not NMS-free, external NMS applies")
        elif layout != policy["expected_layout"]:
            problems.append(f"output layout {layout} != expected {policy['expected_layout']}")
        if policy["quantize"] == 8 and effective_end2end:
            problems.append("INT8 engine with end2end on TensorRT 10.3 is not supported")
    if problems:
        raise ValueError("; ".join(problems))
    return dict(layout=layout, nc=nc, input=dict(name=inp["name"], dtype=inp["dtype"], shape=probe_in),
                output=dict(name=out["name"], dtype=out["dtype"], shape=out["shape"], layout=layout,
                            nms_external=layout == "raw"),
                profile=profile, effective_end2end=effective_end2end,
                header_args=hdr_args, policy=policy)


def smoke_test(engine: Path, images=(), warmup=3) -> dict:
    """Load through the edge engine (no manifest yet, no fallback) and run once."""
    import numpy as np
    sys.path.insert(0, str(SRC))
    from inference import Detector
    det = Detector(engine, device="0", fallback=None, require_manifest=False, warmup=warmup)
    frames = [np.full((720, 1280, 3), 114, np.uint8)]
    if images:
        import cv2
        frames += [cv2.imread(str(p)) for p in images]
    out = det.predict_batch(frames)
    m = det.metrics()
    if m["gpu_executions"] < 1 or len(out) != len(frames) or len(out[0]) != 0:
        raise ValueError(f"smoke test failed: {m}")
    info = det.info()
    return dict(layout=info["layout"], imgsz=info["imgsz"], profile=info["profile"], persons=[len(d) for d in out],
                gpu_executions=m["gpu_executions"], warmup_executions=m["warmup_executions"],
                nms_calls=m["nms_calls"], infer_ms=m["infer_ms"], pre_ms=m["pre_ms"], post_ms=m["post_ms"],
                images=[str(p) for p in images])


# --- manifest and atomic publication ------------------------------------------------------


def artifact_name(weights: Path, weights_sha: str, policy: dict, imgsz, batch, dynamic) -> str:
    prec = {16: "fp16", 8: "int8"}[policy["quantize"]]
    nms = {None: "nmsext", False: "nmsfree" if policy.get("nms_free") else "nmsext", True: "nmsemb"}[policy["nms"]]
    shape = f"{imgsz}_b{batch}" + ("_dyn" if dynamic else "")
    return f"{weights.stem}_{prec}_{shape}_{nms}_{weights_sha[:12]}"


def make_manifest(*, name, engine_sha, engine_size, weights, weights_sha, validation, policy, export_args,
                  info, origin, calibration=None, build=None, smoke=None, source=None) -> dict:
    return dict(
        schema_version=1, name=name, created_utc=datetime.now(timezone.utc).isoformat(), origin=origin,
        engine=dict(file="model.engine", sha256=engine_sha, bytes=engine_size),
        weights=dict(file=str(weights), name=weights.name, sha256=weights_sha),
        model=dict(nc=validation["nc"], task="detect"),
        input=validation["input"], output=validation["output"], profile=validation["profile"],
        policy=dict(quantize=policy["quantize"], nms=policy["nms"], nms_external=validation["output"]["nms_external"],
                    nms_free=bool(policy.get("nms_free")), warnings=policy.get("warnings", [])),
        effective_end2end=validation["effective_end2end"], header_args=validation["header_args"],
        export_args=export_args, calibration=calibration, platform=info, build=build, smoke_test=smoke,
        source=source, validation=dict(passed=True, checks=["io", "classes", "shape", "layout", "policy",
                                                            "load+inference"]))


def _published_ok(dest: Path, sha: str) -> bool:
    """``dest`` holds exactly the engine ``sha``: manifest *and* the real bytes."""
    try:
        old = json.loads((dest / "model.engine.json").read_text())
    except (OSError, ValueError):
        return False
    if old.get("engine", {}).get("sha256") != sha:
        return False
    try:
        return sha256_file(dest / "model.engine") == sha  # never trust the manifest alone
    except OSError:
        return False


_RENAME_NOREPLACE = 1  # linux/fs.h
_RENAME_EXCHANGE = 2
PUBLISH_LOCK = ".publish.lock"


def _renameat2(a: Path, b: Path, flags: int):
    import ctypes
    import ctypes.util
    libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
    fn = getattr(libc, "renameat2", None)
    if fn is None:
        raise OSError(errno.ENOSYS, "renameat2 not available")
    AT_FDCWD = -100
    if fn(AT_FDCWD, os.fsencode(str(a)), AT_FDCWD, os.fsencode(str(b)), flags) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(a))


def exchange(a: Path, b: Path):
    """Swap two paths atomically (``renameat2(RENAME_EXCHANGE)``): at every instant
    both names exist. Raises OSError where the kernel or filesystem cannot do it."""
    _renameat2(a, b, _RENAME_EXCHANGE)


def rename_noreplace(a: Path, b: Path):
    """Rename ``a`` to ``b`` only if ``b`` does not exist (``RENAME_NOREPLACE``):
    FileExistsError otherwise. Where the flag is unsupported, a plain rename of a
    directory still refuses a non-empty target (callers hold the publish lock)."""
    try:
        _renameat2(a, b, _RENAME_NOREPLACE)
    except OSError as e:
        if e.errno not in (errno.ENOSYS, errno.EINVAL):
            raise
        if os.path.lexists(b):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(b)) from None
        os.rename(a, b)


@contextlib.contextmanager
def publish_lock(output_dir: Path):
    """Exclusive ``flock`` on ``<output_dir>/.publish.lock``: publications into one
    directory are serialised, between processes and between threads alike (each
    holder opens its own file description)."""
    import fcntl
    fd = os.open(output_dir / PUBLISH_LOCK, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _fsync_dir(path: Path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _existing(dest: Path, sha: str) -> Path:
    if _published_ok(dest, sha):
        return dest  # identical artefact already published
    raise FileExistsError(f"{dest} exists with a different or altered engine (use --force to replace it)")


def publish(engine: Path, manifest: dict, output_dir: Path, force=False, *, swap=None) -> Path:
    """Stage ``model.engine`` + ``model.engine.json`` in a hidden directory on the same
    filesystem and move it into place: readers see all of it or none of it.

    * Serialised: the whole decision (exists? identical?) and the move happen under
      an exclusive ``flock`` of ``<output_dir>/.publish.lock``, and without ``force``
      the move itself is a ``RENAME_NOREPLACE``: two concurrent publications never
      replace one another. The second one either reuses an identical artefact or
      fails with FileExistsError.
    * Idempotent: an artefact is "already published" only if its manifest *and* the
      SHA-256 of the engine file on disk match; an altered engine is never reused.
    * ``force`` replaces a published artefact with one atomic exchange of the fully
      prepared staging directory and the live one: the destination never disappears,
      even if the process dies at any point. The previous artefact is only moved
      aside as ``.retired-*`` once the exchange is durable (directory fsynced). If
      anything fails after the exchange, the exchange is undone atomically (the
      previous artefact is live again) before the error is raised; if even that is
      impossible the previous artefact is kept as ``.retired-*``, never deleted.
      Without an atomic exchange the replacement is refused."""
    output_dir = outside_repo(output_dir, "--output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / manifest["name"]
    sha = manifest["engine"]["sha256"]
    swap = swap or exchange
    with publish_lock(output_dir):
        if dest.exists() and not force:
            return _existing(dest, sha)
        stage = output_dir / f".staging-{uuid.uuid4().hex}"
        stage.mkdir()
        swapped = False  # True once ``stage`` holds the previous artefact
        try:
            shutil.copy2(engine, stage / "model.engine")
            if sha256_file(stage / "model.engine") != sha:
                raise RuntimeError("copy of the engine does not match its hash")
            (stage / "model.engine.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
            for f in stage.iterdir():
                with open(f, "rb") as fh:
                    os.fsync(fh.fileno())
            _fsync_dir(stage)
            if dest.exists():
                if not force:  # unreachable under the lock, kept as a guard
                    raise FileExistsError(f"{dest} appeared during the publication")
                swap(stage, dest)             # one atomic step: dest is the new artefact
                swapped = True
            else:
                try:
                    rename_noreplace(stage, dest)  # never replaces a concurrent publication
                except FileExistsError:
                    shutil.rmtree(stage, ignore_errors=True)
                    if force:
                        raise
                    return _existing(dest, sha)
            _fsync_dir(output_dir)
        except BaseException as error:
            if swapped:
                _undo_exchange(stage, dest, output_dir, swap, error)
            else:
                shutil.rmtree(stage, ignore_errors=True)
            raise
        if swapped:  # durable: the staging name now holds the previous artefact
            retired = output_dir / f".retired-{manifest['name']}-{uuid.uuid4().hex[:8]}"
            try:
                os.rename(stage, retired)
                _fsync_dir(output_dir)
            except OSError as e:
                log.warning("previous artefact left in %s (%s)", stage, e)
    return dest


def _undo_exchange(stage: Path, dest: Path, output_dir: Path, swap, error):
    """After the exchange, something failed (e.g. the directory fsync): ``stage``
    holds the previous artefact. Exchange back atomically so the previous artefact
    is live again and drop the new copy; if that is impossible, keep the previous
    artefact aside as ``.retired-*``. It is never deleted."""
    try:
        swap(stage, dest)
    except BaseException as e:
        retired = output_dir / f".retired-{dest.name}-{uuid.uuid4().hex[:8]}"
        try:
            os.rename(stage, retired)
            kept = retired
        except OSError:
            kept = stage
        log.error("publication of %s failed after the exchange (%s) and could not be undone (%s): the new "
                  "artefact is live, the previous one is kept in %s", dest, error, e, kept)
        return
    with contextlib.suppress(OSError):
        _fsync_dir(output_dir)
    shutil.rmtree(stage, ignore_errors=True)  # now the new copy: its source engine is untouched
    log.error("publication of %s failed after the exchange (%s): undone, the previous artefact is live again",
              dest, error)


# --- CLI -----------------------------------------------------------------------------------


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, help="PyTorch weights (.pt); identifies the engine by SHA-256")
    p.add_argument("--imgsz", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--quantize", type=int, choices=[16, 8])
    p.add_argument("--nms", type=parse_nms, default=UNSET, help="none (default) | false | true")
    p.add_argument("--data", type=Path, help="calibration-only dataset YAML (quantize=8); never the validation YAML")
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--dynamic-batch-only", action="store_true",
                   help="with --dynamic, lock spatial HxW to imgsz and vary batch 1..--batch only (§1D/3C)")
    p.add_argument("--simplify", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--opset", type=int)
    p.add_argument("--device", default="0")
    p.add_argument("--workspace", type=float, default=4.0, help="TensorRT workspace in GiB (passed to the exporter)")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    p.add_argument("--sample", type=Path, action="append", default=[], help="image(s) for the load+inference check")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--force", action="store_true", help="replace a published artefact with a different engine")
    p.add_argument("--report", type=Path, help="also write the result JSON here (outside the repo)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--adopt-engine", type=Path, help="verify and publish an engine that is already built")
    mode.add_argument("--verify-only", type=Path, help="verify an engine (published or not), publish nothing")
    mode.add_argument("--dry-run", action="store_true", help="resolve and print the plan, build nothing")
    a = p.parse_args(argv)
    a.nms_given = a.nms is not UNSET
    if not a.nms_given:
        a.nms = None
    if a.verify_only is None and a.weights is None:
        p.error("--weights is required to build or adopt")
    if a.adopt_engine is None and a.verify_only is None:
        if a.imgsz is None:
            a.imgsz = 640
        if a.batch is None:
            a.batch = 1
        if a.quantize is None:
            a.quantize = 16
    if a.dynamic_batch_only and not a.dynamic:
        p.error("--dynamic-batch-only requires --dynamic")
    for name in ("imgsz", "batch"):
        v = getattr(a, name)
        if v is not None and (v < 1 or (name == "imgsz" and v % 32)):
            p.error(f"invalid --{name} {v} (imgsz must be a multiple of 32)")
    if a.workspace <= 0:
        p.error("--workspace must be positive")
    return a


def run(a, *, export_fn=ultralytics_export, inspect_fn=inspect_engine, smoke_fn=smoke_test, info=None) -> dict:
    info = info if info is not None else platform_info()
    jp6 = jetpack6_trt103(info)
    if a.verify_only is not None:
        engine = Path(a.verify_only).resolve(strict=True)
        insp = inspect_fn(engine)
        args = insp["header"].get("args") or {}
        policy = resolve_policy(args.get("quantize", 16), args.get("nms"), jetpack6_trt103=jp6,
                                data=args.get("data") or "header")
        validation = validate_inspection(
            insp, policy=policy, imgsz=a.imgsz, batch=a.batch,
            dynamic=a.dynamic if a.dynamic else None,
            dynamic_batch_only=bool(getattr(a, "dynamic_batch_only", False)),
        )
        side = Path(str(engine) + ".json")
        manifest = json.loads(side.read_text()) if side.exists() else None
        sha = sha256_file(engine)
        if manifest is not None and manifest["engine"]["sha256"] != sha:
            raise ValueError(f"{engine} does not match its manifest (corrupt or replaced)")
        smoke = smoke_fn(engine, a.sample, a.warmup)
        return dict(mode="verify-only", engine=str(engine), sha256=sha, manifest=bool(manifest),
                    validation=validation, smoke_test=smoke, inspection=insp)

    weights = Path(a.weights).resolve(strict=True)
    weights_sha = sha256_file(weights)
    calibration = None

    if a.adopt_engine is not None:
        source = Path(a.adopt_engine).resolve(strict=True)
        insp = inspect_fn(source)
        hdr = insp["header"].get("args") or {}
        quantize = hdr.get("quantize")
        nms = hdr.get("nms")
        if a.quantize is not None and a.quantize != quantize:
            raise PolicyError(f"--quantize {a.quantize} contradicts the engine header ({quantize})")
        if a.nms_given and a.nms != nms:
            raise PolicyError(f"--nms {a.nms} contradicts the engine header ({nms})")
        policy = resolve_policy(quantize, nms, jetpack6_trt103=jp6, data=hdr.get("data") or "header")
        sums = source.parent / "SHA256SUMS"
        engine_sha = sha256_file(source)
        if sums.exists():
            listed = dict(reversed(line.split()) for line in sums.read_text().splitlines() if line.strip())
            if listed.get(source.name) not in (None, engine_sha):
                raise ValueError(f"{source} does not match {sums}")
            pt = [v for k, v in listed.items() if k.endswith(".pt")]
            if pt and weights_sha not in pt:
                raise ValueError(f"--weights {weights_sha[:12]} is not the checkpoint the engine was built from")
        validation = validate_inspection(
            insp, policy=policy, imgsz=a.imgsz, batch=a.batch,
            dynamic=a.dynamic if a.dynamic else None,
            dynamic_batch_only=bool(getattr(a, "dynamic_batch_only", False)),
        )
        policy = validation["policy"]
        hw = validation["input"]["shape"]
        imgsz, batch, dynamic = hw[2], hw[0], validation["profile"]["kind"] == "dynamic"
        build_meta = None
        for meta in sorted(source.parent.glob("build_*.json")):
            with contextlib.suppress(ValueError):
                m = json.loads(meta.read_text())
                if Path(m.get("file", "")).name == source.name and "error" not in m:
                    build_meta = dict(m, meta_file=str(meta))
        smoke = smoke_fn(source, a.sample, a.warmup)
        name = artifact_name(weights, weights_sha, policy, imgsz, batch, dynamic)
        manifest = make_manifest(name=name, engine_sha=engine_sha, engine_size=source.stat().st_size, weights=weights,
                                 weights_sha=weights_sha, validation=validation, policy=policy,
                                 export_args=dict(hdr, imgsz=imgsz), info=info, origin="adopted",
                                 build=build_meta, smoke=smoke,
                                 source=dict(path=str(source), sha256sums=str(sums) if sums.exists() else None))
        check_space()
        dest = publish(source, manifest, a.output_dir, force=a.force)
        return dict(mode="adopt", published=str(dest), manifest=manifest)

    # build
    nms = a.nms
    policy = resolve_policy(a.quantize, nms, jetpack6_trt103=jp6, data=a.data)  # rejects before any work
    if a.quantize == 8:
        calibration = calibration_hash(a.data)
    export_args = dict(imgsz=a.imgsz, batch=a.batch, quantize=a.quantize, nms=nms, dynamic=a.dynamic,
                       simplify=a.simplify, device=a.device, workspace=a.workspace, verbose=False)
    if a.opset is not None:
        export_args["opset"] = a.opset
    if a.data is not None:
        export_args["data"] = str(Path(a.data).resolve())
    outside_repo(a.output_dir, "--output-dir")
    outside_repo(a.work_dir, "--work-dir")
    if a.dry_run:
        return dict(mode="dry-run", policy=policy, export_args=export_args, weights_sha256=weights_sha,
                    name=artifact_name(weights, weights_sha, policy, a.imgsz, a.batch, a.dynamic))
    space = check_space()
    tag = artifact_name(weights, weights_sha, policy, a.imgsz, a.batch, a.dynamic)
    job, copy = make_job(a.work_dir, weights, tag)
    if sha256_file(copy) != weights_sha:
        raise RuntimeError("weights copy differs from the source")
    calib_audit = {} if a.quantize == 8 else None
    dyn_batch_only = bool(getattr(a, "dynamic_batch_only", False))
    result = build(copy, job, export_args, export_fn=export_fn, calib_audit=calib_audit,
                   dynamic_batch_only=dyn_batch_only)
    if a.quantize == 8 and calibration is not None:
        require_audit = export_fn is ultralytics_export
        if require_audit and not calib_audit:
            raise RuntimeError("INT8 calibration audit missing: calibrator dataloader was not observed")
        if calib_audit:
            validate_calibration_audit(calibration, calib_audit, batch_size=a.batch)
            # Omit full path lists from manifest to keep it compact while preserving hashes/samples.
            audit_summary = {k: v for k, v in calib_audit.items() if k != "consumed_paths"}
            calibration = {k: v for k, v in calibration.items() if k != "expected_paths"}
            calibration["audit"] = audit_summary
        else:
            calibration = {k: v for k, v in calibration.items() if k != "expected_paths"}
    engine = result.pop("engine")
    insp = inspect_fn(engine)
    validation = validate_inspection(
        insp, policy=policy, imgsz=a.imgsz if (not a.dynamic or dyn_batch_only) else None,
        batch=a.batch, dynamic=a.dynamic, dynamic_batch_only=dyn_batch_only,
    )
    policy = validation["policy"]
    smoke = smoke_fn(engine, a.sample, a.warmup)
    name = artifact_name(weights, weights_sha, policy, a.imgsz, a.batch, a.dynamic)
    manifest = make_manifest(name=name, engine_sha=sha256_file(engine), engine_size=engine.stat().st_size,
                             weights=weights, weights_sha=weights_sha, validation=validation, policy=policy,
                             export_args=export_args, info=info, origin="built", calibration=calibration,
                             build=dict(job=str(job), space_GiB=space, **result), smoke=smoke)
    dest = publish(engine, manifest, a.output_dir, force=a.force)
    return dict(mode="build", published=str(dest), job=str(job), manifest=manifest)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    a = cli(argv)
    try:
        result = run(a)
    except PolicyError as e:
        log.error("%s", e)
        return 2
    text = json.dumps(result, indent=2, default=str)
    if a.report:
        report = outside_repo(a.report, "--report")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
