"""The single detection engine of the edge process (1D).

One :class:`Detector` per process, shared by every camera worker, with one batch
interface: :meth:`Detector.predict_batch` (``recognize``/``run`` are its one-image
form). It loads either PyTorch weights (``.pt``, FP32 or FP16) or a TensorRT engine
(``.engine``, published by ``edge/tools/export_trt.py``) and owns the whole path
from BGR frames to person boxes in original pixels:

* **Letterbox, explicit.** Ultralytics' LetterBox arithmetic (centred, pad 114,
  ``INTER_LINEAR``). A static engine always gets its exact square input; a dynamic
  backend (PyTorch, dynamic engine) gets the minimum stride-aligned rectangle when
  ``EDGE_RECT=auto`` and every frame of the group has the same shape, as
  ``YOLO.predict`` does. Frames of different shapes are grouped, never mixed into
  one tensor of the wrong geometry.
* **Batches, counted.** A fixed-batch profile runs exactly its batch: a longer call
  is split, a short tail is padded with zero images whose rows are cut off *before*
  decoding, so padding can never produce a detection or a track. A dynamic profile
  runs between its minimum and maximum batch. ``gpu_executions`` counts real backend
  calls; warm-up runs are counted apart. Results keep the order of the inputs.
* **Output format, verified.** At load the declared policy (``end2end``, embedded
  NMS, quantization) is cross-checked with a probe execution. ``[B, 4+nc, N]`` is
  the raw one-to-many output and gets the external NMS exactly once; ``[B, K, 6]``
  is final (NMS-free head or embedded NMS) and never gets a second NMS. With two
  classes the raw output is ``[B, 6, N]``: the anchor count of the input size and
  the declared metadata decide, and a contradiction is rejected.
* **Fallback, explicit.** An engine that is missing, corrupt (SHA-256 against its
  sidecar manifest), built for another size or class map, or whose output contradicts
  its metadata, is rejected with an ERROR log; the detector then loads
  ``EDGE_MODEL_FALLBACK`` (``edge/src/models/yolo26m.pt``) with the reference
  configuration (FP32 at 640) and reports ``fallback`` in :meth:`metrics`. Nothing
  falls back silently, and with the fallback disabled the error propagates.

Nothing here imports TensorRT or initialises CUDA at import time; the CPU-only CI
exercises everything through injected backends.

Environment: ``EDGE_MODEL_PATH``, ``EDGE_DEVICE``, ``EDGE_IMGSZ``, ``EDGE_CONF_LOW``
(0.10), ``EDGE_MODEL_FALLBACK``, ``EDGE_WARMUP_ITERS`` (3), ``EDGE_HALF``,
``EDGE_NMS_IOU`` (0.5), ``EDGE_MAX_DET`` (300), ``EDGE_BATCH_MAX`` (4),
``EDGE_RECT`` (auto|0) and ``EDGE_REQUIRE_MANIFEST`` (1).
"""
import contextlib
import hashlib
import json
import logging
import math
import os
import stat
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"  # before the first Ultralytics import

import numpy as np  # noqa: E402

from data import Frame  # noqa: E402
from tracking import CONF_LOW, PERSON, Detections  # noqa: E402

log = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "yolo26m.pt"
REFERENCE_IMGSZ = 640          # configuration of the reference model (0B) and of the fallback
STRIDES = (8, 16, 32)          # detection head strides of YOLO26
RAW, FINAL = "raw", "final"    # [B, 4+nc, N] one-to-many / [B, K, 6] after NMS or NMS-free
PAD_VALUE = 114
MAX_NMS = 30000                # candidates kept before NMS, as Ultralytics
MAX_WH = 7680                  # class offset of the class-aware NMS, as Ultralytics
SAMPLES = 2048                 # timing samples kept per stage


class IncompatibleModel(RuntimeError):
    """The artefact cannot be used as configured (format, size, classes, policy, integrity)."""


# --- configuration --------------------------------------------------------------------------


def _env_float(environ, name, default):
    raw = environ.get(name)
    return float(default) if raw in (None, "") else float(raw)


def _env_int(environ, name, default):
    raw = environ.get(name)
    return default if raw in (None, "") else int(raw)


def settings_from_env(environ=None) -> dict:
    """Detector settings from the environment (unset → defaults)."""
    env = os.environ if environ is None else environ
    fallback = env.get("EDGE_MODEL_FALLBACK")
    if fallback is None:
        fallback = str(MODEL_PATH)
    elif fallback.strip().lower() in ("", "none", "off", "0"):
        fallback = None
    rect = env.get("EDGE_RECT", "auto").strip().lower()
    return dict(
        model_path=env.get("EDGE_MODEL_PATH") or str(MODEL_PATH),
        device=env.get("EDGE_DEVICE") or None,
        imgsz=_env_int(env, "EDGE_IMGSZ", None),
        conf=_env_float(env, "EDGE_CONF_LOW", CONF_LOW),
        fallback=fallback,
        warmup=max(0, _env_int(env, "EDGE_WARMUP_ITERS", 3)),
        half=env.get("EDGE_HALF", "0").strip().lower() in ("1", "true", "yes"),
        iou=_env_float(env, "EDGE_NMS_IOU", 0.5),
        max_det=max(1, _env_int(env, "EDGE_MAX_DET", 300)),
        batch_max=max(1, _env_int(env, "EDGE_BATCH_MAX", 4)),
        rect=rect not in ("0", "false", "no", "off"),
        require_manifest=env.get("EDGE_REQUIRE_MANIFEST", "1").strip().lower() not in ("0", "false", "no"),
        require_publish_lock=env.get("EDGE_REQUIRE_PUBLISH_LOCK", "0").strip().lower() in ("1", "true", "yes"),
        publish_lock_timeout_s=max(0.05, _env_float(env, "EDGE_PUBLISH_LOCK_TIMEOUT_S", 5.0)),
    )


def default_device():
    import torch
    return "0" if torch.cuda.is_available() else "cpu"


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def manifest_path(engine) -> Path:
    """Sidecar manifest written by ``export_trt.py`` next to a published engine."""
    return Path(str(engine) + ".json")


# --- output format (P0-07) ------------------------------------------------------------------


def expected_anchors(hw, strides=STRIDES) -> int:
    h, w = hw
    return sum(math.ceil(h / s) * math.ceil(w / s) for s in strides)


def classify_output(shape, nc: int, *, declared_final=None, input_hw=None) -> str:
    """``RAW`` for ``[B, 4+nc, N]``, ``FINAL`` for ``[B, K, 6]``.

    ``declared_final`` is what the metadata says (NMS-free head or embedded NMS;
    None when unknown). With two classes both layouts contain a 6 (``[B, 6, N]``
    raw vs ``[B, K, 6]`` final): the anchor count of ``input_hw`` disambiguates,
    and the metadata must agree. Anything ambiguous or contradictory raises."""
    shape = tuple(int(v) for v in shape)
    if len(shape) != 3:
        raise IncompatibleModel(f"detection output must be 3-D, got {list(shape)}")
    _, a, b = shape
    raw_ok = a == 4 + nc and (input_hw is None or b == expected_anchors(input_hw))
    final_ok = b == 6 and a >= 1 and (input_hw is None or a != 4 + nc or b != expected_anchors(input_hw))
    if raw_ok and final_ok:
        if declared_final is None:
            raise IncompatibleModel(f"output {list(shape)} with {nc} classes is ambiguous (raw [B,4+nc,N] "
                                    f"or final [B,K,6]) and the metadata does not declare it")
        return FINAL if declared_final else RAW
    if not raw_ok and not final_ok:
        raise IncompatibleModel(f"output {list(shape)} is neither raw [B,{4 + nc},N] nor final [B,K,6] "
                                f"for {nc} classes" + (f" at input {list(input_hw)}" if input_hw else ""))
    layout = RAW if raw_ok else FINAL
    if declared_final is not None and declared_final != (layout == FINAL):
        raise IncompatibleModel(f"output {list(shape)} is {layout} but the metadata declares "
                                f"{'a final (NMS-free/embedded NMS)' if declared_final else 'a raw one-to-many'} output")
    return layout


def declared_final(metadata: dict) -> bool | None:
    """What an Ultralytics header says about the output: final when the NMS-free head
    (``end2end``) or embedded NMS (``args.nms is True``) was exported."""
    if not metadata:
        return None
    args = metadata.get("args") or {}
    if "end2end" not in metadata and "nms" not in args:
        return None
    return bool(metadata.get("end2end")) or args.get("nms") is True


def _torchnms(boxes, scores, iou):
    """Pure PyTorch NMS fallback (never re-enters torchvision.ops.nms, P1-A05)."""
    from ultralytics.utils.nms import TorchNMS
    return TorchNMS.nms(boxes, scores, iou)


def _nms_boxes(boxes, scores, iou):
    try:
        import torchvision
        if boxes.device.type != "xpu":
            return torchvision.ops.nms(boxes, scores, iou)
    except (ImportError, NotImplementedError, RuntimeError):
        pass
    return _torchnms(boxes, scores, iou)


def resolve_nms_backend(device, iou: float = 0.5) -> tuple[str, object]:
    """Probe torchvision.ops.nms on ``device`` with real boxes; degrade explicitly to
    TorchNMS.nms if unavailable or incompatible (P1-A05)."""
    import torch
    b = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], dtype=torch.float32, device=device)
    s = torch.tensor([0.9, 0.8], dtype=torch.float32, device=device)
    try:
        import torchvision
        if b.device.type != "xpu":
            kept = torchvision.ops.nms(b, s, iou)
            if len(kept) >= 1:
                return "torchvision", torchvision.ops.nms
    except (ImportError, NotImplementedError, RuntimeError) as e:
        log.warning("inference: torchvision.ops.nms unavailable on %s (%s: %s); falling back to TorchNMS.nms",
                    device, type(e).__name__, e)
    kept = _torchnms(b, s, iou)
    if len(kept) < 1:
        raise IncompatibleModel("TorchNMS.nms probe returned empty indices on valid boxes")
    return "torchnms", _torchnms


def decode(out, layout: str, *, conf: float, iou: float, classes, max_det: int, nc: int, nms=None) -> list:
    """Per image, ``(n, 6)`` float32 numpy rows ``x1, y1, x2, y2, conf, cls`` in
    *input* pixels. The raw branch applies the class-aware NMS once per image (best
    class, ``score > conf`` as Ultralytics); the final branch only filters."""
    import torch
    nms = nms or _nms_boxes
    out = torch.as_tensor(out)
    want = None if classes is None else torch.as_tensor(list(classes), device=out.device)
    results = []
    for pred in out:
        if layout == FINAL:
            pred = pred.float()
            keep = pred[:, 4] > conf
            if want is not None:
                keep &= torch.isin(pred[:, 5].long(), want)
            rows = pred[keep][:max_det]
        else:
            x = pred.transpose(0, 1).float()                       # (N, 4+nc+extra)
            scores, cls = x[:, 4:4 + nc].max(1)
            keep = scores > conf
            if want is not None:
                keep &= torch.isin(cls, want)
            x, scores, cls = x[keep], scores[keep], cls[keep]
            if len(scores) > MAX_NMS:
                top = scores.argsort(descending=True)[:MAX_NMS]
                x, scores, cls = x[top], scores[top], cls[top]
            xy, wh = x[:, :2], x[:, 2:4] / 2
            boxes = torch.cat((xy - wh, xy + wh), 1)
            if len(scores):
                kept = nms(boxes + cls[:, None].float() * MAX_WH, scores, iou)[:max_det]
            else:
                kept = torch.zeros(0, dtype=torch.long, device=boxes.device)
            rows = torch.cat((boxes[kept], scores[kept, None], cls[kept, None].float()), 1)
        results.append(rows.detach().cpu().numpy().astype(np.float32).reshape(-1, 6))
    return results


# --- letterbox ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Letterbox:
    """Ultralytics' LetterBox arithmetic for one image (centred, no scale-fill)."""
    orig_hw: tuple
    input_hw: tuple
    new_unpad: tuple     # (w, h) after the resize
    top: int
    bottom: int
    left: int
    right: int

    @classmethod
    def plan(cls, orig_hw, new_hw, auto=False, stride=32):
        h0, w0 = orig_hw
        r = min(new_hw[0] / h0, new_hw[1] / w0)
        new_unpad = (max(round(w0 * r), 1), max(round(h0 * r), 1))
        dw, dh = new_hw[1] - new_unpad[0], new_hw[0] - new_unpad[1]
        if auto:
            dw, dh = dw % stride, dh % stride
        dw, dh = dw / 2, dh / 2
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)
        return cls((h0, w0), (new_unpad[1] + top + bottom, new_unpad[0] + left + right), new_unpad,
                   top, bottom, left, right)

    def apply(self, image):
        import cv2
        if image.shape[1::-1] != self.new_unpad:
            image = cv2.resize(image, self.new_unpad, interpolation=cv2.INTER_LINEAR)
        return cv2.copyMakeBorder(image, self.top, self.bottom, self.left, self.right, cv2.BORDER_CONSTANT,
                                  value=(PAD_VALUE,) * 3)

    def to_original(self, rows):
        """Boxes of ``rows`` (input pixels) back to original pixels, clipped (as ``scale_boxes``)."""
        if not len(rows):
            return rows
        h0, w0 = self.orig_hw
        gain_x, gain_y = self.new_unpad[0] / w0, self.new_unpad[1] / h0
        out = rows.copy()
        out[:, [0, 2]] = ((out[:, [0, 2]] - self.left) / gain_x).clip(0, w0)
        out[:, [1, 3]] = ((out[:, [1, 3]] - self.top) / gain_y).clip(0, h0)
        return out


# --- batch profile (P1-10) ------------------------------------------------------------------


@dataclass(frozen=True)
class Profile:
    """Batch and spatial limits of a backend. ``static_hw`` set: one exact input size."""
    batch_min: int
    batch_opt: int
    batch_max: int
    static_batch: bool
    static_hw: tuple | None = None
    hw_min: tuple | None = None
    hw_max: tuple | None = None

    def __post_init__(self):
        if self.batch_min < 1 or self.batch_opt < self.batch_min or self.batch_max < self.batch_opt:
            raise ValueError(
                f"invalid batch profile min={self.batch_min} opt={self.batch_opt} max={self.batch_max}"
            )
        if self.static_batch and not (self.batch_min == self.batch_opt == self.batch_max):
            raise ValueError(
                f"static batch profile requires min==opt==max, got {(self.batch_min, self.batch_opt, self.batch_max)}"
            )
        for label, hw in (("static_hw", self.static_hw), ("hw_min", self.hw_min), ("hw_max", self.hw_max)):
            if hw is not None and (len(hw) != 2 or int(hw[0]) < 1 or int(hw[1]) < 1):
                raise ValueError(f"invalid {label}={hw}")
        if self.hw_min is not None and self.hw_max is not None:
            if self.hw_min[0] > self.hw_max[0] or self.hw_min[1] > self.hw_max[1]:
                raise ValueError(f"invalid spatial range hw_min={self.hw_min} > hw_max={self.hw_max}")

    @classmethod
    def static(cls, batch, hw):
        return cls(batch, batch, batch, True, tuple(hw))

    @classmethod
    def dynamic(cls, batch_min=1, batch_opt=1, batch_max=4, hw_min=None, hw_max=None):
        lo = None if hw_min is None else tuple(hw_min)
        hi = None if hw_max is None else tuple(hw_max)
        fixed_hw = lo if (lo is not None and lo == hi) else None
        return cls(batch_min, batch_opt, batch_max, False, fixed_hw, lo, hi)

    def chunks(self, n: int):
        """``(start, count, pad)`` per execution for ``n`` inputs. Fixed batch: every
        execution runs ``batch_max`` rows, the tail padded. Dynamic: up to
        ``batch_max``, padded only up to ``batch_min``."""
        out = []
        for start in range(0, n, self.batch_max):
            count = min(self.batch_max, n - start)
            floor = self.batch_max if self.static_batch else self.batch_min
            out.append((start, count, max(0, floor - count)))
        return out

    def admits(self, hw) -> bool:
        if self.static_hw is not None:
            return tuple(hw) == self.static_hw
        lo_ok = self.hw_min is None or all(a >= b for a, b in zip(hw, self.hw_min))
        hi_ok = self.hw_max is None or all(a <= b for a, b in zip(hw, self.hw_max))
        return lo_ok and hi_ok

    def to_dict(self):
        return dict(batch=[self.batch_min, self.batch_opt, self.batch_max], static_batch=self.static_batch,
                    static_hw=None if self.static_hw is None else list(self.static_hw),
                    hw_min=None if self.hw_min is None else list(self.hw_min),
                    hw_max=None if self.hw_max is None else list(self.hw_max))


# --- backends ---------------------------------------------------------------------------------


class UltralyticsBackend:
    """``.pt`` or ``.engine`` through Ultralytics' AutoBackend. Called with exactly one
    executable batch (the Detector splits and pads), so AutoBackend never re-splits."""

    def __init__(self, path, device, half=False, batch_max=4):
        import torch
        from ultralytics.nn.autobackend import AutoBackend
        self.path = Path(path)
        self.format = {".pt": "pt", ".engine": "engine"}.get(self.path.suffix)
        if self.format is None:
            raise IncompatibleModel(f"unsupported model format {self.path.suffix!r} (use .pt or .engine)")
        if self.format == "engine" and (str(device) == "cpu" or not torch.cuda.is_available()):
            raise IncompatibleModel("a TensorRT engine needs CUDA (EDGE_DEVICE is cpu or no GPU visible)")
        kwargs = dict(device=device, fp16=bool(half) and self.format == "pt", fuse=True, verbose=False)
        if self.format == "pt":
            kwargs["end2end"] = False  # one-to-many head + external NMS: the reference policy (nms=None)
        self.model = AutoBackend(str(self.path), **kwargs)
        self.model.eval()
        self.device = self.model.device
        self.fp16 = bool(self.model.fp16)
        self.names = dict(self.model.names)
        self.stride = int(max(int(self.model.stride), 32))
        self.metadata = dict(getattr(self.model, "metadata", None) or {})
        self.task = getattr(self.model, "task", None) or self.metadata.get("task")
        self.trt = None
        if self.format == "engine":
            engine = self.model.backend.model
            self.trt = engine_io(engine)
            inp = self.trt["inputs"][0]
            if inp["dynamic"]:
                lo, opt, hi = inp["profile"]
                self.profile = Profile.dynamic(lo[0], opt[0], hi[0], lo[2:], hi[2:])
            else:
                self.profile = Profile.static(inp["shape"][0], inp["shape"][2:])
            self.declared_final = declared_final(self.metadata)
        else:
            self.profile = Profile.dynamic(1, 1, batch_max)
            self.declared_final = False

    def __call__(self, x):
        import torch
        with torch.inference_mode():
            y = self.model(x)
        if isinstance(y, (list, tuple)):
            y = y[0]
        return y

    def prepare(self, batch):
        """uint8 NHWC BGR → NCHW RGB in [0, 1] on the device (as the Ultralytics predictor)."""
        import torch
        t = torch.from_numpy(batch).to(self.device, non_blocking=False)
        t = t.permute(0, 3, 1, 2).flip(1).contiguous()
        return (t.half() if self.fp16 else t.float()).div_(255)

    def synchronize(self):
        import torch
        if getattr(self.device, "type", str(self.device)) == "cuda":
            torch.cuda.synchronize(self.device)

    def describe(self) -> dict:
        d = dict(format=self.format, fp16_input=self.fp16, names=len(self.names), stride=self.stride,
                 task=self.task, profile=self.profile.to_dict(), device=str(self.device))
        if self.trt is not None:
            d.update(tensorrt=self.trt, header_args=self.metadata.get("args"), header_end2end=self.metadata.get("end2end"),
                     header_version=self.metadata.get("version"), cuda_graph=getattr(self.model.backend, "graph", None) is not None)
        return d


def engine_io(engine) -> dict:
    """Inputs and outputs of a deserialised TensorRT 10 engine (names, dtype, shapes, profile 0)."""
    import tensorrt as trt
    inputs, outputs = [], []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = [int(v) for v in engine.get_tensor_shape(name)]
        entry = dict(name=name, dtype=str(engine.get_tensor_dtype(name)).split(".")[-1], shape=shape,
                     format=engine.get_tensor_format_desc(name), dynamic=-1 in shape)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            if entry["dynamic"]:
                entry["profile"] = [[int(v) for v in s] for s in engine.get_tensor_profile_shape(name, 0)]
            inputs.append(entry)
        else:
            outputs.append(entry)
    return dict(inputs=inputs, outputs=outputs, profiles=int(engine.num_optimization_profiles),
                layers=int(engine.num_layers))


def load_backend(path, device, half=False, batch_max=4):
    return UltralyticsBackend(path, device, half=half, batch_max=batch_max)


@contextlib.contextmanager
def _publish_read_lock(engine_path: Path, *, require_lock: bool = False, timeout_s: float = 5.0):
    """Acquire a bounded shared flock on ``<published_root>/.publish.lock`` so engine
    verification/load cannot race with an atomic publication (P2-06 / P2-A06).
    Never silently skips locking when the lock file exists, parent lstat fails, or lock is required."""
    lock_file = engine_path.resolve().parent.parent / ".publish.lock"
    try:
        st_l = os.lstat(lock_file)
    except FileNotFoundError:
        if require_lock:
            raise IncompatibleModel(f"required publish lock {lock_file} is missing") from None
        yield
        return
    except OSError as e:
        raise IncompatibleModel(f"cannot inspect publish lock {lock_file}: {e}") from None
    if stat.S_ISFIFO(st_l.st_mode) or stat.S_ISSOCK(st_l.st_mode) or stat.S_ISDIR(st_l.st_mode):
        raise IncompatibleModel(f"publish lock {lock_file} is not a regular file")
    try:
        import fcntl
        fd = os.open(lock_file, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK)
    except OSError as e:
        raise IncompatibleModel(f"cannot open publish lock {lock_file}: {e}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise IncompatibleModel(f"publish lock {lock_file} is not a regular file")
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise IncompatibleModel(f"publish lock {lock_file} busy after {timeout_s:.1f}s") from None
                time.sleep(0.01)
            except OSError as e:
                raise IncompatibleModel(f"cannot acquire publish lock {lock_file}: {e}") from None
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            os.close(fd)


def verify_manifest(path, require=True) -> dict | None:
    """The sidecar manifest of a published engine, checked against the file (corruption,
    substitution, failed validation). None when absent and not required."""
    side = manifest_path(path)
    if not side.exists():
        if require:
            raise IncompatibleModel(f"{path} has no published manifest {side.name} "
                                    f"(publish it with edge/tools/export_trt.py or set EDGE_REQUIRE_MANIFEST=0)")
        log.warning("inference: %s has no manifest; integrity not verified", path)
        return None
    try:
        manifest = json.loads(side.read_text())
    except (OSError, ValueError) as e:
        raise IncompatibleModel(f"unreadable manifest {side}: {e}") from None
    expected = manifest.get("engine", {}).get("sha256")
    actual = sha256_file(path)
    if expected != actual:
        raise IncompatibleModel(f"{path} SHA-256 {actual[:12]} does not match its manifest ({str(expected)[:12]}): "
                                f"corrupt or replaced")
    if not manifest.get("validation", {}).get("passed"):
        raise IncompatibleModel(f"manifest of {path} does not record a passed validation")
    return manifest


# --- detector ---------------------------------------------------------------------------------


class Detector:
    """One detector per process. Thread-safe: calls from several workers queue up on
    one lock (one consumer, one batch interface)."""

    def __init__(self, model_path=None, *, device=None, imgsz=None, conf=None, iou=None, max_det=None,
                 classes=(PERSON,), half=None, fallback="env", warmup=None, batch_max=None, rect=None,
                 require_manifest=None, loader=None, verbose=False, environ=None):
        env = settings_from_env(environ)
        self.settings = dict(
            model_path=str(model_path or env["model_path"]),
            device=device if device is not None else env["device"],
            imgsz=imgsz if imgsz is not None else env["imgsz"],
            conf=float(conf if conf is not None else env["conf"]),
            iou=float(iou if iou is not None else env["iou"]),
            max_det=int(max_det if max_det is not None else env["max_det"]),
            half=bool(half if half is not None else env["half"]),
            fallback=env["fallback"] if fallback == "env" else (None if fallback is None else str(fallback)),
            warmup=int(warmup if warmup is not None else env["warmup"]),
            batch_max=int(batch_max if batch_max is not None else env["batch_max"]),
            rect=bool(rect if rect is not None else env["rect"]),
            require_manifest=bool(require_manifest if require_manifest is not None else env["require_manifest"]),
            require_publish_lock=bool(env["require_publish_lock"]),
            publish_lock_timeout_s=float(env["publish_lock_timeout_s"]),
        )
        self.classes = None if classes is None else [int(c) for c in classes]
        self.verbose = verbose
        self._loader = loader or load_backend
        self._lock = threading.Lock()
        self.stats = dict(calls=0, images=0, gpu_executions=0, warmup_executions=0, padded_slots=0,
                          nms_calls=0, detections=0, groups=0)
        self._times = {k: deque(maxlen=SAMPLES) for k in ("pre_ms", "infer_ms", "post_ms", "call_ms")}
        self.fallback = None
        self.backend = None
        self.nms_backend = None
        self._nms_fn = _nms_boxes
        self._load()

    # --- loading ---------------------------------------------------------------------------

    def _load(self):
        s = self.settings
        device = s["device"] if s["device"] is not None else default_device()
        try:
            self._open(s["model_path"], device, s["imgsz"], s["half"], primary=True)
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
            if not s["fallback"] or Path(s["fallback"]).resolve() == Path(s["model_path"]).resolve():
                log.error("inference: model %s rejected (%s); no fallback configured", s["model_path"], reason)
                raise
            log.error("inference: model %s rejected (%s); FALLBACK to %s (FP32 at %d)",
                      s["model_path"], reason, s["fallback"], REFERENCE_IMGSZ)
            self.fallback = dict(active=True, rejected=s["model_path"], reason=reason, model=s["fallback"],
                                 imgsz=REFERENCE_IMGSZ, half=False, at_utc=time.time())
            self.backend = None  # release the rejected artefact before loading the fallback
            self._open(s["fallback"], device, REFERENCE_IMGSZ, False, primary=False)

    def _open(self, path, device, imgsz, half, primary):
        path = Path(path)
        if not path.exists():
            raise IncompatibleModel(f"{path} does not exist")
        manifest = None
        lock_ctx = (
            _publish_read_lock(
                path,
                require_lock=self.settings["require_publish_lock"],
                timeout_s=self.settings["publish_lock_timeout_s"],
            )
            if path.suffix == ".engine" else contextlib.nullcontext()
        )
        with lock_ctx:
            if path.suffix == ".engine":
                manifest = verify_manifest(path, require=self.settings["require_manifest"])
            backend = self._loader(path, device, half, self.settings["batch_max"])
        names = {int(k): v for k, v in dict(backend.names).items()}
        if getattr(backend, "task", "detect") not in (None, "detect"):
            raise IncompatibleModel(f"task {backend.task!r} is not detection")
        if self.classes is not None:
            missing = [c for c in self.classes if c not in names]
            if missing:
                raise IncompatibleModel(f"classes {missing} not in the model ({len(names)} classes)")
            if PERSON in self.classes and str(names.get(PERSON, "")).lower() != "person":
                raise IncompatibleModel(f"class {PERSON} is {names.get(PERSON)!r}, not 'person'")
        profile = backend.profile
        if profile.static_hw is not None:
            hw = tuple(profile.static_hw)
            if imgsz is not None and (int(imgsz), int(imgsz)) != hw:
                raise IncompatibleModel(f"engine input is {list(hw)} but EDGE_IMGSZ={imgsz}")
            imgsz = hw[0] if hw[0] == hw[1] else hw
        elif imgsz is None:
            imgsz = REFERENCE_IMGSZ
        self.imgsz = (int(imgsz), int(imgsz)) if np.isscalar(imgsz) else tuple(int(v) for v in imgsz)
        if not profile.admits(self.imgsz):
            raise IncompatibleModel(f"input {list(self.imgsz)} outside the profile {profile.to_dict()}")
        if manifest is not None:
            self._check_manifest(manifest, backend, names)
        self.backend = backend
        self.names = names
        self.nc = len(names)
        self.profile = profile
        self.stride = int(getattr(backend, "stride", 32))
        self.manifest = manifest
        self.path = path
        self.layout = None
        # Probe = the first warm-up run (always one, even with EDGE_WARMUP_ITERS=0):
        # output shape and declared policy must agree before the model is accepted.
        for i in range(max(1, self.settings["warmup"])):
            hw = self.imgsz
            batch = profile.batch_max if profile.static_batch else max(1, profile.batch_min)
            out = self._forward(np.zeros((batch, hw[0], hw[1], 3), dtype=np.uint8), warmup=True)
            if i == 0:
                if int(out.shape[0]) != batch:
                    raise IncompatibleModel(f"output batch {int(out.shape[0])} for an input batch of {batch}")
                self.layout = classify_output(tuple(out.shape), self.nc,
                                              declared_final=getattr(backend, "declared_final", None),
                                              input_hw=hw)
                if self.manifest is not None and self.manifest.get("output", {}).get("layout") not in (None, self.layout):
                    raise IncompatibleModel(f"manifest declares a {self.manifest['output']['layout']} output, "
                                            f"the engine produces {self.layout}")
                if self.layout == RAW:
                    nms_dev = out.device if hasattr(out, "device") else "cpu"
                    self.nms_backend, self._nms_fn = resolve_nms_backend(nms_dev, float(self.settings["iou"]))
                else:
                    self.nms_backend, self._nms_fn = "none", None
        backend.synchronize()
        log.info("inference: %s loaded (%s, %s output, input %s, profile %s, conf %.2f, classes %s)%s",
                 path, getattr(backend, "format", "?"), self.layout, list(self.imgsz), profile.to_dict(),
                 self.settings["conf"], self.classes, "" if primary else " [FALLBACK]")

    def _check_manifest(self, manifest, backend, names):
        policy = manifest.get("policy", {})
        if policy.get("quantize") == 8 and policy.get("nms") is True:
            raise IncompatibleModel("manifest records quantize=8 with nms=True, which TensorRT 10.3 cannot build")
        m_names = manifest.get("model", {}).get("nc")
        if m_names is not None and int(m_names) != len(names):
            raise IncompatibleModel(f"manifest records {m_names} classes, the engine has {len(names)}")
        m_hw = manifest.get("input", {}).get("shape")
        if m_hw and backend.profile.static_hw is not None and tuple(m_hw[2:]) != tuple(backend.profile.static_hw):
            raise IncompatibleModel(f"manifest input {m_hw} differs from the engine {backend.profile.to_dict()}")

    # --- execution ---------------------------------------------------------------------------

    def _forward(self, batch_u8, warmup=False):
        backend = self.backend
        x = backend.prepare(batch_u8)
        out = backend(x)
        self.stats["warmup_executions" if warmup else "gpu_executions"] += 1
        return out

    def _target(self, group_shapes):
        """Input size and rect flag for frames whose original shapes are ``group_shapes``."""
        if self.profile.static_hw is not None:
            return self.profile.static_hw, False
        auto = self.settings["rect"] and len(set(group_shapes)) == 1
        return self.imgsz, auto

    def predict_batch(self, images) -> list:
        """Person :class:`~tracking.Detections` per image, in the order given, boxes in
        original pixels. Padding rows never reach the decoder."""
        images = list(images)
        if not images:
            return []
        with self._lock:
            t_call = time.perf_counter()
            self.stats["calls"] += 1
            self.stats["images"] += len(images)
            results = [None] * len(images)
            shapes = [tuple(int(v) for v in im.shape[:2]) for im in images]
            for im in images:
                if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8:
                    raise ValueError(f"expected HxWx3 uint8 BGR images, got {im.shape} {im.dtype}")
            # group by letterbox target: one tensor never mixes geometries
            if self.profile.static_hw is not None:
                groups = {None: list(range(len(images)))}
            else:
                groups = {}
                for i, shp in enumerate(shapes):
                    groups.setdefault(shp if self.settings["rect"] else None, []).append(i)
            for key, idx in groups.items():
                self.stats["groups"] += 1
                hw, auto = self._target([shapes[i] for i in idx])
                for start, count, pad in self.profile.chunks(len(idx)):
                    part = idx[start:start + count]
                    t0 = time.perf_counter()
                    plans = [Letterbox.plan(shapes[i], hw, auto=auto, stride=self.stride) for i in part]
                    in_hw = plans[0].input_hw
                    if any(p.input_hw != in_hw for p in plans) or not self.profile.admits(in_hw):
                        raise ValueError(f"input {list(in_hw)} not admitted by the profile {self.profile.to_dict()}")
                    batch = np.zeros((count + pad, in_hw[0], in_hw[1], 3), dtype=np.uint8)
                    for row, (i, plan) in enumerate(zip(part, plans)):
                        batch[row] = plan.apply(images[i])
                    x = self.backend.prepare(batch)
                    self.backend.synchronize()
                    t1 = time.perf_counter()
                    out = self.backend(x)
                    self.stats["gpu_executions"] += 1
                    self.stats["padded_slots"] += pad
                    if int(out.shape[0]) != count + pad:
                        raise RuntimeError(f"backend returned {int(out.shape[0])} rows for {count + pad} inputs")
                    out = out[:count]  # padding rows are dropped before decoding: no box, no track
                    self.backend.synchronize()
                    t2 = time.perf_counter()
                    rows = decode(out, self.layout, conf=self.settings["conf"], iou=self.settings["iou"],
                                  classes=self.classes, max_det=self.settings["max_det"], nc=self.nc,
                                  nms=self._counting_nms if self.layout == RAW else None)
                    for i, plan, r in zip(part, plans, rows):
                        r = plan.to_original(r)
                        results[i] = Detections(r[:, :4], r[:, 4], r[:, 5])
                        self.stats["detections"] += len(r)
                    t3 = time.perf_counter()
                    self._times["pre_ms"].append((t1 - t0) * 1000)
                    self._times["infer_ms"].append((t2 - t1) * 1000)
                    self._times["post_ms"].append((t3 - t2) * 1000)
            self._times["call_ms"].append((time.perf_counter() - t_call) * 1000)
            return results

    def _counting_nms(self, boxes, scores, iou):
        self.stats["nms_calls"] += 1
        fn = self._nms_fn or _nms_boxes
        try:
            return fn(boxes, scores, iou)
        except (ImportError, NotImplementedError, RuntimeError) as e:
            if fn is _torchnms:
                raise
            log.warning("inference: NMS backend %r failed at runtime (%s: %s); switching to TorchNMS.nms",
                        self.nms_backend, type(e).__name__, e)
            self.nms_backend, self._nms_fn = "torchnms", _torchnms
            return _torchnms(boxes, scores, iou)

    # --- compatible single-image interface -----------------------------------------------------

    def recognize(self, image) -> Detections:
        return self.predict_batch([image])[0]

    run = recognize

    def run_async(self, frames: list, classes=(PERSON,)):
        """Legacy interface: one Frame with person Objs per input frame, in order."""
        dets = self.predict_batch([f.image for f in frames])
        out = []
        for frame, d in zip(frames, dets):
            objs = [d.obj(i) for i in range(len(d)) if int(d.cls[i]) in classes]
            out.append(Frame(frame.id, frame.image, objs, frame.ts))
        return out

    # --- reporting -------------------------------------------------------------------------------

    def info(self) -> dict:
        d = dict(model=str(self.path), layout=self.layout, nms_backend=self.nms_backend, imgsz=list(self.imgsz),
                 nc=self.nc, classes=self.classes, conf=self.settings["conf"], iou=self.settings["iou"],
                 max_det=self.settings["max_det"], rect=self.settings["rect"] and self.profile.static_hw is None,
                 profile=self.profile.to_dict(), fallback=self.fallback,
                 manifest=None if self.manifest is None else self.manifest.get("name"))
        describe = getattr(self.backend, "describe", None)
        if describe is not None:
            d["backend"] = describe()
        return d

    def metrics(self) -> dict:
        def pct(v):
            if not v:
                return dict(n=0, p50=None, p95=None, max=None)
            a = np.asarray(v)
            return dict(n=len(a), p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)), max=float(a.max()))
        with self._lock:
            return dict(self.stats, fallback=bool(self.fallback), layout=self.layout,
                        nms_backend=self.nms_backend,
                        **{k: pct(list(v)) for k, v in self._times.items()})


Recognize = Detector  # the name main.py, worker.py and the tools have always used
