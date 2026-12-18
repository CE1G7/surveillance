# YOLO26m Aerial & CCTV Person Detection — Fine-Tuning Report

This document explains **why** the default COCO `yolo26m.pt` model was fine-tuned, **how** the dataset and training run were designed, **how much performance improved** on both drone and fixed-camera footage, and **how** the new model integrates cleanly on top of `main`.

---

## 1. Executive Summary

The stock `yolo26m.pt` detector in `main` is pretrained on general-purpose eye-level photos (COCO) and runs at `640 px`. On drone footage—where people appear from steep overhead angles and are often smaller than `32 px` tall—it misses most targets.

We fine-tuned the standard `yolo26m` architecture into a dedicated single-class **`person`** detector at **`1280 px`** using a curated mix of public aerial (VisDrone2019-DET) and ground-level (COCO 2017) images. The resulting checkpoint is a drop-in replacement for `edge/src/inference.py` with no architectural changes to the runtime pipeline.

- **Deployed checkpoint:** `edge/src/models/yolo26m_aerial.pt` (`44.11 MB`, SHA-256 `01317160b402ef05bec05be5e519c5bee7e9763af7e93406b73608b0d6c67e28`)
- **Base model:** Stock `yolo26m` (`models/yolo26m.pt`, 80 COCO classes, SHA-256 `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7`)
- **Output classes:** Single class `{0: "person"}` (directly compatible with `PERSON = 0` in `edge/src/inference.py` and `edge/src/worker.py`)
- **Native resolution:** `1280 px` (embedded in the checkpoint metadata and applied automatically by `YOLO.predict()`)

### Headline Improvements vs. `main` Baseline (`yolo26m.pt`, FP32 @ `640 px`)

- **Aerial detection quality (VisDrone2019-DET val):**
  - **AP50** (overall detection accuracy at 50% box overlap): `36.13%` → **`75.45%`** (**`+39.32` percentage points**)
  - **AP50–95** (stricter box-localization accuracy across 50%–95% overlap): `14.83%` → **`33.38%`** (**`+18.55 pp`**)
  - **Tiny people (`<16 px` tall) Recall @ 0.25:** `1.88%` → **`38.06%`** (**`20.2×`** more tiny people detected)
  - **Small people (`16–31 px` tall) Recall @ 0.25:** `12.62%` → **`68.66%`** (**`5.4×`** more small people detected)
- **Fixed-camera / ground-level quality (COCO 2017 val):**
  - **`+4.36 pp` AP50** (`77.04%` → **`81.40%`**) and **`+15.83 pp` Recall at ≥90% Precision** (`46.95%` → **`62.78%`**) — fine-tuning on drone data **did not degrade** standard camera accuracy; it improved it.
- **False-positive check (`car-detection.mp4`, 212 verified person-free frames):** **`0` false positives**.

---

## 2. Motivation: Why Stock `yolo26m.pt` Was Not Enough

In `main`, `edge/src/inference.py` runs the pretrained COCO `yolo26m.pt` model at `640 px` in 32-bit floating point (FP32). While this works well for large, eye-level people, drone cameras film from high altitudes where human silhouettes shrink to a handful of pixels and look very different from eye-level portraits.

Before investing time in retraining, we ran a controlled baseline on **VisDrone2019-DET val** (`546` comparable aerial images containing `13,907` valid ground-truth people, while respecting VisDrone's *ignored regions*—crowded or ambiguous areas marked by the dataset authors so detectors are not unfairly penalized there). We also tested whether simply increasing the input image resolution (`640 → 960 → 1280 px`) without retraining would solve the problem:

| Stock `yolo26m.pt` (COCO, no retraining) | AP50 (%) | AP50–95 (%) | P / R @ 0.25 (%) | P / R @ 0.50 (%) | `<16 px` R@0.25 (%) | `16–31 px` R@0.25 (%) | `<32 px` R@0.25 (%) |
|---|---:|---:|---|---|---:|---:|---:|
| FP32 @ 640 (`main` baseline) | 36.13 | 14.83 | 83.55 / 20.53 | 92.96 / 9.87 | 1.88 | 12.62 | 9.54 |
| FP16 @ 640 (precision sanity check) | 36.12 | 14.68 | 83.49 / 20.54 | 93.19 / 9.84 | 1.84 | 12.63 | 9.54 |
| FP16 @ 960 (higher resolution only) | 49.40 | 21.87 | 86.07 / 30.61 | 94.66 / 16.96 | 4.29 | 22.24 | 17.09 |
| FP16 @ 1280 (higher resolution only) | 56.25 | 25.59 | 86.49 / 38.99 | 94.32 / 23.87 | 6.74 | 31.80 | 24.61 |

**Key takeaway:** Increasing resolution from `640` to `1280 px` helped substantially (`+20.12 pp` AP50), and switching FP32 → FP16 caused virtually zero accuracy loss (`36.13%` vs. `36.12%`). However, even at `1280 px`, the stock COCO model still missed **three out of four aerial people under `32 px`** (`24.61%` recall) and almost all people under `16 px` (`6.74%`). Bridging that domain gap required fine-tuning on aerial imagery while mixing in ground-level examples to protect fixed-camera performance.

---

## 3. Dataset Design & Anti-Leakage Verification

The training dataset is generated reproducibly by `edge/tools/build_aerial_dataset.py` (with source rules in `edge/tools/aerial_sources.py` and visual checks in `edge/tools/aerial_sanity.py`) using **100% public datasets**—no private, production, or operator-starred footage—and a fixed random seed (`42`).

### 3.1 Public Sources & Why Both Were Combined

If a model is fine-tuned *only* on drone imagery, it tends to forget how close-up, ground-level people look ("catastrophic forgetting") and can start misfiring on vehicles or street clutter. To avoid this, we combined two complementary public datasets:

| Source | Domain | How Labels Were Prepared |
|---|---|---|
| **VisDrone2019-DET** (original raw annotations) | Aerial / drone | Parsed directly from VisDrone's raw annotation files (never preconverted labels, preventing class-index shift bugs). Both `pedestrian` (`1`) and `people` (`2`) are merged into class `0: person`. Entries with `score == 0` are excluded from positives, while `ignored` (`0`) and `others` (`11`) regions are preserved in `records.jsonl` for accurate evaluation. |
| **COCO 2017** (`train2017` + `val2017` official JSON) | Ground / fixed CCTV + hard negatives | Maps official category `1` (`person`) to class `0: person` while respecting COCO's `iscrowd` ignore flags. Images were sampled deterministically (`seed=42`) across four balanced scene types—`person+vehicle`, `person-only`, `vehicle-only`, and `empty/background` (`1250 / 1250 / 600 / 400` in train; `100 / 100 / 60 / 40` in val)—giving the detector both ground-level people and realistic vehicle/street hard negatives. |

### 3.2 Final Split Composition

| Split | VisDrone Images | COCO Images | Total Images | Person Boxes | Person-Negative Images | Role |
|---|---:|---:|---:|---:|---:|---|
| **Train** | 5,397 | 3,350 | **8,747** | 89,493 | 1,701 | Fine-tuning updates |
| **Calibration** | 306 | 150 | **456** | 10,286 | 60 | Dedicated held-out split for quantization calibration (never used in training or validation) |
| **Validation** | 546 | 300 | **846** | 14,791 | 117 | Frozen evaluation (`546` comparable VisDrone + `300` COCO val) |
| **Total** | **6,249** | **3,800** | **10,049** | **114,570** | **1,878** | — |

### 3.3 Anti-Leakage & Label Quality Audit

To guarantee that validation metrics reflect genuine generalization—rather than memorizing near-identical frames from the same video clip—the dataset builder ran `78,416,112` pairwise checks across all splits:

- **Exact duplicate check:** SHA-256 hashes of both raw image files and decoded BGR pixel arrays.
- **Near-duplicate check:** 63-coefficient DCT perceptual hashes (Hamming distance `<= 6`) to catch nearly identical consecutive frames.
- **Scene/sequence grouping:** VisDrone sequence prefixes plus `37` manually reviewed scene groups were kept intact so frames from the same flight or intersection were never split across train, calibration, and validation.

**Verified audit result:** **`0`** cross-split leakages, **`0`** exact duplicates retained, and **`0`** invalid or degenerate bounding boxes. Label alignment was also visually checked on stratified contact sheets, including exact `1280×1280` centered letterbox projections matching inference preprocessing.

---

## 4. Architecture Selection: Why Standard `YOLO26m` Over `YOLO26m-P2`

For small-object detection, a common idea is to add a high-resolution **P2 (`stride 4`) detection head** (`yolo26m-p2`), which inspects finer spatial feature maps than the standard three-scale head (`strides 8, 16, 32`). Before committing to a full training run, we ran a controlled 2-epoch pilot on the Jetson AGX Orin (`1280 px`, `seed=42`, same dataset) comparing both architectures:

| Criterion | Standard `yolo26m` (Selected) | `yolo26m-p2` (Rejected after pilot) |
|---|---|---|
| Detection strides | `8, 16, 32` | `4, 8, 16, 32` |
| Parameters | `21,774,430` | `21,062,760` |
| Pretrained tensors transferred from COCO `yolo26m.pt` | **`756 / 768`** (`384` trainable) | `408 / 962` (`204` trainable) |
| Epoch 1 → Epoch 2 Val mAP50 (2A val) | **`62.07% → 65.40%`** (`batch=8`) | `28.70% → 35.30%` (`batch=4`) |
| Projected 80-epoch Orin training time | **`29.78 h`** (`batch=8`) | `47.86 h` (`batch=4`, `20.57 GiB` CUDA) |
| Deployment simplicity | Standard `YOLO()` checkpoint, zero custom YAML | Extra memory/latency at `1280 px`, slower convergence |

**Why standard `yolo26m` won:** Adding a P2 head changes the model's neck structure, which breaks weight compatibility for more than half of the network—`yolo26m-p2` could only reuse `408 / 962` tensors from the COCO checkpoint and had to learn the rest from scratch. By contrast, standard `yolo26m` preserved **98.4% (`756 / 768`)** of the pretrained COCO backbone and neck weights (re-initializing only the final 1-class classification layer), started much stronger (`62.07%` vs. `28.70%` mAP50 in epoch 1), trained faster at twice the batch size, and requires no custom architecture definitions at runtime.

---

## 5. Full Fine-Tuning Setup & Training Curve

The final model was trained with `edge/tools/train_aerial.py` via the exact launch script archived in `edge/docs/training/run_yolo26m_1280_b8_35ep.sh`. Full machine-generated training provenance is stored in this repository:
- `edge/docs/training/run_yolo26m_1280_b8_35ep/args.yaml` — complete Ultralytics training configuration
- `edge/docs/training/run_yolo26m_1280_b8_35ep/manifest.json` — base weight and split SHA-256 hashes, software versions, and weight-transfer audit
- `edge/docs/training/run_yolo26m_1280_b8_35ep/results.csv` — full 34-epoch training/validation loss and mAP log

### 5.1 Hardware, Software & Hyperparameters

| Parameter | Value | Why / Notes |
|---|---|---|
| Hardware | Jetson AGX Orin (L4T `R36.5.2`) | MAXN power mode with default dynamic clocks (no `jetson_clocks`) |
| Software stack | PyTorch `2.11.0`, CUDA `12.6`, Ultralytics `8.4.210` | `YOLO_AUTOINSTALL=False` to prevent silent package updates |
| Initialization | `models/yolo26m.pt` (`80` COCO classes) | `756/768` tensors transferred cleanly (`cls_remap=False`) |
| Target classes | `1` (`0: person`) | Matches `PERSON = 0` expected by `edge/src/` |
| Input size (`imgsz`) | `1280` | Saved into checkpoint overrides for automatic runtime use |
| Batch size | `8` (effective batch `64` via `nbs=64` gradient accumulation) | Automatic Mixed Precision (`amp=True`) enabled |
| Optimizer & LR | `MuSGD`, `lr0=0.0004`, cosine schedule (`cos_lr=True`) | Conservative LR to preserve COCO features; `3`-epoch warmup (`3,282` steps) |
| Schedule & early stop | Max `35` epochs, `patience=12`, `close_mosaic=10` | Stopped at **epoch 34** (`12.62 h`); **best checkpoint at epoch 22** |
| Loss functions | `box_loss`, `cls_loss`, `l1_loss` | YOLO26 uses `reg_max=1` (L1 box refinement instead of DFL) |
| Stability & seed | `seed=42`, `deterministic=True` | **0 NaN / 0 Inf** values across all training batches and validations |
| Enabled augmentations | `mosaic=1.0`, `scale=0.5`, `degrees=10.0`, `fliplr=0.5`, `translate=0.1`, `hsv=(0.015, 0.7, 0.4)` | Mosaic stitching turned off for the final 10 epochs (`close_mosaic=10`) so the detector calibrates on normal full-frame images |
| Disabled augmentations | `flipud=0.0`, `copy_paste=0.0`, `erasing=0.0`, `mixup=0.0`, `cutmix=0.0` | Vertical flips break upright CCTV/oblique cues; `copy_paste` needs segmentation masks and `erasing` targets image classification |

### 5.2 Training Progression on Combined Validation (`846` images: VisDrone + COCO)

| Epoch | Elapsed (h) | Train `box / cls / l1` | Val `box / cls / l1` | Precision (%) | Recall (%) | mAP50 (%) | mAP50–95 (%) |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 0.39 | `2.090 / 2.717 / 0.0038` | `1.952 / 1.520 / 0.0067` | 70.24 | 55.57 | 62.07 | 26.13 |
| 2 | 0.76 | `2.018 / 1.705 / 0.0035` | `1.981 / 1.367 / 0.0064` | 72.19 | 57.52 | 65.40 | 27.96 |
| 3 | 1.13 | `1.967 / 1.563 / 0.0033` | `1.894 / 1.289 / 0.0061` | 73.59 | 59.85 | 67.59 | 29.27 |
| **22 (best)** | **8.14** | **`1.792 / 1.187 / 0.0026`** | **`1.609 / 1.072 / 0.0044`** | **77.81** | **67.77** | **75.56** | **38.11** |
| 34 (early stop) | 12.60 | `1.714 / 1.113 / 0.0028` | `1.610 / 1.065 / 0.0045` | 77.25 | 68.31 | 75.47 | 37.91 |

Ultralytics selected **epoch 22** as `best.pt` based on peak validation `mAP50–95`. After epoch 22, training loss kept drifting down slightly while validation metrics plateaued, triggering early stopping at epoch 34 (`patience=12`). Independent re-validation of `best.pt` on the combined 2A validation split confirmed **`75.53%` mAP50** and **`38.12%` mAP50–95** (`77.42%` precision, `68.05%` recall).

---

## 6. Benchmark Results: Before vs. After

**How to read the metrics below:**
- **Precision (P):** Percentage of predicted boxes that are genuinely people (higher = fewer false alarms).
- **Recall (R):** Percentage of real people in the scene that the detector actually finds (higher = fewer missed intruders).
- **AP50 / AP50–95:** Standard object-detection summary scores combining Precision and Recall across all confidence thresholds (at 50% overlap, and averaged across 50%–95% overlap).
- **Height buckets (`<16 px`, `16–31 px`, `<32 px`):** Recall grouped by the person's original pixel height in the frame, showing how well the model handles distant aerial targets.

All aerial evaluations used the exact same benchmark script (`edge/tools/benchmark.py --profile detector`, 101-point AP, confidence sweep from `0.001`, NMS IoU `0.50`, `max_det=300`, VisDrone ignored-region handling).

### 6.1 Aerial Domain — VisDrone2019-DET val (`546` images, `13,907` GT persons)

| Model | Engine / Precision | AP50 (%) | AP50–95 (%) | P / R @ 0.25 (%) | P / R @ 0.50 (%) | `<16 px` R@0.25 (%) | `16–31 px` R@0.25 (%) | `<32 px` R@0.25 (%) | `pedestrian` / `people` R@0.25 (%) |
|---|---|---:|---:|---|---|---:|---:|---:|---|
| Stock `yolo26m.pt` (`main` baseline) | PyTorch FP32 @ 640 | 36.13 | 14.83 | 83.55 / 20.53 | 92.96 / 9.87 | 1.88 | 12.62 | 9.54 | 21.07 / 19.60 |
| Stock `yolo26m.pt` (diag) | PyTorch FP16 @ 960 | 49.40 | 21.87 | 86.07 / 30.61 | 94.66 / 16.96 | 4.29 | 22.24 | 17.09 | 32.05 / 28.12 |
| Stock `yolo26m.pt` (diag) | PyTorch FP16 @ 1280 | 56.25 | 25.59 | 86.49 / 38.99 | 94.32 / 23.87 | 6.74 | 31.80 | 24.61 | 40.63 / 36.15 |
| **`yolo26m_aerial.pt` (deployed)** | **PyTorch FP16 @ 1280** | **75.45** | **33.38** | **80.05 / 69.30** | **91.83 / 52.48** | **38.06** | **68.66** | **59.89** | **72.46 / 63.87** |
| *Reference: same weights in TensorRT* | *TensorRT FP16 @ 1280 (`nmsext`)* | *75.68* | *33.68* | *80.20 / 69.94* | *91.96 / 52.62* | *39.57* | *69.19* | *60.70* | — |

On larger aerial subjects (`conf=0.25`), the deployed PyTorch FP16 `@1280` checkpoint achieves **`87.65%`** recall on medium people (`32–95 px`) and **`93.56%`** on large people (`≥96 px`). Even under a strict alerting threshold (`conf=0.50`), aerial recall rises **`5.3×`** (`9.87%` → **`52.48%`**) while keeping precision above **`91.8%`**.

### 6.2 Non-Aerial / Fixed CCTV Domain & Negative Frames

To confirm that fine-tuning on aerial data did not hurt standard fixed cameras or increase false alarms, we evaluated the fine-tuned model on the `300` frozen **COCO 2017 val** images (`884` ground-level people) and on public Intel IoT DevKit fixed-camera clips (measured on parity-verified FP16 `@1280` engines):

| Model (`FP16 @ 1280`, external NMS) | COCO AP50 (%) | COCO AP50–95 (%) | COCO R @ P≥80% (%) | COCO R @ P≥90% (%) | `car-detection.mp4` (`212` neg frames) | `person-bicycle-car` frames / boxes @ 0.50 |
|---|---:|---:|---:|---:|---|---|
| Stock `yolo26m` (COCO) | 77.04 | 51.61 | 64.59 | 46.95 | **0 FP** | 201 / 208 |
| **`yolo26m_aerial` (fine-tuned)** | **81.40** | **52.54** | **75.23** | **62.78** | **0 FP** | **212 / 222** |

Because the model was specialized onto a single `person` class while keeping COCO ground-level scenes and hard negatives in training, fixed-camera accuracy actually **improved** (`+4.36 pp` AP50 and `+15.83 pp` recall at high precision).

*Scope note on false alarms:* `car-detection.mp4` provides `212` verified person-free frames (`16.96 s`), confirming there are no obvious false-positive spikes on moving traffic. Measuring a statistically tight false-alarm rate per hour (FAR/h) still requires longer negative field recordings.

### 6.3 Why We Kept FP16 External-NMS (and Rejected INT8 & NMS-Free)

After training, we tested two common edge-acceleration options on the exact same epoch-22 checkpoint to see whether extra speed could be gained without sacrificing accuracy:

- **INT8 quantization (8-bit integer compression, calibrated on the exclusive `456`-image split):** Rejected. It reduced inference time by only `~6%` while dropping aerial recall by **`-6.00 pp`** (`-9.68 pp` on `<16 px`) and collapsing non-aerial COCO AP50 by **`-28.42 pp`** (`81.40% → 52.98%`).
- **NMS-free export (removing the external box-deduplication post-processing step):** Rejected. Although slightly faster, it lost **`-3.28 pp`** aerial recall (`-6.40 pp` on `<16 px`) and **`-3.85 pp`** COCO recall at ≥80% precision.
- **Selected configuration:** Standard **FP16 with external NMS** (`end2end=False`, `nms=None`), which preserves full accuracy across both domains and matches the default behavior of `YOLO("yolo26m_aerial.pt").predict(..., quantize=16)`.

### 6.4 Inference Speed & Live Spot-Check on Jetson AGX Orin

- **Steady-state batch-1 PyTorch FP16 @ `1280 px`** across `545` VisDrone validation frames (Jetson AGX Orin with default dynamic GPU clocks, without forcing `sudo jetson_clocks`): **`34.5 ms` median / `38.7 ms` p95** (`24.0 img/s` including JPEG decode; `27.8 img/s` for predict + CPU copy).
- **Direct test using `edge/src/inference.py` (`Recognize`)** on real video frames on this Orin:

| Sample Frame | Stock `yolo26m.pt` (FP32 @ 640) | `yolo26m_aerial.pt` (FP32 @ 1280) | **`yolo26m_aerial.pt` (FP16 @ 1280, default on CUDA)** |
|---|---|---|---|
| `market-square.mp4` (4K aerial, frame 0) | 14 persons · `41.6 ms` | 104 persons · `65.0 ms` | **104 persons · `42.5 ms`** |
| `person-bicycle-car-detection.mp4` (fixed, frame 48) | 1 person · `42.9 ms` | 1 person · `67.2 ms` | **1 person · `54.4 ms`** |
| `car-detection.mp4` (negative, frame 0) | 0 persons · `33.7 ms` | 0 persons · `60.6 ms` | **0 persons · `39.7 ms`** |

Enabling FP16 on CUDA cuts the `1280 px` frame time down to roughly the same speed as the old `640 px` FP32 baseline (`~42.5 ms` vs. `41.6 ms` on the 4K aerial frame) while detecting **7× more people (`104` vs. `14`)**.

---

## 7. Integration on This Branch (`feature/yolo-fine-tuning`)

This branch starts directly from `main` and keeps runtime changes intentionally minimal—only `edge/src/inference.py` and the model file are touched in production code:

| Path | Change |
|---|---|
| `edge/src/models/yolo26m_aerial.pt` | Fine-tuned epoch-22 weights (`44.11 MB`). Replaces the duplicate `edge/src/models/yolo26m.pt` so the Docker image does not grow by +44 MB; the original COCO checkpoint remains untouched in `models/yolo26m.pt`. |
| `edge/src/inference.py` | Points `MODEL_PATH` to `yolo26m_aerial.pt`, adds an `EDGE_MODEL_PATH` environment variable for instant A/B testing or rollback, and automatically enables FP16 (`quantize=16`) on CUDA while keeping FP32 on CPU (also eliminating Ultralytics 8.4's deprecated `half=False` warning). |
| `edge/requirements.txt` | Sets `ultralytics>=8.4.210` (matching the version that trained and saved `yolo26m_aerial.pt`). |
| `edge/.dockerignore` | Excludes `docs/` and `tools/` from the runtime Docker build context. |
| `edge/tools/*.py` | Reproducible offline dataset builder (`build_aerial_dataset.py`, `aerial_sources.py`, `aerial_sanity.py`), controlled trainer (`train_aerial.py`), and evaluator (`benchmark.py`). |
| `edge/tests/test_{inference,build_aerial_dataset,train_aerial,benchmark_tool}.py` | Fast CPU-only unit tests for inference behavior and all offline ML tools. |
| `edge/docs/YOLO_FINE_TUNING.md` + `edge/docs/training/` | This report plus the raw training provenance (`args.yaml`, `manifest.json`, `results.csv`, launch script). |

### Operational Notes & Pre-Existing `main` Caveats

- **Instant rollback / A-B comparison:** Set `EDGE_MODEL_PATH=/path/to/models/yolo26m.pt` to switch back to stock COCO `yolo26m.pt` without editing any code.
- **CPU-only development machines:** Because `yolo26m_aerial.pt` defaults to `1280 px`, CPU-only inference runs about 4× slower per frame than `640 px` (it works cleanly without errors, just slower).
- **Pre-existing `main` behaviors (left untouched on this branch):**
  - `edge/src/worker.py` in `main` creates two `Recognize()` model instances per camera (one for live frames and one inside `FrameBuffer.get_missing()`). This works comfortably for a single drone stream on the 64 GB Jetson AGX Orin, though running many cameras at once will load two copies per stream.
  - `edge/src/worker.py` in `main` currently has an unrelated pre-existing bug in `within_roi()` for fixed cameras (`kind != "drone"`, accessing `self.camera.zones.polygon` on a tuple of `Zone` objects); drone cameras skip `within_roi()` and are unaffected.

---

## 8. Reproducing Tests, Dataset, Training & Evaluation

```bash
# 1. Run the full CPU test suite (no GPU or external dataset needed)
cd edge
CUDA_VISIBLE_DEVICES="" YOLO_AUTOINSTALL=False pytest

# 2. Rebuild the public 2A dataset outside the repository
python3 -B edge/tools/build_aerial_dataset.py --phase2a --download

# 3. Verify model architecture & COCO weight transfer on CPU (no training)
python3 -B edge/tools/train_aerial.py --arch yolo26m --dry-run

# 4. Run the full fine-tuning job (see edge/docs/training/run_yolo26m_1280_b8_35ep.sh)
bash edge/docs/training/run_yolo26m_1280_b8_35ep.sh

# 5. Evaluate any .pt checkpoint on VisDrone2019-DET val
python3 -B edge/tools/benchmark.py --profile detector \
  --weights edge/src/models/yolo26m_aerial.pt --imgsz 1280 --half
```
