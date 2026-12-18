#!/usr/bin/env bash
set -euo pipefail

RUN_NAME="${1:-yolo26m_1280_b8_35ep}"
RUN_ROOT="/mnt/data/surveillance_yolo/runs/train_aerial"
LOG_FILE="${RUN_ROOT}/${RUN_NAME}.log"
PID_FILE="${RUN_ROOT}/${RUN_NAME}.pid"

mkdir -p "${RUN_ROOT}"
echo "$$" > "${PID_FILE}"

export PYTHONDONTWRITEBYTECODE=1
export YOLO_AUTOINSTALL=False
export PYTHONUNBUFFERED=1
export PYTHONPATH="/mnt/data/surveillance_yolo/pydeps/phase2a:/mnt/data/surveillance_yolo/pydeps/runtime"

CMD=(
  python3 -B /home/g7/surveillance/edge/tools/train_aerial.py
  --arch yolo26m
  --data /mnt/data/surveillance_yolo/datasets/aerial_person_dataset/dataset_1class.yaml
  --project "${RUN_ROOT}"
  --name "${RUN_NAME}"
  --imgsz 1280
  --batch 8
  --epochs 35
  --close-mosaic 10
  --patience 12
  --workers 4
  --optimizer MuSGD
  --lr0 0.0004
  --seed 42
  --amp
  --cos-lr
)

if [ -t 1 ]; then
  exec "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
else
  exec "${CMD[@]}" >"${LOG_FILE}" 2>&1
fi
