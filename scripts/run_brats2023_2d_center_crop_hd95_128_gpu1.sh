#!/usr/bin/env bash
# Evaluate BraTS2023 U-Net-2D and ResUNet-2D best checkpoints on the same
# 128^3 center-crop validation patches used during training, adding HD95.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="runs/brats2023_2d_center_crop_hd95_128_${STAMP}_gpu1"
mkdir -p "${OUTPUT_ROOT}"

PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python3"
fi

echo "OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "device mapping: CUDA_VISIBLE_DEVICES=1 -> --device cuda:0"
echo "protocol: checkpoint=best.pt crop=128x128x128 split=val amp=snapshot ET-threshold=disabled"
echo "start: $(date -Is)"

"${PYTHON}" scripts/validate_center_crop.py \
  --run "U-Net-2D=runs/brats2023-slicewise-2d-paper-unet-dc-ce_unet_2d_20260719_172929" \
  --run "ResUNet-2D=runs/brats2023-slicewise-2d-resunet-dc-ce_resunet_2d_20260720_012059" \
  --output-root "${OUTPUT_ROOT}" \
  --device cuda:0 \
  --et-empty-pred-threshold -1 \
  2>&1 | tee "${OUTPUT_ROOT}/run.log"

echo "done: $(date -Is)"
echo "Results: ${OUTPUT_ROOT}"
echo "  comparison.csv / comparison.json / per-case metrics"
