#!/usr/bin/env bash
# Evaluate the Dice-only, CE-only, and Focal-only loss ablations on the
# training-style BraTS2020 128^3 center-crop validation set. Dice must match
# each run's best validation metrics; this pass additionally computes HD95.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="runs/brats2020_loss_ablation_center_crop_hd95_128_${STAMP}_gpu1"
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
  --run "Dice-only=runs/brats2020-loss-ablation-dice_dgcmfnet_V2_20260719_005548" \
  --run "CE-only=runs/brats2020-loss-ablation-ce_dgcmfnet_V2_20260719_054805" \
  --run "Focal-only=runs/brats2020-loss-ablation-focal_dgcmfnet_V2_20260719_103921" \
  --output-root "${OUTPUT_ROOT}" \
  --device cuda:0 \
  --et-empty-pred-threshold -1 \
  2>&1 | tee "${OUTPUT_ROOT}/run.log"

"${PYTHON}" scripts/summarize_center_crop_vs_expected.py \
  --output-root "${OUTPUT_ROOT}" \
  --dice-tol 0.01 \
  --expected \
    "Dice-only=85.72327141557728" \
    "CE-only=84.70158822633124" \
    "Focal-only=84.68938310806816"

echo "done: $(date -Is)"
echo "Results: ${OUTPUT_ROOT}"
echo "  comparison.csv / comparison.md / dice_check.md"
