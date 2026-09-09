#!/usr/bin/env bash
set -euo pipefail

cd /home/cjh/DG-CMFNet

export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

OUTPUT_ROOT="runs/brats2023_ablation_center_crop_hd95_128_20260718_gpu1"
mkdir -p "${OUTPUT_ROOT}"

.venv/bin/python scripts/validate_center_crop.py \
  --run "ours_full_uahl=runs/brats-segmentation_dgcmfnet_V2_20260713_111815" \
  --run "wo_fdfm=runs/brats-segmentation-dice-wo-fdfm_dgcmfnet_V2_20260715_180239" \
  --run "wo_gfm=runs/brats-segmentation-dice-wo-gfm_dgcmfnet_V2_20260716_181818" \
  --run "wo_gim=runs/brats-segmentation-dice-wo-gim_dgcmfnet_V2_20260717_110700" \
  --run "wo_all=runs/brats-segmentation-dice-wo-all_dgcmfnet_V2_20260717_223756" \
  --output-root "${OUTPUT_ROOT}" \
  --device cuda:0 \
  --et-empty-pred-threshold -1 \
  2>&1 | tee "${OUTPUT_ROOT}/run.log"
