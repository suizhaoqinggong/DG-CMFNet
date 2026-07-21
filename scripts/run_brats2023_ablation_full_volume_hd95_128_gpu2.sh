#!/usr/bin/env bash
set -euo pipefail

cd /home/cjh/DG-CMFNet

export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

ROOT_OUT="runs/brats2023_ablation_full_volume_hd95_128_20260718_gpu2"
mkdir -p "${ROOT_OUT}/logs"

run_eval() {
  local variant="$1"
  local run_dir="$2"
  local out_dir="${ROOT_OUT}/${variant}"
  local log_file="${ROOT_OUT}/logs/${variant}.log"

  echo "[$(date '+%F %T')] START ${variant}"
  echo "run_dir=${run_dir}"
  echo "checkpoint=${run_dir}/checkpoints/best.pt"
  echo "out_dir=${out_dir}"
  echo "window_size=128 128 128 overlap=0.5 device=cuda:0 visible_gpu=${CUDA_VISIBLE_DEVICES}"

  .venv/bin/python scripts/validate_full_volume.py \
    --run-dir "${run_dir}" \
    --checkpoint "${run_dir}/checkpoints/best.pt" \
    --split val \
    --window-size 128 128 128 \
    --window-batch-size 1 \
    --overlap 0.5 \
    --device cuda:0 \
    --amp \
    --output-dir "${out_dir}" \
    2>&1 | tee "${log_file}"

  echo "[$(date '+%F %T')] DONE ${variant}"
}

run_eval "ours_full_uahl" "runs/brats-segmentation_dgcmfnet_V2_20260713_111815"
run_eval "wo_fdfm" "runs/brats-segmentation-dice-wo-fdfm_dgcmfnet_V2_20260715_180239"
run_eval "wo_gfm" "runs/brats-segmentation-dice-wo-gfm_dgcmfnet_V2_20260716_181818"
run_eval "wo_gim" "runs/brats-segmentation-dice-wo-gim_dgcmfnet_V2_20260717_110700"
run_eval "wo_all" "runs/brats-segmentation-dice-wo-all_dgcmfnet_V2_20260717_223756"

echo "[$(date '+%F %T')] All BraTS2023 128-window full-volume HD95 evaluations finished."
