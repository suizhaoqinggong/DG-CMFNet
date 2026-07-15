#!/usr/bin/env bash
set -euo pipefail

cd /home/cjh/DG-CMFNet

export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

ROOT_OUT="runs/ablation_full_volume_hd95_128_20260707_gpu1"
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

run_eval "ours_8667" "runs/brats2020-segmentation_dgcmfnet_V2_20260628_151652"
run_eval "wo_fg_gim" "runs/brats2020-ablation-wo_fg_gim_dgcmfnet_V2_20260705_182259"
run_eval "wo_cg_gfm" "runs/brats2020-ablation-wo_cg_gfm_dgcmfnet_V2_20260705_213957"
run_eval "wo_fdfm" "runs/brats2020-ablation-wo_fdfm_dgcmfnet_V2_20260706_022732"
run_eval "wo_all" "runs/brats2020-ablation-wo_all_dgcmfnet_V2_20260705_153417"

echo "[$(date '+%F %T')] All 128-window ablation full-volume HD95 evaluations finished."
