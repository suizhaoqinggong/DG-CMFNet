#!/usr/bin/env bash
# Center-crop 128 Dice+HD95 for BraTS2020 baselines that score below DG-CMFNet (86.67).
# Protocol matches the ablation table:
#   training-style CenterCrop3D(128), et_empty_pred_threshold=50, empty_hd95_penalty=373.13, AMP on.
# Runs on physical GPU 1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="runs/brats2020_weaker_baselines_center_crop_hd95_128_${STAMP}_gpu1"
mkdir -p "${OUTPUT_ROOT}/logs"

PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python3"
fi

echo "OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "device mapping: CUDA_VISIBLE_DEVICES=1 -> --device cuda:0"
echo "start: $(date -Is)"

# Patch U-Net snapshot: original-loss run used configurable UNet3D (base_ch=...),
# while registry name "unet" now points at PaperUNet3D.
UNET_SRC="runs/brats2020-unet_original_dc_ce_unet_20260710_000954"
UNET_PATCHED="${OUTPUT_ROOT}/_patched_runs/U-Net"
mkdir -p "${UNET_PATCHED}"
if [[ ! -e "${UNET_PATCHED}/checkpoints" ]]; then
  ln -s "$(cd "${UNET_SRC}" && pwd)/checkpoints" "${UNET_PATCHED}/checkpoints"
fi
"${PYTHON}" - <<'PY' "${UNET_SRC}/experiment.snapshot.toml" "${UNET_PATCHED}/experiment.snapshot.toml"
import re
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
out = []
in_model = False
replaced = False
for line in src.splitlines(keepends=True):
    stripped = line.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        in_model = stripped == "[model]"
    if in_model and re.match(r'^name\s*=\s*"unet"\s*$', stripped) and not replaced:
        out.append('name = "unet3d"\n' if line.endswith("\n") else 'name = "unet3d"')
        replaced = True
        continue
    out.append(line)
if not replaced:
    raise SystemExit("Failed to rewrite [model].name unet -> unet3d")
Path(sys.argv[2]).write_text("".join(out))
print(f"patched snapshot -> {sys.argv[2]}")
PY

# name=run_dir  (best.pt under each run)
# Expected Mean Dice (%) from the current comparison table (train-val or prior center-crop).
# Used only for post-run consistency checks.
"${PYTHON}" scripts/validate_center_crop.py \
  --run "TransBTS=runs/brats2020-transbts_original_softmax_dice_transbts_20260710_074009" \
  --run "NestedFormer=runs/brats2020-nestedformer_original_sigmoid_region_dice_nestedformer_20260710_103805" \
  --run "U-Net=${UNET_PATCHED}" \
  --run "SegMamba=runs/brats2020-segmentation_segmamba_20260714_224040" \
  --run "SegMamba-V2=runs/brats2020-segmentation_segmamba_v2_20260715_154844" \
  --run "nnFormer=runs/brats2020-nnformer_original_dc_ce_nnformer_20260709_015531" \
  --run "VT-UNet=runs/brats2020-vtunet_original_dc_ce_vtunet_20260709_065712" \
  --run "nnMamba=runs/brats2020-segmentation_nnmamba_20260717_130153" \
  --run "Attention-U-Net=runs/brats2020-attention_unet_original_bce_focal_attention_unet_20260709_165541" \
  --run "Slim-UNETR=runs/brats2020-slim_unetr_original_focal_dice_slim_unetr_20260710_151322" \
  --run "SegFormer3D=runs/brats2020-segformer3d_original_region_dice_segformer3d_20260709_000117" \
  --output-root "${OUTPUT_ROOT}" \
  --device cuda:0 \
  --amp \
  --et-empty-pred-threshold 50 \
  2>&1 | tee "${OUTPUT_ROOT}/run.log"

"${PYTHON}" scripts/summarize_center_crop_vs_expected.py \
  --output-root "${OUTPUT_ROOT}" \
  --ours-mean 86.67 \
  --expected \
    "TransBTS=86.59" \
    "NestedFormer=86.44" \
    "U-Net=86.40" \
    "SegMamba=86.12" \
    "SegMamba-V2=85.68" \
    "nnFormer=85.66" \
    "VT-UNet=85.06" \
    "nnMamba=84.73" \
    "Attention-U-Net=84.25" \
    "Slim-UNETR=83.82" \
    "SegFormer3D=82.81"

echo "done: $(date -Is)"
echo "Results: ${OUTPUT_ROOT}"
echo "  comparison.csv / comparison.md / dice_check.md"
