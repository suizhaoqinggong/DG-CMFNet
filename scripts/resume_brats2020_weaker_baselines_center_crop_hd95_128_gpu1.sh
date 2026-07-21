#!/usr/bin/env bash
# Resume center-crop 128 Dice+HD95 for remaining weaker baselines.
#
# Each model is evaluated in its own Python process so SegMamba's BiMamba fork
# cannot pollute later imports (SegMamba-V2 needs stock mamba-ssm).
# Already-finished model directories under OUTPUT_ROOT are skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

OUTPUT_ROOT="${1:-runs/brats2020_weaker_baselines_center_crop_hd95_128_20260718_215326_gpu1}"
mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/_patched_runs"

PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python3"
fi

LOG="${OUTPUT_ROOT}/run_resume2.log"
echo "OUTPUT_ROOT=${OUTPUT_ROOT}" | tee -a "${LOG}"
echo "device mapping: CUDA_VISIBLE_DEVICES=1 -> --device cuda:0" | tee -a "${LOG}"
echo "start: $(date -Is)" | tee -a "${LOG}"

# Patch U-Net snapshot if still needed (configurable UNet3D -> registry name unet3d).
UNET_SRC="runs/brats2020-unet_original_dc_ce_unet_20260710_000954"
UNET_PATCHED="${OUTPUT_ROOT}/_patched_runs/U-Net"
mkdir -p "${UNET_PATCHED}"
if [[ ! -e "${UNET_PATCHED}/checkpoints" ]]; then
  ln -s "$(cd "${UNET_SRC}" && pwd)/checkpoints" "${UNET_PATCHED}/checkpoints"
fi
if [[ ! -f "${UNET_PATCHED}/experiment.snapshot.toml" ]]; then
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
fi

# name|run_dir  (pipe-separated for bash portability)
MODELS=(
  "TransBTS|runs/brats2020-transbts_original_softmax_dice_transbts_20260710_074009"
  "NestedFormer|runs/brats2020-nestedformer_original_sigmoid_region_dice_nestedformer_20260710_103805"
  "U-Net|${UNET_PATCHED}"
  "SegMamba|runs/brats2020-segmentation_segmamba_20260714_224040"
  "SegMamba-V2|runs/brats2020-segmentation_segmamba_v2_20260715_154844"
  "nnFormer|runs/brats2020-nnformer_original_dc_ce_nnformer_20260709_015531"
  "VT-UNet|runs/brats2020-vtunet_original_dc_ce_vtunet_20260709_065712"
  "nnMamba|runs/brats2020-segmentation_nnmamba_20260717_130153"
  "Attention-U-Net|runs/brats2020-attention_unet_original_bce_focal_attention_unet_20260709_165541"
  "Slim-UNETR|runs/brats2020-slim_unetr_original_focal_dice_slim_unetr_20260710_151322"
  "SegFormer3D|runs/brats2020-segformer3d_original_region_dice_segformer3d_20260709_000117"
)

for entry in "${MODELS[@]}"; do
  name="${entry%%|*}"
  run_dir="${entry#*|}"
  summary="${OUTPUT_ROOT}/${name}/summary.json"
  if [[ -f "${summary}" ]]; then
    echo "[skip] ${name} already has ${summary}" | tee -a "${LOG}"
    continue
  fi

  # Drop incomplete dir from a previous crash.
  if [[ -d "${OUTPUT_ROOT}/${name}" ]]; then
    echo "[clean] removing incomplete ${OUTPUT_ROOT}/${name}" | tee -a "${LOG}"
    rm -rf "${OUTPUT_ROOT}/${name}"
  fi

  echo | tee -a "${LOG}"
  echo "================================================================" | tee -a "${LOG}"
  echo "[run] ${name}  $(date -Is)" | tee -a "${LOG}"
  echo "================================================================" | tee -a "${LOG}"

  # Fresh process per model: isolates SegMamba mamba_ssm fork from SegMamba-V2.
  "${PYTHON}" scripts/validate_center_crop.py \
    --run "${name}=${run_dir}" \
    --output-root "${OUTPUT_ROOT}" \
    --device cuda:0 \
    --amp \
    --et-empty-pred-threshold 50 \
    2>&1 | tee -a "${LOG}"

  if [[ ! -f "${summary}" ]]; then
    echo "[error] ${name} finished without summary.json" | tee -a "${LOG}"
    exit 1
  fi
  echo "[ok] ${name}" | tee -a "${LOG}"
done

# Rebuild comparison.csv from every completed model directory.
"${PYTHON}" - <<'PY' "${OUTPUT_ROOT}"
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for summary_path in sorted(root.glob("*/summary.json")):
    if summary_path.parent.name.startswith("_"):
        continue
    payload = json.loads(summary_path.read_text())
    meta = payload.get("metadata", {})
    summary = payload.get("summary", {})
    rows.append(
        {
            "variant": meta.get("variant") or summary_path.parent.name,
            "checkpoint_epoch": meta.get("checkpoint_epoch", ""),
            "num_cases": meta.get("num_cases", summary.get("num_cases", "")),
            "mean_dice_mean": summary["mean_dice_mean"],
            "wt_dice_mean": summary["wt_dice_mean"],
            "tc_dice_mean": summary["tc_dice_mean"],
            "et_dice_mean": summary["et_dice_mean"],
            "mean_hd95_mean": summary["mean_hd95_mean"],
            "wt_hd95_mean": summary["wt_hd95_mean"],
            "tc_hd95_mean": summary["tc_hd95_mean"],
            "et_hd95_mean": summary["et_hd95_mean"],
            "mean_dice_std": summary.get("mean_dice_std", ""),
            "mean_hd95_std": summary.get("mean_hd95_std", ""),
            "run_dir": meta.get("run_dir", ""),
        }
    )

rows.sort(key=lambda r: float(r["mean_dice_mean"]), reverse=True)
fields = list(rows[0].keys()) if rows else []
with (root / "comparison.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()})
(root / "comparison.json").write_text(json.dumps({"runs": rows}, indent=2))
print(f"rebuilt comparison from {len(rows)} summaries -> {root / 'comparison.csv'}")
PY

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
    "SegFormer3D=82.81" \
  2>&1 | tee -a "${LOG}"

echo "done: $(date -Is)" | tee -a "${LOG}"
echo "Results: ${OUTPUT_ROOT}" | tee -a "${LOG}"
