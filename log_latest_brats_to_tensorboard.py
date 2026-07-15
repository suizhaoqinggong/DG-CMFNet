from __future__ import annotations

import json
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


RUNS = [
    {
        "label": "baseline_20260605_164058",
        "run_dir": Path("runs/brats-segmentation_dgcmfnet_20260605_164058"),
        "command": "uv run framework train --configs configs/experiment.brats.toml --model configs/model.dgcmfnet.baseline.toml",
        "description": "DG-CMFNet baseline: FG-GIM disabled, CG-GFM disabled, standard decoder, cuda:3.",
    },
    {
        "label": "full_dgcmfnet_20260605_163958",
        "run_dir": Path("runs/brats-segmentation_dgcmfnet_20260605_163958"),
        "command": "uv run framework train --configs configs/experiment.brats.toml --model configs/model.dgcmfnet.toml",
        "description": "Full DG-CMFNet: FG-GIM stages 0-5, CG-GFM enabled, frequency_guided decoder, cuda:0.",
    },
]


def load_metrics(path: Path) -> list[dict]:
    records = []
    for line in path.read_text().splitlines():
        if line.strip():
            records.append(json.loads(line))
    if not records:
        raise RuntimeError(f"No metrics found in {path}")
    return records


def main() -> None:
    for item in RUNS:
        run_dir = item["run_dir"]
        metrics_path = run_dir / "metrics.jsonl"
        records = load_metrics(metrics_path)
        last = records[-1]
        best = max(records, key=lambda row: row["val"]["brats_dice_mean"])
        final_step = int(last["epoch"])
        best_epoch = int(best["epoch"])
        best_metric = float(best["val"]["brats_dice_mean"])
        final_metric = float(last["val"]["brats_dice_mean"])

        writer = SummaryWriter(log_dir=str(run_dir / "logs"))
        writer.add_scalar("summary/best_val_brats_dice_mean", best_metric, final_step)
        writer.add_scalar("summary/best_epoch", best_epoch, final_step)
        writer.add_scalar("summary/final_val_brats_dice_mean", final_metric, final_step)

        for split in ("train", "val"):
            for name, value in last[split].items():
                writer.add_scalar(f"summary/final_{split}_{name}", float(value), final_step)

        for name, value in best["val"].items():
            writer.add_scalar(f"summary/best_epoch_val_{name}", float(value), final_step)

        writer.add_text(
            "run/summary",
            "\n".join(
                [
                    f"label: {item['label']}",
                    f"command: {item['command']}",
                    f"description: {item['description']}",
                    f"epochs: {final_step}",
                    f"best_epoch: {best_epoch}",
                    f"best_val_brats_dice_mean: {best_metric:.12f}",
                    f"final_val_brats_dice_mean: {final_metric:.12f}",
                ]
            ),
            final_step,
        )
        writer.flush()
        writer.close()
        print(
            f"{item['label']}: best_epoch={best_epoch}, "
            f"best_val={best_metric:.12f}, final_val={final_metric:.12f}"
        )


if __name__ == "__main__":
    main()
