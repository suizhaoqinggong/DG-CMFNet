from __future__ import annotations

import json
import shutil
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


OUT_DIR = Path("tb_latest_brats_clean")

RUNS = [
    {
        "label": "baseline",
        "source": Path("runs/brats-segmentation_dgcmfnet_20260605_164058"),
        "command": "uv run framework train --configs configs/experiment.brats.toml --model configs/model.dgcmfnet.baseline.toml",
        "model": "DG-CMFNet baseline: no FG-GIM, no CG-GFM, standard decoder, cuda:3",
    },
    {
        "label": "full_dgcmfnet",
        "source": Path("runs/brats-segmentation_dgcmfnet_20260605_163958"),
        "command": "uv run framework train --configs configs/experiment.brats.toml --model configs/model.dgcmfnet.toml",
        "model": "Full DG-CMFNet: FG-GIM stages 0-5, CG-GFM enabled, frequency_guided decoder, cuda:0",
    },
]


def read_metrics(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_run(item: dict) -> None:
    records = read_metrics(item["source"] / "metrics.jsonl")
    if not records:
        raise RuntimeError(f"No records in {item['source'] / 'metrics.jsonl'}")

    best = max(records, key=lambda row: row["val"]["brats_dice_mean"])
    last = records[-1]
    writer = SummaryWriter(log_dir=str(OUT_DIR / item["label"]))

    for rec in records:
        epoch = int(rec["epoch"])
        for split in ("train", "val"):
            for name, value in rec[split].items():
                writer.add_scalar(f"{split}/{name}", float(value), epoch)

    final_step = int(last["epoch"])
    writer.add_scalar("summary/best_val_brats_dice_mean", float(best["val"]["brats_dice_mean"]), final_step)
    writer.add_scalar("summary/best_epoch", int(best["epoch"]), final_step)
    writer.add_scalar("summary/final_val_brats_dice_mean", float(last["val"]["brats_dice_mean"]), final_step)
    writer.add_scalar("summary/final_train_brats_dice_mean", float(last["train"]["brats_dice_mean"]), final_step)
    writer.add_scalar("summary/final_train_loss", float(last["train"]["loss"]), final_step)
    writer.add_scalar("summary/final_val_loss", float(last["val"]["loss"]), final_step)

    # Keep exactly one readable text card per run.
    writer.add_text(
        "summary",
        "\n".join(
            [
                f"run: {item['label']}",
                f"source: {item['source']}",
                f"model: {item['model']}",
                f"command: {item['command']}",
                f"epochs: {final_step}",
                f"best_epoch: {int(best['epoch'])}",
                f"best_val_brats_dice_mean: {float(best['val']['brats_dice_mean']):.12f}",
                f"final_val_brats_dice_mean: {float(last['val']['brats_dice_mean']):.12f}",
            ]
        ),
        final_step,
    )
    writer.flush()
    writer.close()

    print(
        f"{item['label']}: source={item['source']} "
        f"best_epoch={int(best['epoch'])} "
        f"best_val={float(best['val']['brats_dice_mean']):.12f} "
        f"final_val={float(last['val']['brats_dice_mean']):.12f}"
    )


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    for item in RUNS:
        write_run(item)
    print(f"clean TensorBoard logdir: {OUT_DIR}")


if __name__ == "__main__":
    main()
