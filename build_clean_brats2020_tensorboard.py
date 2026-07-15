from __future__ import annotations

import json
import shutil
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


OUT_DIR = Path("tb_brats2020_recent_clean")

RUNS = [
    {
        "label": "20260606_nnunet_500",
        "source": Path("runs/brats2020-segmentation_nnunet_20260606_215603"),
        "note": "nnUNet, 500 epochs",
    },
    {
        "label": "20260606_base_500",
        "source": Path("runs/brats2020-segmentation_dgcmfnet_20260606_213919"),
        "note": "DG-CMFNet baseline: standard decoder, no FG-GIM, no CG-GFM, 500 epochs",
    },
    {
        "label": "20260606_ours_500",
        "source": Path("runs/brats2020-segmentation_dgcmfnet_20260606_213836"),
        "note": "DG-CMFNet ours: FG-GIM + CG-GFM + frequency-guided decoder, 500 epochs",
    },
    {
        "label": "20260604_ours_1000",
        "source": Path("runs/brats2020-segmentation_dgcmfnet_20260604_235337"),
        "note": "DG-CMFNet ours: FG-GIM + CG-GFM + frequency-guided decoder, ran to 1000 epochs",
    },
    {
        "label": "20260604_base_1000",
        "source": Path("runs/brats2020-segmentation_dgcmfnet_20260604_233526"),
        "note": "DG-CMFNet baseline: standard decoder, no FG-GIM, no CG-GFM, ran to 1000 epochs",
    },
    {
        "label": "20260604_base_200",
        "source": Path("runs/brats2020-segmentation_dgcmfnet_20260604_202550"),
        "note": "DG-CMFNet baseline: standard decoder, no FG-GIM, no CG-GFM, stopped at 200 epochs",
    },
    {
        "label": "20260604_ours_200",
        "source": Path("runs/brats2020-segmentation_dgcmfnet_20260604_162506"),
        "note": "DG-CMFNet ours: FG-GIM + CG-GFM + frequency-guided decoder, stopped at 200 epochs",
    },
]


def read_metrics(source: Path) -> list[dict]:
    path = source / "metrics.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        raise RuntimeError(f"No metrics in {path}")
    return records


def record_by_epoch(records: list[dict], epoch: int) -> dict | None:
    for index, record in enumerate(records, 1):
        if int(record.get("epoch", index)) == epoch:
            return record
    return None


def best_through(records: list[dict], max_epoch: int | None = None) -> dict:
    selected = records
    if max_epoch is not None:
        selected = [
            record
            for index, record in enumerate(records, 1)
            if int(record.get("epoch", index)) <= max_epoch
        ]
    return max(selected, key=lambda record: record["val"].get("brats_dice_mean", float("-inf")))


def add_val_summary(writer: SummaryWriter, prefix: str, record: dict, step: int) -> None:
    for key, value in record["val"].items():
        writer.add_scalar(f"summary/{prefix}_val_{key}", float(value), step)


def write_run(item: dict) -> None:
    records = read_metrics(item["source"])
    writer = SummaryWriter(log_dir=str(OUT_DIR / item["label"]))

    for index, record in enumerate(records, 1):
        epoch = int(record.get("epoch", index))
        for split in ("train", "val"):
            for key, value in record.get(split, {}).items():
                writer.add_scalar(f"{split}/{key}", float(value), epoch)

    last = records[-1]
    last_epoch = int(last.get("epoch", len(records)))
    best_all = best_through(records)
    best_200 = best_through(records, 200) if last_epoch >= 200 else None
    e200 = record_by_epoch(records, 200)
    e500 = record_by_epoch(records, 500)

    writer.add_scalar("summary/best_all_val_brats_dice_mean", float(best_all["val"]["brats_dice_mean"]), last_epoch)
    writer.add_scalar("summary/best_all_epoch", int(best_all["epoch"]), last_epoch)
    add_val_summary(writer, "best_all", best_all, last_epoch)

    summary_lines = [
        f"run: {item['label']}",
        f"source: {item['source']}",
        f"note: {item['note']}",
        f"last_epoch: {last_epoch}",
        f"best_all_epoch: {int(best_all['epoch'])}",
        f"best_all_val_brats_dice_mean: {float(best_all['val']['brats_dice_mean']):.12f}",
    ]

    if e200 is not None:
        writer.add_scalar("summary/e200_val_brats_dice_mean", float(e200["val"]["brats_dice_mean"]), 200)
        add_val_summary(writer, "e200", e200, 200)
        summary_lines.extend(
            [
                f"epoch200_val_brats_dice_mean: {float(e200['val']['brats_dice_mean']):.12f}",
                f"epoch200_val_wt_tc_et: {float(e200['val']['brats_dice_wt']):.12f}, "
                f"{float(e200['val']['brats_dice_tc']):.12f}, {float(e200['val']['brats_dice_et']):.12f}",
            ]
        )

    if best_200 is not None:
        writer.add_scalar("summary/best200_val_brats_dice_mean", float(best_200["val"]["brats_dice_mean"]), 200)
        writer.add_scalar("summary/best200_epoch", int(best_200["epoch"]), 200)
        add_val_summary(writer, "best200", best_200, 200)
        summary_lines.extend(
            [
                f"best200_epoch: {int(best_200['epoch'])}",
                f"best200_val_brats_dice_mean: {float(best_200['val']['brats_dice_mean']):.12f}",
            ]
        )

    if e500 is not None:
        writer.add_scalar("summary/e500_val_brats_dice_mean", float(e500["val"]["brats_dice_mean"]), 500)
        add_val_summary(writer, "e500", e500, 500)
        summary_lines.extend(
            [
                f"epoch500_val_brats_dice_mean: {float(e500['val']['brats_dice_mean']):.12f}",
                f"epoch500_val_wt_tc_et: {float(e500['val']['brats_dice_wt']):.12f}, "
                f"{float(e500['val']['brats_dice_tc']):.12f}, {float(e500['val']['brats_dice_et']):.12f}",
            ]
        )

    writer.add_text("summary", "\n".join(summary_lines), last_epoch)
    writer.flush()
    writer.close()
    print(
        f"{item['label']}: last_epoch={last_epoch} "
        f"best_all_epoch={int(best_all['epoch'])} "
        f"best_all={float(best_all['val']['brats_dice_mean']):.12f}"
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
