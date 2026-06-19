from __future__ import annotations

import json
import re
from pathlib import Path


def section(text: str, name: str) -> str:
    match = re.search(rf"\[{re.escape(name)}\]([\s\S]*?)(?:\n\[|\Z)", text)
    return match.group(1) if match else ""


def field(text: str, section_name: str, key: str, default: str = "") -> str:
    body = section(text, section_name)
    match = re.search(rf"^{re.escape(key)}\s*=\s*(.+)$", body, re.MULTILINE)
    if not match:
        return default
    value = match.group(1).strip()
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    return value


def fg_state(text: str) -> str:
    body = section(text, "model")
    match = re.search(r"^fg_gim_stages\s*=\s*\[([\s\S]*?)\]", body, re.MULTILINE)
    if not match:
        return "-"
    return "on" if re.search(r"\d", match.group(1)) else "off"


def fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.6f}"


def main() -> None:
    rows = []
    for metrics_path in Path("runs").glob("*/metrics.jsonl"):
        run_dir = metrics_path.parent
        snapshot_path = run_dir / "experiment.snapshot.toml"
        if not snapshot_path.exists():
            continue
        snapshot = snapshot_path.read_text(errors="replace")
        identity = " ".join(
            [
                field(snapshot, "data", "root_dir"),
                field(snapshot, "data", "preprocessed_dir"),
                str(run_dir),
            ]
        )
        if "BraTS2020" not in identity and "brats2020" not in identity:
            continue

        records = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
        by_epoch = {int(record.get("epoch", index + 1)): record for index, record in enumerate(records)}
        if 200 not in by_epoch:
            continue

        e200 = by_epoch[200]
        best200 = max(
            (record for record in records if int(record.get("epoch", 0)) <= 200),
            key=lambda record: record["val"].get("brats_dice_mean", float("-inf")),
        )
        best_all = max(records, key=lambda record: record["val"].get("brats_dice_mean", float("-inf")))
        decoder = field(snapshot, "model", "decoder_type")
        cg = field(snapshot, "model", "use_cg_gfm")
        config = []
        if decoder:
            config.append(f"decoder={decoder}")
        if cg:
            config.append(f"cg={cg}")
        fg = fg_state(snapshot)
        if fg != "-":
            config.append(f"fg={fg}")
        rows.append(
            {
                "run": str(run_dir),
                "mtime": run_dir.stat().st_mtime,
                "model": field(snapshot, "model", "name", "?"),
                "config": ", ".join(config) if config else "-",
                "device": field(snapshot, "trainer", "device", ""),
                "last_epoch": int(records[-1].get("epoch", len(records))),
                "epoch200": e200["val"],
                "best200_epoch": int(best200["epoch"]),
                "best200": best200["val"],
                "best_all_epoch": int(best_all["epoch"]),
                "best_all": best_all["val"],
            }
        )

    rows.sort(key=lambda row: row["mtime"], reverse=True)
    print(
        "rank\trun\tmodel\tconfig\tdevice\tepochs\t"
        "e200_mean\te200_wt\te200_tc\te200_et\te200_loss\t"
        "best200_ep\tbest200_mean\tbest200_wt\tbest200_tc\tbest200_et\tbest200_loss\t"
        "best_all_ep\tbest_all_mean"
    )
    for index, row in enumerate(rows, 1):
        val = row["epoch200"]
        best200 = row["best200"]
        best_all = row["best_all"]
        print(
            "\t".join(
                [
                    str(index),
                    row["run"],
                    row["model"],
                    row["config"],
                    row["device"],
                    str(row["last_epoch"]),
                    fmt(val.get("brats_dice_mean")),
                    fmt(val.get("brats_dice_wt")),
                    fmt(val.get("brats_dice_tc")),
                    fmt(val.get("brats_dice_et")),
                    fmt(val.get("loss")),
                    str(row["best200_epoch"]),
                    fmt(best200.get("brats_dice_mean")),
                    fmt(best200.get("brats_dice_wt")),
                    fmt(best200.get("brats_dice_tc")),
                    fmt(best200.get("brats_dice_et")),
                    fmt(best200.get("loss")),
                    str(row["best_all_epoch"]),
                    fmt(best_all.get("brats_dice_mean")),
                ]
            )
        )
    print(f"COUNT\t{len(rows)}")


if __name__ == "__main__":
    main()
