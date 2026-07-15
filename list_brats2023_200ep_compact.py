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


def fmt(value: float | int | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.6f}"


def main() -> None:
    rows = []
    for metrics in Path("runs").glob("*/metrics.jsonl"):
        run_dir = metrics.parent
        snapshot = run_dir / "experiment.snapshot.toml"
        if not snapshot.exists():
            continue
        snapshot_text = snapshot.read_text(errors="replace")
        if "BraTS2023" not in snapshot_text and "brats2023" not in snapshot_text:
            continue
        records = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
        if len(records) < 200:
            continue
        by_epoch = {int(record.get("epoch", index + 1)): record for index, record in enumerate(records)}
        if 200 not in by_epoch:
            continue
        e200 = by_epoch[200]
        best200 = max(
            (record for record in records if int(record.get("epoch", 0)) <= 200),
            key=lambda record: record["val"]["brats_dice_mean"],
        )
        val = e200["val"]
        best_val = best200["val"]
        model = field(snapshot_text, "model", "name", "?")
        decoder = field(snapshot_text, "model", "decoder_type", "")
        use_cg = field(snapshot_text, "model", "use_cg_gfm", "")
        config = []
        if decoder:
            config.append(f"decoder={decoder}")
        if use_cg:
            config.append(f"cg={use_cg}")
        fg = fg_state(snapshot_text)
        if fg != "-":
            config.append(f"fg={fg}")
        rows.append(
            {
                "run": str(run_dir),
                "mtime": run_dir.stat().st_mtime,
                "epochs": len(records),
                "last_epoch": int(records[-1].get("epoch", len(records))),
                "model": model,
                "config": ", ".join(config) if config else "-",
                "e200_mean": val.get("brats_dice_mean"),
                "e200_wt": val.get("brats_dice_wt"),
                "e200_tc": val.get("brats_dice_tc"),
                "e200_et": val.get("brats_dice_et"),
                "e200_loss": val.get("loss"),
                "best200_epoch": int(best200["epoch"]),
                "best200_mean": best_val.get("brats_dice_mean"),
                "best200_wt": best_val.get("brats_dice_wt"),
                "best200_tc": best_val.get("brats_dice_tc"),
                "best200_et": best_val.get("brats_dice_et"),
                "best200_loss": best_val.get("loss"),
            }
        )

    rows.sort(key=lambda row: row["best200_mean"], reverse=True)
    headers = [
        "rank",
        "run",
        "model",
        "config",
        "epochs",
        "e200_mean",
        "e200_wt",
        "e200_tc",
        "e200_et",
        "e200_loss",
        "best_ep",
        "best_mean",
        "best_wt",
        "best_tc",
        "best_et",
        "best_loss",
    ]
    print("\t".join(headers))
    for index, row in enumerate(rows, 1):
        print(
            "\t".join(
                [
                    str(index),
                    row["run"],
                    row["model"],
                    row["config"],
                    str(row["last_epoch"]),
                    fmt(row["e200_mean"]),
                    fmt(row["e200_wt"]),
                    fmt(row["e200_tc"]),
                    fmt(row["e200_et"]),
                    fmt(row["e200_loss"]),
                    str(row["best200_epoch"]),
                    fmt(row["best200_mean"]),
                    fmt(row["best200_wt"]),
                    fmt(row["best200_tc"]),
                    fmt(row["best200_et"]),
                    fmt(row["best200_loss"]),
                ]
            )
        )
    print(f"COUNT\t{len(rows)}")


if __name__ == "__main__":
    main()
