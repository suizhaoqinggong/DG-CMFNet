from __future__ import annotations

import json
import re
from pathlib import Path


def toml_field(text: str, section: str, key: str, default: str = "") -> str:
    match = re.search(rf"\[{re.escape(section)}\]([\s\S]*?)(?:\n\[|\Z)", text)
    if not match:
        return default
    body = match.group(1)
    value = re.search(rf"^{re.escape(key)}\s*=\s*(.+)$", body, flags=re.MULTILINE)
    if not value:
        return default
    raw = value.group(1).strip()
    if raw.startswith('"') and raw.endswith('"'):
        return raw[1:-1]
    return raw


def fg_gim_state(text: str) -> str:
    match = re.search(r"\[model\]([\s\S]*?)(?:\n\[|\Z)", text)
    if not match:
        return "unknown"
    body = match.group(1)
    stages = re.search(r"^fg_gim_stages\s*=\s*\[([\s\S]*?)\]", body, flags=re.MULTILINE)
    if not stages:
        return "unset"
    return "on" if re.search(r"\d", stages.group(1)) else "off"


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

        records = [
            json.loads(line)
            for line in metrics.read_text().splitlines()
            if line.strip()
        ]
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
        best_all = max(records, key=lambda record: record["val"]["brats_dice_mean"])

        rows.append(
            {
                "run": str(run_dir),
                "mtime": run_dir.stat().st_mtime,
                "epochs": len(records),
                "last_epoch": int(records[-1].get("epoch", len(records))),
                "model": toml_field(snapshot_text, "model", "name", "?"),
                "device": toml_field(snapshot_text, "trainer", "device", "?"),
                "decoder": toml_field(snapshot_text, "model", "decoder_type", ""),
                "use_cg_gfm": toml_field(snapshot_text, "model", "use_cg_gfm", ""),
                "fg_gim": fg_gim_state(snapshot_text),
                "epoch200_val": e200["val"],
                "epoch200_train": e200["train"],
                "best200_epoch": int(best200["epoch"]),
                "best200_val": best200["val"],
                "best_all_epoch": int(best_all["epoch"]),
                "best_all_val": best_all["val"],
            }
        )

    rows.sort(key=lambda row: row["mtime"], reverse=True)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
