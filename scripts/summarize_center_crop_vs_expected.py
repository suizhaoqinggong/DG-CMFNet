"""Summarize center-crop comparison.csv and check Dice against expected table values."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _pct(value: float) -> float:
    """Convert fraction dice (0-1) to percent if needed."""
    v = float(value)
    return v * 100.0 if v <= 1.5 else v


def _parse_expected(items: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected entry must be name=mean_dice_pct, got: {item}")
        name, raw = item.split("=", 1)
        out[name.strip()] = float(raw.strip())
    return out


def _load_rows(output_root: Path) -> list[dict[str, str]]:
    path = output_root / "comparison.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing comparison.csv: {path}")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--ours-mean", type=float, default=86.67, help="DG-CMFNet mean Dice (%) reference.")
    parser.add_argument(
        "--expected",
        nargs="*",
        default=[],
        help="Optional name=mean_dice_pct pairs from the current table for consistency checks.",
    )
    parser.add_argument(
        "--dice-tol",
        type=float,
        default=0.05,
        help="Absolute tolerance in Dice percentage points for PASS/FAIL checks.",
    )
    args = parser.parse_args()

    rows = _load_rows(args.output_root)
    expected = _parse_expected(args.expected)

    # Sort by measured mean dice descending.
    parsed: list[dict[str, float | str]] = []
    for row in rows:
        parsed.append(
            {
                "variant": row["variant"],
                "epoch": row.get("checkpoint_epoch", ""),
                "cases": row.get("num_cases", ""),
                "mean_dice": _pct(row["mean_dice_mean"]),
                "wt_dice": _pct(row["wt_dice_mean"]),
                "tc_dice": _pct(row["tc_dice_mean"]),
                "et_dice": _pct(row["et_dice_mean"]),
                "mean_hd95": float(row["mean_hd95_mean"]),
                "wt_hd95": float(row["wt_hd95_mean"]),
                "tc_hd95": float(row["tc_hd95_mean"]),
                "et_hd95": float(row["et_hd95_mean"]),
                "mean_dice_std": _pct(row.get("mean_dice_std", "nan")) if row.get("mean_dice_std") else float("nan"),
                "mean_hd95_std": float(row["mean_hd95_std"]) if row.get("mean_hd95_std") else float("nan"),
                "run_dir": row.get("run_dir", ""),
            }
        )
    parsed.sort(key=lambda r: float(r["mean_dice"]), reverse=True)

    md_lines = [
        "| Method | Dice Mean | Dice WT | Dice TC | Dice ET | HD95 Mean | HD95 WT | HD95 TC | HD95 ET |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| DG-CMFNet (ref) | {_fmt(args.ours_mean)} | — | — | — | — | — | — | — |",
    ]
    for r in parsed:
        md_lines.append(
            "| {variant} | {mean_dice} | {wt_dice} | {tc_dice} | {et_dice} | "
            "{mean_hd95} | {wt_hd95} | {tc_hd95} | {et_hd95} |".format(
                variant=r["variant"],
                mean_dice=_fmt(float(r["mean_dice"])),
                wt_dice=_fmt(float(r["wt_dice"])),
                tc_dice=_fmt(float(r["tc_dice"])),
                et_dice=_fmt(float(r["et_dice"])),
                mean_hd95=_fmt(float(r["mean_hd95"])),
                wt_hd95=_fmt(float(r["wt_hd95"])),
                tc_hd95=_fmt(float(r["tc_hd95"])),
                et_hd95=_fmt(float(r["et_hd95"])),
            )
        )
    comparison_md = args.output_root / "comparison.md"
    comparison_md.write_text("\n".join(md_lines) + "\n")

    check_lines = [
        f"# Dice consistency check vs current table (tol=±{args.dice_tol:.2f} pp)",
        "",
        f"Reference DG-CMFNet Mean Dice = {args.ours_mean:.2f}",
        "",
        "| Method | Expected Mean | Measured Mean | Δ | Status | vs Ours |",
        "|---|---:|---:|---:|---|---:|",
    ]
    all_pass = True
    checks: list[dict[str, object]] = []
    for r in parsed:
        name = str(r["variant"])
        measured = float(r["mean_dice"])
        exp = expected.get(name)
        if exp is None:
            status = "NO_EXPECTED"
            delta = float("nan")
            exp_str = "—"
            delta_str = "—"
        else:
            delta = measured - exp
            ok = abs(delta) <= args.dice_tol
            status = "PASS" if ok else "FAIL"
            if not ok:
                all_pass = False
            exp_str = _fmt(exp)
            delta_str = f"{delta:+.2f}"
        vs_ours = measured - args.ours_mean
        check_lines.append(
            f"| {name} | {exp_str} | {_fmt(measured)} | {delta_str} | {status} | {vs_ours:+.2f} |"
        )
        checks.append(
            {
                "variant": name,
                "expected_mean": exp,
                "measured_mean": measured,
                "delta": None if exp is None else delta,
                "status": status,
                "vs_ours": vs_ours,
                "mean_hd95": float(r["mean_hd95"]),
            }
        )

    check_lines.extend(
        [
            "",
            f"Overall dice check: {'ALL PASS' if all_pass and expected else 'SEE STATUS COLUMN'}",
            "",
            "Notes:",
            "- Evaluation: training-style center crop 128³ (same protocol as BraTS2020 ablation table).",
            "- Metrics: WT/TC/ET Dice (%) and HD95 (mm).",
            f"- Dice tolerance for table consistency: ±{args.dice_tol:.2f} percentage points.",
        ]
    )
    dice_check_md = args.output_root / "dice_check.md"
    dice_check_md.write_text("\n".join(check_lines) + "\n")

    payload = {
        "ours_mean": args.ours_mean,
        "dice_tol": args.dice_tol,
        "all_pass": bool(all_pass and expected),
        "rows": parsed,
        "checks": checks,
    }
    (args.output_root / "dice_check.json").write_text(json.dumps(payload, indent=2))

    print("\n" + comparison_md.read_text())
    print(dice_check_md.read_text())
    print(f"Wrote {comparison_md}")
    print(f"Wrote {dice_check_md}")
    print(f"Wrote {args.output_root / 'dice_check.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
