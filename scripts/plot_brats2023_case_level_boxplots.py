#!/usr/bin/env python3
"""Create publication-ready case-level boxplots for the BraTS 2023 comparison.

The visual design, validation, descriptive statistics, and paired Wilcoxon
analysis are shared with the BraTS 2020 figure so the two dataset figures are
directly comparable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import plot_brats2020_case_level_boxplots as boxplots


METHODS = (
    boxplots.Method("unet", "U-Net", "U-Net", 89.43, 6.88),
    boxplots.Method("resunet", "ResU-Net", "U-Net", 90.11, 5.60),
    boxplots.Method("attention_unet", "Attention U-Net", "U-Net", 89.70, 5.02),
    boxplots.Method("vt_unet", "VT-UNet", "Transformer", 89.33, 6.52),
    boxplots.Method("transbts", "TransBTS", "Transformer", 89.72, 6.13),
    boxplots.Method("nestedformer", "NestedFormer", "Transformer", 90.52, 5.27),
    boxplots.Method("segformer3d", "SegFormer3D", "Transformer", 89.16, 5.39),
    boxplots.Method("slim_unetr", "Slim UNETR", "Transformer", 89.42, 4.82),
    boxplots.Method("segmamba", "SegMamba", "Mamba", 90.09, 5.84),
    boxplots.Method("segmamba_v2", "SegMamba-V2", "Mamba", 89.94, 6.23),
    boxplots.Method("nnmamba", "nnMamba", "Mamba", 89.23, 6.31),
    boxplots.Method("dgcmfnet", "DG-CMFNet (Ours)", "Ours", 90.86, 4.58),
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=root / "Paper" / "source_data" / "brats2023_boxplot",
        help="Directory containing one <method>.csv or <method>.json file per method.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "Paper" / "figures" / "brats2023_case_level_boxplots",
        help="Output path without a file extension.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # The shared implementation deliberately reads one ordered method tuple so
    # colors, family separators, source-data rows, and statistical comparisons
    # cannot silently drift between the 2020 and 2023 figures.
    boxplots.METHODS = METHODS
    case_ids, data = boxplots.load_and_validate(args.data_dir)
    boxplots.write_csv(
        args.output.with_name(args.output.name + "_source_data.csv"),
        boxplots.source_data_rows(case_ids, data),
    )
    boxplots.write_csv(
        args.output.with_name(args.output.name + "_summary.csv"),
        boxplots.descriptive_statistics(data),
    )
    boxplots.write_csv(
        args.output.with_name(args.output.name + "_wilcoxon.csv"),
        boxplots.paired_statistics(data),
    )
    saved = boxplots.draw_figure(data, args.output, dataset_label="BraTS 2023")
    print(f"Validated {len(METHODS)} methods on {len(case_ids)} identical cases.")
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
