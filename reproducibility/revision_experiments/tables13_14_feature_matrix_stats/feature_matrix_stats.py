#!/usr/bin/env python3
"""Compute read-level Label 0 and intron-count summaries from GLASS features."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path


def load_features(glass_code: Path, bam: Path, gtf: Path | None):
    code = glass_code.resolve()
    sys.path.insert(0, str(code))
    old_cwd = Path.cwd()
    os.chdir(code)
    try:
        if gtf is None:
            from align_compute import test_preprocess

            feature_df, _ = test_preprocess(str(bam))
        else:
            from align_compute import train_preprocess
            from anno_process import process_junction

            junction_df = process_junction(str(gtf))
            feature_df, _ = train_preprocess(str(bam), junction_df)
    finally:
        os.chdir(old_cwd)
    required = {"read_id", "read_id2_intron_number"}
    missing = required - set(feature_df.columns)
    if missing:
        raise RuntimeError(f"GLASS feature matrix is missing columns: {sorted(missing)}")
    return feature_df


def intron_bin(value: object) -> str:
    count = int(value)
    if count == 1:
        return "1"
    if count == 2:
        return "2"
    return ">=3"


def write_rows(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def label0(args: argparse.Namespace) -> None:
    features = load_features(args.glass_code, args.bam, args.gtf)
    if "label" not in features.columns:
        raise RuntimeError("Training feature matrix does not contain the read label")
    features = features.copy()
    features["intron_bin"] = features["read_id2_intron_number"].map(intron_bin)
    rows = []
    for group in ("1", "2", ">=3", "all"):
        subset = features if group == "all" else features[features["intron_bin"] == group]
        total = len(subset)
        n0 = int((subset["label"] == 0).sum())
        rows.append(
            {
                "dataset": args.dataset,
                "intron_count_group": group,
                "read_count": total,
                "label0_count": n0,
                "label0_percent": f"{(0.0 if total == 0 else 100.0 * n0 / total):.4f}",
            }
        )
    write_rows(
        args.output,
        rows,
        ["dataset", "intron_count_group", "read_count", "label0_count", "label0_percent"],
    )


def compare(args: argparse.Namespace) -> None:
    raw = load_features(args.glass_code, args.raw_bam, None).copy()
    filtered = load_features(args.glass_code, args.filtered_bam, None).copy()
    raw["intron_bin"] = raw["read_id2_intron_number"].map(intron_bin)
    filtered_ids = set(filtered["read_id"])
    retained = raw[raw["read_id"].isin(filtered_ids)]
    removed = raw[~raw["read_id"].isin(filtered_ids)]
    rows = []
    for category, frame in (("raw", raw), ("retained", retained), ("removed", removed)):
        for group in ("1", "2", ">=3", "all"):
            subset = frame if group == "all" else frame[frame["intron_bin"] == group]
            denominator = len(raw if group == "all" else raw[raw["intron_bin"] == group])
            rows.append(
                {
                    "dataset": args.dataset,
                    "category": category,
                    "intron_count_group": group,
                    "read_count": len(subset),
                    "percent_of_corresponding_raw_group": f"{(0.0 if denominator == 0 else 100.0 * len(subset) / denominator):.4f}",
                }
            )
    write_rows(
        args.output,
        rows,
        ["dataset", "category", "intron_count_group", "read_count", "percent_of_corresponding_raw_group"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("label0")
    p.add_argument("--glass-code", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--bam", type=Path, required=True)
    p.add_argument("--gtf", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=label0)

    p = sub.add_parser("compare")
    p.add_argument("--glass-code", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--raw-bam", type=Path, required=True)
    p.add_argument("--filtered-bam", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

