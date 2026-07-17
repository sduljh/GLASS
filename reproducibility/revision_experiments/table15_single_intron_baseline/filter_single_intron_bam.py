#!/usr/bin/env python3
"""Remove query names represented by a usable single-intron spliced alignment."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import pysam


def representative_features(glass_code: Path, bam: Path):
    code = glass_code.resolve()
    sys.path.insert(0, str(code))
    old_cwd = Path.cwd()
    os.chdir(code)
    try:
        from align_compute import test_preprocess

        feature_df, _ = test_preprocess(str(bam))
    finally:
        os.chdir(old_cwd)
    return feature_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--glass-code", type=Path, required=True)
    parser.add_argument("--input-bam", type=Path, required=True)
    parser.add_argument("--output-bam", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    features = representative_features(args.glass_code, args.input_bam)
    required = {"read_id", "read_id2_intron_number"}
    missing = required - set(features.columns)
    if missing:
        raise RuntimeError(f"GLASS feature matrix is missing columns: {sorted(missing)}")
    usable_names = set(features["read_id"])
    removed_names = set(features.loc[features["read_id2_intron_number"] == 1, "read_id"])

    args.output_bam.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    removed_records = 0
    with pysam.AlignmentFile(str(args.input_bam), "rb") as src:
        with pysam.AlignmentFile(str(args.output_bam), "wb", template=src) as dst:
            for read in src:
                if read.query_name in removed_names:
                    removed_records += 1
                    continue
                dst.write(read)
                written += 1

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("metric", "value"))
        writer.writerows(
            (
                ("usable_spliced_query_names", len(usable_names)),
                ("removed_single_intron_query_names", len(removed_names)),
                ("removed_bam_records", removed_records),
                ("written_bam_records", written),
            )
        )


if __name__ == "__main__":
    main()
