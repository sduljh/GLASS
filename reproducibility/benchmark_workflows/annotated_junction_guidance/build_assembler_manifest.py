#!/usr/bin/env python3
"""Expand each guided-alignment sample into before/after assembler rows."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    with args.samples.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            for condition, bam_key in (
                ("AnnotatedJunc", "guided_bam"),
                ("AnnotatedJunc+GLASS", "glass_bam"),
            ):
                rows.append(
                    {
                        "sample_id": row["sample_id"],
                        "species": row["species"],
                        "ref_gtf": row["ref_gtf"],
                        "ref_fa": row["ref_fa"],
                        "condition": condition,
                        "bam": row[bam_key],
                        "sample_outdir": row["sample_outdir"],
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["sample_id", "species", "ref_gtf", "ref_fa", "condition", "bam", "sample_outdir"]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
