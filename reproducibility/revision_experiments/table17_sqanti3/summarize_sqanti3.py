#!/usr/bin/env python3
"""Summarize SQANTI3 FSM, NIC, and NNC counts before and after GLASS."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


CATEGORY_MAP = {
    "full-splice_match": "FSM",
    "novel_in_catalog": "NIC",
    "novel_not_in_catalog": "NNC",
}


def count_categories(path: Path) -> tuple[int, Counter[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if "structural_category" not in (reader.fieldnames or ()):
            raise ValueError(f"No structural_category column in {path}")
        counts: Counter[str] = Counter()
        total = 0
        for row in reader:
            total += 1
            category = CATEGORY_MAP.get(row["structural_category"])
            if category:
                counts[category] += 1
    return total, counts


def pct_delta(after: int, before: int) -> str:
    return "" if before == 0 else f"{100.0 * (after - before) / before:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records: dict[tuple[str, str, str], dict[str, tuple[int, Counter[str]]]] = {}
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            prefix = f"{row['sample']}.{row['assembler']}.{row['condition']}"
            path = Path(row["output_dir"]) / f"{prefix}_classification.txt"
            key = (row["sample"], row["species"], row["assembler"])
            records.setdefault(key, {})[row["condition"].lower()] = count_categories(path)

    columns = [
        "sample", "species", "assembler", "total_before", "total_after",
        "FSM_before", "FSM_after", "NIC_before", "NIC_after", "NNC_before",
        "NNC_after", "NNC_delta_pct",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for (sample, species, assembler), conditions in sorted(records.items()):
            if set(conditions) != {"before", "after"}:
                raise RuntimeError(f"Expected before and after for {(sample, species, assembler)}")
            total_before, before = conditions["before"]
            total_after, after = conditions["after"]
            writer.writerow(
                {
                    "sample": sample,
                    "species": species,
                    "assembler": assembler,
                    "total_before": total_before,
                    "total_after": total_after,
                    "FSM_before": before["FSM"],
                    "FSM_after": after["FSM"],
                    "NIC_before": before["NIC"],
                    "NIC_after": after["NIC"],
                    "NNC_before": before["NNC"],
                    "NNC_after": after["NNC"],
                    "NNC_delta_pct": pct_delta(after["NNC"], before["NNC"]),
                }
            )


if __name__ == "__main__":
    main()

