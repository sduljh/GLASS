#!/usr/bin/env python3
"""Parse gffcompare summaries into the metric table used in the manuscript."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


METRICS = ("NRER", "NRIR", "ICLP", "ICLS", "TPR", "TSR", "AIC", "MIC", "AT", "MT")


def parse_summary(text: str) -> dict[str, int | float]:
    values: dict[str, int | float] = {}
    query = re.search(
        r"Query mRNAs\s*:\s*([0-9,]+).*?\(([0-9,]+) multi-exon transcripts\)",
        text,
        re.S,
    )
    if query:
        values["AT"] = int(query.group(1).replace(",", ""))
        values["AIC"] = int(query.group(2).replace(",", ""))

    for name, pattern in (
        ("MIC", r"Matching intron chains:\s*([0-9,]+)"),
        ("MT", r"Matching transcripts:\s*([0-9,]+)"),
    ):
        match = re.search(pattern, text)
        if match:
            values[name] = int(match.group(1).replace(",", ""))

    for name, pattern in (
        ("NRER", r"Novel exons:\s*[0-9,]+/[0-9,]+\s*\(\s*([0-9.]+)%"),
        ("NRIR", r"Novel introns:\s*[0-9,]+/[0-9,]+\s*\(\s*([0-9.]+)%"),
    ):
        match = re.search(pattern, text)
        if match:
            values[name] = float(match.group(1))

    intron_chain = re.search(r"Intron chain level:\s*([0-9.]+)\s*\|\s*([0-9.]+)", text)
    transcript = re.search(r"Transcript level:\s*([0-9.]+)\s*\|\s*([0-9.]+)", text)
    if intron_chain:
        values["ICLS"] = float(intron_chain.group(1))
        values["ICLP"] = float(intron_chain.group(2))
    if transcript:
        values["TSR"] = float(transcript.group(1))
        values["TPR"] = float(transcript.group(2))
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail unless all ten metrics are present in every summary.",
    )
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    with args.manifest.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"dataset", "input", "assembler", "mode", "summary_file"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
        for source in reader:
            summary = Path(source["summary_file"])
            if not summary.is_file():
                raise FileNotFoundError(summary)
            metrics = parse_summary(summary.read_text(encoding="utf-8", errors="replace"))
            absent = set(METRICS) - set(metrics)
            if args.strict and absent:
                raise RuntimeError(f"Missing metrics in {summary}: {sorted(absent)}")
            row: dict[str, object] = {
                "Dataset": source["dataset"],
                "Input": source["input"],
                "Assembler": source["assembler"],
                "Mode": source["mode"],
            }
            row.update(metrics)
            row["summary_file"] = str(summary)
            rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["Dataset", "Input", "Assembler", "Mode", *METRICS, "summary_file"]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({name: row.get(name, "") for name in columns} for row in rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()

