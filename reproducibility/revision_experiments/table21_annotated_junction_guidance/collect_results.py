#!/usr/bin/env python3
"""Collect gffcompare metrics and paired GLASS effects for the experiment."""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean


LOWER_IS_BETTER = {"NRER", "NRIR"}
HIGHER_IS_BETTER = {"ICLP", "ICLS", "TPR", "TSR", "MIC", "MT"}
METRICS = ("NRER", "NRIR", "ICLP", "ICLS", "TPR", "TSR", "AIC", "MIC", "AT", "MT")
ASSEMBLER_ORDER = {"IsoQuant": 0, "Bambu": 1, "StringTie2": 2, "StringTie3": 3}
CONDITION_ORDER = {"AnnotatedJunc": 0, "AnnotatedJunc+GLASS": 1}


def parse_summary(text):
    values = {}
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


def write_tsv(path, rows, columns):
    with path.open("wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({column: row.get(column, "") for column in columns} for row in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--samples", nargs="+", default=None)
    parser.add_argument("--expected-rows", type=int, default=10 * 2 * 4)
    args = parser.parse_args()
    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    merged = []
    for summary in sorted(results_root.rglob("*.gffcompare.summary.txt")):
        parts = summary.relative_to(results_root).parts
        if len(parts) < 5 or parts[1] != "assemblies":
            continue
        sample, assembler, condition = parts[0], parts[2], parts[3]
        if args.samples is not None and sample not in args.samples:
            continue
        text = summary.read_text(encoding="utf-8", errors="replace")
        metrics = parse_summary(text)
        if not metrics:
            continue
        row = {
            "Dataset": sample,
            "Input": condition,
            "Assembler": assembler,
            "Mode": "Free",
            "summary_file": str(summary),
        }
        row.update(metrics)
        rows.append(row)
        merged.append(f"===== {summary} =====\n{text.rstrip()}\n")

    rows.sort(
        key=lambda row: (
            row["Dataset"],
            CONDITION_ORDER.get(row["Input"], 99),
            ASSEMBLER_ORDER.get(row["Assembler"], 99),
        )
    )
    expected_rows = args.expected_rows
    if len(rows) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} metric rows, found {len(rows)}")

    metric_columns = ["Dataset", "Input", "Assembler", "Mode", *METRICS, "summary_file"]
    write_tsv(output_dir / "annotated_junction_guidance_metrics.tsv", rows, metric_columns)
    (output_dir / "annotated_junction_guidance_gffcompare_summaries.txt").write_text(
        "\n".join(merged), encoding="utf-8"
    )

    indexed = {(row["Dataset"], row["Assembler"], row["Input"]): row for row in rows}
    delta_rows = []
    for sample in sorted({row["Dataset"] for row in rows}):
        for assembler in sorted(ASSEMBLER_ORDER, key=ASSEMBLER_ORDER.get):
            before = indexed[(sample, assembler, "AnnotatedJunc")]
            after = indexed[(sample, assembler, "AnnotatedJunc+GLASS")]
            delta = {"Dataset": sample, "Assembler": assembler}
            for metric in METRICS:
                if metric in before and metric in after:
                    delta[f"{metric}_before"] = before[metric]
                    delta[f"{metric}_after"] = after[metric]
                    delta[f"{metric}_delta"] = after[metric] - before[metric]
            delta_rows.append(delta)

    delta_columns = ["Dataset", "Assembler"]
    for metric in METRICS:
        delta_columns.extend((f"{metric}_before", f"{metric}_after", f"{metric}_delta"))
    write_tsv(output_dir / "annotated_junction_guidance_deltas.tsv", delta_rows, delta_columns)

    summary_rows = []
    for metric in METRICS:
        deltas = [row[f"{metric}_delta"] for row in delta_rows if f"{metric}_delta" in row]
        if not deltas:
            continue
        improved = None
        if metric in LOWER_IS_BETTER:
            improved = sum(value < 0 for value in deltas)
        elif metric in HIGHER_IS_BETTER:
            improved = sum(value > 0 for value in deltas)
        summary_rows.append(
            {
                "Metric": metric,
                "N_pairs": len(deltas),
                "Mean_delta_after_minus_before": f"{mean(deltas):.4f}",
                "Min_delta": f"{min(deltas):.4f}",
                "Max_delta": f"{max(deltas):.4f}",
                "N_pairs_improved": "" if improved is None else improved,
            }
        )
    write_tsv(
        output_dir / "annotated_junction_guidance_summary.tsv",
        summary_rows,
        ("Metric", "N_pairs", "Mean_delta_after_minus_before", "Min_delta", "Max_delta", "N_pairs_improved"),
    )
    print(f"[DONE] collected {len(rows)} metric rows and {len(delta_rows)} paired comparisons")


if __name__ == "__main__":
    main()
