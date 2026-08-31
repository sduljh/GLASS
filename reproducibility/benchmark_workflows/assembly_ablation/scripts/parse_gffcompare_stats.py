#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
from pathlib import Path


LEVELS = {
    "Base level": "base",
    "Exon level": "exon",
    "Intron level": "intron",
    "Intron chain level": "intron_chain",
    "Transcript level": "transcript",
    "Locus level": "locus",
}
ASSEMBLERS = ("StringTie2", "IsoQuant", "Bambu")
CONDITIONS = ("raw", "full_glass", "single_only", "multi_only")


def parse_stats(path: Path) -> dict[str, str]:
    metrics: dict[str, str] = {}
    text = path.read_text(errors="replace")
    for line in text.splitlines():
        stripped = line.strip()
        for label, prefix in LEVELS.items():
            if stripped.startswith(label) and "|" in stripped:
                left, right = stripped.split(":", 1)[1].split("|", 1)
                left_numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", left)
                right_numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", right)
                if left_numbers:
                    metrics[f"{prefix}_sensitivity"] = left_numbers[0]
                if right_numbers:
                    metrics[f"{prefix}_precision"] = right_numbers[0]
        for key, pattern in {
            "matching_intron_chains": r"Matching intron chains:\s*([0-9]+)",
            "matching_transcripts": r"Matching transcripts:\s*([0-9]+)",
            "matching_loci": r"Matching loci:\s*([0-9]+)",
            "query_mrnas": r"Query mRNAs\s*:\s*([0-9]+)",
            "reference_mrnas": r"Reference mRNAs\s*:\s*([0-9]+)",
        }.items():
            match = re.search(pattern, stripped)
            if match:
                metrics[key] = match.group(1)
    return metrics


def f1(precision: str | None, sensitivity: str | None) -> str:
    if precision is None or sensitivity is None:
        return ""
    p, s = float(precision), float(sensitivity)
    return f"{(2 * p * s / (p + s)):.4f}" if p + s else "0.0000"


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    config = base / "config" / "datasets.tsv"
    with config.open(newline="") as handle:
        datasets = list(csv.DictReader(handle, delimiter="\t"))

    rows: list[dict[str, str]] = []
    for dataset in datasets:
        dataset_id = dataset["dataset_id"]
        for condition in CONDITIONS:
            for assembler in ASSEMBLERS:
                out_dir = base / "results" / "assemblies" / dataset_id / condition / assembler
                # gffcompare v0.12.6 on this cluster writes the human-readable
                # statistics report to the exact -o prefix (without .stats).
                stats = out_dir / f"{dataset_id}.{condition}.{assembler}.gffcompare"
                row = {
                    "dataset_id": dataset_id,
                    "mode": dataset["mode"],
                    "condition": condition,
                    "assembler": assembler,
                    "status": "OK" if stats.exists() and stats.stat().st_size else "MISSING",
                    "stats_path": str(stats),
                }
                if row["status"] == "OK":
                    row.update(parse_stats(stats))
                    row["intron_chain_f1"] = f1(row.get("intron_chain_precision"), row.get("intron_chain_sensitivity"))
                    row["transcript_f1"] = f1(row.get("transcript_precision"), row.get("transcript_sensitivity"))
                rows.append(row)

    fixed = ["dataset_id", "mode", "condition", "assembler", "status", "stats_path"]
    metric_keys = sorted({key for row in rows for key in row if key not in fixed})
    output = base / "results" / "assembly_ablation_metrics.tsv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fixed + metric_keys)
        writer.writeheader()
        writer.writerows(rows)

    missing = [row for row in rows if row["status"] != "OK"]
    print(f"wrote {len(rows)} rows to {output}; missing={len(missing)}")
    if missing:
        for row in missing:
            print("MISSING", row["dataset_id"], row["condition"], row["assembler"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
