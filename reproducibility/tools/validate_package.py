#!/usr/bin/env python3
"""Perform local completeness, syntax, result, and secret checks."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "README.md",
    "docs/BENCHMARK_INDEX.md",
    "benchmark_workflows/short_read_support/short_read_support_glass_scope.py",
    "benchmark_workflows/sqanti3/run_sqanti3.sh",
    "benchmark_workflows/removed_set_overlap/overlap_removed_reads_junctions.py",
    "benchmark_workflows/annotation_withholding/annotation_withholding_stress_test.py",
    "benchmark_workflows/annotated_junction_guidance/run_pipeline.sh",
    "benchmark_workflows/matched_single_intron/matched_single_intron_validation.py",
    "benchmark_workflows/matched_multi_intron/matched_multi_intron_validation.py",
    "benchmark_workflows/assembly_ablation/scripts/prepare_ablation_bams.py",
    "results/sqanti3/sqanti3_structural_classification.tsv",
    "results/annotated_junction_guidance/annotated_junction_guidance_metrics.tsv",
    "results/matched_single_intron/matched_budget_single_intron_detailed.tsv",
    "results/matched_multi_intron/matched_budget_multi_intron_detailed.tsv",
    "results/assembly_ablation_all10/assembly_ablation_metrics_public.tsv",
)
SECRET_PATTERNS = (
    re.compile(r"BEGIN (?:RSA |OPENSSH )?PRIVATE KEY"),
    re.compile(r"10\.102\.33\."),
    re.compile(r"(?:CODEX_SSH_PASSWORD|SSH_ASKPASS)\s*="),
    re.compile(r"(?:Lijiahao|Gaoyun)@2025", re.I),
)


def tsv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle, delimiter="\t"))


def main() -> None:
    errors: list[str] = []
    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            errors.append(f"missing required file: {relative}")

    for path in ROOT.rglob("*.py"):
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except SyntaxError as exc:
            errors.append(f"Python syntax error in {path.relative_to(ROOT)}: {exc}")

    text_suffixes = {".py", ".sh", ".md", ".tsv", ".csv", ".R", ".yml", ".json", ".cff", ".txt"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in text_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                errors.append(f"sensitive pattern {pattern.pattern!r} in {path.relative_to(ROOT)}")

    expected_rows = {
        ROOT / "results/sqanti3/sqanti3_structural_classification.tsv": 30,
        ROOT / "results/removed_set_overlap/removed_set_pairwise_overlap.tsv": 160,
        ROOT / "results/annotation_withholding/annotation_withholding_summary.tsv": 2,
        ROOT / "results/annotated_junction_guidance/annotated_junction_guidance_metrics.tsv": 64,
        ROOT / "results/matched_single_intron/matched_budget_single_intron_detailed.tsv": 24,
        ROOT / "results/matched_multi_intron/matched_budget_multi_intron_detailed.tsv": 72,
        ROOT / "results/matched_multi_intron/matched_budget_multi_intron_summary.tsv": 24,
        ROOT / "results/assembly_ablation_all10/assembly_ablation_metrics_public.tsv": 120,
        ROOT / "results/assembly_ablation_all10/assembly_ablation_deltas.tsv": 300,
        ROOT / "results/assembly_ablation_all10/primary_pair_contrasts.tsv": 120,
        ROOT / "results/assembly_ablation_all10/dataset_component_summary.tsv": 40,
    }
    for path, expected in expected_rows.items():
        if path.is_file() and tsv_rows(path) != expected:
            errors.append(f"unexpected row count in {path.relative_to(ROOT)}")

    sqanti3 = ROOT / "results/sqanti3/sqanti3_structural_classification.tsv"
    if sqanti3.is_file():
        with sqanti3.open(newline="", encoding="utf-8") as handle:
            first = next(csv.DictReader(handle, delimiter="\t"))
        expected = {"total_before": "91446", "NNC_before": "22334", "NNC_after": "20334"}
        if any(first.get(key) != value for key, value in expected.items()):
            errors.append("SQANTI3 sentinel values do not match the packaged result")

    benchmark_root = ROOT / "benchmark_workflows"
    for path in benchmark_root.rglob("*"):
        if not path.is_file() or path.suffix not in text_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if "/storage/lijiahao" in text or "/home/lijiahao" in text:
            errors.append(f"site-specific path remains in {path.relative_to(ROOT)}")

    for directory in benchmark_root.iterdir():
        if directory.is_dir() and not (directory / "README.md").is_file():
            errors.append(f"missing experiment README: {directory.relative_to(ROOT)}")

    scheduler_files = list(ROOT.rglob("*.sbatch"))
    if scheduler_files:
        errors.append("scheduler-specific .sbatch files are present")

    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print(f"- {error}")
        sys.exit(1)
    print("VALIDATION PASSED")


if __name__ == "__main__":
    main()
