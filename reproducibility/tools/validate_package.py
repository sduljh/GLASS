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
    "docs/EXPERIMENT_INDEX.md",
    "revision_experiments/table16_short_read_support/short_read_support_glass_scope.py",
    "revision_experiments/table17_sqanti3/run_sqanti3_array.sbatch",
    "revision_experiments/tables18_19_removed_set_overlap/overlap_removed_reads_junctions.py",
    "revision_experiments/table20_annotation_withholding/annotation_withholding_stress_test.py",
    "revision_experiments/table21_annotated_junction_guidance/submit_pipeline.sh",
    "results/table17_sqanti3/sqanti3_table17.tsv",
    "results/table21_annotated_junction_guidance/table21_reported_metrics.tsv",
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

    text_suffixes = {".py", ".sh", ".sbatch", ".md", ".tsv", ".csv", ".R", ".yml"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in text_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                errors.append(f"sensitive pattern {pattern.pattern!r} in {path.relative_to(ROOT)}")

    expected_rows = {
        ROOT / "results/table17_sqanti3/sqanti3_table17.tsv": 30,
        ROOT / "results/tables18_19_overlap/removed_set_pairwise_overlap.tsv": 160,
        ROOT / "results/table20_annotation_withholding/table20_reported_summary.tsv": 2,
        ROOT / "results/table21_annotated_junction_guidance/table21_reported_metrics.tsv": 64,
    }
    for path, expected in expected_rows.items():
        if path.is_file() and tsv_rows(path) != expected:
            errors.append(f"unexpected row count in {path.relative_to(ROOT)}")

    table17 = ROOT / "results/table17_sqanti3/sqanti3_table17.tsv"
    if table17.is_file():
        with table17.open(newline="", encoding="utf-8") as handle:
            first = next(csv.DictReader(handle, delimiter="\t"))
        expected = {"total_before": "91446", "NNC_before": "22334", "NNC_after": "20334"}
        if any(first.get(key) != value for key, value in expected.items()):
            errors.append("Table 17 sentinel values do not match the final SQANTI3 table")

    revision_root = ROOT / "revision_experiments"
    for path in revision_root.rglob("*"):
        if not path.is_file() or path.suffix not in text_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if "/storage/lijiahao" in text or "/home/lijiahao" in text:
            errors.append(f"site-specific path remains in {path.relative_to(ROOT)}")

    for directory in revision_root.iterdir():
        if directory.is_dir() and not (directory / "README.md").is_file():
            errors.append(f"missing experiment README: {directory.relative_to(ROOT)}")

    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print(f"- {error}")
        sys.exit(1)
    print("VALIDATION PASSED")


if __name__ == "__main__":
    main()
