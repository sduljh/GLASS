#!/usr/bin/env python3
"""Synthetic structural test for summarize_multi_intron_results.py."""

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path


METHODS = (
    "GLASS",
    "random_matched_by_exact_intron_count",
    "lowest_MAPQ_matched_by_exact_intron_count",
    "highest_softclip_fraction_matched_by_exact_intron_count",
)


def make_rows(benchmark):
    rows = []
    for tolerance in (0, 5, 10):
        for cohort in ("multi_ge2", "exactly_2", "multi_ge3"):
            for method_index, method in enumerate(METHODS):
                removed_rate = 80 - tolerance - 15 * method_index
                rows.append(
                    {
                        "benchmark": benchmark,
                        "tolerance_bp": tolerance,
                        "cohort": cohort,
                        "matching_scheme": "exact_intron_count",
                        "method": method,
                        "candidate_reads": 100,
                        "candidate_junctions": 250,
                        "overall_adverse_reads": 40,
                        "overall_adverse_read_rate_percent": 40,
                        "overall_adverse_junctions": 60,
                        "overall_adverse_junction_rate_percent": 24,
                        "matched_removed_reads": 10,
                        "matched_removed_junctions": 25,
                        "removed_adverse_reads": removed_rate / 10,
                        "removed_adverse_read_rate_percent": removed_rate,
                        "removed_adverse_read_interval_low_percent": removed_rate - 5,
                        "removed_adverse_read_interval_high_percent": removed_rate + 5,
                        "removed_adverse_junctions": removed_rate / 4,
                        "removed_adverse_junction_rate_percent": removed_rate,
                        "retained_reads": 90,
                        "retained_junctions": 225,
                        "retained_adverse_reads": 32,
                        "retained_adverse_read_rate_percent": 35.6,
                        "retained_adverse_junctions": 40,
                        "retained_adverse_junction_rate_percent": 17.8,
                        "read_enrichment_vs_all": 2,
                        "adverse_reads_captured_percent": 20,
                        "matched_removal_counts_by_intron_count": '{"2":10}',
                        "selector_details": "",
                    }
                )
    return rows


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    script = Path(__file__).with_name("summarize_multi_intron_results.py")
    renderer = Path(__file__).with_name("render_multi_intron_latex.py")
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        real = root / "real.tsv"
        sim = root / "sim.tsv"
        combined = root / "combined.tsv"
        summary = root / "summary.tsv"
        audit = root / "audit.json"
        latex = root / "table.tex"
        write(real, make_rows("real_short_read_any_junction_unsupported"))
        write(sim, make_rows("sim_truth_any_junction_mismatch"))
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--real",
                str(real),
                "--sim",
                str(sim),
                "--combined",
                str(combined),
                "--summary",
                str(summary),
                "--audit",
                str(audit),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        report = json.loads(audit.read_text())
        assert report["row_count"] == 72
        assert report["group_count"] == 18
        assert report["all_groups_complete"]
        assert report["all_budgets_matched"]
        assert report["all_tolerance_series_monotone"]
        assert report["glass_ranked_first_everywhere"]
        assert report["glass_read_interval_separated_everywhere"]
        assert len(summary.read_text().splitlines()) == 25
        subprocess.run(
            [
                sys.executable,
                str(renderer),
                "--summary",
                str(summary),
                "--output",
                str(latex),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        table_text = latex.read_text()
        assert "Intron-count-matched validation" in table_text
        assert table_text.count("Highest soft-clipped fraction") == 6
    print("synthetic summarizer test: PASS")


if __name__ == "__main__":
    main()
