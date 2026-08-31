#!/usr/bin/env python3
"""Render the audited >=2-intron summary as a compact portrait LaTeX table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


METHOD_ORDER = {
    "GLASS": 0,
    "random_matched_by_exact_intron_count": 1,
    "lowest_MAPQ_matched_by_exact_intron_count": 2,
    "highest_softclip_fraction_matched_by_exact_intron_count": 3,
}
METHOD_LABEL = {
    "GLASS": "GLASS",
    "random_matched_by_exact_intron_count": "Random",
    "lowest_MAPQ_matched_by_exact_intron_count": "Lowest MAPQ",
    "highest_softclip_fraction_matched_by_exact_intron_count":
        "Highest soft-clipped fraction",
}
BENCHMARK_LABEL = {
    "real_short_read_any_junction_unsupported":
        "A. Real data: short-read non-support",
    "sim_truth_any_junction_mismatch":
        "B. Simulation: source-isoform junction mismatch",
}


def tidy_percent(value):
    return f"{float(value):.2f}"


def render_panel(rows):
    lines = []
    for row in sorted(
        rows,
        key=lambda item: (
            int(item["tolerance_bp"]), METHOD_ORDER[item["method"]]
        ),
    ):
        point = tidy_percent(row["removed_adverse_read_rate_percent"])
        low = tidy_percent(row["removed_adverse_read_interval_low_percent"])
        high = tidy_percent(row["removed_adverse_read_interval_high_percent"])
        read_result = f"{point} ({low}--{high})"
        junction_result = tidy_percent(
            row["removed_adverse_junction_rate_percent"]
        )
        lines.append(
            f'{row["tolerance_bp"]} & {METHOD_LABEL[row["method"]]} & '
            f"{read_result} & {junction_result} \\\\"
        )
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.summary.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    rows = [row for row in rows if row["cohort"] == "multi_ge2"]
    if len(rows) != 24:
        raise RuntimeError(f"Expected 24 >=2-intron rows, found {len(rows)}")

    by_benchmark = {}
    for row in rows:
        by_benchmark.setdefault(row["benchmark"], []).append(row)
    if set(by_benchmark) != set(BENCHMARK_LABEL):
        raise RuntimeError(f"Unexpected benchmarks: {sorted(by_benchmark)}")

    sample_notes = []
    for benchmark in BENCHMARK_LABEL:
        first = by_benchmark[benchmark][0]
        sample_notes.append(
            f'Panel {BENCHMARK_LABEL[benchmark][0]} contained '
            f'{int(first["candidate_reads"]):,} candidate reads; each selector '
            f'removed {int(first["matched_removed_reads"]):,} reads.'
        )

    lines = [
        r"\begingroup",
        r"\color{red}",
        r"\scriptsize",
        r"\linespread{0.96}\selectfont",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.02}",
        r"\begin{longtable}{@{}>{\centering\arraybackslash}p{0.9cm}>{\raggedright\arraybackslash}p{4.0cm}>{\centering\arraybackslash}p{4.3cm}>{\centering\arraybackslash}p{3.0cm}@{}}",
        r"\caption{Intron-count-matched validation among primary multi-intron reads.}\label{tab:matched_budget_multi_intron}\\",
        r"\toprule",
        r"\shortstack{Tol.\\(bp)} & Selector & \shortstack{Reads with $\geq1$\\adverse junction, \%\\(95\% interval)} & \shortstack{Adverse junctions,\\\%} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\caption[]{Intron-count-matched validation among primary multi-intron reads (continued).}\\",
        r"\toprule",
        r"\shortstack{Tol.\\(bp)} & Selector & \shortstack{Reads with $\geq1$\\adverse junction, \%\\(95\% interval)} & \shortstack{Adverse junctions,\\\%} \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{4}{r}{Continued on next page}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for benchmark, panel_label in BENCHMARK_LABEL.items():
        lines.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textbf{{{panel_label}}}}}\\")
        lines.append(r"\addlinespace[1pt]")
        lines.extend(render_panel(by_benchmark[benchmark]))
    lines.extend(
        [
            r"\end{longtable}",
            r"\vspace{-0.6em}",
            r"\noindent\begin{minipage}{0.96\textwidth}",
            r"\scriptsize",
            r"\textit{Notes.} Tol., tolerance window in base pairs. "
            + " ".join(sample_notes)
            + r" All candidates contained at least two introns. Each comparator matched the GLASS removal count separately within every exact intron-count stratum; consequently, the selected read and junction totals were identical across methods. The read-level outcome denotes at least one adverse junction, whereas the junction-level outcome is the fraction of all junctions in the selected reads that were adverse. GLASS intervals are Wilson 95\% intervals. Comparator intervals are empirical 2.5th--97.5th percentiles from 10,000 draws with seed 20260825. Real-data short-read non-support is indirect evidence and is not interpreted as proof of alignment error.",
            r"\end{minipage}",
            r"\endgroup",
            "",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
