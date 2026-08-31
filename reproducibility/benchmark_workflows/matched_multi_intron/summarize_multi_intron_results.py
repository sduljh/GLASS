#!/usr/bin/env python3
"""Combine and audit the real/simulation multi-intron validation outputs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


METHODS = (
    "GLASS",
    "random_matched_by_exact_intron_count",
    "lowest_MAPQ_matched_by_exact_intron_count",
    "highest_softclip_fraction_matched_by_exact_intron_count",
)
TOLERANCES = (0, 5, 10)
COHORTS = ("multi_ge2", "exactly_2", "multi_ge3")


def read_rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_rows(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def as_float(row, field):
    value = row[field]
    return float(value) if value != "" else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--combined", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()

    rows = read_rows(args.real) + read_rows(args.sim)
    if not rows:
        raise RuntimeError("No result rows found")
    write_rows(args.combined, rows)

    groups = defaultdict(list)
    for row in rows:
        key = (row["benchmark"], int(row["tolerance_bp"]), row["cohort"])
        groups[key].append(row)

    audit = {
        "row_count": len(rows),
        "group_count": len(groups),
        "missing_or_incomplete_groups": [],
        "matched_budget_failures": [],
        "monotonicity_failures": [],
        "glass_rank": [],
        "read_interval_separation": [],
    }
    for key, group in sorted(groups.items()):
        methods = {row["method"] for row in group}
        if methods != set(METHODS):
            audit["missing_or_incomplete_groups"].append(
                {"group": key, "methods": sorted(methods)}
            )
        for field in (
            "candidate_reads",
            "candidate_junctions",
            "matched_removed_reads",
            "matched_removed_junctions",
            "matched_removal_counts_by_intron_count",
        ):
            values = {row[field] for row in group}
            if len(values) != 1:
                audit["matched_budget_failures"].append(
                    {"group": key, "field": field, "values": sorted(values)}
                )
        for outcome in (
            "removed_adverse_read_rate_percent",
            "removed_adverse_junction_rate_percent",
        ):
            ranked = sorted(
                ((as_float(row, outcome), row["method"]) for row in group),
                reverse=True,
            )
            glass_position = next(
                index + 1 for index, (_, method) in enumerate(ranked) if method == "GLASS"
            )
            glass_rate = next(value for value, method in ranked if method == "GLASS")
            next_best_rate = max(
                value for value, method in ranked if method != "GLASS"
            )
            audit["glass_rank"].append(
                {
                    "benchmark": key[0],
                    "tolerance_bp": key[1],
                    "cohort": key[2],
                    "outcome": outcome,
                    "rank": glass_position,
                    "top_method": ranked[0][1],
                    "glass_rate": glass_rate,
                    "next_best_rate": next_best_rate,
                    "glass_minus_next_best_percentage_points": (
                        glass_rate - next_best_rate
                    ),
                    "glass_to_next_best_ratio": (
                        glass_rate / next_best_rate if next_best_rate else None
                    ),
                }
            )
        glass_row = next(row for row in group if row["method"] == "GLASS")
        comparator_rows = [row for row in group if row["method"] != "GLASS"]
        glass_low = as_float(
            glass_row, "removed_adverse_read_interval_low_percent"
        )
        comparator_high = max(
            as_float(row, "removed_adverse_read_interval_high_percent")
            for row in comparator_rows
        )
        audit["read_interval_separation"].append(
            {
                "benchmark": key[0],
                "tolerance_bp": key[1],
                "cohort": key[2],
                "glass_interval_low": glass_low,
                "largest_comparator_interval_high": comparator_high,
                "glass_lower_bound_exceeds_all_comparator_upper_bounds": (
                    glass_low > comparator_high
                ),
            }
        )

    by_series = defaultdict(dict)
    for row in rows:
        key = (row["benchmark"], row["cohort"], row["method"])
        by_series[key][int(row["tolerance_bp"])] = row
    for key, series in sorted(by_series.items()):
        if set(series) != set(TOLERANCES):
            continue
        for outcome in (
            "removed_adverse_read_rate_percent",
            "removed_adverse_junction_rate_percent",
        ):
            values = [as_float(series[tolerance], outcome) for tolerance in TOLERANCES]
            if any(left + 1e-9 < right for left, right in zip(values, values[1:])):
                audit["monotonicity_failures"].append(
                    {"series": key, "outcome": outcome, "values": values}
                )

    summary_fields = [
        "benchmark",
        "tolerance_bp",
        "cohort",
        "method",
        "candidate_reads",
        "matched_removed_reads",
        "removed_adverse_read_rate_percent",
        "removed_adverse_read_interval_low_percent",
        "removed_adverse_read_interval_high_percent",
        "removed_adverse_junction_rate_percent",
        "retained_adverse_read_rate_percent",
        "read_enrichment_vs_all",
        "adverse_reads_captured_percent",
    ]
    summary_rows = [row for row in rows if row["cohort"] == "multi_ge2"]
    write_rows(args.summary, summary_rows, summary_fields)

    audit["all_groups_complete"] = not audit["missing_or_incomplete_groups"]
    audit["all_budgets_matched"] = not audit["matched_budget_failures"]
    audit["all_tolerance_series_monotone"] = not audit["monotonicity_failures"]
    audit["glass_ranked_first_everywhere"] = all(
        item["rank"] == 1 for item in audit["glass_rank"]
    )
    audit["glass_read_interval_separated_everywhere"] = all(
        item["glass_lower_bound_exceeds_all_comparator_upper_bounds"]
        for item in audit["read_interval_separation"]
    )
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, indent=2, sort_keys=True))

    if not audit["all_groups_complete"] or not audit["all_budgets_matched"]:
        raise RuntimeError("Structural audit failed; see audit JSON")
    print(json.dumps({key: audit[key] for key in (
        "row_count",
        "group_count",
        "all_groups_complete",
        "all_budgets_matched",
        "all_tolerance_series_monotone",
        "glass_ranked_first_everywhere",
        "glass_read_interval_separated_everywhere",
    )}, indent=2))


if __name__ == "__main__":
    main()
