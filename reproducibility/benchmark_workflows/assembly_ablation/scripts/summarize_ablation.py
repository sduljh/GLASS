#!/usr/bin/env python3
"""Summarize the locked ten-dataset assembly ablation without inferential tests."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


METRICS = (
    "exon_precision",
    "exon_sensitivity",
    "intron_precision",
    "intron_sensitivity",
    "intron_chain_precision",
    "intron_chain_sensitivity",
    "intron_chain_f1",
    "transcript_precision",
    "transcript_sensitivity",
    "transcript_f1",
)
PRIMARY_METRICS = (
    "intron_chain_precision",
    "intron_chain_sensitivity",
    "transcript_precision",
    "transcript_sensitivity",
)
ASSEMBLERS = ("StringTie2", "IsoQuant", "Bambu")
CONDITIONS = ("raw", "full_glass", "single_only", "multi_only")
DELTA_FIELDS = (
    "full_minus_raw",
    "single_minus_raw",
    "multi_minus_raw",
    "full_minus_single",
    "full_minus_multi",
    "multi_component_score",
    "single_component_score",
)


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average_rank = (position + 1 + end) / 2.0
        for index in order[position:end]:
            ranks[index] = average_rank
        position = end
    return ranks


def spearman(x_values: list[float], y_values: list[float]) -> float | None:
    if len(x_values) < 2 or len(x_values) != len(y_values):
        return None
    x_ranks = average_ranks(x_values)
    y_ranks = average_ranks(y_values)
    x_mean = mean(x_ranks)
    y_mean = mean(y_ranks)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_ranks, y_ranks))
    x_sum = sum((x - x_mean) ** 2 for x in x_ranks)
    y_sum = sum((y - y_mean) ** 2 for y in y_ranks)
    denominator = (x_sum * y_sum) ** 0.5
    return numerator / denominator if denominator else None


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    results_dir = base / "results"
    metrics_path = results_dir / "assembly_ablation_metrics.tsv"
    dataset_config = read_tsv(base / "config" / "datasets.tsv")
    composition_rows = read_tsv(base / "config" / "removed_composition.tsv")
    metrics_rows = read_tsv(metrics_path)

    dataset_ids = [row["dataset_id"] for row in dataset_config]
    modes = {row["dataset_id"]: row["mode"] for row in dataset_config}
    composition = {row["dataset_id"]: row for row in composition_rows}
    expected_rows = len(dataset_ids) * len(CONDITIONS) * len(ASSEMBLERS)
    observed_keys = {
        (row["dataset_id"], row["assembler"], row["condition"]) for row in metrics_rows
    }
    expected_keys = {
        (dataset, assembler, condition)
        for dataset in dataset_ids
        for assembler in ASSEMBLERS
        for condition in CONDITIONS
    }
    missing_keys = sorted(expected_keys - observed_keys)
    duplicate_count = len(metrics_rows) - len(observed_keys)
    incomplete_rows = [row for row in metrics_rows if row.get("status") != "OK"]
    if missing_keys or duplicate_count or incomplete_rows or len(metrics_rows) != expected_rows:
        raise RuntimeError(
            "Assembly table is incomplete: "
            f"expected={expected_rows}, observed={len(metrics_rows)}, "
            f"missing_keys={len(missing_keys)}, duplicates={duplicate_count}, "
            f"non_OK={len(incomplete_rows)}"
        )

    by_key = {
        (row["dataset_id"], row["assembler"], row["condition"]): row
        for row in metrics_rows
    }
    delta_rows: list[dict[str, object]] = []
    for dataset in dataset_ids:
        for assembler in ASSEMBLERS:
            raw = by_key[(dataset, assembler, "raw")]
            full = by_key[(dataset, assembler, "full_glass")]
            single = by_key[(dataset, assembler, "single_only")]
            multi = by_key[(dataset, assembler, "multi_only")]
            for metric in METRICS:
                values = (raw.get(metric, ""), full.get(metric, ""), single.get(metric, ""), multi.get(metric, ""))
                if any(value == "" for value in values):
                    continue
                raw_value, full_value, single_value, multi_value = map(float, values)
                multi_direct = multi_value - raw_value
                multi_incremental = full_value - single_value
                single_direct = single_value - raw_value
                single_incremental = full_value - multi_value
                delta_rows.append(
                    {
                        "dataset_id": dataset,
                        "mode": modes[dataset],
                        "assembler": assembler,
                        "metric": metric,
                        "raw": f"{raw_value:.4f}",
                        "full_glass": f"{full_value:.4f}",
                        "single_only": f"{single_value:.4f}",
                        "multi_only": f"{multi_value:.4f}",
                        "full_minus_raw": f"{full_value - raw_value:.4f}",
                        "single_minus_raw": f"{single_direct:.4f}",
                        "multi_minus_raw": f"{multi_direct:.4f}",
                        "full_minus_single": f"{multi_incremental:.4f}",
                        "full_minus_multi": f"{single_incremental:.4f}",
                        "multi_component_score": f"{0.5 * (multi_direct + multi_incremental):.4f}",
                        "single_component_score": f"{0.5 * (single_direct + single_incremental):.4f}",
                    }
                )

    delta_fields = [
        "dataset_id", "mode", "assembler", "metric",
        "raw", "full_glass", "single_only", "multi_only", *DELTA_FIELDS,
    ]
    write_tsv(results_dir / "assembly_ablation_deltas.tsv", delta_rows, delta_fields)

    primary_rows = [row for row in delta_rows if row["metric"] in PRIMARY_METRICS]
    write_tsv(results_dir / "primary_pair_contrasts.tsv", primary_rows, delta_fields)

    dataset_summary: list[dict[str, object]] = []
    for dataset in dataset_ids:
        for metric in PRIMARY_METRICS:
            selected = [
                row for row in primary_rows
                if row["dataset_id"] == dataset and row["metric"] == metric
            ]
            if len(selected) != len(ASSEMBLERS):
                raise RuntimeError(f"Expected three assembler rows for {dataset} {metric}")
            output: dict[str, object] = {
                "dataset_id": dataset,
                "mode": modes[dataset],
                "single_in_removed_percent": composition[dataset]["single_in_removed_percent"],
                "multi_in_removed_percent": composition[dataset]["multi_in_removed_percent"],
                "metric": metric,
            }
            for field in ("raw", "full_glass", "single_only", "multi_only", *DELTA_FIELDS):
                output[field] = f"{mean(float(row[field]) for row in selected):.4f}"
            dataset_summary.append(output)

    dataset_fields = [
        "dataset_id", "mode", "single_in_removed_percent", "multi_in_removed_percent", "metric",
        "raw", "full_glass", "single_only", "multi_only", *DELTA_FIELDS,
    ]
    write_tsv(results_dir / "dataset_component_summary.tsv", dataset_summary, dataset_fields)

    iclp_pairs = [row for row in primary_rows if row["metric"] == "intron_chain_precision"]
    icls_datasets = [row for row in dataset_summary if row["metric"] == "intron_chain_sensitivity"]
    iclp_datasets = [row for row in dataset_summary if row["metric"] == "intron_chain_precision"]

    pair_counts = Counter()
    for row in iclp_pairs:
        pair_counts["multi_direct_positive"] += float(row["multi_minus_raw"]) > 0
        pair_counts["multi_incremental_positive"] += float(row["full_minus_single"]) > 0
        pair_counts["single_direct_positive"] += float(row["single_minus_raw"]) > 0
        pair_counts["single_incremental_positive"] += float(row["full_minus_multi"]) > 0

    dataset_counts = Counter()
    for row in iclp_datasets:
        dataset_counts["multi_direct_positive"] += float(row["multi_minus_raw"]) > 0
        dataset_counts["multi_incremental_positive"] += float(row["full_minus_single"]) > 0
        dataset_counts["single_direct_positive"] += float(row["single_minus_raw"]) > 0
        dataset_counts["single_incremental_positive"] += float(row["full_minus_multi"]) > 0
    for row in icls_datasets:
        dataset_counts["multi_direct_material_loss"] += float(row["multi_minus_raw"]) < -0.5
        dataset_counts["multi_incremental_material_loss"] += float(row["full_minus_single"]) < -0.5

    median_multi_score = median(float(row["multi_component_score"]) for row in iclp_pairs)
    median_single_score = median(float(row["single_component_score"]) for row in iclp_pairs)
    reproducible_multi = (
        pair_counts["multi_direct_positive"] >= 20
        and pair_counts["multi_incremental_positive"] >= 20
        and dataset_counts["multi_direct_positive"] >= 7
        and dataset_counts["multi_incremental_positive"] >= 7
        and dataset_counts["multi_direct_material_loss"] < 5
        and dataset_counts["multi_incremental_material_loss"] < 5
    )
    broadly_positive_single = (
        pair_counts["single_direct_positive"] >= 20
        and pair_counts["single_incremental_positive"] >= 20
        and dataset_counts["single_direct_positive"] >= 7
        and dataset_counts["single_incremental_positive"] >= 7
    )
    single_dominated = (
        not reproducible_multi
        and broadly_positive_single
        and median_single_score > 0
        and median_multi_score < 0.5 * median_single_score
    )
    if reproducible_multi:
        verdict = "reproducible_multi_intron_contribution"
    elif single_dominated:
        verdict = "single_intron_dominated"
    else:
        verdict = "heterogeneous"

    multi_shares = [float(composition[dataset]["multi_in_removed_percent"]) for dataset in dataset_ids]
    dataset_iclp_by_id = {row["dataset_id"]: row for row in iclp_datasets}
    correlations = {}
    for field in ("multi_minus_raw", "full_minus_single", "multi_component_score"):
        value = spearman(
            multi_shares,
            [float(dataset_iclp_by_id[dataset][field]) for dataset in dataset_ids],
        )
        correlations[f"multi_removed_share_vs_mean_iclp_{field}"] = (
            None if value is None else round(value, 6)
        )

    diagnostics = []
    for dataset in dataset_ids:
        path = results_dir / "preparation" / dataset / "diagnostics.json"
        diagnostics.append(json.loads(path.read_text()))

    audit = {
        "analysis_status": "exploratory_extension_locked_before_new_outcomes",
        "analysis_plan": "ANALYSIS_PLAN.md",
        "expected_assembly_rows": expected_rows,
        "observed_assembly_rows": len(metrics_rows),
        "all_assemblies_complete": True,
        "dataset_count": len(dataset_ids),
        "assembler_count": len(ASSEMBLERS),
        "pair_count": len(iclp_pairs),
        "locked_thresholds": {
            "positive_pairs_required_per_contrast": 20,
            "positive_datasets_required_per_contrast": 7,
            "material_icls_loss_threshold_percentage_points": -0.5,
            "maximum_datasets_with_material_loss_for_reproducible_multi": 4,
            "single_dominated_multi_to_single_median_score_ratio": 0.5,
        },
        "iclp_positive_pair_counts_out_of_30": dict(sorted(pair_counts.items())),
        "dataset_counts_out_of_10": dict(sorted(dataset_counts.items())),
        "median_iclp_component_scores": {
            "multi_intron": round(median_multi_score, 6),
            "single_intron": round(median_single_score, 6),
        },
        "exploratory_spearman_correlations": correlations,
        "locked_rule_verdict": verdict,
        "preparation_diagnostics": diagnostics,
    }
    audit_path = results_dir / "assembly_ablation_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(delta_rows)} delta rows")
    print(f"locked-rule verdict: {verdict}")
    print(json.dumps(audit["iclp_positive_pair_counts_out_of_30"], sort_keys=True))


if __name__ == "__main__":
    main()
