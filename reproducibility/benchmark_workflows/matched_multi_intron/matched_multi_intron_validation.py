#!/usr/bin/env python3
"""Intron-count-stratified validation of GLASS removals among multi-intron reads.

The analysis is restricted to mapped primary alignments containing at least two
introns.  Within every exact intron-count stratum, each comparator removes the
same number of reads as GLASS.  This controls both the total removal budget and
the number of junctions (opportunities for an adverse outcome) in the selected
set.

Primary outcome:
  * real: a read has at least one junction without matched short-read support;
  * sim: a read has at least one junction absent from its source isoform.

Secondary outcome:
  * fraction of selected junctions that are unsupported/mismatched.

Both outcomes are evaluated at 0-bp, 5-bp, and 10-bp boundary tolerances.  BAMs
are scanned sequentially and are never modified.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

import numpy as np
import pysam


Candidate = namedtuple(
    "Candidate",
    ["chrom", "junctions", "intron_count", "mapq", "softclip_fraction"],
)


def eligible_primary(read: pysam.AlignedSegment) -> bool:
    return not (
        read.is_unmapped
        or read.is_secondary
        or read.is_supplementary
        or read.cigartuples is None
    )


def aligned_introns(read: pysam.AlignedSegment, chrom: str):
    result = []
    ref_pos = read.reference_start
    for op, length in read.cigartuples or []:
        if op == 3:
            result.append((chrom, ref_pos, ref_pos + length))
            ref_pos += length
        elif op in (0, 2, 7, 8):
            ref_pos += length
    return tuple(result)


def softclip_fraction(read: pysam.AlignedSegment) -> float:
    cigar = read.cigartuples or []
    soft = sum(length for op, length in cigar if op == 4)
    inferred = read.infer_read_length()
    if inferred is None or inferred <= 0:
        inferred = sum(length for op, length in cigar if op in (0, 1, 4, 7, 8))
    return 0.0 if not inferred else soft / inferred


def collect_raw_multi_intron_candidates(bam_path: Path, threads: int):
    """Collect read-name candidates using the maximum primary intron count.

    A SAM file should contain only one primary alignment per read.  For the rare
    duplicate-primary name, the record with more introns is retained, with MAPQ
    used as the deterministic tie-breaker.  Filtering to >=2 introns is done
    only after all eligible primary records have been inspected.
    """
    best_by_name = {}
    counts = Counter()
    with pysam.AlignmentFile(str(bam_path), "rb", threads=threads) as bam:
        for read in bam:
            counts["records_total"] += 1
            if not eligible_primary(read):
                counts["records_ineligible"] += 1
                continue
            counts["records_primary_mapped"] += 1
            chrom = bam.get_reference_name(read.reference_id)
            junctions = aligned_introns(read, chrom)
            n_introns = len(junctions)
            if n_introns == 0:
                counts["records_primary_unspliced"] += 1
                continue
            counts["records_primary_spliced"] += 1
            counts[f"records_primary_{min(n_introns, 10)}_introns_capped"] += 1
            current = Candidate(
                chrom=chrom,
                junctions=junctions,
                intron_count=n_introns,
                mapq=int(read.mapping_quality),
                softclip_fraction=softclip_fraction(read),
            )
            previous = best_by_name.get(read.query_name)
            if previous is None or (current.intron_count, current.mapq) > (
                previous.intron_count,
                previous.mapq,
            ):
                if previous is not None:
                    counts["duplicate_primary_names_replaced"] += 1
                best_by_name[read.query_name] = current
            elif previous is not None:
                counts["duplicate_primary_records_not_selected"] += 1

    candidates = {
        name: item for name, item in best_by_name.items() if item.intron_count >= 2
    }
    counts["candidate_spliced_read_names"] = len(best_by_name)
    counts["candidate_multi_intron_read_names"] = len(candidates)
    counts["candidate_multi_intron_junctions"] = sum(
        item.intron_count for item in candidates.values()
    )
    return candidates, counts


def mark_glass_retained(candidate_names, filtered_bam: Path, threads: int):
    retained = set()
    counts = Counter()
    with pysam.AlignmentFile(str(filtered_bam), "rb", threads=threads) as bam:
        for read in bam:
            counts["records_total"] += 1
            if not eligible_primary(read):
                counts["records_ineligible"] += 1
                continue
            counts["records_primary_mapped"] += 1
            if read.query_name not in candidate_names:
                continue
            if any(op == 3 for op, _ in read.cigartuples or []):
                retained.add(read.query_name)
    counts["candidate_names_retained_as_primary_spliced"] = len(retained)
    return retained, counts


def collect_short_read_supported_coordinates(
    short_bam: Path, targets, tolerances, threads: int
):
    """Find candidate junctions supported at each boundary tolerance."""
    tolerances = tuple(sorted(set(tolerances)))
    if not tolerances or tolerances[0] < 0:
        raise ValueError("At least one non-negative tolerance is required")
    max_tolerance = tolerances[-1]
    supported = {tolerance: set() for tolerance in tolerances}
    targets_by_chrom = defaultdict(list)
    for coordinate in targets:
        chrom, start, end = coordinate
        targets_by_chrom[chrom].append((start, end, coordinate))
    target_starts = {}
    for chrom, entries in targets_by_chrom.items():
        entries.sort(key=lambda item: (item[0], item[1]))
        target_starts[chrom] = [item[0] for item in entries]

    counts = Counter()
    with pysam.AlignmentFile(str(short_bam), "rb", threads=threads) as bam:
        for read in bam:
            counts["records_total"] += 1
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                continue
            counts["records_primary_mapped"] += 1
            if read.cigartuples is None:
                continue
            chrom = bam.get_reference_name(read.reference_id)
            entries = targets_by_chrom.get(chrom)
            starts = target_starts.get(chrom)
            ref_pos = read.reference_start
            for op, length in read.cigartuples:
                if op == 3:
                    counts["splice_operations"] += 1
                    short_start, short_end = ref_pos, ref_pos + length
                    if entries:
                        left = bisect_left(starts, short_start - max_tolerance)
                        right = bisect_right(starts, short_start + max_tolerance)
                        for target_start, target_end, coordinate in entries[left:right]:
                            distance = max(
                                abs(short_start - target_start),
                                abs(short_end - target_end),
                            )
                            if distance <= max_tolerance:
                                for tolerance in tolerances:
                                    if distance <= tolerance:
                                        supported[tolerance].add(coordinate)
                    ref_pos += length
                elif op in (0, 2, 7, 8):
                    ref_pos += length
    for tolerance in tolerances:
        counts[f"supported_target_coordinates_{tolerance}bp"] = len(
            supported[tolerance]
        )
    return supported, counts


def open_text(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else path.open()


def collect_simulated_isoform_truth(
    read_to_isoform_path: Path, truth_gtf: Path, candidate_names
):
    """Map each candidate read to the introns of its simulated source isoform."""
    read_to_transcript = {}
    counts = Counter()
    with open_text(read_to_isoform_path) as handle:
        for line in handle:
            counts["read_to_isoform_rows"] += 1
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                continue
            qname, transcript_id = fields[0], fields[1]
            if qname in candidate_names:
                read_to_transcript[qname] = transcript_id
    counts["candidate_names_with_source_isoform_id"] = len(read_to_transcript)
    target_transcripts = set(read_to_transcript.values())

    transcript_exons = defaultdict(list)
    transcript_pattern = re.compile(r'transcript_id[ =]"?([^"; ]+)')
    with open_text(truth_gtf) as handle:
        for line in handle:
            counts["truth_gtf_rows"] += 1
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "exon":
                continue
            match = transcript_pattern.search(fields[8])
            if match is None:
                continue
            transcript_id = match.group(1)
            if transcript_id not in target_transcripts:
                continue
            chrom = fields[0]
            start = int(fields[3]) - 1
            end = int(fields[4])
            transcript_exons[transcript_id].append((chrom, start, end))
    counts["source_isoforms_with_exons"] = len(transcript_exons)

    transcript_introns = {}
    for transcript_id, exons in transcript_exons.items():
        exons.sort(key=lambda item: (item[0], item[1], item[2]))
        result = set()
        for left, right in zip(exons, exons[1:]):
            if left[0] == right[0] and right[1] > left[2]:
                result.add((left[0], left[2], right[1]))
        transcript_introns[transcript_id] = result

    truth = {
        qname: transcript_introns[transcript_id]
        for qname, transcript_id in read_to_transcript.items()
        if transcript_id in transcript_introns
    }
    counts["candidate_names_with_evaluable_source_isoform"] = len(truth)
    return truth, counts


def junction_matches(raw_coordinate, truth_coordinates, tolerance: int) -> bool:
    chrom, start, end = raw_coordinate
    for truth_chrom, truth_start, truth_end in truth_coordinates:
        if (
            chrom == truth_chrom
            and abs(start - truth_start) <= tolerance
            and abs(end - truth_end) <= tolerance
        ):
            return True
    return False


def wilson_interval(successes: float, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return float("nan"), float("nan")
    p = successes / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def finite(value):
    return value if math.isfinite(value) else ""


def cohort_names(candidates, cohort):
    if cohort == "multi_ge2":
        return list(candidates)
    if cohort == "exactly_2":
        return [name for name, item in candidates.items() if item.intron_count == 2]
    if cohort == "multi_ge3":
        return [name for name, item in candidates.items() if item.intron_count >= 3]
    raise ValueError(f"Unknown cohort: {cohort}")


def make_row(
    benchmark,
    tolerance,
    cohort,
    method,
    candidates,
    names,
    bad_junction_count,
    selected_n,
    selected_junctions,
    selected_bad_reads,
    interval_low,
    interval_high,
    selected_bad_junctions,
    target_counts,
    selector_details="",
):
    total_n = len(names)
    total_junctions = sum(candidates[name].intron_count for name in names)
    total_bad_reads = sum(bad_junction_count[name] > 0 for name in names)
    total_bad_junctions = sum(bad_junction_count[name] for name in names)
    retained_n = total_n - selected_n
    retained_junctions = total_junctions - selected_junctions
    retained_bad_reads = total_bad_reads - selected_bad_reads
    retained_bad_junctions = total_bad_junctions - selected_bad_junctions

    selected_read_rate = selected_bad_reads / selected_n if selected_n else float("nan")
    total_read_rate = total_bad_reads / total_n if total_n else float("nan")
    retained_read_rate = (
        retained_bad_reads / retained_n if retained_n else float("nan")
    )
    selected_junction_rate = (
        selected_bad_junctions / selected_junctions
        if selected_junctions
        else float("nan")
    )
    total_junction_rate = (
        total_bad_junctions / total_junctions if total_junctions else float("nan")
    )
    retained_junction_rate = (
        retained_bad_junctions / retained_junctions
        if retained_junctions
        else float("nan")
    )
    enrichment = (
        selected_read_rate / total_read_rate if total_read_rate else float("nan")
    )
    capture = (
        selected_bad_reads / total_bad_reads if total_bad_reads else float("nan")
    )

    return {
        "benchmark": benchmark,
        "tolerance_bp": tolerance,
        "cohort": cohort,
        "matching_scheme": "exact_intron_count",
        "method": method,
        "candidate_reads": total_n,
        "candidate_junctions": total_junctions,
        "overall_adverse_reads": total_bad_reads,
        "overall_adverse_read_rate_percent": f"{100.0 * total_read_rate:.4f}",
        "overall_adverse_junctions": total_bad_junctions,
        "overall_adverse_junction_rate_percent": f"{100.0 * total_junction_rate:.4f}",
        "matched_removed_reads": selected_n,
        "matched_removed_junctions": selected_junctions,
        "removed_adverse_reads": f"{selected_bad_reads:.3f}",
        "removed_adverse_read_rate_percent": f"{100.0 * selected_read_rate:.4f}",
        "removed_adverse_read_interval_low_percent": (
            f"{100.0 * interval_low:.4f}" if math.isfinite(interval_low) else ""
        ),
        "removed_adverse_read_interval_high_percent": (
            f"{100.0 * interval_high:.4f}" if math.isfinite(interval_high) else ""
        ),
        "removed_adverse_junctions": f"{selected_bad_junctions:.3f}",
        "removed_adverse_junction_rate_percent": f"{100.0 * selected_junction_rate:.4f}",
        "retained_reads": retained_n,
        "retained_junctions": retained_junctions,
        "retained_adverse_reads": f"{retained_bad_reads:.3f}",
        "retained_adverse_read_rate_percent": (
            f"{100.0 * retained_read_rate:.4f}"
            if math.isfinite(retained_read_rate)
            else ""
        ),
        "retained_adverse_junctions": f"{retained_bad_junctions:.3f}",
        "retained_adverse_junction_rate_percent": (
            f"{100.0 * retained_junction_rate:.4f}"
            if math.isfinite(retained_junction_rate)
            else ""
        ),
        "read_enrichment_vs_all": (
            f"{enrichment:.4f}" if math.isfinite(enrichment) else ""
        ),
        "adverse_reads_captured_percent": (
            f"{100.0 * capture:.4f}" if math.isfinite(capture) else ""
        ),
        "matched_removal_counts_by_intron_count": json.dumps(
            dict(sorted(target_counts.items())), separators=(",", ":")
        ),
        "selector_details": selector_details,
    }


def fixed_glass_row(
    benchmark,
    tolerance,
    cohort,
    candidates,
    names,
    glass_removed,
    bad_junction_count,
    target_counts,
):
    selected = [name for name in names if name in glass_removed]
    selected_n = len(selected)
    selected_junctions = sum(candidates[name].intron_count for name in selected)
    selected_bad_reads = sum(bad_junction_count[name] > 0 for name in selected)
    selected_bad_junctions = sum(bad_junction_count[name] for name in selected)
    low, high = wilson_interval(selected_bad_reads, selected_n)
    return make_row(
        benchmark,
        tolerance,
        cohort,
        "GLASS",
        candidates,
        names,
        bad_junction_count,
        selected_n,
        selected_junctions,
        selected_bad_reads,
        low,
        high,
        selected_bad_junctions,
        target_counts,
    )


def random_matched_row(
    benchmark,
    tolerance,
    cohort,
    candidates,
    names,
    bad_junction_count,
    target_counts,
    rng,
    simulations,
):
    names_by_count = defaultdict(list)
    for name in names:
        names_by_count[candidates[name].intron_count].append(name)
    selected_n = sum(target_counts.values())
    selected_junctions = sum(count * k for count, k in target_counts.items())
    draws = np.zeros(simulations, dtype=np.int64)
    expected_bad_junctions = 0.0
    for intron_count, k in sorted(target_counts.items()):
        stratum_names = names_by_count[intron_count]
        n = len(stratum_names)
        bad_reads = sum(bad_junction_count[name] > 0 for name in stratum_names)
        draws += rng.hypergeometric(bad_reads, n - bad_reads, k, size=simulations)
        bad_junctions = sum(bad_junction_count[name] for name in stratum_names)
        expected_bad_junctions += bad_junctions * (k / n)
    selected_bad_reads = float(draws.mean())
    low_count, high_count = np.quantile(draws, [0.025, 0.975])
    return make_row(
        benchmark,
        tolerance,
        cohort,
        "random_matched_by_exact_intron_count",
        candidates,
        names,
        bad_junction_count,
        selected_n,
        selected_junctions,
        selected_bad_reads,
        low_count / selected_n,
        high_count / selected_n,
        expected_bad_junctions,
        target_counts,
    )


def threshold_matched_row(
    benchmark,
    tolerance,
    cohort,
    method,
    candidates,
    names,
    bad_junction_count,
    target_counts,
    score_getter,
    prefer_low,
    rng,
    simulations,
):
    names_by_count = defaultdict(list)
    for name in names:
        names_by_count[candidates[name].intron_count].append(name)
    selected_n = sum(target_counts.values())
    selected_junctions = sum(count * k for count, k in target_counts.items())
    draws = np.zeros(simulations, dtype=np.int64)
    expected_bad_junctions = 0.0
    details = {}

    for intron_count, k in sorted(target_counts.items()):
        stratum_names = names_by_count[intron_count]
        scores = np.asarray([score_getter(candidates[name]) for name in stratum_names])
        ordered = np.sort(scores)
        threshold = ordered[k - 1] if prefer_low else ordered[-k]
        if prefer_low:
            fixed_mask = scores < threshold
            tie_mask = scores == threshold
        else:
            fixed_mask = scores > threshold
            tie_mask = scores == threshold
        fixed_names = [
            name for name, flag in zip(stratum_names, fixed_mask) if flag
        ]
        tie_names = [name for name, flag in zip(stratum_names, tie_mask) if flag]
        draw_n = k - len(fixed_names)
        if draw_n < 0 or draw_n > len(tie_names):
            raise RuntimeError("Invalid threshold/tie matched selection")

        fixed_bad_reads = sum(
            bad_junction_count[name] > 0 for name in fixed_names
        )
        tie_bad_reads = sum(bad_junction_count[name] > 0 for name in tie_names)
        draws += fixed_bad_reads
        if draw_n:
            draws += rng.hypergeometric(
                tie_bad_reads,
                len(tie_names) - tie_bad_reads,
                draw_n,
                size=simulations,
            )

        fixed_bad_junctions = sum(
            bad_junction_count[name] for name in fixed_names
        )
        tie_bad_junctions = sum(bad_junction_count[name] for name in tie_names)
        expected_bad_junctions += fixed_bad_junctions
        if draw_n:
            expected_bad_junctions += tie_bad_junctions * (
                draw_n / len(tie_names)
            )
        details[str(intron_count)] = {
            "threshold": float(threshold),
            "fixed_n": len(fixed_names),
            "tie_n": len(tie_names),
            "draw_from_tie_n": draw_n,
        }

    selected_bad_reads = float(draws.mean())
    low_count, high_count = np.quantile(draws, [0.025, 0.975])
    return make_row(
        benchmark,
        tolerance,
        cohort,
        method,
        candidates,
        names,
        bad_junction_count,
        selected_n,
        selected_junctions,
        selected_bad_reads,
        low_count / selected_n,
        high_count / selected_n,
        expected_bad_junctions,
        target_counts,
        selector_details=json.dumps(details, separators=(",", ":")),
    )


def evaluate_cohort(
    benchmark,
    tolerance,
    cohort,
    candidates,
    glass_removed,
    bad_junction_count,
    seed,
    simulations,
):
    names = cohort_names(candidates, cohort)
    selected = [name for name in names if name in glass_removed]
    if not selected:
        return [], {
            "cohort": cohort,
            "candidate_reads": len(names),
            "glass_removed_reads": 0,
            "status": "no_glass_removed_reads",
        }
    target_counts = Counter(candidates[name].intron_count for name in selected)
    available_counts = Counter(candidates[name].intron_count for name in names)
    for intron_count, k in target_counts.items():
        if k > available_counts[intron_count]:
            raise RuntimeError("Matched-removal count exceeds available stratum")

    rng = np.random.default_rng(seed)
    rows = [
        fixed_glass_row(
            benchmark,
            tolerance,
            cohort,
            candidates,
            names,
            glass_removed,
            bad_junction_count,
            target_counts,
        ),
        random_matched_row(
            benchmark,
            tolerance,
            cohort,
            candidates,
            names,
            bad_junction_count,
            target_counts,
            rng,
            simulations,
        ),
        threshold_matched_row(
            benchmark,
            tolerance,
            cohort,
            "lowest_MAPQ_matched_by_exact_intron_count",
            candidates,
            names,
            bad_junction_count,
            target_counts,
            lambda item: item.mapq,
            True,
            rng,
            simulations,
        ),
        threshold_matched_row(
            benchmark,
            tolerance,
            cohort,
            "highest_softclip_fraction_matched_by_exact_intron_count",
            candidates,
            names,
            bad_junction_count,
            target_counts,
            lambda item: item.softclip_fraction,
            False,
            rng,
            simulations,
        ),
    ]
    diagnostics = {
        "cohort": cohort,
        "candidate_reads": len(names),
        "candidate_junctions": sum(candidates[name].intron_count for name in names),
        "glass_removed_reads": len(selected),
        "glass_removed_junctions": sum(
            candidates[name].intron_count for name in selected
        ),
        "candidate_counts_by_intron_count": dict(sorted(available_counts.items())),
        "glass_removed_counts_by_intron_count": dict(sorted(target_counts.items())),
        "status": "evaluated",
    }
    return rows, diagnostics


def write_tsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("No result rows were produced")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("real", "sim"), required=True)
    parser.add_argument("--raw-bam", type=Path, required=True)
    parser.add_argument("--glass-bam", type=Path, required=True)
    parser.add_argument("--short-bam", type=Path)
    parser.add_argument("--read-to-isoform", type=Path)
    parser.add_argument("--truth-gtf", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--simulations", type=int, default=10000)
    parser.add_argument("--min-truth-coverage", type=float, default=0.99)
    args = parser.parse_args()

    tolerances = (0, 5, 10)
    cohorts = ("multi_ge2", "exactly_2", "multi_ge3")

    print("[1/4] Collecting raw multi-intron candidates", flush=True)
    candidates, raw_counts = collect_raw_multi_intron_candidates(
        args.raw_bam, args.threads
    )
    if not candidates:
        raise RuntimeError("No primary multi-intron candidates were found")
    print(
        f"candidate multi-intron reads: {len(candidates):,}; "
        f"junctions: {sum(item.intron_count for item in candidates.values()):,}",
        flush=True,
    )

    print("[2/4] Identifying GLASS-removed candidates", flush=True)
    retained, glass_counts = mark_glass_retained(
        set(candidates), args.glass_bam, args.threads
    )
    glass_removed = set(candidates) - retained
    print(
        f"GLASS removed multi-intron reads: {len(glass_removed):,} "
        f"({100.0 * len(glass_removed) / len(candidates):.4f}%)",
        flush=True,
    )

    rows = []
    evidence_counts = Counter()
    cohort_diagnostics = []
    if args.mode == "real":
        if args.short_bam is None:
            parser.error("--short-bam is required in real mode")
        print("[3/4] Scanning matched short-read support", flush=True)
        targets = {
            coordinate
            for item in candidates.values()
            for coordinate in item.junctions
        }
        supported_by_tolerance, evidence_counts = (
            collect_short_read_supported_coordinates(
                args.short_bam, targets, tolerances, args.threads
            )
        )
        for tolerance in tolerances:
            supported = supported_by_tolerance[tolerance]
            bad_junction_count = {
                name: sum(coordinate not in supported for coordinate in item.junctions)
                for name, item in candidates.items()
            }
            for cohort_index, cohort in enumerate(cohorts):
                cohort_rows, cohort_info = evaluate_cohort(
                    "real_short_read_any_junction_unsupported",
                    tolerance,
                    cohort,
                    candidates,
                    glass_removed,
                    bad_junction_count,
                    args.seed + tolerance * 100 + cohort_index,
                    args.simulations,
                )
                rows.extend(cohort_rows)
                cohort_info["tolerance_bp"] = tolerance
                cohort_diagnostics.append(cohort_info)
    else:
        if args.read_to_isoform is None or args.truth_gtf is None:
            parser.error("--read-to-isoform and --truth-gtf are required in sim mode")
        print("[3/4] Loading simulated source-isoform truth", flush=True)
        truth, evidence_counts = collect_simulated_isoform_truth(
            args.read_to_isoform, args.truth_gtf, set(candidates)
        )
        truth_coverage = len(truth) / len(candidates)
        if truth_coverage < args.min_truth_coverage:
            raise RuntimeError(
                f"Source-isoform truth coverage {truth_coverage:.4%} is below "
                f"the required {args.min_truth_coverage:.4%}"
            )
        if len(truth) < len(candidates):
            candidates = {
                name: item for name, item in candidates.items() if name in truth
            }
            glass_removed &= set(candidates)
            print(
                f"restricted to {len(candidates):,} candidates with evaluable truth",
                flush=True,
            )
        for tolerance in tolerances:
            bad_junction_count = {
                name: sum(
                    not junction_matches(coordinate, truth[name], tolerance)
                    for coordinate in item.junctions
                )
                for name, item in candidates.items()
            }
            for cohort_index, cohort in enumerate(cohorts):
                cohort_rows, cohort_info = evaluate_cohort(
                    "sim_truth_any_junction_mismatch",
                    tolerance,
                    cohort,
                    candidates,
                    glass_removed,
                    bad_junction_count,
                    args.seed + tolerance * 100 + cohort_index,
                    args.simulations,
                )
                rows.extend(cohort_rows)
                cohort_info["tolerance_bp"] = tolerance
                cohort_diagnostics.append(cohort_info)

    print("[4/4] Writing results", flush=True)
    write_tsv(args.output, rows)
    diagnostics = {
        "analysis_plan": "ANALYSIS_PLAN.md",
        "mode": args.mode,
        "raw_bam": str(args.raw_bam),
        "glass_bam": str(args.glass_bam),
        "short_bam": str(args.short_bam) if args.short_bam else None,
        "read_to_isoform": str(args.read_to_isoform) if args.read_to_isoform else None,
        "truth_gtf": str(args.truth_gtf) if args.truth_gtf else None,
        "candidate_multi_intron_reads_evaluated": len(candidates),
        "candidate_multi_intron_junctions_evaluated": sum(
            item.intron_count for item in candidates.values()
        ),
        "glass_removed_multi_intron_reads_evaluated": len(glass_removed),
        "glass_removed_fraction_evaluated": len(glass_removed) / len(candidates),
        "seed": args.seed,
        "monte_carlo_draws": args.simulations,
        "tolerances_bp": list(tolerances),
        "cohorts": list(cohorts),
        "raw_scan": dict(raw_counts),
        "glass_scan": dict(glass_counts),
        "evidence_scan": dict(evidence_counts),
        "cohort_evaluations": cohort_diagnostics,
    }
    args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics.write_text(json.dumps(diagnostics, indent=2, sort_keys=True))
    print(f"results: {args.output}", flush=True)
    for row in rows:
        print(
            row["benchmark"],
            row["tolerance_bp"],
            row["cohort"],
            row["method"],
            row["removed_adverse_read_rate_percent"],
            row["removed_adverse_junction_rate_percent"],
            sep="\t",
            flush=True,
        )


if __name__ == "__main__":
    main()
