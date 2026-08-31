#!/usr/bin/env python3
"""Matched-budget validation within the single-intron read class.

This analysis asks whether GLASS preferentially removes less reliable reads even
after conditioning on intron count.  It compares the GLASS-selected subset with
three selectors that remove exactly the same number of single-intron reads:

  * random matched removal;
  * lowest-MAPQ removal;
  * highest soft-clipped-fraction removal.

Two independent outcomes are supported, each evaluated at exact, 5-bp, and
10-bp boundary tolerances:

  * real: junction support in a matched short-read BAM;
  * sim: agreement with the known simulated source isoform.

The script scans BAMs sequentially and does not write or modify BAM data.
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
    "Candidate", ["chrom", "start", "end", "mapq", "softclip_fraction"]
)


def eligible_primary(read: pysam.AlignedSegment) -> bool:
    return not (
        read.is_unmapped
        or read.is_secondary
        or read.is_supplementary
        or read.cigartuples is None
    )


def introns(read: pysam.AlignedSegment, chrom: str):
    result = []
    ref_pos = read.reference_start
    for op, length in read.cigartuples or []:
        if op == 3:
            result.append((chrom, ref_pos, ref_pos + length))
            ref_pos += length
        elif op in (0, 2, 7, 8):
            ref_pos += length
    return result


def softclip_fraction(read: pysam.AlignedSegment) -> float:
    cigar = read.cigartuples or []
    soft = sum(length for op, length in cigar if op == 4)
    inferred = read.infer_read_length()
    if inferred is None or inferred <= 0:
        inferred = sum(length for op, length in cigar if op in (0, 1, 4, 7, 8))
    return 0.0 if not inferred else soft / inferred


def collect_raw_single_intron_candidates(bam_path: Path, threads: int):
    """Match Table 14's primary-record/max-intron-count read-name scope."""
    candidates = {}
    disqualified = set()
    counts = Counter()
    with pysam.AlignmentFile(str(bam_path), "rb", threads=threads) as bam:
        for read in bam:
            counts["records_total"] += 1
            if not eligible_primary(read):
                counts["records_ineligible"] += 1
                continue
            counts["records_primary_mapped"] += 1
            chrom = bam.get_reference_name(read.reference_id)
            read_introns = introns(read, chrom)
            n_introns = len(read_introns)
            if n_introns == 0:
                counts["records_primary_unspliced"] += 1
                continue
            counts["records_primary_spliced"] += 1
            qname = read.query_name
            if n_introns > 1:
                counts["records_primary_multi_intron"] += 1
                # Under the SAM specification a read normally has one primary
                # alignment.  Track only the exceptional duplicate-primary names
                # that first appeared as single-intron; retaining every ordinary
                # multi-intron name would waste several GB on large BAMs.
                if qname in candidates:
                    candidates.pop(qname, None)
                    disqualified.add(qname)
                continue
            counts["records_primary_single_intron"] += 1
            if qname in disqualified:
                continue
            start, end = read_introns[0][1], read_introns[0][2]
            current = Candidate(
                chrom=chrom,
                start=start,
                end=end,
                mapq=int(read.mapping_quality),
                softclip_fraction=softclip_fraction(read),
            )
            previous = candidates.get(qname)
            if previous is None or current.mapq > previous.mapq:
                candidates[qname] = current
    counts["candidate_single_intron_read_names"] = len(candidates)
    counts["read_names_disqualified_by_multi_intron_record"] = len(disqualified)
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
    """Find candidate junctions supported at each boundary tolerance.

    Candidate junctions are indexed by chromosome and donor coordinate.  This
    avoids storing every short-read junction while still allowing non-zero
    boundary tolerances to be evaluated symmetrically with the simulation.
    """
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
    counts["candidate_names_with_source_isoform"] = len(read_to_transcript)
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
        qname: transcript_introns.get(transcript_id, set())
        for qname, transcript_id in read_to_transcript.items()
    }
    counts["candidate_names_with_truth_introns"] = sum(bool(x) for x in truth.values())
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


def quantile_interval(samples):
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def row_from_counts(
    benchmark,
    tolerance,
    method,
    selected_n,
    bad_count,
    bad_low,
    bad_high,
    total_n,
    total_bad,
    selector_threshold="",
    threshold_tie_n="",
):
    selected_rate = bad_count / selected_n if selected_n else float("nan")
    overall_rate = total_bad / total_n if total_n else float("nan")
    retained_n = total_n - selected_n
    retained_bad = total_bad - bad_count
    retained_rate = retained_bad / retained_n if retained_n else float("nan")
    enrichment = selected_rate / overall_rate if overall_rate else float("nan")
    capture = bad_count / total_bad if total_bad else float("nan")
    return {
        "benchmark": benchmark,
        "tolerance_bp": tolerance,
        "method": method,
        "candidate_single_intron_reads": total_n,
        "overall_adverse_count": total_bad,
        "matched_removed_reads": selected_n,
        "adverse_count": f"{bad_count:.3f}",
        "adverse_rate_percent": f"{100.0 * selected_rate:.4f}",
        "adverse_rate_ci_low_percent": f"{100.0 * bad_low:.4f}",
        "adverse_rate_ci_high_percent": f"{100.0 * bad_high:.4f}",
        "overall_adverse_rate_percent": f"{100.0 * overall_rate:.4f}",
        "retained_reads_after_selector": retained_n,
        "retained_adverse_count": f"{retained_bad:.3f}",
        "retained_adverse_rate_percent": f"{100.0 * retained_rate:.4f}",
        "enrichment_vs_all": f"{enrichment:.4f}",
        "adverse_capture_percent": f"{100.0 * capture:.4f}",
        "selector_threshold": selector_threshold,
        "threshold_tie_n": threshold_tie_n,
    }


def evaluate_fixed(benchmark, tolerance, method, selected_mask, bad):
    selected_n = int(selected_mask.sum())
    bad_count = int(np.logical_and(selected_mask, bad).sum())
    low, high = wilson_interval(bad_count, selected_n)
    return row_from_counts(
        benchmark,
        tolerance,
        method,
        selected_n,
        bad_count,
        low,
        high,
        len(bad),
        int(bad.sum()),
    )


def evaluate_threshold_with_random_ties(
    benchmark,
    tolerance,
    method,
    scores,
    bad,
    selected_n,
    prefer_low,
    rng,
    simulations,
):
    ordered = np.sort(scores)
    threshold = ordered[selected_n - 1] if prefer_low else ordered[-selected_n]
    if prefer_low:
        fixed = scores < threshold
        tied = scores == threshold
    else:
        fixed = scores > threshold
        tied = scores == threshold
    fixed_n = int(fixed.sum())
    draw_n = selected_n - fixed_n
    tie_n = int(tied.sum())
    if draw_n < 0 or draw_n > tie_n:
        raise RuntimeError("Invalid matched threshold/tie calculation")
    fixed_bad = int(np.logical_and(fixed, bad).sum())
    tie_bad = int(np.logical_and(tied, bad).sum())
    draws = rng.hypergeometric(tie_bad, tie_n - tie_bad, draw_n, size=simulations)
    counts = fixed_bad + draws
    mean_bad = float(counts.mean())
    low_count, high_count = quantile_interval(counts)
    return row_from_counts(
        benchmark,
        tolerance,
        method,
        selected_n,
        mean_bad,
        low_count / selected_n,
        high_count / selected_n,
        len(bad),
        int(bad.sum()),
        selector_threshold=f"{threshold:.8g}",
        threshold_tie_n=tie_n,
    )


def evaluate_random(
    benchmark, tolerance, bad, selected_n, rng, simulations
):
    total_n = len(bad)
    total_bad = int(bad.sum())
    counts = rng.hypergeometric(
        total_bad, total_n - total_bad, selected_n, size=simulations
    )
    mean_bad = float(counts.mean())
    low_count, high_count = quantile_interval(counts)
    return row_from_counts(
        benchmark,
        tolerance,
        "random_matched",
        selected_n,
        mean_bad,
        low_count / selected_n,
        high_count / selected_n,
        total_n,
        total_bad,
    )


def evaluate_all(benchmark, tolerance, candidates, glass_removed, bad, seed, simulations):
    names = list(candidates)
    glass_mask = np.fromiter((name in glass_removed for name in names), dtype=bool)
    mapq = np.fromiter((candidates[name].mapq for name in names), dtype=float)
    softclip = np.fromiter(
        (candidates[name].softclip_fraction for name in names), dtype=float
    )
    bad_array = np.fromiter((bad[name] for name in names), dtype=bool)
    selected_n = int(glass_mask.sum())
    if selected_n <= 0 or selected_n >= len(names):
        raise RuntimeError(
            f"Invalid GLASS matched-removal count {selected_n} for {len(names)} candidates"
        )
    rng = np.random.default_rng(seed)
    rows = [
        evaluate_fixed(benchmark, tolerance, "GLASS", glass_mask, bad_array),
        evaluate_random(
            benchmark, tolerance, bad_array, selected_n, rng, simulations
        ),
        evaluate_threshold_with_random_ties(
            benchmark,
            tolerance,
            "lowest_MAPQ_matched",
            mapq,
            bad_array,
            selected_n,
            True,
            rng,
            simulations,
        ),
        evaluate_threshold_with_random_ties(
            benchmark,
            tolerance,
            "highest_softclip_fraction_matched",
            softclip,
            bad_array,
            selected_n,
            False,
            rng,
            simulations,
        ),
    ]
    return rows


def write_tsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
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
    args = parser.parse_args()

    print("[1/4] Collecting raw single-intron candidates", flush=True)
    candidates, raw_counts = collect_raw_single_intron_candidates(
        args.raw_bam, args.threads
    )
    print(f"candidate single-intron reads: {len(candidates):,}", flush=True)

    print("[2/4] Identifying GLASS-removed candidates", flush=True)
    retained, glass_counts = mark_glass_retained(
        candidates, args.glass_bam, args.threads
    )
    glass_removed = set(candidates) - retained
    print(
        f"GLASS removed single-intron reads: {len(glass_removed):,} "
        f"({100.0 * len(glass_removed) / len(candidates):.2f}%)",
        flush=True,
    )

    rows = []
    evidence_counts = Counter()
    if args.mode == "real":
        if args.short_bam is None:
            parser.error("--short-bam is required in real mode")
        print("[3/4] Scanning matched short-read support", flush=True)
        targets = {
            (item.chrom, item.start, item.end) for item in candidates.values()
        }
        tolerances = (0, 5, 10)
        supported_by_tolerance, evidence_counts = (
            collect_short_read_supported_coordinates(
                args.short_bam, targets, tolerances, args.threads
            )
        )
        for tolerance in tolerances:
            # Adverse outcome: the read's sole junction lacks short-read support
            # when both boundaries must fall within the specified tolerance.
            supported = supported_by_tolerance[tolerance]
            bad = {
                name: (item.chrom, item.start, item.end) not in supported
                for name, item in candidates.items()
            }
            rows.extend(
                evaluate_all(
                    "real_short_read_unsupported",
                    tolerance,
                    candidates,
                    glass_removed,
                    bad,
                    args.seed + tolerance,
                    args.simulations,
                )
            )
    else:
        if args.read_to_isoform is None or args.truth_gtf is None:
            parser.error("--read-to-isoform and --truth-gtf are required in sim mode")
        print("[3/4] Loading simulated source-isoform truth", flush=True)
        truth, evidence_counts = collect_simulated_isoform_truth(
            args.read_to_isoform, args.truth_gtf, candidates
        )
        for tolerance in (0, 5, 10):
            # Adverse outcome: sole raw junction is absent from the truth alignment.
            bad = {}
            for name, item in candidates.items():
                raw_coordinate = (item.chrom, item.start, item.end)
                bad[name] = not junction_matches(
                    raw_coordinate, truth.get(name, ()), tolerance
                )
            rows.extend(
                evaluate_all(
                    "sim_truth_junction_mismatch",
                    tolerance,
                    candidates,
                    glass_removed,
                    bad,
                    args.seed + tolerance,
                    args.simulations,
                )
            )

    print("[4/4] Writing results", flush=True)
    write_tsv(args.output, rows)
    diagnostics = {
        "mode": args.mode,
        "raw_bam": str(args.raw_bam),
        "glass_bam": str(args.glass_bam),
        "short_bam": str(args.short_bam) if args.short_bam else None,
        "read_to_isoform": str(args.read_to_isoform) if args.read_to_isoform else None,
        "truth_gtf": str(args.truth_gtf) if args.truth_gtf else None,
        "candidate_single_intron_reads": len(candidates),
        "glass_removed_single_intron_reads": len(glass_removed),
        "glass_removed_single_intron_fraction": len(glass_removed) / len(candidates),
        "seed": args.seed,
        "monte_carlo_draws": args.simulations,
        "raw_scan": dict(raw_counts),
        "glass_scan": dict(glass_counts),
        "evidence_scan": dict(evidence_counts),
    }
    args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics.write_text(json.dumps(diagnostics, indent=2, sort_keys=True))
    print(f"results: {args.output}", flush=True)
    for row in rows:
        print("\t".join(str(row[key]) for key in row), flush=True)


if __name__ == "__main__":
    main()
