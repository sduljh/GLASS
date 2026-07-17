#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from typing import Iterable, TextIO, Tuple

import pysam


Junction = Tuple[str, str, int, int]
Coordinate = Tuple[str, int, int]


def open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open()


def glass_strand(read: pysam.AlignedSegment, has_n: bool) -> str:
    """Replicate the strand handling used by GLASS bam_process.py."""
    if not has_n:
        return "."
    if read.has_tag("ts"):
        tag = read.get_tag("ts")
        if tag == "+":
            return "-" if read.is_reverse else "+"
        if tag == "-":
            return "+" if read.is_reverse else "-"
        return tag
    if read.has_tag("XS"):
        tag = read.get_tag("XS")
        if tag == "+":
            return "-" if read.is_reverse else "+"
        if tag == "-":
            return "+" if read.is_reverse else "-"
    return "."


def extract_glass_scope_junctions(
    bam_path: Path, threads: int
) -> tuple[set[Junction], dict[str, int]]:
    """Extract junctions using the record eligibility rules used in Tables 18-19."""
    junctions: set[Junction] = set()
    counts = defaultdict(int)
    with pysam.AlignmentFile(str(bam_path), "rb", threads=threads) as bam:
        for read in bam:
            counts["records_total"] += 1
            if read.is_unmapped:
                counts["records_unmapped"] += 1
                continue
            if read.is_secondary:
                counts["records_secondary"] += 1
                continue
            if read.cigartuples is None:
                counts["records_without_cigar"] += 1
                continue
            has_n = any(op == 3 for op, _ in read.cigartuples)
            strand = glass_strand(read, has_n)
            if strand not in {"+", "-"}:
                counts["records_without_resolved_splice_strand"] += 1
                continue

            counts["records_usable_spliced"] += 1
            if read.is_supplementary:
                counts["records_usable_supplementary"] += 1
            chrom = bam.get_reference_name(read.reference_id)
            ref_pos = read.reference_start
            for op, length in read.cigartuples:
                if op == 3:
                    junctions.add((chrom, strand, ref_pos, ref_pos + length))
                    ref_pos += length
                elif op in (0, 2, 7, 8):
                    ref_pos += length
    counts["unique_junctions"] = len(junctions)
    return junctions, dict(counts)


def transcript_id(attributes: str) -> str:
    for field in attributes.rstrip().split(";"):
        field = field.strip()
        if not field:
            continue
        if field.startswith("transcript_id "):
            return field.split(None, 1)[1].strip().strip('"')
        if field.startswith("transcript_id="):
            return field.split("=", 1)[1].strip().strip('"')
    return ""


def annotation_introns(gtf_path: Path) -> set[Junction]:
    transcripts: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    with open_text(gtf_path) as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "exon":
                continue
            tx_id = transcript_id(fields[8])
            if not tx_id:
                continue
            chrom = fields[0]
            strand = fields[6]
            start = int(fields[3]) - 1
            end = int(fields[4])
            transcripts[(chrom, strand, tx_id)].append((start, end))

    introns: set[Junction] = set()
    for (chrom, strand, _), exons in transcripts.items():
        exons.sort()
        for left, right in zip(exons, exons[1:]):
            intron_start = left[1]
            intron_end = right[0]
            if intron_end > intron_start:
                introns.add((chrom, strand, intron_start, intron_end))
    return introns


def exact_short_read_supported_coordinates(
    bam_path: Path, target_coordinates: set[Coordinate], threads: int
) -> tuple[set[Coordinate], dict[str, int]]:
    """Scan primary mapped short-read records once and retain exact target coordinates."""
    supported: set[Coordinate] = set()
    counts = defaultdict(int)
    with pysam.AlignmentFile(str(bam_path), "rb", threads=threads) as bam:
        for read in bam:
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                continue
            counts["primary_mapped_records"] += 1
            if read.cigartuples is None:
                continue
            chrom = bam.get_reference_name(read.reference_id)
            ref_pos = read.reference_start
            for op, length in read.cigartuples:
                if op == 3:
                    counts["observed_splice_operations"] += 1
                    coordinate = (chrom, ref_pos, ref_pos + length)
                    if coordinate in target_coordinates:
                        supported.add(coordinate)
                    ref_pos += length
                elif op in (0, 2, 7, 8):
                    ref_pos += length
    counts["supported_unique_target_coordinates"] = len(supported)
    return supported, dict(counts)


def percent(numerator: int, denominator: int) -> float:
    return 0.0 if denominator == 0 else 100.0 * numerator / denominator


def write_metrics(path: Path, rows: Iterable[tuple[str, int, float]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["category", "count", "percent"])
        for category, count, pct in rows:
            writer.writerow([category, count, f"{pct:.2f}"])


def write_diagnostics(path: Path, sections: dict[str, dict[str, int]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["section", "metric", "count"])
        for section, metrics in sections.items():
            for metric, count in sorted(metrics.items()):
                writer.writerow([section, metric, count])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-bam", type=Path, required=True)
    parser.add_argument("--filtered-bam", type=Path, required=True)
    parser.add_argument("--short-bam", type=Path, required=True)
    parser.add_argument("--refseq-gtf", type=Path, required=True)
    parser.add_argument("--gencode-gtf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--expected-removed", type=int)
    args = parser.parse_args()

    print("[1/5] Extracting raw long-read junctions", flush=True)
    raw, raw_counts = extract_glass_scope_junctions(args.raw_bam, args.threads)
    print(f"raw unique junctions: {len(raw):,}", flush=True)

    print("[2/5] Extracting GLASS-filtered long-read junctions", flush=True)
    filtered, filtered_counts = extract_glass_scope_junctions(args.filtered_bam, args.threads)
    print(f"filtered unique junctions: {len(filtered):,}", flush=True)

    removed = raw - filtered
    retained = raw & filtered
    filtered_only = filtered - raw
    print(
        f"removed={len(removed):,}; retained={len(retained):,}; "
        f"filtered_only={len(filtered_only):,}",
        flush=True,
    )
    if filtered_only:
        raise RuntimeError("Filtered BAM contains junctions absent from the raw BAM")
    if args.expected_removed is not None and len(removed) != args.expected_removed:
        raise RuntimeError(
            f"Removed count {len(removed):,} does not match expected "
            f"Tables 18-19 count {args.expected_removed:,}"
        )

    print("[3/5] Loading RefSeq and GENCODE introns", flush=True)
    refseq = annotation_introns(args.refseq_gtf)
    print(f"RefSeq introns: {len(refseq):,}", flush=True)
    gencode = annotation_introns(args.gencode_gtf)
    print(f"GENCODE introns: {len(gencode):,}", flush=True)

    removed_refseq = removed & refseq
    removed_gencode = removed & gencode
    removed_either = removed & (refseq | gencode)

    print("[4/5] Scanning matched short-read BAM once", flush=True)
    target_coordinates = {(chrom, start, end) for chrom, _, start, end in raw}
    supported_coordinates, short_counts = exact_short_read_supported_coordinates(
        args.short_bam, target_coordinates, args.threads
    )
    removed_supported = sum(
        (chrom, start, end) in supported_coordinates
        for chrom, _, start, end in removed
    )
    retained_supported = sum(
        (chrom, start, end) in supported_coordinates
        for chrom, _, start, end in retained
    )

    print("[5/5] Writing results", flush=True)
    rows = [
        ("raw_long_read_junctions", len(raw), 100.0),
        ("glass_retained_junctions", len(retained), percent(len(retained), len(raw))),
        ("glass_removed_junctions", len(removed), percent(len(removed), len(raw))),
        ("removed_matching_refseq", len(removed_refseq), percent(len(removed_refseq), len(removed))),
        ("removed_not_matching_refseq", len(removed) - len(removed_refseq), percent(len(removed) - len(removed_refseq), len(removed))),
        ("removed_matching_gencode", len(removed_gencode), percent(len(removed_gencode), len(removed))),
        ("removed_not_matching_gencode", len(removed) - len(removed_gencode), percent(len(removed) - len(removed_gencode), len(removed))),
        ("removed_matching_refseq_or_gencode", len(removed_either), percent(len(removed_either), len(removed))),
        ("removed_matching_neither", len(removed) - len(removed_either), percent(len(removed) - len(removed_either), len(removed))),
        ("removed_with_short_read_support", removed_supported, percent(removed_supported, len(removed))),
        ("removed_without_short_read_support", len(removed) - removed_supported, percent(len(removed) - removed_supported, len(removed))),
        ("retained_with_short_read_support", retained_supported, percent(retained_supported, len(retained))),
        ("retained_without_short_read_support", len(retained) - retained_supported, percent(len(retained) - retained_supported, len(retained))),
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_metrics(args.output, rows)
    write_diagnostics(
        args.diagnostics,
        {"raw_long_read": raw_counts, "filtered_long_read": filtered_counts, "short_read": short_counts},
    )
    print(f"results: {args.output}", flush=True)
    for category, count, pct in rows:
        print(f"{category}\t{count}\t{pct:.2f}", flush=True)


if __name__ == "__main__":
    main()
