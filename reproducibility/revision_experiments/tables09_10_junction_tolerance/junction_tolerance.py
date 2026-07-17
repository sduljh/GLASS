#!/usr/bin/env python3
"""Evaluate annotation matching under exact, 5-bp, and 10-bp windows."""

from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import re
from collections import defaultdict
from pathlib import Path
from typing import TextIO

import pysam


Junction = tuple[str, str, int, int]
TRANSCRIPT_RE = re.compile(r'(?:^|;)\s*transcript_id[ =]"?([^";]+)')


def open_text(path: Path) -> TextIO:
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def annotation_junctions(gtf: Path) -> dict[tuple[str, str], list[tuple[int, int]]]:
    exons: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    with open_text(gtf) as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2].lower() != "exon":
                continue
            match = TRANSCRIPT_RE.search(fields[8])
            if not match or fields[6] not in {"+", "-"}:
                continue
            exons[(fields[0], fields[6], match.group(1))].append(
                (int(fields[3]) - 1, int(fields[4]))
            )

    junctions: dict[tuple[str, str], set[tuple[int, int]]] = defaultdict(set)
    for (chrom, strand, _), transcript_exons in exons.items():
        ordered = sorted(set(transcript_exons))
        for left, right in zip(ordered, ordered[1:]):
            donor = left[1]
            acceptor = right[0]
            if acceptor > donor:
                junctions[(chrom, strand)].add((donor, acceptor))
    return {key: sorted(value) for key, value in junctions.items()}


def glass_strand(read: pysam.AlignedSegment) -> str:
    for tag_name in ("ts", "XS"):
        if not read.has_tag(tag_name):
            continue
        tag = read.get_tag(tag_name)
        if tag == "+":
            return "-" if read.is_reverse else "+"
        if tag == "-":
            return "+" if read.is_reverse else "-"
    return "."


def read_junctions(read: pysam.AlignedSegment, chrom: str, strand: str) -> list[Junction]:
    result: list[Junction] = []
    ref_pos = read.reference_start
    for op, length in read.cigartuples or ():
        if op == 3:
            result.append((chrom, strand, ref_pos, ref_pos + length))
            ref_pos += length
        elif op in (0, 2, 7, 8):
            ref_pos += length
    return result


def is_match(
    junction: Junction,
    reference: dict[tuple[str, str], list[tuple[int, int]]],
    tolerance: int,
) -> bool:
    chrom, strand, donor, acceptor = junction
    candidates = reference.get((chrom, strand), ())
    if not candidates:
        return False
    left = bisect.bisect_left(candidates, (donor - tolerance, -1))
    right = bisect.bisect_right(candidates, (donor + tolerance, 10**18))
    return any(abs(ref_acceptor - acceptor) <= tolerance for _, ref_acceptor in candidates[left:right])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--bam", type=Path, required=True)
    parser.add_argument("--gtf", type=Path, required=True)
    parser.add_argument("--tolerances", type=int, nargs="+", default=(0, 5, 10))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = annotation_junctions(args.gtf)
    counters = {
        tolerance: {
            "usable_spliced_reads": 0,
            "observed_intron_occurrences": 0,
            "nonreference_intron_occurrences": 0,
            "reads_all_introns_nonreference": 0,
        }
        for tolerance in args.tolerances
    }

    with pysam.AlignmentFile(str(args.bam), "rb") as bam:
        for read in bam:
            if read.is_unmapped or read.is_secondary or read.cigartuples is None:
                continue
            if not any(op == 3 for op, _ in read.cigartuples):
                continue
            strand = glass_strand(read)
            if strand not in {"+", "-"}:
                continue
            chrom = bam.get_reference_name(read.reference_id)
            junctions = read_junctions(read, chrom, strand)
            if not junctions:
                continue
            for tolerance, count in counters.items():
                matches = [is_match(junction, reference, tolerance) for junction in junctions]
                count["usable_spliced_reads"] += 1
                count["observed_intron_occurrences"] += len(junctions)
                count["nonreference_intron_occurrences"] += sum(not value for value in matches)
                count["reads_all_introns_nonreference"] += int(not any(matches))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "dataset",
        "condition",
        "tolerance_bp",
        "usable_spliced_reads",
        "observed_intron_occurrences",
        "nonreference_intron_occurrences",
        "nonreference_intron_rate_pct",
        "reads_all_introns_nonreference",
        "reads_all_introns_nonreference_rate_pct",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for tolerance in args.tolerances:
            count = counters[tolerance]
            introns = count["observed_intron_occurrences"]
            reads = count["usable_spliced_reads"]
            writer.writerow(
                {
                    "dataset": args.dataset,
                    "condition": args.condition,
                    "tolerance_bp": tolerance,
                    **count,
                    "nonreference_intron_rate_pct": f"{(0.0 if introns == 0 else 100.0 * count['nonreference_intron_occurrences'] / introns):.4f}",
                    "reads_all_introns_nonreference_rate_pct": f"{(0.0 if reads == 0 else 100.0 * count['reads_all_introns_nonreference'] / reads):.4f}",
                }
            )


if __name__ == "__main__":
    main()

