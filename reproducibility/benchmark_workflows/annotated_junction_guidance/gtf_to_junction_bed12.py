#!/usr/bin/env python3
"""Build a deduplicated BED12 splice-junction file from annotated GTF exons."""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path


TRANSCRIPT_PATTERNS = (
    re.compile(r'(?:^|;)\s*transcript_id\s+"([^"]+)"'),
    re.compile(r'(?:^|;)\s*transcript_id=([^;]+)'),
    re.compile(r'(?:^|;)\s*Parent=([^;]+)'),
)


def transcript_id(attributes):
    for pattern in TRANSCRIPT_PATTERNS:
        match = pattern.search(attributes)
        if match:
            return match.group(1).split(",", 1)[0]
    return None


def fasta_contigs(path):
    contigs = set()
    with open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith(">"):
                contigs.add(line[1:].split(None, 1)[0])
    return contigs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gtf", required=True)
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stats", required=True)
    args = parser.parse_args()

    gtf = Path(args.gtf)
    fasta = Path(args.fasta)
    output = Path(args.output)
    stats_path = Path(args.stats)
    for path in (gtf, fasta):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    valid_contigs = fasta_contigs(fasta)
    if not valid_contigs:
        raise RuntimeError(f"No FASTA contigs found in {fasta}")

    exons = defaultdict(set)
    exon_records = 0
    missing_transcript_id = 0
    excluded_contig = 0

    with gtf.open("rt", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2].lower() != "exon":
                continue
            exon_records += 1
            chrom, start_text, end_text, strand = fields[0], fields[3], fields[4], fields[6]
            if chrom not in valid_contigs:
                excluded_contig += 1
                continue
            tid = transcript_id(fields[8])
            if not tid:
                missing_transcript_id += 1
                continue
            try:
                start0 = int(start_text) - 1
                end0 = int(end_text)
            except ValueError as exc:
                raise ValueError(f"Invalid coordinates at {gtf}:{line_number}") from exc
            if start0 < 0 or end0 <= start0 or strand not in {"+", "-"}:
                continue
            exons[(chrom, strand, tid)].add((start0, end0))

    junctions = set()
    multi_exon_transcripts = 0
    invalid_pairs = 0
    for (chrom, strand, _tid), exon_set in exons.items():
        ordered = sorted(exon_set)
        if len(ordered) < 2:
            continue
        multi_exon_transcripts += 1
        for left, right in zip(ordered, ordered[1:]):
            donor = left[1]
            acceptor = right[0]
            if donor < 1 or acceptor <= donor:
                invalid_pairs += 1
                continue
            junctions.add((chrom, donor, acceptor, strand))

    if not junctions:
        raise RuntimeError("No valid annotated splice junctions were produced")

    output.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wt", encoding="ascii", newline="\n") as handle:
        for index, (chrom, donor, acceptor, strand) in enumerate(sorted(junctions), 1):
            chrom_start = donor - 1
            chrom_end = acceptor + 1
            second_block_start = acceptor - chrom_start
            fields = (
                chrom,
                chrom_start,
                chrom_end,
                f"annotated_junction_{index}",
                0,
                strand,
                chrom_start,
                chrom_end,
                0,
                2,
                "1,1",
                f"0,{second_block_start}",
            )
            handle.write("\t".join(map(str, fields)) + "\n")

    stats = {
        "gtf": str(gtf),
        "fasta": str(fasta),
        "fasta_contigs": len(valid_contigs),
        "gtf_exon_records": exon_records,
        "usable_transcript_records": len(exons),
        "multi_exon_transcripts": multi_exon_transcripts,
        "unique_junctions": len(junctions),
        "excluded_contig_exons": excluded_contig,
        "missing_transcript_id_exons": missing_transcript_id,
        "invalid_adjacent_exon_pairs": invalid_pairs,
        "bed": str(output),
    }
    with stats_path.open("wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("metric", "value"))
        writer.writerows(stats.items())

    if excluded_contig == exon_records:
        raise RuntimeError("All GTF exons were excluded because contig names did not match the FASTA")
    print("\n".join(f"{key}\t{value}" for key, value in stats.items()))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise
