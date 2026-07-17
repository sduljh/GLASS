#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pysam


Intron = Tuple[str, int, int, str]


TRANSCRIPT_RE = re.compile(r'transcript_id "([^"]+)"')


def transcript_id(attrs: str) -> str | None:
    match = TRANSCRIPT_RE.search(attrs)
    return match.group(1) if match else None


def write_tsv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def glass_strand(read: pysam.AlignedSegment, has_n: bool) -> str:
    """Replicate GLASS strand handling in bam_process.py."""
    if not has_n:
        return "."
    if read.has_tag("ts"):
        ts_tag = read.get_tag("ts")
        if ts_tag == "+":
            return "-" if read.flag & 16 else "+"
        if ts_tag == "-":
            return "+" if read.flag & 16 else "-"
        return ts_tag
    if read.has_tag("XS"):
        xs_tag = read.get_tag("XS")
        if xs_tag == "+":
            return "-" if read.flag & 16 else "+"
        if xs_tag == "-":
            return "+" if read.flag & 16 else "-"
    return "."


def is_glass_usable_spliced(read: pysam.AlignedSegment) -> bool:
    if read.is_unmapped or read.is_secondary or read.cigartuples is None:
        return False
    has_n = any(op == 3 for op, _ in read.cigartuples)
    return glass_strand(read, has_n) in {"+", "-"}


def bam_junctions_and_hidden_reads(bam_path: Path, hidden: Set[Intron] | None = None) -> tuple[Set[Intron], Set[str]]:
    junctions: Set[Intron] = set()
    hidden_reads: Set[str] = set()
    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        for read in bam:
            if not is_glass_usable_spliced(read):
                continue
            chrom = bam.get_reference_name(read.reference_id)
            strand = glass_strand(read, True)
            ref_pos = read.reference_start
            read_hidden = False
            for op, length in read.cigartuples or ():
                if op == 3:
                    # Match GLASS bam_process.py: start=current_ref_pos and
                    # end=current_ref_pos+N_length+1.
                    intron = (chrom, ref_pos, ref_pos + length + 1, strand)
                    junctions.add(intron)
                    if hidden is not None and intron in hidden:
                        read_hidden = True
                    ref_pos += length
                elif op in (0, 2, 7, 8):
                    ref_pos += length
            if read_hidden:
                hidden_reads.add(read.query_name)
    return junctions, hidden_reads


def parse_gtf(gtf_path: Path):
    transcript_lines: Dict[str, list[str]] = defaultdict(list)
    passthrough_lines: list[str] = []
    exons: Dict[str, list[tuple[str, int, int, str]]] = defaultdict(list)

    with gtf_path.open() as handle:
        for line in handle:
            if line.startswith("#"):
                passthrough_lines.append(line)
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                passthrough_lines.append(line)
                continue
            tid = transcript_id(fields[8])
            if tid is None:
                passthrough_lines.append(line)
                continue
            transcript_lines[tid].append(line)
            if fields[2] == "exon":
                chrom = fields[0]
                # Keep the same coordinate convention used by GLASS
                # anno_process.py: introns are exon_end to next_exon_start.
                start = int(fields[3])
                end = int(fields[4])
                strand = fields[6]
                exons[tid].append((chrom, start, end, strand))
    return passthrough_lines, transcript_lines, exons


def transcript_introns(exons: list[tuple[str, int, int, str]]) -> Set[Intron]:
    introns: Set[Intron] = set()
    grouped: Dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for chrom, start, end, strand in exons:
        grouped[(chrom, strand)].append((start, end))
    for (chrom, strand), exon_list in grouped.items():
        exon_list.sort()
        for (_, prev_end), (next_start, _) in zip(exon_list, exon_list[1:]):
            if next_start > prev_end:
                introns.add((chrom, prev_end, next_start, strand))
    return introns


def prepare(args: argparse.Namespace) -> None:
    out_prefix = Path(args.out_prefix)
    raw_junctions, _ = bam_junctions_and_hidden_reads(Path(args.raw_bam))
    passthrough, transcript_lines, exons = parse_gtf(Path(args.gtf))

    introns_by_tid = {tid: transcript_introns(exon_list) for tid, exon_list in exons.items()}
    candidates = [
        tid for tid, introns in introns_by_tid.items()
        if len(introns) > 0 and len(introns & raw_junctions) > 0
    ]
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    n_select = max(1, int(len(candidates) * args.fraction))
    if args.max_transcripts > 0:
        n_select = min(n_select, args.max_transcripts)
    selected = set(candidates[:n_select])

    kept_introns: Set[Intron] = set()
    selected_introns: Set[Intron] = set()
    for tid, introns in introns_by_tid.items():
        if tid in selected:
            selected_introns |= introns
        else:
            kept_introns |= introns
    hidden_introns = (selected_introns - kept_introns) & raw_junctions

    masked_gtf = out_prefix.with_suffix(".masked.gtf")
    with masked_gtf.open("w") as out:
        for line in passthrough:
            out.write(line)
        for tid, lines in transcript_lines.items():
            if tid in selected:
                continue
            for line in lines:
                out.write(line)

    write_tsv(
        out_prefix.with_suffix(".selected_transcripts.tsv"),
        [{"transcript_id": tid, "intron_count": len(introns_by_tid.get(tid, set()))} for tid in sorted(selected)],
        ["transcript_id", "intron_count"],
    )
    write_tsv(
        out_prefix.with_suffix(".hidden_introns.tsv"),
        [
            {"chrom": chrom, "start0": start, "end0": end, "strand": strand}
            for chrom, start, end, strand in sorted(hidden_introns)
        ],
        ["chrom", "start0", "end0", "strand"],
    )
    write_tsv(
        out_prefix.with_suffix(".prepare_summary.tsv"),
        [
            {
                "candidate_transcripts": len(candidates),
                "selected_transcripts": len(selected),
                "raw_supported_hidden_introns": len(hidden_introns),
                "masked_gtf": str(masked_gtf),
            }
        ],
        ["candidate_transcripts", "selected_transcripts", "raw_supported_hidden_introns", "masked_gtf"],
    )


def load_hidden(path: Path) -> Set[Intron]:
    hidden: Set[Intron] = set()
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            hidden.add((row["chrom"], int(row["start0"]), int(row["end0"]), row["strand"]))
    return hidden


def score(args: argparse.Namespace) -> None:
    hidden = load_hidden(Path(args.hidden_introns))
    raw_junctions, raw_hidden_reads = bam_junctions_and_hidden_reads(Path(args.raw_bam), hidden)
    filtered_junctions, filtered_hidden_reads = bam_junctions_and_hidden_reads(Path(args.filtered_bam), hidden)

    mapping_stats = {
        "feature_nodes": "",
        "predicted_nodes": "",
        "matched_nodes": "",
        "nodes_without_prediction": "",
        "predictions_without_feature": "",
        "prediction_coverage_pct": "",
    }
    mapping_stats_path = Path(f"{args.filtered_bam}.prediction_mapping.tsv")
    if mapping_stats_path.exists():
        with mapping_stats_path.open() as handle:
            mapping_row = next(csv.DictReader(handle, delimiter="\t"), None)
        if mapping_row:
            mapping_stats.update(mapping_row)

    observed_hidden = hidden & raw_junctions
    retained_hidden = observed_hidden & filtered_junctions
    removed_hidden = observed_hidden - filtered_junctions

    out = Path(args.out)
    write_tsv(
        out,
        [
            {
                "hidden_introns": len(hidden),
                "raw_observed_hidden_introns": len(observed_hidden),
                "retained_hidden_introns": len(retained_hidden),
                "removed_hidden_introns": len(removed_hidden),
                "hidden_intron_false_removal_rate_pct": f"{(0.0 if len(observed_hidden) == 0 else 100 * len(removed_hidden) / len(observed_hidden)):.2f}",
                "raw_reads_supporting_hidden_introns": len(raw_hidden_reads),
                "filtered_reads_supporting_hidden_introns": len(filtered_hidden_reads),
                "removed_reads_supporting_hidden_introns": len(raw_hidden_reads - filtered_hidden_reads),
                "hidden_read_false_removal_rate_pct": f"{(0.0 if len(raw_hidden_reads) == 0 else 100 * len(raw_hidden_reads - filtered_hidden_reads) / len(raw_hidden_reads)):.2f}",
                "prediction_feature_nodes": mapping_stats["feature_nodes"],
                "prediction_predicted_nodes": mapping_stats["predicted_nodes"],
                "prediction_matched_nodes": mapping_stats["matched_nodes"],
                "prediction_nodes_without_prediction": mapping_stats["nodes_without_prediction"],
                "prediction_predictions_without_feature": mapping_stats["predictions_without_feature"],
                "prediction_coverage_pct": mapping_stats["prediction_coverage_pct"],
            }
        ],
        [
            "hidden_introns",
            "raw_observed_hidden_introns",
            "retained_hidden_introns",
            "removed_hidden_introns",
            "hidden_intron_false_removal_rate_pct",
            "raw_reads_supporting_hidden_introns",
            "filtered_reads_supporting_hidden_introns",
            "removed_reads_supporting_hidden_introns",
            "hidden_read_false_removal_rate_pct",
            "prediction_feature_nodes",
            "prediction_predicted_nodes",
            "prediction_matched_nodes",
            "prediction_nodes_without_prediction",
            "prediction_predictions_without_feature",
            "prediction_coverage_pct",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare or score an annotation-withholding GLASS stress test.")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    p_prepare = subparsers.add_parser("prepare")
    p_prepare.add_argument("--gtf", required=True)
    p_prepare.add_argument("--raw-bam", required=True)
    p_prepare.add_argument("--out-prefix", required=True)
    p_prepare.add_argument("--fraction", type=float, default=0.05)
    p_prepare.add_argument("--max-transcripts", type=int, default=2000)
    p_prepare.add_argument("--seed", type=int, default=42)
    p_prepare.set_defaults(func=prepare)

    p_score = subparsers.add_parser("score")
    p_score.add_argument("--hidden-introns", required=True)
    p_score.add_argument("--raw-bam", required=True)
    p_score.add_argument("--filtered-bam", required=True)
    p_score.add_argument("--out", required=True)
    p_score.set_defaults(func=score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
