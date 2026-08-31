#!/usr/bin/env python3
"""Partition GLASS-removed read names by representative raw intron count."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import Counter
from pathlib import Path

import pysam


EXCLUDED_FLAGS = 4 | 256 | 2048


def intron_count(record: pysam.AlignedSegment) -> int:
    return sum(1 for op, _length in (record.cigartuples or ()) if op == 3)


def eligible_primary(record: pysam.AlignedSegment) -> bool:
    return (record.flag & EXCLUDED_FLAGS) == 0


def write_names(path: Path, names: set[str]) -> None:
    with gzip.open(path, "wt") as handle:
        for name in sorted(names):
            handle.write(name)
            handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--raw-bam", required=True)
    parser.add_argument("--glass-bam", required=True)
    parser.add_argument("--single-output", required=True)
    parser.add_argument("--multi-output", required=True)
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--name-dir", required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    raw_path = Path(args.raw_bam)
    glass_path = Path(args.glass_bam)
    single_output = Path(args.single_output)
    multi_output = Path(args.multi_output)
    diagnostics_path = Path(args.diagnostics)
    name_dir = Path(args.name_dir)
    for path in (single_output.parent, multi_output.parent, diagnostics_path.parent, name_dir):
        path.mkdir(parents=True, exist_ok=True)

    best: dict[str, tuple[int, int]] = {}
    raw_records = 0
    raw_primary_records = 0
    replaced_representatives = 0
    with pysam.AlignmentFile(raw_path, "rb", threads=args.threads) as bam:
        for record in bam.fetch(until_eof=True):
            raw_records += 1
            if not eligible_primary(record):
                continue
            raw_primary_records += 1
            value = (intron_count(record), int(record.mapping_quality))
            previous = best.get(record.query_name)
            if previous is None or value > previous:
                if previous is not None:
                    replaced_representatives += 1
                best[record.query_name] = value

    raw_primary_names = len(best)
    raw_intron_distribution = Counter(value[0] for value in best.values())

    glass_records = 0
    glass_primary_records = 0
    retained_raw_primary_names = 0
    with pysam.AlignmentFile(glass_path, "rb", threads=args.threads) as bam:
        for record in bam.fetch(until_eof=True):
            glass_records += 1
            if not eligible_primary(record):
                continue
            glass_primary_records += 1
            if record.query_name in best:
                del best[record.query_name]
                retained_raw_primary_names += 1

    removed_by_intron = Counter(value[0] for value in best.values())
    drop_single = {name for name, value in best.items() if value[0] == 1}
    drop_multi = {name for name, value in best.items() if value[0] >= 2}
    drop_zero = {name for name, value in best.items() if value[0] == 0}
    if drop_single & drop_multi:
        raise RuntimeError("single- and multi-intron removal sets overlap")

    write_names(name_dir / f"{args.dataset_id}.removed_single.names.txt.gz", drop_single)
    write_names(name_dir / f"{args.dataset_id}.removed_multi.names.txt.gz", drop_multi)
    write_names(name_dir / f"{args.dataset_id}.removed_zero.names.txt.gz", drop_zero)

    single_tmp = single_output.with_suffix(single_output.suffix + f".tmp.{os.getpid()}")
    multi_tmp = multi_output.with_suffix(multi_output.suffix + f".tmp.{os.getpid()}")
    kept_single_records = 0
    kept_multi_records = 0
    dropped_single_records = 0
    dropped_multi_records = 0
    with pysam.AlignmentFile(raw_path, "rb", threads=args.threads) as source:
        with pysam.AlignmentFile(single_tmp, "wb", template=source, threads=args.threads) as single_bam, \
             pysam.AlignmentFile(multi_tmp, "wb", template=source, threads=args.threads) as multi_bam:
            for record in source.fetch(until_eof=True):
                qname = record.query_name
                if qname in drop_single:
                    dropped_single_records += 1
                else:
                    single_bam.write(record)
                    kept_single_records += 1
                if qname in drop_multi:
                    dropped_multi_records += 1
                else:
                    multi_bam.write(record)
                    kept_multi_records += 1

    os.replace(single_tmp, single_output)
    os.replace(multi_tmp, multi_output)

    diagnostics = {
        "dataset_id": args.dataset_id,
        "raw_bam": str(raw_path),
        "glass_bam": str(glass_path),
        "representative_rule": "largest intron count, then MAPQ, among mapped primary records",
        "raw_alignment_records": raw_records,
        "raw_primary_records": raw_primary_records,
        "raw_primary_read_names": raw_primary_names,
        "representative_replacements": replaced_representatives,
        "glass_alignment_records": glass_records,
        "glass_primary_records": glass_primary_records,
        "raw_primary_names_retained_in_glass": retained_raw_primary_names,
        "raw_primary_names_absent_from_glass": len(best),
        "removed_zero_intron_read_names": len(drop_zero),
        "removed_single_intron_read_names": len(drop_single),
        "removed_multi_intron_read_names": len(drop_multi),
        "raw_primary_intron_count_distribution": dict(sorted(raw_intron_distribution.items())),
        "removed_primary_intron_count_distribution": dict(sorted(removed_by_intron.items())),
        "single_only_kept_alignment_records": kept_single_records,
        "single_only_dropped_alignment_records": dropped_single_records,
        "multi_only_kept_alignment_records": kept_multi_records,
        "multi_only_dropped_alignment_records": dropped_multi_records,
        "single_output_bytes": single_output.stat().st_size,
        "multi_output_bytes": multi_output.stat().st_size,
    }
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")

    print(json.dumps({
        "dataset": args.dataset_id,
        "removed_zero": len(drop_zero),
        "removed_single": len(drop_single),
        "removed_multi": len(drop_multi),
        "single_output": str(single_output),
        "multi_output": str(multi_output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
