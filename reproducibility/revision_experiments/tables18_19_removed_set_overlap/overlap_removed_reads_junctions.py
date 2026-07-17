#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Tuple

import pysam


Junction = Tuple[str, str, int, int]


SAMPLES = [
    "SRR23513619",
    "ERR6053080",
    "SRR30786404",
    "SRR30692516",
    "SRR20637410",
    "SRR26545106",
    "SRR17253008",
    "SRR30692520",
    "SRR28341944",
    "DRR424742",
]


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


def extract_sets(bam_path: Path) -> Tuple[Set[str], Set[Junction]]:
    reads: Set[str] = set()
    junctions: Set[Junction] = set()
    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        for read in bam:
            if not is_glass_usable_spliced(read):
                continue
            reads.add(read.query_name)
            chrom = bam.get_reference_name(read.reference_id)
            strand = glass_strand(read, True)
            ref_pos = read.reference_start
            for op, length in read.cigartuples or ():
                if op == 3:
                    # GLASS represents a skipped intron as start=current_ref_pos and
                    # end=current_ref_pos+N_length+1, matching anno_process.py output.
                    junctions.add((chrom, strand, ref_pos, ref_pos + length + 1))
                    ref_pos += length
                elif op in (0, 2, 7, 8):
                    ref_pos += length
                else:
                    continue
    return reads, junctions


def pct(num: int, den: int) -> float:
    return 0.0 if den == 0 else 100.0 * num / den


def jaccard(a: Set, b: Set) -> float:
    union = len(a | b)
    return 0.0 if union == 0 else len(a & b) / union


def find_existing(*paths: Path) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def find_minisplice_bam(root: Path, sample: str, filtered: bool) -> Optional[Path]:
    if not root.exists():
        return None
    sample_lower = sample.lower()
    candidates = []
    for dirpath, _, filenames in os.walk(root):
        d = dirpath.lower()
        if sample_lower not in d:
            continue
        for filename in filenames:
            if not filename.endswith(".bam"):
                continue
            name = filename.lower()
            if sample_lower not in name:
                continue
            has_filter = "filter" in name or "glass" in name
            has_minisplice = "minisplice" in name or "mini" in name or "spsc" in name
            if not has_minisplice and "minisplice" not in d:
                continue
            if filtered != has_filter:
                continue
            candidates.append(Path(dirpath) / filename)
    if not candidates:
        return None
    candidates.sort(key=lambda p: (len(str(p)), str(p)))
    return candidates[0]


def bam_paths(data_root: Path, minisplice_root: Path, sample: str) -> Dict[str, Optional[Path]]:
    sample_dir = data_root / sample
    return {
        "raw": find_existing(sample_dir / f"{sample}.bam"),
        "glass": find_existing(sample_dir / f"{sample}_filter.bam"),
        "2pass": find_existing(sample_dir / f"{sample}_2pass.bam"),
        "2pass_glass": find_existing(sample_dir / f"{sample}_2pass_2pass_filter.bam"),
        "minisplice": find_minisplice_bam(minisplice_root, sample, filtered=False),
        "minisplice_glass": find_minisplice_bam(minisplice_root, sample, filtered=True),
    }


def write_tsv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute read- and junction-level overlap among GLASS, 2passtools and minisplice removed sets."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--minisplice-root", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--samples", nargs="*", default=SAMPLES)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    minisplice_root = Path(args.minisplice_root)
    outdir = Path(args.outdir)

    count_rows = []
    removed_sets: dict[tuple[str, str, str], Set] = {}
    missing_rows = []

    cache: dict[Path, tuple[Set[str], Set[Junction]]] = {}

    for sample in args.samples:
        paths = bam_paths(data_root, minisplice_root, sample)
        sets: dict[str, tuple[Set[str], Set[Junction]]] = {}
        for condition, path in paths.items():
            if path is None or not path.exists():
                missing_rows.append({"sample": sample, "condition": condition, "path": "" if path is None else str(path)})
                continue
            if path not in cache:
                cache[path] = extract_sets(path)
            reads, junctions = cache[path]
            sets[condition] = (reads, junctions)
            count_rows.append(
                {
                    "sample": sample,
                    "condition": condition,
                    "bam_path": str(path),
                    "glass_usable_spliced_reads": len(reads),
                    "unique_junctions": len(junctions),
                }
            )

        comparisons = [
            ("raw_glass_removed", "raw", "glass"),
            ("raw_2pass_removed", "raw", "2pass"),
            ("2pass_glass_removed", "2pass", "2pass_glass"),
            ("raw_minisplice_removed", "raw", "minisplice"),
            ("minisplice_glass_removed", "minisplice", "minisplice_glass"),
        ]
        for label, before, after in comparisons:
            if before not in sets or after not in sets:
                continue
            before_reads, before_junctions = sets[before]
            after_reads, after_junctions = sets[after]
            removed_sets[(sample, label, "read")] = before_reads - after_reads
            removed_sets[(sample, label, "junction")] = before_junctions - after_junctions

    pair_rows = []
    labels = [
        "raw_glass_removed",
        "raw_2pass_removed",
        "2pass_glass_removed",
        "raw_minisplice_removed",
        "minisplice_glass_removed",
    ]
    for sample in args.samples:
        for level in ("read", "junction"):
            for i, label_a in enumerate(labels):
                for label_b in labels[i + 1 :]:
                    key_a = (sample, label_a, level)
                    key_b = (sample, label_b, level)
                    if key_a not in removed_sets or key_b not in removed_sets:
                        continue
                    a = removed_sets[key_a]
                    b = removed_sets[key_b]
                    inter = a & b
                    pair_rows.append(
                        {
                            "sample": sample,
                            "level": level,
                            "set_a": label_a,
                            "set_b": label_b,
                            "a_count": len(a),
                            "b_count": len(b),
                            "overlap_count": len(inter),
                            "a_only_count": len(a - b),
                            "b_only_count": len(b - a),
                            "overlap_over_a_pct": f"{pct(len(inter), len(a)):.2f}",
                            "overlap_over_b_pct": f"{pct(len(inter), len(b)):.2f}",
                            "jaccard": f"{jaccard(a, b):.6f}",
                        }
                    )

    write_tsv(
        outdir / "bam_primary_spliced_counts.tsv",
        count_rows,
        ["sample", "condition", "bam_path", "glass_usable_spliced_reads", "unique_junctions"],
    )
    write_tsv(
        outdir / "removed_set_pairwise_overlap.tsv",
        pair_rows,
        [
            "sample",
            "level",
            "set_a",
            "set_b",
            "a_count",
            "b_count",
            "overlap_count",
            "a_only_count",
            "b_only_count",
            "overlap_over_a_pct",
            "overlap_over_b_pct",
            "jaccard",
        ],
    )
    write_tsv(outdir / "missing_bam_files.tsv", missing_rows, ["sample", "condition", "path"])

    print(f"Wrote results to {outdir}")


if __name__ == "__main__":
    main()
