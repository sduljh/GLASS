#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pysam


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bam", required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    bam = Path(args.bam)
    if not bam.exists() or bam.stat().st_size == 0:
        raise SystemExit(f"BAM is missing or empty: {bam}")
    with pysam.AlignmentFile(bam, "rb", threads=max(1, args.threads)) as handle:
        if not handle.header:
            raise SystemExit(f"BAM header is empty: {bam}")
        iterator = handle.fetch(until_eof=True)
        next(iterator, None)

    bai = Path(str(bam) + ".bai")
    if not bai.exists() or bai.stat().st_size == 0:
        pysam.index("-@", str(max(1, args.threads)), str(bam))
    if not bai.exists() or bai.stat().st_size == 0:
        raise SystemExit(f"BAM index was not created: {bai}")
    print(f"[OK] {bam} index={bai}")


if __name__ == "__main__":
    main()
