#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 FASTQ REF_FA OUT_BAM [THREADS]" >&2
  exit 2
fi

FASTQ="$1"
REF_FA="$2"
OUT_BAM="$3"
THREADS="${4:-${THREADS:-16}}"
MINIMAP2="${MINIMAP2:-minimap2}"
SAMTOOLS="${SAMTOOLS:-samtools}"
mkdir -p "$(dirname "$OUT_BAM")"

tmp="${OUT_BAM}.tmp.bam"
"$MINIMAP2" -t "$THREADS" -ax splice:hq -uf "$REF_FA" "$FASTQ" \
  | "$SAMTOOLS" sort -@ 6 -m 2G -o "$tmp" -
"$SAMTOOLS" quickcheck "$tmp"
mv "$tmp" "$OUT_BAM"
"$SAMTOOLS" index -@ 6 "$OUT_BAM"
