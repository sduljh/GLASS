#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 FIRST_PASS_BAM FASTQ REF_FA OUT_BAM [THREADS]" >&2
  exit 2
fi

FIRST_PASS_BAM="$1"
FASTQ="$2"
REF_FA="$3"
OUT_BAM="$4"
THREADS="${5:-${THREADS:-16}}"
TWOPASSTOOLS="${TWOPASSTOOLS:-2passtools}"
MINIMAP2="${MINIMAP2:-minimap2}"
SAMTOOLS="${SAMTOOLS:-samtools}"
PREFIX="${PREFIX:-${OUT_BAM%.bam}}"

mkdir -p "$(dirname "$OUT_BAM")"
"$TWOPASSTOOLS" score -o "${PREFIX}.junctions.bed" -f "$REF_FA" "$FIRST_PASS_BAM"
"$TWOPASSTOOLS" filter --exprs decision_tree_2_pred \
  "${PREFIX}.junctions.bed" -o "${PREFIX}.filtered_junctions.bed"

tmp="${OUT_BAM}.tmp.bam"
"$MINIMAP2" -t "$THREADS" -ax splice --cs=long \
  --junc-bed "${PREFIX}.filtered_junctions.bed" "$REF_FA" "$FASTQ" \
  | "$SAMTOOLS" sort -@ 6 -m 2G -o "$tmp" -
"$SAMTOOLS" quickcheck "$tmp"
mv "$tmp" "$OUT_BAM"
"$SAMTOOLS" index -@ 6 "$OUT_BAM"
