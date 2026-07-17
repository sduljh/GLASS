#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 ]]; then
  echo "Usage: $0 FASTQ REF_FA MODEL CALIBRATION OUT_BAM [THREADS]" >&2
  exit 2
fi

FASTQ="$1"
REF_FA="$2"
MODEL="$3"
CALIBRATION="$4"
OUT_BAM="$5"
THREADS="${6:-${THREADS:-16}}"
MINISPLICE="${MINISPLICE:-minisplice}"
MINIMAP2="${MINIMAP2:-minimap2}"
SAMTOOLS="${SAMTOOLS:-samtools}"
PRESET="${MINIMAP_PRESET:-splice}"
SPSC="${SPSC:-${OUT_BAM%.bam}.spsc.tsv}"

mkdir -p "$(dirname "$OUT_BAM")"
if [[ ! -s "$SPSC" ]]; then
  "$MINISPLICE" predict -t "$THREADS" -c "$CALIBRATION" "$MODEL" "$REF_FA" > "$SPSC"
fi

tmp="${OUT_BAM}.tmp.bam"
"$MINIMAP2" -t "$THREADS" -ax "$PRESET" --spsc="$SPSC" "$REF_FA" "$FASTQ" \
  | "$SAMTOOLS" sort -@ 6 -m 2G -o "$tmp" -
"$SAMTOOLS" quickcheck "$tmp"
mv "$tmp" "$OUT_BAM"
"$SAMTOOLS" index -@ 6 "$OUT_BAM"
