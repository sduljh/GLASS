#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="${1:?Usage: $0 SAMPLES_TSV ROW_INDEX}"
ROW_INDEX="${2:?Usage: $0 SAMPLES_TSV ROW_INDEX}"
MINIMAP2="${MINIMAP2:-minimap2}"
SAMTOOLS="${SAMTOOLS:-samtools}"
THREADS="${THREADS:-16}"

line="$(awk -v i="$ROW_INDEX" 'BEGIN{FS="\t"} NR==i+1 {print; exit}' "$MANIFEST")"
[[ -n "$line" ]] || { echo "[ERROR] no manifest row for index $ROW_INDEX" >&2; exit 1; }
IFS=$'\t' read -r SAMPLE SPECIES FASTQ REF_FA REF_GTF JUNCTION_BED GUIDED_BAM GLASS_BAM SAMPLE_OUTDIR <<< "$line"
for file in "$FASTQ" "$REF_FA" "$REF_GTF" "$JUNCTION_BED"; do
    [[ -s "$file" ]] || { echo "[ERROR] missing input: $file" >&2; exit 1; }
done
[[ "$(awk 'END{print NR}' "$JUNCTION_BED")" -gt 1000 ]] || { echo "[ERROR] invalid junction BED" >&2; exit 1; }

mkdir -p "$(dirname "$GUIDED_BAM")" "$SAMPLE_OUTDIR/qc"
if [[ -s "$GUIDED_BAM" && -s "${GUIDED_BAM}.bai" ]]; then
    "$SAMTOOLS" quickcheck "$GUIDED_BAM"
    echo "[SKIP] existing $GUIDED_BAM"
    exit 0
fi

tmp_bam="${GUIDED_BAM}.tmp.bam"
tmp_prefix="$SAMPLE_OUTDIR/bam/${SAMPLE}.AnnotatedJunc.sorttmp"
mkdir -p "$(dirname "$tmp_prefix")"
"$MINIMAP2" -t "$THREADS" -ax splice --junc-bed "$JUNCTION_BED" "$REF_FA" "$FASTQ" \
    2> "$SAMPLE_OUTDIR/qc/${SAMPLE}.AnnotatedJunc.minimap2.log" \
  | "$SAMTOOLS" sort -@ 6 -m 2G -T "$tmp_prefix" -o "$tmp_bam" -
"$SAMTOOLS" quickcheck "$tmp_bam"
mv "$tmp_bam" "$GUIDED_BAM"
"$SAMTOOLS" index -@ 6 "$GUIDED_BAM"
"$SAMTOOLS" flagstat -@ 4 "$GUIDED_BAM" > "$SAMPLE_OUTDIR/qc/${SAMPLE}.AnnotatedJunc.flagstat.txt"
