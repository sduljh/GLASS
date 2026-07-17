#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="${1:?Usage: $0 SAMPLES_TSV ROW_INDEX GLASS_CODE_DIR}"
ROW_INDEX="${2:?Usage: $0 SAMPLES_TSV ROW_INDEX GLASS_CODE_DIR}"
GLASS_CODE_DIR="${3:?Usage: $0 SAMPLES_TSV ROW_INDEX GLASS_CODE_DIR}"
SAMTOOLS="${SAMTOOLS:-samtools}"

line="$(awk -v i="$ROW_INDEX" 'BEGIN{FS="\t"} NR==i+1 {print; exit}' "$MANIFEST")"
[[ -n "$line" ]] || { echo "[ERROR] no manifest row for index $ROW_INDEX" >&2; exit 1; }
IFS=$'\t' read -r SAMPLE SPECIES FASTQ REF_FA REF_GTF JUNCTION_BED GUIDED_BAM GLASS_BAM SAMPLE_OUTDIR <<< "$line"
for file in "$GUIDED_BAM" "$REF_GTF" "$GLASS_CODE_DIR/trained_models.pth"; do
    [[ -s "$file" ]] || { echo "[ERROR] missing input: $file" >&2; exit 1; }
done

mkdir -p "$(dirname "$GLASS_BAM")" "$SAMPLE_OUTDIR/qc"
if [[ -s "$GLASS_BAM" && -s "${GLASS_BAM}.bai" ]]; then
    "$SAMTOOLS" quickcheck "$GLASS_BAM"
    echo "[SKIP] existing $GLASS_BAM"
    exit 0
fi

python "$SCRIPT_DIR/glass_runner.py" \
    --glass-code-dir "$GLASS_CODE_DIR" --bam "$GUIDED_BAM" \
    --ref-gtf "$REF_GTF" --out-bam "$GLASS_BAM" --device cpu
"$SAMTOOLS" quickcheck "$GLASS_BAM"
if ! "$SAMTOOLS" index -@ 6 "$GLASS_BAM"; then
    sorted="${GLASS_BAM}.sorted.tmp.bam"
    "$SAMTOOLS" sort -@ 6 -m 2G -o "$sorted" "$GLASS_BAM"
    mv "$sorted" "$GLASS_BAM"
    "$SAMTOOLS" index -@ 6 "$GLASS_BAM"
fi
"$SAMTOOLS" flagstat -@ 4 "$GLASS_BAM" > "$SAMPLE_OUTDIR/qc/${SAMPLE}.AnnotatedJunc.GLASS.flagstat.txt"
