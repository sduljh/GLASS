#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
MANIFEST="${1:?Usage: $0 ASSEMBLER_MANIFEST ROW_INDEX}"
ROW_INDEX="${2:?Usage: $0 ASSEMBLER_MANIFEST ROW_INDEX}"
ISOQUANT="${ISOQUANT:-isoquant.py}"
THREADS="${THREADS:-8}"

load_assembler_row "$MANIFEST" "$ROW_INDEX"
ensure_bam_index "$BAM"
outdir="$SAMPLE_OUTDIR/assemblies/IsoQuant/$CONDITION"
prefix="$outdir/${SAMPLE}.${CONDITION}.IsoQuant.gffcompare"
mkdir -p "$outdir"
gtf="$(find "$outdir" -type f -name '*transcript_models.gtf' -print -quit)"
if [[ ! -s "$gtf" ]]; then
    "$ISOQUANT" --reference "$REF_FA" --bam "$BAM" --data_type nanopore \
        --threads "$THREADS" -o "$outdir"
    gtf="$(find "$outdir" -type f -name '*transcript_models.gtf' -print -quit)"
fi
[[ -s "$gtf" ]] || { echo "[ERROR] IsoQuant GTF not found under $outdir" >&2; exit 1; }
run_gffcompare "$REF_GTF" "$gtf" "$prefix"
