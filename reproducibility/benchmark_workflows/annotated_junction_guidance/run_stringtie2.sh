#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
MANIFEST="${1:?Usage: $0 ASSEMBLER_MANIFEST ROW_INDEX}"
ROW_INDEX="${2:?Usage: $0 ASSEMBLER_MANIFEST ROW_INDEX}"
STRINGTIE2="${STRINGTIE2:-stringtie}"
THREADS="${THREADS:-8}"

load_assembler_row "$MANIFEST" "$ROW_INDEX"
ensure_bam_index "$BAM"
outdir="$SAMPLE_OUTDIR/assemblies/StringTie2/$CONDITION"
gtf="$outdir/${SAMPLE}.${CONDITION}.StringTie2.gtf"
prefix="$outdir/${SAMPLE}.${CONDITION}.StringTie2.gffcompare"
mkdir -p "$outdir"
[[ -s "$gtf" ]] || "$STRINGTIE2" -L -p "$THREADS" -o "$gtf" "$BAM"
run_gffcompare "$REF_GTF" "$gtf" "$prefix"
