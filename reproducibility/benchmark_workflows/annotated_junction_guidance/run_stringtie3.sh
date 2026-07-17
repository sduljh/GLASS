#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
MANIFEST="${1:?Usage: $0 ASSEMBLER_MANIFEST ROW_INDEX}"
ROW_INDEX="${2:?Usage: $0 ASSEMBLER_MANIFEST ROW_INDEX}"
STRINGTIE3="${STRINGTIE3:-stringtie3}"
THREADS="${THREADS:-8}"

load_assembler_row "$MANIFEST" "$ROW_INDEX"
ensure_bam_index "$BAM"
outdir="$SAMPLE_OUTDIR/assemblies/StringTie3/$CONDITION"
gtf="$outdir/${SAMPLE}.${CONDITION}.StringTie3.gtf"
prefix="$outdir/${SAMPLE}.${CONDITION}.StringTie3.gffcompare"
mkdir -p "$outdir"
[[ -s "$gtf" ]] || "$STRINGTIE3" -L -p "$THREADS" -o "$gtf" "$BAM"
run_gffcompare "$REF_GTF" "$gtf" "$prefix"
