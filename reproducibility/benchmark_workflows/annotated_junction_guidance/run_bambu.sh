#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/common.sh"
MANIFEST="${1:?Usage: $0 ASSEMBLER_MANIFEST ROW_INDEX}"
ROW_INDEX="${2:?Usage: $0 ASSEMBLER_MANIFEST ROW_INDEX}"
BAMBU_RSCRIPT="${BAMBU_RSCRIPT:-$SCRIPT_DIR/../common/bambu_wrapper.R}"

load_assembler_row "$MANIFEST" "$ROW_INDEX"
ensure_bam_index "$BAM"
[[ -s "$BAMBU_RSCRIPT" ]] || { echo "[ERROR] missing Bambu wrapper: $BAMBU_RSCRIPT" >&2; exit 1; }
outdir="$SAMPLE_OUTDIR/assemblies/Bambu/$CONDITION"
gtf="$outdir/extended_annotations.gtf"
prefix="$outdir/${SAMPLE}.${CONDITION}.Bambu.gffcompare"
mkdir -p "$outdir"
[[ -s "$gtf" ]] || Rscript "$BAMBU_RSCRIPT" "$BAM" "$REF_FA" "$REF_GTF" Free "$outdir"
[[ -s "$gtf" ]] || { echo "[ERROR] Bambu GTF not found: $gtf" >&2; exit 1; }
run_gffcompare "$REF_GTF" "$gtf" "$prefix"
