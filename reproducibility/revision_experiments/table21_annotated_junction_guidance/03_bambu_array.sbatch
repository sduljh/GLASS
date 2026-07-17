#!/bin/bash
#SBATCH -J AJ_Bambu
#SBATCH --array=1-20%3
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G
#SBATCH --ntasks-per-node=1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --qos=cpu96
#SBATCH -p cpu
#SBATCH -o logs/AJ_Bambu_%A_%a.out
#SBATCH -e logs/AJ_Bambu_%A_%a.err

set -euo pipefail
date
SCRIPT_DIR="${SCRIPT_DIR:-$PWD}"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/common.sh"
MANIFEST="${ASM_MANIFEST:-$SCRIPT_DIR/assembler_inputs.tsv}"
GFFCOMPARE="${GFFCOMPARE:-gffcompare}"
SAMTOOLS="${SAMTOOLS:-samtools}"
BAMBU_RSCRIPT="${BAMBU_RSCRIPT:-$SCRIPT_DIR/../common/bambu_wrapper.R}"

load_assembler_row "$MANIFEST"
ensure_bam_index "$BAM"
[[ -s "$BAMBU_RSCRIPT" ]] || { echo "[ERROR] missing Bambu wrapper: $BAMBU_RSCRIPT" >&2; exit 1; }
outdir="$SAMPLE_OUTDIR/assemblies/Bambu/$CONDITION"
gtf="$outdir/extended_annotations.gtf"
prefix="$outdir/${SAMPLE}.${CONDITION}.Bambu.gffcompare"
mkdir -p "$outdir"
if [[ ! -s "$gtf" ]]; then
    Rscript "$BAMBU_RSCRIPT" "$BAM" "$REF_FA" "$REF_GTF" "Free" "$outdir"
fi
[[ -s "$gtf" ]] || { echo "[ERROR] Bambu GTF not found: $gtf" >&2; exit 1; }
run_gffcompare "$REF_GTF" "$gtf" "$prefix"
date
