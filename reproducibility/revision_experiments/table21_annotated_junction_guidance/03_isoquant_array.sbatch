#!/bin/bash
#SBATCH -J AJ_IsoQ
#SBATCH --array=1-20%5
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH --ntasks-per-node=1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --qos=cpu96
#SBATCH -p cpu
#SBATCH -o logs/AJ_IsoQ_%A_%a.out
#SBATCH -e logs/AJ_IsoQ_%A_%a.err

set -euo pipefail
date
SCRIPT_DIR="${SCRIPT_DIR:-$PWD}"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/common.sh"
MANIFEST="${ASM_MANIFEST:-$SCRIPT_DIR/assembler_inputs.tsv}"
GFFCOMPARE="${GFFCOMPARE:-gffcompare}"
SAMTOOLS="${SAMTOOLS:-samtools}"
ISOQUANT="${ISOQUANT:-isoquant.py}"
THREADS="${SLURM_CPUS_PER_TASK:-8}"

load_assembler_row "$MANIFEST"
ensure_bam_index "$BAM"
outdir="$SAMPLE_OUTDIR/assemblies/IsoQuant/$CONDITION"
prefix="$outdir/${SAMPLE}.${CONDITION}.IsoQuant.gffcompare"
mkdir -p "$outdir"

find_gtf() {
    find "$outdir" -type f -name '*transcript_models.gtf' -print -quit
}

gtf="$(find_gtf)"
if [[ ! -s "$gtf" ]]; then
    "$ISOQUANT" --reference "$REF_FA" --bam "$BAM" --data_type nanopore \
        --threads "$THREADS" -o "$outdir"
    gtf="$(find_gtf)"
fi
[[ -s "$gtf" ]] || { echo "[ERROR] IsoQuant GTF not found under $outdir" >&2; exit 1; }
run_gffcompare "$REF_GTF" "$gtf" "$prefix"
date
