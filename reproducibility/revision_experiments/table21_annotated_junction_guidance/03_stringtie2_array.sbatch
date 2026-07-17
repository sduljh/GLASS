#!/bin/bash
#SBATCH -J AJ_ST2
#SBATCH --array=1-20%8
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --ntasks-per-node=1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --qos=cpu96
#SBATCH -p cpu
#SBATCH -o logs/AJ_ST2_%A_%a.out
#SBATCH -e logs/AJ_ST2_%A_%a.err

set -euo pipefail
date
SCRIPT_DIR="${SCRIPT_DIR:-$PWD}"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/common.sh"
MANIFEST="${ASM_MANIFEST:-$SCRIPT_DIR/assembler_inputs.tsv}"
STRINGTIE2="${STRINGTIE2:-stringtie}"
GFFCOMPARE="${GFFCOMPARE:-gffcompare}"
SAMTOOLS="${SAMTOOLS:-samtools}"
THREADS="${SLURM_CPUS_PER_TASK:-8}"

load_assembler_row "$MANIFEST"
ensure_bam_index "$BAM"
outdir="$SAMPLE_OUTDIR/assemblies/StringTie2/$CONDITION"
gtf="$outdir/${SAMPLE}.${CONDITION}.StringTie2.gtf"
prefix="$outdir/${SAMPLE}.${CONDITION}.StringTie2.gffcompare"
mkdir -p "$outdir"
if [[ ! -s "$gtf" ]]; then
    "$STRINGTIE2" -L -p "$THREADS" -o "$gtf" "$BAM"
fi
run_gffcompare "$REF_GTF" "$gtf" "$prefix"
date
