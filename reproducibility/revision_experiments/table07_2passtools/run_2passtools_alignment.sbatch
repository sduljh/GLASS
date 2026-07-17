#!/usr/bin/env bash
#SBATCH -J glass_2pass
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH -p cpu
#SBATCH -o logs/2passtools_%j.out
#SBATCH -e logs/2passtools_%j.err

set -euo pipefail

: "${FIRST_PASS_BAM:?Set FIRST_PASS_BAM}"
: "${FASTQ:?Set FASTQ}"
: "${REF_FA:?Set REF_FA}"
: "${OUT_BAM:?Set OUT_BAM}"

TWOPASSTOOLS="${TWOPASSTOOLS:-2passtools}"
MINIMAP2="${MINIMAP2:-minimap2}"
SAMTOOLS="${SAMTOOLS:-samtools}"
THREADS="${SLURM_CPUS_PER_TASK:-16}"
PREFIX="${PREFIX:-${OUT_BAM%.bam}}"

mkdir -p "$(dirname "$OUT_BAM")" logs
"$TWOPASSTOOLS" score -o "${PREFIX}.junctions.bed" -f "$REF_FA" "$FIRST_PASS_BAM"
"$TWOPASSTOOLS" filter --exprs decision_tree_2_pred \
  "${PREFIX}.junctions.bed" -o "${PREFIX}.filtered_junctions.bed"

tmp="${OUT_BAM}.tmp.bam"
"$MINIMAP2" -t "$THREADS" -ax splice --cs=long \
  --junc-bed "${PREFIX}.filtered_junctions.bed" "$REF_FA" "$FASTQ" \
  | "$SAMTOOLS" sort -@ 6 -m 2G -o "$tmp" -
"$SAMTOOLS" quickcheck "$tmp"
mv "$tmp" "$OUT_BAM"
"$SAMTOOLS" index -@ 6 "$OUT_BAM"

