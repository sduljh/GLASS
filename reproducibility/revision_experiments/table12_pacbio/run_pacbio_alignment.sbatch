#!/usr/bin/env bash
#SBATCH -J glass_pacbio
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH -p cpu
#SBATCH -o logs/pacbio_%j.out
#SBATCH -e logs/pacbio_%j.err

set -euo pipefail
: "${FASTQ:?Set FASTQ}"
: "${REF_FA:?Set REF_FA}"
: "${OUT_BAM:?Set OUT_BAM}"

MINIMAP2="${MINIMAP2:-minimap2}"
SAMTOOLS="${SAMTOOLS:-samtools}"
THREADS="${SLURM_CPUS_PER_TASK:-16}"
mkdir -p "$(dirname "$OUT_BAM")" logs

tmp="${OUT_BAM}.tmp.bam"
"$MINIMAP2" -t "$THREADS" -ax splice:hq -uf "$REF_FA" "$FASTQ" \
  | "$SAMTOOLS" sort -@ 6 -m 2G -o "$tmp" -
"$SAMTOOLS" quickcheck "$tmp"
mv "$tmp" "$OUT_BAM"
"$SAMTOOLS" index -@ 6 "$OUT_BAM"

