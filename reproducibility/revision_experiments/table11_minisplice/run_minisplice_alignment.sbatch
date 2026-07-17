#!/usr/bin/env bash
#SBATCH -J glass_minisplice
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH -p cpu
#SBATCH -o logs/minisplice_%j.out
#SBATCH -e logs/minisplice_%j.err

set -euo pipefail

: "${FASTQ:?Set FASTQ}"
: "${REF_FA:?Set REF_FA}"
: "${MODEL:?Set the minisplice model file}"
: "${CALIBRATION:?Set the minisplice calibration file}"
: "${OUT_BAM:?Set OUT_BAM}"

MINISPLICE="${MINISPLICE:-minisplice}"
MINIMAP2="${MINIMAP2:-minimap2}"
SAMTOOLS="${SAMTOOLS:-samtools}"
THREADS="${SLURM_CPUS_PER_TASK:-16}"
PRESET="${MINIMAP_PRESET:-splice}"
SPSC="${SPSC:-${OUT_BAM%.bam}.spsc.tsv}"

mkdir -p "$(dirname "$OUT_BAM")" logs
if [[ ! -s "$SPSC" ]]; then
  "$MINISPLICE" predict -t "$THREADS" -c "$CALIBRATION" "$MODEL" "$REF_FA" > "$SPSC"
fi

tmp="${OUT_BAM}.tmp.bam"
"$MINIMAP2" -t "$THREADS" -ax "$PRESET" --spsc="$SPSC" "$REF_FA" "$FASTQ" \
  | "$SAMTOOLS" sort -@ 6 -m 2G -o "$tmp" -
"$SAMTOOLS" quickcheck "$tmp"
mv "$tmp" "$OUT_BAM"
"$SAMTOOLS" index -@ 6 "$OUT_BAM"

