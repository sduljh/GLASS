#!/bin/bash
#SBATCH --job-name=glass_overlap
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH -p cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTDIR="${OUTDIR:-$SCRIPT_DIR/results}"
: "${DATA_ROOT:?Set DATA_ROOT to sample BAM directories}"
: "${MINISPLICE_ROOT:?Set MINISPLICE_ROOT}"
mkdir -p "${OUTDIR}/logs"

sample_args=()
if [[ -n "${SAMPLES:-}" ]]; then
  read -r -a sample_list <<< "$SAMPLES"
  sample_args=(--samples "${sample_list[@]}")
fi
python "$SCRIPT_DIR/overlap_removed_reads_junctions.py" \
  --data-root "$DATA_ROOT" \
  --minisplice-root "$MINISPLICE_ROOT" \
  --outdir "${OUTDIR}" \
  "${sample_args[@]}"
