#!/bin/bash
#SBATCH --job-name=glass_sr_scope
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTDIR="${OUTDIR:-$SCRIPT_DIR/results}"
PYTHON="${PYTHON:-python}"
: "${RAW_BAM:?Set RAW_BAM}"
: "${FILTERED_BAM:?Set FILTERED_BAM}"
: "${SHORT_BAM:?Set SHORT_BAM}"
: "${REFSEQ_GTF:?Set REFSEQ_GTF}"
: "${GENCODE_GTF:?Set GENCODE_GTF}"
mkdir -p "${OUTDIR}/logs"

expected=()
[[ -n "${EXPECTED_REMOVED:-}" ]] && expected=(--expected-removed "$EXPECTED_REMOVED")
"$PYTHON" "$SCRIPT_DIR/short_read_support_glass_scope.py" \
  --raw-bam "$RAW_BAM" \
  --filtered-bam "$FILTERED_BAM" \
  --short-bam "$SHORT_BAM" \
  --refseq-gtf "$REFSEQ_GTF" \
  --gencode-gtf "$GENCODE_GTF" \
  --output "${OUTDIR}/short_read_support_glass_scope.tsv" \
  --diagnostics "${OUTDIR}/short_read_support_glass_scope_diagnostics.tsv" \
  --threads "${SLURM_CPUS_PER_TASK:-8}" \
  "${expected[@]}"
