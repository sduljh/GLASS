#!/bin/bash
#SBATCH --job-name=glass_withhold
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=72:00:00
#SBATCH -p cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTDIR="${OUTDIR:-$SCRIPT_DIR/results}"
mkdir -p "${OUTDIR}/logs"

SCRIPT="$SCRIPT_DIR/annotation_withholding_stress_test.py"
: "${GLASS_DIR:?Set GLASS_DIR to an experiment-local copy of GLASS}"
PATCHED_BAM_CLEAN="$SCRIPT_DIR/bam_clean_withhold.py"
: "${FULL_GTF:?Set FULL_GTF}"
: "${TEST_BAM:?Set TEST_BAM}"
: "${TRAIN_BAMS_FILE:?Set TRAIN_BAMS_FILE with one BAM path per line}"
: "${VAL_BAM:?Set VAL_BAM}"

if [[ ! -f "${PATCHED_BAM_CLEAN}" ]]; then
  echo "Missing withholding patch: ${PATCHED_BAM_CLEAN}" >&2
  exit 1
fi
if [[ ! -d "${GLASS_DIR}" ]]; then
  echo "Missing experiment-local GLASS copy: ${GLASS_DIR}" >&2
  exit 1
fi
cp "${PATCHED_BAM_CLEAN}" "${GLASS_DIR}/bam_clean.py"

MASK_PREFIX=${OUTDIR}/human_refseq_holdout_SRR23513619

python "${SCRIPT}" prepare \
  --gtf "${FULL_GTF}" \
  --raw-bam "${TEST_BAM}" \
  --out-prefix "${MASK_PREFIX}" \
  --fraction 0.05 \
  --max-transcripts 2000 \
  --seed 42

TEST_LINK=${OUTDIR}/SRR23513619_holdout.bam
ln -sf "${TEST_BAM}" "${TEST_LINK}"
FILTERED_BAM=${OUTDIR}/SRR23513619_holdout_filter.bam
[[ ! -e "$FILTERED_BAM" ]] || { echo "Output exists: $FILTERED_BAM" >&2; exit 1; }

cd "${OUTDIR}"

mapfile -t TRAIN_BAMS < "$TRAIN_BAMS_FILE"
[[ "${#TRAIN_BAMS[@]}" -gt 0 ]] || { echo "No training BAMs listed" >&2; exit 1; }

PYTHONPATH="${GLASS_DIR}" python "${GLASS_DIR}/GLASS.py" \
  --train_junction_gtf_file "${MASK_PREFIX}.masked.gtf" \
  --train_bam_files "${TRAIN_BAMS[@]}" \
  --val_bam_file "$VAL_BAM" \
  --val_junction_gtf_file "${MASK_PREFIX}.masked.gtf" \
  --train_device cpu \
  --test_device cpu \
  "${TEST_LINK}"

if [[ ! -s "${FILTERED_BAM}" ]]; then
  echo "GLASS did not generate a non-empty filtered BAM: ${FILTERED_BAM}" >&2
  exit 1
fi

python "${SCRIPT}" score \
  --hidden-introns "${MASK_PREFIX}.hidden_introns.tsv" \
  --raw-bam "${TEST_BAM}" \
  --filtered-bam "${FILTERED_BAM}" \
  --out "${OUTDIR}/human_refseq_holdout_SRR23513619_score.tsv"
