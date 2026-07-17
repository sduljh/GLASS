#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 ]]; then
  echo "Usage: $0 GLASS_DIR FULL_GTF TEST_BAM TRAIN_BAMS_FILE VAL_BAM OUTDIR" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GLASS_DIR="$1"
FULL_GTF="$2"
TEST_BAM="$3"
TRAIN_BAMS_FILE="$4"
VAL_BAM="$5"
OUTDIR="$6"
SCRIPT="$SCRIPT_DIR/annotation_withholding_stress_test.py"
PATCHED_BAM_CLEAN="$SCRIPT_DIR/bam_clean_withhold.py"
mkdir -p "$OUTDIR"

[[ -f "$PATCHED_BAM_CLEAN" ]] || { echo "Missing withholding patch: $PATCHED_BAM_CLEAN" >&2; exit 1; }
[[ -d "$GLASS_DIR" ]] || { echo "Missing GLASS copy: $GLASS_DIR" >&2; exit 1; }
cp "$PATCHED_BAM_CLEAN" "$GLASS_DIR/bam_clean.py"

MASK_PREFIX="$OUTDIR/human_refseq_holdout"
python "$SCRIPT" prepare \
  --gtf "$FULL_GTF" \
  --raw-bam "$TEST_BAM" \
  --out-prefix "$MASK_PREFIX" \
  --fraction 0.05 \
  --max-transcripts 2000 \
  --seed 42

TEST_LINK="$OUTDIR/annotation_holdout.bam"
ln -sf "$TEST_BAM" "$TEST_LINK"
FILTERED_BAM="$OUTDIR/annotation_holdout_filter.bam"
[[ ! -e "$FILTERED_BAM" ]] || { echo "Output exists: $FILTERED_BAM" >&2; exit 1; }

mapfile -t TRAIN_BAMS < "$TRAIN_BAMS_FILE"
[[ "${#TRAIN_BAMS[@]}" -gt 0 ]] || { echo "No training BAMs listed" >&2; exit 1; }

cd "$OUTDIR"
PYTHONPATH="$GLASS_DIR" python "$GLASS_DIR/GLASS.py" \
  --train_junction_gtf_file "${MASK_PREFIX}.masked.gtf" \
  --train_bam_files "${TRAIN_BAMS[@]}" \
  --val_bam_file "$VAL_BAM" \
  --val_junction_gtf_file "${MASK_PREFIX}.masked.gtf" \
  --train_device cpu \
  --test_device cpu \
  "$TEST_LINK"

[[ -s "$FILTERED_BAM" ]] || { echo "GLASS did not generate $FILTERED_BAM" >&2; exit 1; }
python "$SCRIPT" score \
  --hidden-introns "${MASK_PREFIX}.hidden_introns.tsv" \
  --raw-bam "$TEST_BAM" \
  --filtered-bam "$FILTERED_BAM" \
  --out "$OUTDIR/annotation_withholding_score.tsv"
