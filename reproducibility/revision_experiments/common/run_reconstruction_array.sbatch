#!/usr/bin/env bash
#SBATCH -J glass_assemble
#SBATCH --array=1-2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -p cpu
#SBATCH -o logs/assemble_%A_%a.out
#SBATCH -e logs/assemble_%A_%a.err

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="${MANIFEST:?Set MANIFEST to a reconstruction TSV}"
THREADS="${SLURM_CPUS_PER_TASK:-8}"
SAMTOOLS="${SAMTOOLS:-samtools}"
GFFCOMPARE="${GFFCOMPARE:-gffcompare}"

line="$(awk -v i="${SLURM_ARRAY_TASK_ID}" 'BEGIN{FS="\t"} NR==i+1 {print; exit}' "$MANIFEST")"
[[ -n "$line" ]] || { echo "No manifest row for task ${SLURM_ARRAY_TASK_ID}" >&2; exit 1; }
IFS=$'\t' read -r DATASET INPUT ASSEMBLER MODE BAM REF_FA REF_GTF OUTDIR DATA_TYPE <<< "$line"

for path in "$BAM" "$REF_FA" "$REF_GTF"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 1; }
done
mkdir -p "$OUTDIR" logs
"$SAMTOOLS" quickcheck "$BAM"

case "$ASSEMBLER" in
  StringTie2)
    binary="${STRINGTIE2:-stringtie}"
    gtf="$OUTDIR/${DATASET}.${INPUT}.StringTie2.gtf"
    guided=()
    [[ "$MODE" == "Guided" ]] && guided=(-G "$REF_GTF")
    "$binary" -L -p "$THREADS" "${guided[@]}" -o "$gtf" "$BAM"
    ;;
  StringTie3)
    binary="${STRINGTIE3:-stringtie3}"
    gtf="$OUTDIR/${DATASET}.${INPUT}.StringTie3.gtf"
    guided=()
    [[ "$MODE" == "Guided" ]] && guided=(-G "$REF_GTF")
    "$binary" -L -p "$THREADS" "${guided[@]}" -o "$gtf" "$BAM"
    ;;
  IsoQuant)
    isoquant="${ISOQUANT:-isoquant.py}"
    iq_out="$OUTDIR/isoquant"
    guided=()
    [[ "$MODE" == "Guided" ]] && guided=(--genedb "$REF_GTF")
    "$isoquant" --reference "$REF_FA" --bam "$BAM" --data_type "$DATA_TYPE" \
      --threads "$THREADS" "${guided[@]}" -o "$iq_out"
    gtf="$(find "$iq_out" -type f -name '*transcript_models.gtf' -print -quit)"
    ;;
  Bambu)
    Rscript "${BAMBU_WRAPPER:-$SCRIPT_DIR/bambu_wrapper.R}" \
      "$BAM" "$REF_FA" "$REF_GTF" "$MODE" "$OUTDIR/bambu"
    gtf="$OUTDIR/bambu/extended_annotations.gtf"
    ;;
  *)
    echo "Unsupported assembler: $ASSEMBLER" >&2
    exit 1
    ;;
esac

[[ -s "$gtf" ]] || { echo "Assembler output GTF missing: $gtf" >&2; exit 1; }
prefix="$OUTDIR/${DATASET}.${INPUT}.${ASSEMBLER}.${MODE}.gffcompare"
"$GFFCOMPARE" -r "$REF_GTF" -o "$prefix" "$gtf" > "${prefix}.stdout" 2> "${prefix}.stderr"

for candidate in "$prefix" "${prefix}.stats" "${prefix}.stderr" "${prefix}.stdout"; do
  if [[ -s "$candidate" ]] && grep -qE 'Query mRNAs|Intron chain level' "$candidate"; then
    cp "$candidate" "${prefix}.summary.txt"
    exit 0
  fi
done
echo "Could not identify gffcompare summary for $gtf" >&2
exit 1

