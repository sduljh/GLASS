#!/usr/bin/env bash
#SBATCH -J glass_sqanti3
#SBATCH --array=1-2
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -p cpu
#SBATCH -o logs/sqanti3_%A_%a.out
#SBATCH -e logs/sqanti3_%A_%a.err

set -euo pipefail

MANIFEST="${MANIFEST:?Set MANIFEST to the SQANTI3 TSV}"
SQANTI3_QC="${SQANTI3_QC:-sqanti3_qc.py}"
EXTRA_ARGS="${SQANTI_EXTRA_ARGS:-}"

line="$(awk -v i="${SLURM_ARRAY_TASK_ID}" 'BEGIN{FS="\t"} NR==i+1 {print; exit}' "$MANIFEST")"
[[ -n "$line" ]] || { echo "No manifest row for task ${SLURM_ARRAY_TASK_ID}" >&2; exit 1; }
IFS=$'\t' read -r SAMPLE SPECIES ASSEMBLER CONDITION INPUT_GTF REF_GTF REF_FA OUTDIR <<< "$line"

for path in "$INPUT_GTF" "$REF_GTF" "$REF_FA"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 1; }
done
mkdir -p "$OUTDIR" logs
prefix="${SAMPLE}.${ASSEMBLER}.${CONDITION}"

# shellcheck disable=SC2086
"$SQANTI3_QC" "$INPUT_GTF" "$REF_GTF" "$REF_FA" \
  --output "$prefix" --dir "$OUTDIR" --skipORF --report skip $EXTRA_ARGS

classification="$OUTDIR/${prefix}_classification.txt"
[[ -s "$classification" ]] || { echo "Missing SQANTI3 classification: $classification" >&2; exit 1; }

