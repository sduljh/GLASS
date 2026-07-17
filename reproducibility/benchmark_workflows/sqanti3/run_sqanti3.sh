#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 MANIFEST_TSV ROW_INDEX" >&2
  exit 2
fi

MANIFEST="$1"
ROW_INDEX="$2"
SQANTI3_QC="${SQANTI3_QC:-sqanti3_qc.py}"
EXTRA_ARGS="${SQANTI_EXTRA_ARGS:-}"

line="$(awk -v i="$ROW_INDEX" 'BEGIN{FS="\t"} NR==i+1 {print; exit}' "$MANIFEST")"
[[ -n "$line" ]] || { echo "No manifest row for index $ROW_INDEX" >&2; exit 1; }
IFS=$'\t' read -r SAMPLE SPECIES ASSEMBLER CONDITION INPUT_GTF REF_GTF REF_FA OUTDIR <<< "$line"

for path in "$INPUT_GTF" "$REF_GTF" "$REF_FA"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 1; }
done
mkdir -p "$OUTDIR"
prefix="${SAMPLE}.${ASSEMBLER}.${CONDITION}"

# shellcheck disable=SC2086
"$SQANTI3_QC" "$INPUT_GTF" "$REF_GTF" "$REF_FA" \
  --output "$prefix" --dir "$OUTDIR" --skipORF --report skip $EXTRA_ARGS

classification="$OUTDIR/${prefix}_classification.txt"
[[ -s "$classification" ]] || { echo "Missing SQANTI3 classification: $classification" >&2; exit 1; }
