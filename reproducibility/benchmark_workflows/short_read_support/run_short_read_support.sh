#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 ]]; then
  echo "Usage: $0 RAW_BAM FILTERED_BAM SHORT_BAM REFSEQ_GTF GENCODE_GTF OUTDIR [THREADS]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RAW_BAM="$1"
FILTERED_BAM="$2"
SHORT_BAM="$3"
REFSEQ_GTF="$4"
GENCODE_GTF="$5"
OUTDIR="$6"
THREADS="${7:-${THREADS:-8}}"
PYTHON="${PYTHON:-python}"
mkdir -p "$OUTDIR"

expected=()
[[ -n "${EXPECTED_REMOVED:-}" ]] && expected=(--expected-removed "$EXPECTED_REMOVED")
"$PYTHON" "$SCRIPT_DIR/short_read_support_glass_scope.py" \
  --raw-bam "$RAW_BAM" \
  --filtered-bam "$FILTERED_BAM" \
  --short-bam "$SHORT_BAM" \
  --refseq-gtf "$REFSEQ_GTF" \
  --gencode-gtf "$GENCODE_GTF" \
  --output "$OUTDIR/short_read_support_glass_scope.tsv" \
  --diagnostics "$OUTDIR/short_read_support_glass_scope_diagnostics.tsv" \
  --threads "$THREADS" \
  "${expected[@]}"
