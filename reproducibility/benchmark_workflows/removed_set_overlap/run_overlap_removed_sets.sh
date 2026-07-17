#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 DATA_ROOT MINISPLICE_ROOT OUTDIR [SAMPLE ...]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_ROOT="$1"
MINISPLICE_ROOT="$2"
OUTDIR="$3"
shift 3
mkdir -p "$OUTDIR"

sample_args=()
[[ $# -gt 0 ]] && sample_args=(--samples "$@")
python "$SCRIPT_DIR/overlap_removed_reads_junctions.py" \
  --data-root "$DATA_ROOT" \
  --minisplice-root "$MINISPLICE_ROOT" \
  --outdir "$OUTDIR" \
  "${sample_args[@]}"
