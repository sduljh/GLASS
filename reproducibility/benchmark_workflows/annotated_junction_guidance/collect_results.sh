#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RESULTS_ROOT="${1:?Usage: $0 RESULTS_ROOT OUTPUT_DIR EXPECTED_ROWS}"
OUTPUT_DIR="${2:?Usage: $0 RESULTS_ROOT OUTPUT_DIR EXPECTED_ROWS}"
EXPECTED_ROWS="${3:?Usage: $0 RESULTS_ROOT OUTPUT_DIR EXPECTED_ROWS}"
python "$SCRIPT_DIR/collect_results.py" \
    --results-root "$RESULTS_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --expected-rows "$EXPECTED_ROWS"
