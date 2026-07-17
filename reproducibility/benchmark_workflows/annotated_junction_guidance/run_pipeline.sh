#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 SAMPLES_TSV GLASS_CODE_DIR RESULTS_ROOT" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SAMPLES_MANIFEST="$1"
GLASS_CODE_DIR="$2"
RESULTS_ROOT="$3"
ASM_MANIFEST="${ASM_MANIFEST:-$RESULTS_ROOT/assembler_inputs.tsv}"
COLLECTED_DIR="${COLLECTED_DIR:-$RESULTS_ROOT/collected}"

python "$SCRIPT_DIR/build_assembler_manifest.py" \
    --samples "$SAMPLES_MANIFEST" --output "$ASM_MANIFEST"
sample_count="$(( $(wc -l < "$SAMPLES_MANIFEST") - 1 ))"
asm_count="$(( $(wc -l < "$ASM_MANIFEST") - 1 ))"
expected_rows="$((sample_count * 2 * 4))"

"$SCRIPT_DIR/prepare_junction_beds.sh" "$SAMPLES_MANIFEST"
for ((row=1; row<=sample_count; row++)); do
    "$SCRIPT_DIR/align_sample.sh" "$SAMPLES_MANIFEST" "$row"
    "$SCRIPT_DIR/run_glass_sample.sh" "$SAMPLES_MANIFEST" "$row" "$GLASS_CODE_DIR"
done

for ((row=1; row<=asm_count; row++)); do
    "$SCRIPT_DIR/run_stringtie2.sh" "$ASM_MANIFEST" "$row"
    "$SCRIPT_DIR/run_stringtie3.sh" "$ASM_MANIFEST" "$row"
    "$SCRIPT_DIR/run_isoquant.sh" "$ASM_MANIFEST" "$row"
    "$SCRIPT_DIR/run_bambu.sh" "$ASM_MANIFEST" "$row"
done

"$SCRIPT_DIR/collect_results.sh" "$RESULTS_ROOT" "$COLLECTED_DIR" "$expected_rows"
