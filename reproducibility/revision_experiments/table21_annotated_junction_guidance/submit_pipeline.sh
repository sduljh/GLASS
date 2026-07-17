#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
mkdir -p logs references results collected
SAMPLES_MANIFEST="${SAMPLES_MANIFEST:-$SCRIPT_DIR/samples.tsv}"
ASM_MANIFEST="${ASM_MANIFEST:-$SCRIPT_DIR/assembler_inputs.tsv}"
[[ -s "$SAMPLES_MANIFEST" ]] || { echo "Missing samples manifest: $SAMPLES_MANIFEST" >&2; exit 1; }
python "$SCRIPT_DIR/build_assembler_manifest.py" --samples "$SAMPLES_MANIFEST" --output "$ASM_MANIFEST"
sample_count="$(( $(wc -l < "$SAMPLES_MANIFEST") - 1 ))"
asm_count="$(( $(wc -l < "$ASM_MANIFEST") - 1 ))"
expected_rows="$((sample_count * 2 * 4))"

submit() {
    local output
    output="$(sbatch "$@")"
    echo "$output" >&2
    awk '{print $NF}' <<< "$output"
}

prepare_job="$(submit --export="ALL,MANIFEST=$SAMPLES_MANIFEST" 00_prepare_junction_beds.sbatch)"
align_job="$(submit --array="1-${sample_count}%3" --export="ALL,MANIFEST=$SAMPLES_MANIFEST" --dependency="afterok:${prepare_job}" 01_align_array.sbatch)"
glass_job="$(submit --array="1-${sample_count}%2" --export="ALL,MANIFEST=$SAMPLES_MANIFEST" --dependency="afterok:${align_job}" 02_glass_array.sbatch)"

st2_job="$(submit --array="1-${asm_count}%8" --export="ALL,ASM_MANIFEST=$ASM_MANIFEST" --dependency="afterok:${glass_job}" 03_stringtie2_array.sbatch)"
st3_job="$(submit --array="1-${asm_count}%8" --export="ALL,ASM_MANIFEST=$ASM_MANIFEST" --dependency="afterok:${glass_job}" 03_stringtie3_array.sbatch)"
isoquant_job="$(submit --array="1-${asm_count}%5" --export="ALL,ASM_MANIFEST=$ASM_MANIFEST" --dependency="afterok:${glass_job}" 03_isoquant_array.sbatch)"
bambu_job="$(submit --array="1-${asm_count}%3" --export="ALL,ASM_MANIFEST=$ASM_MANIFEST" --dependency="afterok:${glass_job}" 03_bambu_array.sbatch)"
collect_job="$(submit --export="ALL,EXPECTED_ROWS=$expected_rows" --dependency="afterok:${st2_job}:${st3_job}:${isoquant_job}:${bambu_job}" 04_collect.sbatch)"

cat <<EOF
prepare=${prepare_job}
align=${align_job}
glass=${glass_job}
stringtie2=${st2_job}
stringtie3=${st3_job}
isoquant=${isoquant_job}
bambu=${bambu_job}
collect=${collect_job}
EOF
