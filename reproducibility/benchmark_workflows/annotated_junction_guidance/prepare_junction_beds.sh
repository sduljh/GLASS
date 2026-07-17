#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="${1:?Usage: $0 SAMPLES_TSV}"
[[ -s "$MANIFEST" ]] || { echo "[ERROR] missing manifest: $MANIFEST" >&2; exit 1; }

prepare_one() {
    local gtf="$1"
    local fasta="$2"
    local bed="$3"
    local stats="${bed%.bed}.stats.tsv"
    if [[ -s "$bed" && -s "$stats" ]]; then
        echo "[SKIP] existing $bed"
        return 0
    fi
    mkdir -p "$(dirname "$bed")"
    python "$SCRIPT_DIR/gtf_to_junction_bed12.py" \
        --gtf "$gtf" --fasta "$fasta" --output "${bed}.tmp" --stats "${stats}.tmp"
    [[ "$(awk 'END{print NR}' "${bed}.tmp")" -gt 1000 ]] || {
        echo "[ERROR] too few junctions in ${bed}.tmp" >&2
        exit 1
    }
    awk 'BEGIN{FS=OFS="\t"} NF!=12 || $10!=2 || $2<0 || $3<=$2 {bad++} END{exit bad>0}' "${bed}.tmp"
    mv "${bed}.tmp" "$bed"
    mv "${stats}.tmp" "$stats"
}

declare -A seen=()
while IFS=$'\t' read -r sample species fastq fasta gtf bed guided glass outdir; do
    [[ "$sample" != "sample_id" ]] || continue
    [[ -n "${seen[$bed]:-}" ]] && continue
    seen[$bed]=1
    prepare_one "$gtf" "$fasta" "$bed"
done < "$MANIFEST"
