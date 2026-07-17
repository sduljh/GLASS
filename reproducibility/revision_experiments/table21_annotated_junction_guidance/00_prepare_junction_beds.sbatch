#!/bin/bash
#SBATCH -J AJ_prepare
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --ntasks-per-node=1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --qos=cpu96
#SBATCH -p cpu
#SBATCH -o logs/AJ_prepare_%j.out
#SBATCH -e logs/AJ_prepare_%j.err

set -euo pipefail
date
SCRIPT_DIR="${SCRIPT_DIR:-$PWD}"
cd "$SCRIPT_DIR"
mkdir -p references logs
MANIFEST="${MANIFEST:-$SCRIPT_DIR/samples.tsv}"
[[ -s "$MANIFEST" ]] || { echo "[ERROR] missing manifest: $MANIFEST" >&2; exit 1; }

prepare_one() {
    local species="$1"
    local gtf="$2"
    local fasta="$3"
    local bed="$4"
    local stats="${bed%.bed}.stats.tsv"
    if [[ -s "$bed" && -s "$stats" ]]; then
        echo "[SKIP] existing $bed"
        return 0
    fi
    python "$SCRIPT_DIR/gtf_to_junction_bed12.py" \
        --gtf "$gtf" --fasta "$fasta" --output "${bed}.tmp" --stats "${stats}.tmp"
    [[ "$(awk 'END{print NR}' "${bed}.tmp")" -gt 1000 ]] || {
        echo "[ERROR] too few junctions in ${bed}.tmp" >&2
        exit 1
    }
    awk 'BEGIN{FS=OFS="\t"} NF!=12 || $10!=2 || $2<0 || $3<=$2 {bad++} END{exit bad>0}' "${bed}.tmp"
    mv "${bed}.tmp" "$bed"
    mv "${stats}.tmp" "$stats"
    echo "[DONE] $bed: $(wc -l < "$bed") unique annotated junctions"
}

declare -A seen=()
while IFS=$'\t' read -r sample species fastq fasta gtf bed guided glass outdir; do
    [[ "$sample" != "sample_id" ]] || continue
    [[ -n "${seen[$bed]:-}" ]] && continue
    seen[$bed]=1
    prepare_one "$species" "$gtf" "$fasta" "$bed"
done < "$MANIFEST"

date
