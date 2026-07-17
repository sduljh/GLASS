#!/usr/bin/env bash
#SBATCH -J glass_resource
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -p cpu
#SBATCH -o logs/resource_%j.out
#SBATCH -e logs/resource_%j.err

set -euo pipefail

: "${COMMAND:?Export COMMAND with the command to benchmark}"
LABEL="${LABEL:-unnamed}"
OUTPUT="${OUTPUT:-resource_usage.tsv}"
TIME_FILE="${TIME_FILE:-resource_usage.${SLURM_JOB_ID:-manual}.txt}"

mkdir -p "$(dirname "$OUTPUT")" logs
start_epoch="$(date +%s)"
/usr/bin/time -v -o "$TIME_FILE" bash -lc "$COMMAND"
end_epoch="$(date +%s)"

max_rss_kb="$(awk -F: '/Maximum resident set size/{gsub(/^[ \t]+/,"",$2); print $2}' "$TIME_FILE")"
elapsed_seconds="$((end_epoch - start_epoch))"

if [[ ! -s "$OUTPUT" ]]; then
    printf 'label\truntime_seconds\tpeak_rss_kb\tcommand\n' > "$OUTPUT"
fi
printf '%s\t%s\t%s\t%s\n' "$LABEL" "$elapsed_seconds" "$max_rss_kb" "$COMMAND" >> "$OUTPUT"

