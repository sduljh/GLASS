#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 LABEL OUTPUT_TSV COMMAND [ARG ...]" >&2
  exit 2
fi

LABEL="$1"
OUTPUT="$2"
shift 2
TIME_FILE="${TIME_FILE:-${OUTPUT}.time.txt}"
mkdir -p "$(dirname "$OUTPUT")"

start_epoch="$(date +%s)"
/usr/bin/time -v -o "$TIME_FILE" -- "$@"
end_epoch="$(date +%s)"

max_rss_kb="$(awk -F: '/Maximum resident set size/{gsub(/^[ \t]+/,"",$2); print $2}' "$TIME_FILE")"
elapsed_seconds="$((end_epoch - start_epoch))"
printf -v command_string '%q ' "$@"

if [[ ! -s "$OUTPUT" ]]; then
  printf 'label\truntime_seconds\tpeak_rss_kb\tcommand\n' > "$OUTPUT"
fi
printf '%s\t%s\t%s\t%s\n' "$LABEL" "$elapsed_seconds" "$max_rss_kb" "$command_string" >> "$OUTPUT"
