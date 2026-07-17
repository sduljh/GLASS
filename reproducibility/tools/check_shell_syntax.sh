#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
count=0
while IFS= read -r -d '' file; do
  bash -n "$file"
  count=$((count + 1))
done < <(find "$root" -type f \( -name '*.sh' -o -name '*.sbatch' \) -print0)
printf 'BASH_SYNTAX_OK files=%d\n' "$count"
