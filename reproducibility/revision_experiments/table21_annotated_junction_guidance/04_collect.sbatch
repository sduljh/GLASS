#!/bin/bash
#SBATCH -J AJ_collect
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --ntasks-per-node=1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --qos=cpu96
#SBATCH -p cpu
#SBATCH -o logs/AJ_collect_%j.out
#SBATCH -e logs/AJ_collect_%j.err

set -euo pipefail
date
SCRIPT_DIR="${SCRIPT_DIR:-$PWD}"
cd "$SCRIPT_DIR"
python "$SCRIPT_DIR/collect_results.py" \
    --results-root "$SCRIPT_DIR/results" \
    --output-dir "$SCRIPT_DIR/collected" \
    --expected-rows "${EXPECTED_ROWS:?Set EXPECTED_ROWS}"
date
