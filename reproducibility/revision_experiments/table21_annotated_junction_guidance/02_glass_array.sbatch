#!/bin/bash
#SBATCH -J AJ_GLASS
#SBATCH --array=1-10%2
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --ntasks-per-node=1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --qos=cpu96
#SBATCH -p cpu
#SBATCH -o logs/AJ_GLASS_%A_%a.out
#SBATCH -e logs/AJ_GLASS_%A_%a.err

set -euo pipefail
date
SCRIPT_DIR="${SCRIPT_DIR:-$PWD}"
cd "$SCRIPT_DIR"
MANIFEST="${MANIFEST:-$SCRIPT_DIR/samples.tsv}"
GLASS_CODE_DIR="${GLASS_CODE_DIR:?Set GLASS_CODE_DIR}"
SAMTOOLS="${SAMTOOLS:-samtools}"

line="$(awk -v i="$SLURM_ARRAY_TASK_ID" 'BEGIN{FS="\t"} NR==i+1 {print; exit}' "$MANIFEST")"
IFS=$'\t' read -r SAMPLE SPECIES FASTQ REF_FA REF_GTF JUNCTION_BED GUIDED_BAM GLASS_BAM SAMPLE_OUTDIR <<< "$line"
echo "[INFO] sample=$SAMPLE species=$SPECIES"
for file in "$GUIDED_BAM" "$REF_GTF" "$GLASS_CODE_DIR/trained_models.pth"; do
    [[ -s "$file" ]] || { echo "[ERROR] missing input: $file" >&2; exit 1; }
done

mkdir -p "$(dirname "$GLASS_BAM")" "$SAMPLE_OUTDIR/qc"
if [[ -s "$GLASS_BAM" && -s "${GLASS_BAM}.bai" ]]; then
    "$SAMTOOLS" quickcheck "$GLASS_BAM"
    echo "[SKIP] existing $GLASS_BAM"
    exit 0
fi

python "$SCRIPT_DIR/glass_runner.py" \
    --glass-code-dir "$GLASS_CODE_DIR" \
    --bam "$GUIDED_BAM" \
    --ref-gtf "$REF_GTF" \
    --out-bam "$GLASS_BAM" \
    --device cpu

"$SAMTOOLS" quickcheck "$GLASS_BAM"
if ! "$SAMTOOLS" index -@ 6 "$GLASS_BAM"; then
    echo "[INFO] coordinate-sorting GLASS output before indexing"
    sorted="${GLASS_BAM}.sorted.tmp.bam"
    "$SAMTOOLS" sort -@ 6 -m 2G -o "$sorted" "$GLASS_BAM"
    mv "$sorted" "$GLASS_BAM"
    "$SAMTOOLS" index -@ 6 "$GLASS_BAM"
fi
"$SAMTOOLS" flagstat -@ 4 "$GLASS_BAM" > "$SAMPLE_OUTDIR/qc/${SAMPLE}.AnnotatedJunc.GLASS.flagstat.txt"
ls -lh "$GLASS_BAM" "${GLASS_BAM}.bai"
date
