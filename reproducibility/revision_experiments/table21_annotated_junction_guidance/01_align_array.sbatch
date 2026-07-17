#!/bin/bash
#SBATCH -J AJ_align
#SBATCH --array=1-10%3
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --ntasks-per-node=1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --qos=cpu96
#SBATCH -p cpu
#SBATCH -o logs/AJ_align_%A_%a.out
#SBATCH -e logs/AJ_align_%A_%a.err

set -euo pipefail
date
SCRIPT_DIR="${SCRIPT_DIR:-$PWD}"
cd "$SCRIPT_DIR"
MANIFEST="${MANIFEST:-$SCRIPT_DIR/samples.tsv}"
MINIMAP2="${MINIMAP2:-minimap2}"
SAMTOOLS="${SAMTOOLS:-samtools}"
THREADS="${SLURM_CPUS_PER_TASK:-16}"

line="$(awk -v i="$SLURM_ARRAY_TASK_ID" 'BEGIN{FS="\t"} NR==i+1 {print; exit}' "$MANIFEST")"
IFS=$'\t' read -r SAMPLE SPECIES FASTQ REF_FA REF_GTF JUNCTION_BED GUIDED_BAM GLASS_BAM SAMPLE_OUTDIR <<< "$line"
echo "[INFO] sample=$SAMPLE species=$SPECIES"
for file in "$FASTQ" "$REF_FA" "$REF_GTF" "$JUNCTION_BED"; do
    [[ -s "$file" ]] || { echo "[ERROR] missing input: $file" >&2; exit 1; }
done
[[ "$(awk 'END{print NR}' "$JUNCTION_BED")" -gt 1000 ]] || {
    echo "[ERROR] invalid or empty junction BED: $JUNCTION_BED" >&2
    exit 1
}

mkdir -p "$(dirname "$GUIDED_BAM")" "$SAMPLE_OUTDIR/qc"
if [[ -s "$GUIDED_BAM" && -s "${GUIDED_BAM}.bai" ]]; then
    "$SAMTOOLS" quickcheck "$GUIDED_BAM"
    echo "[SKIP] existing $GUIDED_BAM"
    exit 0
fi

tmp_bam="${GUIDED_BAM}.tmp.bam"
tmp_prefix="${SAMPLE_OUTDIR}/bam/${SAMPLE}.AnnotatedJunc.sorttmp"
rm -f "$tmp_bam" "${tmp_prefix}".*

"$MINIMAP2" -t "$THREADS" -ax splice --junc-bed "$JUNCTION_BED" "$REF_FA" "$FASTQ" \
    2> "$SAMPLE_OUTDIR/qc/${SAMPLE}.AnnotatedJunc.minimap2.log" \
  | "$SAMTOOLS" sort -@ 6 -m 2G -T "$tmp_prefix" -o "$tmp_bam" -

"$SAMTOOLS" quickcheck "$tmp_bam"
mv "$tmp_bam" "$GUIDED_BAM"
"$SAMTOOLS" index -@ 6 "$GUIDED_BAM"
"$SAMTOOLS" flagstat -@ 4 "$GUIDED_BAM" > "$SAMPLE_OUTDIR/qc/${SAMPLE}.AnnotatedJunc.flagstat.txt"
"$SAMTOOLS" view -H "$GUIDED_BAM" | grep '^@PG' > "$SAMPLE_OUTDIR/qc/${SAMPLE}.AnnotatedJunc.programs.txt"
ls -lh "$GUIDED_BAM" "${GUIDED_BAM}.bai"
date
