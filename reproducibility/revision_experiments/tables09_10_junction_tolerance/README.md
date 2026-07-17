# Supplementary Tables 9-10: junction-tolerance analysis

For each usable strand-resolved spliced alignment, every intron is compared with
the species-matched annotation. A match requires the same chromosome and strand,
with both splice boundaries within the requested tolerance. The script reports
intron-occurrence NRIR and the proportion of reads for which every intron remains
non-reference.

```bash
python junction_tolerance.py \
  --dataset SRR23513619 \
  --condition Raw \
  --bam SRR23513619.bam \
  --gtf hg38.gtf \
  --tolerances 0 5 10 \
  --output SRR23513619.Raw.tolerance.tsv
```

Run the command for Raw, GLASS, EASTR, 2passtools, and 2passtools+GLASS inputs,
then concatenate the TSV files for the detailed table. The summary table is the
mean of paired per-dataset rates at each tolerance.

