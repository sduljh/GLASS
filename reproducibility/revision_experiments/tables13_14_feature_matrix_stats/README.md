# Supplementary Tables 13-14: read-level feature statistics

This analysis calls the same GLASS preprocessing functions used for graph
construction. It therefore applies the same usable-record rules and the same
representative-alignment selection before calculating read-level statistics.

```bash
python feature_matrix_stats.py label0 \
  --glass-code /path/to/GLASS \
  --dataset SRR23513619 \
  --bam SRR23513619.bam \
  --gtf hg38.gtf \
  --output SRR23513619.label0.tsv

python feature_matrix_stats.py compare \
  --glass-code /path/to/GLASS \
  --dataset SRR23513619 \
  --raw-bam SRR23513619.bam \
  --filtered-bam SRR23513619_filter.bam \
  --output SRR23513619.intron_count.tsv
```

Run one sample per Slurm job for large BAM files and concatenate the TSV rows
after all jobs complete.

