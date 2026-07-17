# Supplementary Table 15: single-intron filtering baseline

The baseline first runs the standard GLASS preprocessing and representative-
alignment selection. It identifies query names whose selected alignment contains
exactly one intron, then removes all BAM records for those query names. This keeps
the baseline's read definition consistent with the GLASS feature matrix.

```bash
python filter_single_intron_bam.py \
  --glass-code /path/to/GLASS \
  --input-bam sample.bam \
  --output-bam sample.no_single_intron.bam \
  --summary sample.no_single_intron.summary.tsv
samtools index sample.no_single_intron.bam
```

Run the filtered BAM through the same assembler and gffcompare workflow used for
the paired raw and GLASS conditions.
