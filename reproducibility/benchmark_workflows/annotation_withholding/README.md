# Annotation-withholding stress test

The `prepare` stage selects up to 2,000 eligible multi-exon RefSeq transcript
models with fixed seed 42, removes them from the training annotation, and records
hidden introns that are directly observed in the raw BAM. GLASS is then retrained
with the masked annotation. The `score` stage measures retention of the observed
hidden introns and of query names supporting at least one hidden intron.

```bash
python annotation_withholding_stress_test.py prepare \
  --gtf hg38.gtf --raw-bam SRR23513619.bam \
  --out-prefix withholding --fraction 0.05 \
  --max-transcripts 2000 --seed 42

# Retrain and apply GLASS with withholding.masked.gtf.

python annotation_withholding_stress_test.py score \
  --hidden-introns withholding.hidden_introns.tsv \
  --raw-bam SRR23513619.bam \
  --filtered-bam withholding.filtered.bam \
  --out withholding.score.tsv
```

The patch files in `withholding_patch/` preserve prediction-to-feature mapping
during this controlled retraining run. This is an annotation-withholding proxy,
not a complete simulation of novel transcript biology.

`run_annotation_withholding.sh` provides a complete command-line driver. It
requires an experiment-local copy of the GLASS source because the workflow
temporarily replaces `bam_clean.py` in that copy.
