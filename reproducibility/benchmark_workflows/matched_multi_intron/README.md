# Intron-count-matched multi-intron validation

This workflow reproduces Supplementary Table 23. Candidate reads contain at
least two introns. Every comparator removes the same number of reads as GLASS
separately within each exact intron-count stratum, controlling both the removal
budget and the number of junction opportunities.

The real-data endpoint is absence of matched short-read junction support; the
simulation endpoint is disagreement with source-isoform truth. Full >=2-intron,
exactly-2-intron and >=3-intron cohorts are evaluated at 0-, 5- and 10-bp
tolerances using 10,000 draws and seed 20260825. See `ANALYSIS_PLAN.md` for the
locked definitions and interpretation rules.

Example:

```bash
python matched_multi_intron_validation.py \
  --mode real --raw-bam raw.bam --glass-bam glass.bam \
  --short-bam matched_short_read.bam \
  --output real.tsv --diagnostics real.json
```

Use `--mode sim`, `--read-to-isoform` and `--truth-gtf` for simulation. Run the
synthetic regression checks with `python test_evaluator.py` and
`python test_summarizer.py`.
