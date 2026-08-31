# Matched-budget single-intron validation

This workflow reproduces Supplementary Table 22. It restricts analysis to
primary single-intron alignments and gives GLASS, random selection, lowest MAPQ
and highest soft-clipping the same removal budget.

Real-data evaluation uses the matched Illumina dataset SRR4235527 as independent
junction support for SRR23513619. Simulation evaluation compares each alignment
junction with the known source isoform. Both use 0-, 5- and 10-bp boundary
tolerances, 10,000 Monte Carlo draws and seed 20260825.

Example real-data invocation:

```bash
python matched_single_intron_validation.py \
  --mode real --raw-bam raw.bam --glass-bam glass.bam \
  --short-bam matched_short_read.bam \
  --output real.tsv --diagnostics real.json
```

For simulation, use `--mode sim` with `--read-to-isoform` and `--truth-gtf`.
The published detailed output is in
`../../results/matched_single_intron/matched_budget_single_intron_detailed.tsv`.
