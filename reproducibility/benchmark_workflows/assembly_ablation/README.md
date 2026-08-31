# Ten-dataset downstream assembly ablation

This workflow reproduces Supplementary Tables 24 and 25 for all ten real
datasets and three transcript assemblers: StringTie2, IsoQuant and Bambu.

For each dataset, `scripts/prepare_ablation_bams.py` constructs four conditions:
raw, full GLASS, removal of only the GLASS-selected single-intron reads, and
removal of only the GLASS-selected multi-intron reads. Assemble every condition
with identical settings, evaluate with gffcompare, and use
`scripts/parse_gffcompare_stats.py` and `scripts/summarize_ablation.py` to collect
the paired contrasts. The fixed design and interpretation are in
`ANALYSIS_PLAN.md`.

Copy `config/datasets.example.tsv` to `config/datasets.tsv` and replace the path
placeholders. The common reconstruction commands are documented in
`../common/`. The final compact results are in
`../../results/assembly_ablation_all10/`.
