# Supplementary Table 17: standard SQANTI3 classification

SQANTI3 v6.0.1 was run on transcript models assembled before and after GLASS for
ten real datasets and three assemblers. The condensed table reports full-splice
match (FSM), novel-in-catalog (NIC), and novel-not-in-catalog (NNC) counts. Total
includes all SQANTI3 structural categories.

1. Copy `config/sqanti3_manifest.example.tsv` and list paired `before` and `after`
   GTF files.
2. Set the Slurm array range to the number of manifest rows.
3. Submit with `sbatch --export=ALL,MANIFEST=/path/to/manifest.tsv run_sqanti3_array.sbatch`.
4. Run `summarize_sqanti3.py` on the completed manifest.

The optional `SQANTI_EXTRA_ARGS` environment variable can be used for documented
species- or identifier-specific SQANTI3 options. NNC is a structural category,
not a false-positive label.

