# Shared reconstruction and metric utilities

`run_reconstruction_array.sbatch` runs one manifest row with IsoQuant, Bambu,
StringTie2, or StringTie3 and evaluates the resulting GTF with gffcompare.
`gffcompare_metrics.py` converts gffcompare summaries to the common manuscript
metric schema. `run_with_resources.sbatch` records wall-clock runtime and maximum
resident set size for a command.

The reconstruction manifest columns are:

`dataset`, `input`, `assembler`, `mode`, `bam`, `ref_fasta`, `ref_gtf`,
`output_dir`, and `data_type`.

Set the Slurm array length to the number of data rows. Paths to external binaries
can be supplied with `STRINGTIE2`, `STRINGTIE3`, `ISOQUANT`, `GFFCOMPARE`, and
`SAMTOOLS`. Bambu uses the included R wrapper by default.

