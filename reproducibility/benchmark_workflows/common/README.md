# Shared reconstruction and metric utilities

`run_reconstruction.sh` runs one manifest row with IsoQuant, Bambu, StringTie2,
or StringTie3 and evaluates the resulting GTF with gffcompare.
`gffcompare_metrics.py` converts gffcompare summaries to a common metric schema.
`run_with_resources.sh` records wall-clock runtime and maximum resident set size
for a command.

The reconstruction manifest columns are:

`dataset`, `input`, `assembler`, `mode`, `bam`, `ref_fasta`, `ref_gtf`,
`output_dir`, and `data_type`.

Run `bash run_reconstruction.sh MANIFEST_TSV ROW_INDEX`, where `ROW_INDEX` is
one-based and excludes the header. Paths to external binaries can be supplied
with `STRINGTIE2`, `STRINGTIE3`, `ISOQUANT`, `GFFCOMPARE`, and `SAMTOOLS`.
Bambu uses the included R wrapper by default.
