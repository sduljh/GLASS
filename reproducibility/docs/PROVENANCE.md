# Provenance and packaging notes

The package consolidates the code and compact outputs used to benchmark GLASS.
Scientific result files were copied without changing numerical values. Portable
workflow wrappers exclude site-specific paths, credentials, private transfer
code, and one-off debugging commands.

The following large files are intentionally excluded:

- raw and filtered BAM/SAM/CRAM files;
- FASTQ/FASTA downloads that are available from public archives;
- assembler GTF directories and gffcompare auxiliary files when the compact
  summaries are sufficient;
- DGL graph files and temporary feature matrices;
- private SSH keys and password helper files.

The internal cluster used absolute `/storage/...` paths. Public manifests use
placeholders so that users can reproduce the workflows on another filesystem.
Historical scripts under `legacy_experiments/` are retained as provenance and may
still contain old local defaults; use the parameterized workflows under
`benchmark_workflows/` for new runs.
