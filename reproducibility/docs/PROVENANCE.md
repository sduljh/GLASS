# Provenance and packaging notes

The public package was assembled from the GLASS analysis archive used for the
major revision. Scientific result files were copied without changing numerical
values. Public workflow wrappers were cleaned only to remove site-specific paths,
credentials, private host transfer code, and one-off debugging commands.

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
still contain old local defaults; use the parameterized revision workflows for new
runs.

