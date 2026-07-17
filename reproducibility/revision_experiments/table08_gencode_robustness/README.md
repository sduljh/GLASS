# Supplementary Table 8: GENCODE annotation robustness

This analysis repeats transcript reconstruction evaluation with GENCODE release
50 for human and release M39 for mouse. Run the same assembled GTF files through
gffcompare with the corresponding GENCODE GTF, then collect metrics with
`../common/gffcompare_metrics.py`.

The analysis changes the evaluation annotation only; it does not relabel the
reported structures as biological truth.

