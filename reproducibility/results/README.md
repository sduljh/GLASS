# Result files

This directory contains compact machine-readable outputs for the packaged
benchmarks:

- `short_read_support/`: exact matched short-read support and diagnostics.
- `sqanti3/`: standard SQANTI3 v6.0.1 FSM, NIC, and NNC counts.
- `removed_set_overlap/`: pairwise removed-read and removed-junction overlap.
- `annotation_withholding/`: controlled annotation-withholding summary.
- `annotated_junction_guidance/`: guided-alignment metrics, gffcompare summaries,
  and collector outputs.
- `matched_single_intron/`: removal-budget-matched single-intron validation.
- `matched_multi_intron/`: exact-intron-count-matched multi-intron validation,
  compact summaries and audit metadata.
- `assembly_ablation_all10/`: four-condition assembly-ablation results for ten
  datasets and StringTie2, IsoQuant and Bambu.
