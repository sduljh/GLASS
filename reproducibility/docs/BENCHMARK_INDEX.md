# Benchmark index

This index maps each GLASS benchmark to its portable implementation and compact
result files.

| Analysis | Workflow or source code | Packaged results |
|---|---|---|
| Classifier comparison | `legacy_experiments/experiment_1/` | reported metrics in the project documentation |
| Feature importance | `legacy_experiments/Feature_rank/` | figure-generation inputs |
| Simulated, SIRV, and deSALT controls | `legacy_experiments/experiment_2/` and `benchmark_workflows/common/` | reconstruction summaries |
| Abundance correlation | `legacy_experiments/quantification/` | figure-generation inputs |
| Runtime and peak memory | `benchmark_workflows/common/run_with_resources.sh` | generated TSV |
| Reconstruction metrics | `benchmark_workflows/common/run_reconstruction.sh` and `gffcompare_metrics.py` | generated TSV |
| GENCODE robustness | `benchmark_workflows/gencode_robustness/` | reconstruction summaries |
| Junction-coordinate tolerance | `benchmark_workflows/junction_tolerance/` | generated TSV |
| 2passtools integration | `benchmark_workflows/two_passtools/` | reconstruction summaries |
| minisplice integration | `benchmark_workflows/minisplice/` | reconstruction summaries |
| PacBio evaluation | `benchmark_workflows/pacbio/` | reconstruction summaries |
| Label and intron-count statistics | `benchmark_workflows/feature_matrix_statistics/` | generated TSV |
| Single-intron baseline | `benchmark_workflows/single_intron_baseline/` | reconstruction summaries |
| Short-read junction support | `benchmark_workflows/short_read_support/` | `results/short_read_support/` |
| SQANTI3 structural classification | `benchmark_workflows/sqanti3/` | `results/sqanti3/` |
| Removed read and junction overlap | `benchmark_workflows/removed_set_overlap/` | `results/removed_set_overlap/` |
| Annotation-withholding stress test | `benchmark_workflows/annotation_withholding/` | `results/annotation_withholding/` |
| Annotated-junction guidance | `benchmark_workflows/annotated_junction_guidance/` | `results/annotated_junction_guidance/` |
| Matched-budget single-intron validation | `benchmark_workflows/matched_single_intron/` | `results/matched_single_intron/` |
| Intron-count-matched multi-intron validation | `benchmark_workflows/matched_multi_intron/` | `results/matched_multi_intron/` |
| Ten-dataset, three-assembler ablation | `benchmark_workflows/assembly_ablation/` | `results/assembly_ablation_all10/` |

## Shared reconstruction metrics

Assembler output is evaluated with species-matched reference annotation using
`gffcompare`. The common collector reports NRER, NRIR, ICLP, ICLS, transcript
precision/sensitivity, and matching/all transcript and intron-chain counts. A
matching intron chain is exact unless an experiment explicitly specifies a
tolerance window.
