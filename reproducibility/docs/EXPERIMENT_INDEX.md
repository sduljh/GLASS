# Experiment index

This index maps manuscript outputs to the code needed to reproduce them. Table
numbers follow the final revised supplementary materials.

| Output | Analysis | Public code location |
|---|---|---|
| Main Table 1 | Classifier comparison | `legacy_experiments/experiment_1/` |
| Main Figures 1-4 | Event, reconstruction, downsampling, and 2passtools plots | `figures/main/` plus the workflows below |
| Supplementary Figure 1 | Feature importance | `legacy_experiments/Feature_rank/` |
| Supplementary Figure 2 | deSALT robustness | `legacy_experiments/experiment_2/` and `revision_experiments/common/` |
| Supplementary Figure 3 | Simulated and SIRV controls | `legacy_experiments/experiment_2/` and `revision_experiments/common/` |
| Supplementary Figure 4 | Annotation-guided assembly | `revision_experiments/common/` |
| Supplementary Figure 5 | Training and validation loss | `legacy_experiments/experiment_6/` and `figures/supplementary/` |
| Supplementary Table 1 | deSALT execution failures | run logs plus `revision_experiments/common/gffcompare_metrics.py` |
| Supplementary Table 2 | Abundance correlations | `legacy_experiments/quantification/` |
| Supplementary Table 3 | Runtime and peak memory | `revision_experiments/common/run_with_resources.sbatch` |
| Supplementary Table 4 | Reference/non-reference splice-event counts | `legacy_experiments/experiment_2/` |
| Supplementary Tables 5-6 | Dataset and reference metadata | `config/datasets.tsv` and `config/references.tsv` |
| Supplementary Table 7 | Integrated assembler metrics | `revision_experiments/common/run_reconstruction_array.sbatch` and `gffcompare_metrics.py` |
| Supplementary Table 8 | GENCODE robustness | same reconstruction workflow with GENCODE references |
| Supplementary Tables 9-10 | Junction-tolerance analysis | `revision_experiments/tables09_10_junction_tolerance/` |
| Supplementary Table 11 | minisplice plus GLASS | `revision_experiments/table11_minisplice/` and common reconstruction workflow |
| Supplementary Table 12 | Additional PacBio datasets | `revision_experiments/table12_pacbio/` and common reconstruction workflow |
| Supplementary Table 13 | Label 0 proportions by intron count | `revision_experiments/tables13_14_feature_matrix_stats/` |
| Supplementary Table 14 | Raw/retained/removed intron-count distributions | `revision_experiments/tables13_14_feature_matrix_stats/` |
| Supplementary Table 15 | Single-intron filtering baseline | `revision_experiments/table15_single_intron_baseline/` and common reconstruction workflow |
| Supplementary Table 16 | Exact matched short-read junction support | `revision_experiments/table16_short_read_support/` |
| Supplementary Table 17 | SQANTI3 FSM/NIC/NNC classification | `revision_experiments/table17_sqanti3/` |
| Supplementary Tables 18-19 | Removed read/junction overlap | `revision_experiments/tables18_19_removed_set_overlap/` |
| Supplementary Table 20 | Annotation-withholding stress test | `revision_experiments/table20_annotation_withholding/` |
| Supplementary Table 21 | Direct annotated-junction guidance | `revision_experiments/table21_annotated_junction_guidance/` |

## Shared reconstruction contract

Assembler output is evaluated with species-matched reference annotation using
`gffcompare`. The common collector reports NRER, NRIR, ICLP, ICLS, transcript
precision/sensitivity, and matching/all transcript and intron-chain counts. A
matching intron chain is exact unless an experiment explicitly specifies a
tolerance window.

