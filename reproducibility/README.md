# GLASS experiment and revision reproducibility package

This directory collects the analysis code, public workflow wrappers, and compact
result tables used for the GLASS manuscript and its major revision. It is designed
to be copied into the public GLASS repository without publishing raw sequencing
data, large intermediate graphs, local credentials, or cluster-specific transfer
utilities.

## Directory layout

- `core_snapshot/`: GLASS source and trained model files used during the revision.
- `legacy_experiments/`: original experiment scripts preserved for provenance.
- `revision_experiments/`: parameterized workflows for the added revision analyses.
- `figures/`: scripts used to regenerate main and supplementary figures.
- `config/`: example manifests and reference-resource metadata.
- `results/`: compact machine-readable outputs available in the working archive.
- `docs/`: experiment-to-table mapping, software notes, and provenance details.

## Reproducibility scope

Raw FASTQ/BAM files and large assembler outputs are not redistributed. Public SRA
accessions and reference-resource links are listed in `config/`. Each workflow
accepts paths through command-line arguments, manifests, or environment variables.
Compute jobs intended for the Slurm cluster are submitted with `sbatch`.

The package contains two types of code:

1. Historical scripts are preserved under `legacy_experiments/` and may retain
   historical assumptions from the original analysis.
2. Revision workflows under `revision_experiments/` are canonical public versions.
   Site-specific paths and transfer/debug logic were removed while the scientific
   commands, record definitions, metric formulas, and fixed random seeds were
   retained.

## Quick start

1. Install the GLASS environment and the external tools required by the experiment.
2. Download the SRA datasets and species-matched reference files.
3. Copy the relevant example manifest from `config/` and replace placeholder paths.
4. Run the experiment-level README instructions.
5. Use `revision_experiments/common/gffcompare_metrics.py` to collect reconstruction
   metrics in a consistent format.

The complete table mapping is in `docs/EXPERIMENT_INDEX.md`.

## Data policy

This repository does not contain passwords, private keys, host-specific transfer
scripts, raw human sequencing reads, or multi-gigabyte DGL/BAM/GTF intermediates.
All numerical results included here originated from the study data and executed
analyses; no synthetic replacement results are supplied.

