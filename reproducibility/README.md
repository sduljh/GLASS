# GLASS benchmarks and reproducibility

This directory contains benchmark code, portable workflow scripts,
configuration templates, and compact result tables for evaluating GLASS.

## Directory layout

- `core_snapshot/`: GLASS source and trained model files used by the benchmarks.
- `legacy_experiments/`: original experiment scripts preserved for provenance.
- `benchmark_workflows/`: parameterized, scheduler-independent benchmark workflows.
- `figures/`: scripts used to regenerate main and supplementary figures.
- `config/`: example manifests and reference-resource metadata.
- `results/`: compact machine-readable benchmark outputs.
- `docs/`: benchmark index, software notes, and provenance details.

The revision-specific matched-budget and assembly-ablation analyses are under
`benchmark_workflows/matched_single_intron/`,
`benchmark_workflows/matched_multi_intron/`, and
`benchmark_workflows/assembly_ablation/`; their complete compact outputs are in
the correspondingly named `results/` directories.

## Reproducibility scope

Raw SRA reads and large assembler outputs are not duplicated here. Public SRA
accessions and reference-resource links are listed in `config/`; the
study-generated Trans-NanoSim reads, source-isoform truth and aligned BAM are
available as assets of the public
[`v1.0.0` release](https://github.com/sduljh/GLASS/releases/tag/v1.0.0). Each workflow
accepts paths through command-line arguments, manifests, or environment variables.
Shell entry points can be run directly or wrapped by any scheduler or workflow
engine.

The package contains two types of code:

1. Historical scripts are preserved under `legacy_experiments/` and may retain
   historical assumptions from the original analysis.
2. Workflows under `benchmark_workflows/` are canonical portable versions.
   Site-specific paths and transfer/debug logic were removed while the scientific
   commands, record definitions, metric formulas, and fixed random seeds were
   retained.

## Quick start

1. Install the GLASS environment and the external tools required by the experiment.
2. Download the SRA datasets and species-matched reference files.
3. Copy the relevant example manifest from `config/` and replace placeholder paths.
4. Run the experiment-level README instructions.
5. Use `benchmark_workflows/common/gffcompare_metrics.py` to collect reconstruction
   metrics in a consistent format.

The complete workflow map is in `docs/BENCHMARK_INDEX.md`.

## Data policy

This repository does not contain passwords, private keys, host-specific transfer
scripts, raw human sequencing reads, or multi-gigabyte DGL/BAM/GTF intermediates.
All numerical results included here originated from the study data and executed
analyses; no synthetic replacement results are supplied.

Study-generated data and machine-readable benchmark results are released under
CC BY 4.0. GLASS software and workflow code remain under the MIT License.
