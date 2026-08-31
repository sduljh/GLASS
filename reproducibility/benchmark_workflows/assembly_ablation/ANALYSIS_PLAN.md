# Locked exploratory analysis plan: ten-dataset downstream assembly ablation

Date locked: 2026-08-26, before inspecting any new ablation outcome from the nine
additional real datasets.

## Status and scope

This is an exploratory extension requested during peer-review revision. It was
designed after the SRR23513619 and NanoSim four-condition ablation had been
completed. It must therefore not be described as a confirmatory or prospectively
registered experiment. The purpose of this lock is narrower: prevent selection of
datasets, assemblers, endpoints or reporting rules after seeing the new outcomes.

All ten real datasets reported in Supplementary Table 14 are included. No dataset
is selected or excluded according to its assembly-ablation result.

## Question

Across the full ten-dataset real-data panel, do GLASS-selected multi-intron reads
make a reproducible marginal contribution to downstream transcript-reconstruction
precision, or are the reconstruction changes predominantly attributable to the
single-intron component?

## Datasets

- Human: ERR6053080, SRR20637410, SRR23513619, SRR30692516, SRR30786404.
- Mouse: SRR17253008, SRR26545106, SRR30692520.
- Arabidopsis: DRR424742, SRR28341944.

Species-specific genome FASTA and RefSeq/TAIR annotation files are exactly those
used in the manuscript workflow. Results are evaluated within dataset; metrics are
not pooled across species annotations.

## Four input conditions

For every dataset, all three assemblers receive one of four coordinate-sorted BAMs:

1. `raw`: original splice-aware alignment;
2. `full_glass`: original GLASS-filtered BAM;
3. `single_only`: raw BAM after removing only read names absent from the GLASS BAM
   whose representative mapped primary alignment contains exactly one intron;
4. `multi_only`: raw BAM after removing only read names absent from the GLASS BAM
   whose representative mapped primary alignment contains at least two introns.

For a read name with more than one eligible primary record, its representative is
the record with the greatest intron count, with MAPQ breaking ties. Once assigned
to a removal component, all alignment records bearing that read name are removed
from the corresponding BAM. GLASS-removed primary alignments with zero introns are
counted in diagnostics but are not assigned to `single_only` or `multi_only`.
Consequently, `full_glass - single_only` is a practical incremental contrast that
may also contain a small zero-intron component; this limitation will be stated.

## Assemblers and fixed settings

- StringTie2 2.2.1: `stringtie -L -p THREADS -o output.gtf input.bam`;
- IsoQuant 3.7.1: `isoquant.py --reference genome.fa --bam input.bam --data_type nanopore -o output`;
- Bambu 3.8.3: existing `R_bambu.R` wrapper with discovery rate 1.0.

All conditions use identical assembler settings. No dataset- or condition-specific
parameter tuning is permitted. Every GTF is evaluated with gffcompare v0.12.6 and
the same species-specific reference GTF.

Expected output: 10 datasets x 4 conditions x 3 assemblers = 120 paired assembly
evaluations.

## Outcomes and locked contrasts

Primary outcome: intron-chain precision (ICLP).

Primary multi-intron contrasts, calculated within every dataset-assembler pair:

- direct multi contrast: `multi_only - raw`;
- incremental multi contrast: `full_glass - single_only`.

Primary single-intron contrasts:

- direct single contrast: `single_only - raw`;
- incremental single contrast: `full_glass - multi_only`.

For descriptive attribution, two symmetric component scores are also fixed:

- multi-intron score: 0.5 x [(`multi_only - raw`) + (`full_glass - single_only`)];
- single-intron score: 0.5 x [(`single_only - raw`) + (`full_glass - multi_only`)].

These two scores sum exactly to `full_glass - raw`. They are practical descriptive
decompositions, not causal effects, because the full GLASS condition also excludes
the small zero-intron component described above.

Intron-chain sensitivity (ICLS) is the co-primary trade-off metric. Transcript
precision/sensitivity, intron-chain and transcript F1, exon/intron metrics and
matching counts are secondary outcomes.

Results will be reported for all 30 dataset-assembler pairs and as ten dataset-level
means across the three assemblers. Assemblers are not treated as independent
biological replicates. No P values are calculated for deterministic assembler runs.
The previously known fraction of removed spliced reads that is multi-intron will be
related descriptively to dataset-level multi contrasts using Spearman correlation;
this is exploratory and will not be used to exclude datasets.

## Locked interpretation

- Reproducible multi-intron contribution: both ICLP multi contrasts are positive in
  at least 20 of 30 dataset-assembler pairs and their dataset-level means are both
  positive in at least 7 of 10 datasets. For both multi contrasts, a material ICLS
  loss must occur in fewer than 5 of 10 dataset-level means.
- Single-intron-dominated: the analogous single-intron direction thresholds are
  met, the reproducible-multi rule is not met, and the median ICLP multi-intron
  component score is less than half the median single-intron component score.
- Heterogeneous: multi contrasts vary materially by dataset or assembler and do not
  support either uniform conclusion. Heterogeneity will be reported rather than
  selecting favorable datasets.

For the sensitivity safeguard, a material loss is defined as a dataset-level mean
ICLS change below -0.5 percentage points. This threshold is descriptive, not a
formal non-inferiority margin.

The manuscript and response will be changed only if the complete ten-dataset result
strengthens or materially qualifies the current interpretation. All outcomes will
be retained regardless of direction.
