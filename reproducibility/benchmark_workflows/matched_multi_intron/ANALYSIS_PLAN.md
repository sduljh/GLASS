# Pre-specified analysis plan: GLASS removals among multi-intron reads

Date locked: 2026-08-25, before inspecting multi-intron validation outcomes.

## Question

Do GLASS-removed non-single-intron alignments contain more adverse splice
evidence than equally sized subsets chosen from the same intron-count strata by
random selection or simple alignment-quality heuristics?

## Candidate alignments

- Mapped primary alignments only; unmapped, secondary, and supplementary records
  are excluded.
- Read names are represented by the eligible primary alignment with the largest
  number of introns (MAPQ breaks exceptional ties).
- The primary cohort contains reads with at least two introns.
- Results are also reported for exactly two introns and at least three introns.

## Exposure / selectors

The GLASS removal count is fixed separately within every exact intron-count
stratum. Each comparator removes the same count from every stratum:

1. GLASS;
2. random matched removal;
3. lowest-MAPQ matched removal;
4. highest-soft-clipped-fraction matched removal.

This exact-stratum matching controls both the total removal budget and the
number of opportunities for a read to contain an adverse junction.

## Outcomes

Primary read-level outcome:

- Real data: at least one aligned junction lacks a primary short-read junction
  on the same chromosome with both boundaries within the specified tolerance.
- Simulation: at least one aligned junction does not match an intron of the
  known source isoform at both boundaries within the specified tolerance.

Secondary junction-level outcome:

- The fraction of all aligned junctions in the selected subset that are
  unsupported (real data) or source-isoform mismatched (simulation).

Both benchmarks use 0-bp, 5-bp, and 10-bp boundary tolerances.

## Estimation

- GLASS read-level proportions receive Wilson 95% intervals.
- Random selection and random tie-breaking at score thresholds use empirical
  2.5th-97.5th percentiles from 10,000 draws with seed 20260825.
- Junction-level proportions are descriptive point estimates; junctions within
  a read are not treated as independent observations for confidence intervals.
- Report removed-set adverse rate, retained-set adverse rate, enrichment versus
  all candidates, and percentage of adverse reads captured.

## Interpretation rule

- Strong support: GLASS is consistently the highest-risk selector in both real
  and simulated data across all three tolerances.
- Partial support: the ordering is consistent in only one benchmark or subgroup;
  claims will be limited accordingly.
- No support: GLASS is comparable to or worse than simple matched selectors;
  the manuscript will not claim effective multi-intron prioritization.

Short-read non-support is indirect evidence and will never be described as proof
of alignment error. Simulation provides controlled source-isoform truth.
