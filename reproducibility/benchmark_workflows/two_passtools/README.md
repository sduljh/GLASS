# 2passtools robustness workflow

The first-pass Minimap2 BAM is scored by 2passtools. Junctions passing the
`decision_tree_2_pred` filter are supplied to a second Minimap2 alignment through
`--junc-bed`. The second-pass BAM is evaluated alone and after GLASS.

This workflow differs from `annotated_junction_guidance/`: here the junctions are
selected from first-pass alignment evidence rather than extracted directly from
the species annotation.

```bash
bash run_2passtools_alignment.sh first_pass.bam reads.fastq reference.fa \
  second_pass.bam 16
```
