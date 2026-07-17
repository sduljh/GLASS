# 2passtools robustness workflow

The first-pass Minimap2 BAM is scored by 2passtools. Junctions passing the
`decision_tree_2_pred` filter are supplied to a second Minimap2 alignment through
`--junc-bed`. The second-pass BAM is evaluated alone and after GLASS.

This workflow is distinct from Supplementary Table 21: Table 21 uses junctions
extracted directly from the species annotation, whereas this workflow uses
junctions selected from first-pass alignment evidence.

