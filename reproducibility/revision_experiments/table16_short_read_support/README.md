# Supplementary Table 16: matched short-read junction support

Unique long-read splice junctions are extracted from GLASS-usable alignment
records in the raw and filtered BAM files. Removed and retained junctions are set
differences/intersections. A matched short-read junction must have the same
chromosome and exact donor and acceptor coordinates; no boundary tolerance or
minimum intron-length threshold is applied.

The script also reports overlap with RefSeq and GENCODE annotation introns. The
matched short-read BAM is SRR4235527 and the long-read sample is SRR23513619.

Run the Python script directly with explicit paths, or edit the environment
variables in the public Slurm template before submitting with `sbatch`.

