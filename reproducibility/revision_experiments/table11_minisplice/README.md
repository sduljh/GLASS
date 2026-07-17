# Supplementary Table 11: minisplice plus GLASS

minisplice predicts genome-wide donor/acceptor splice scores with its pretrained
model. Minimap2 v2.29 or later reads these scores with `--spsc`. The resulting BAM
is evaluated both before and after GLASS using the shared reconstruction workflow.

Submit one sample per job:

```bash
sbatch --export=ALL,FASTQ=sample.fastq,REF_FA=reference.fa,MODEL=model.kan,CALIBRATION=model.kan.cali,OUT_BAM=sample.minisplice.bam run_minisplice_alignment.sbatch
```

Use `MINIMAP_PRESET=splice:hq` for appropriate high-quality PacBio cDNA data;
otherwise the manuscript real-data workflow used the long-read splice preset.

