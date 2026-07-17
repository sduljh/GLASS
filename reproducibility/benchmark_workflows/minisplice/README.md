# minisplice integration

minisplice predicts genome-wide donor/acceptor splice scores with its pretrained
model. Minimap2 v2.29 or later reads these scores with `--spsc`. The resulting BAM
is evaluated both before and after GLASS using the shared reconstruction workflow.

Run one sample at a time:

```bash
bash run_minisplice_alignment.sh sample.fastq reference.fa \
  model.kan model.kan.cali sample.minisplice.bam 16
```

Use `MINIMAP_PRESET=splice:hq` for appropriate high-quality PacBio cDNA data;
otherwise use the long-read `splice` preset.
