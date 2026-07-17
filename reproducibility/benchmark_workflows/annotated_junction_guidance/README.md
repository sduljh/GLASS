# Direct annotated-junction guidance

Species-matched reference GTF exons are converted to a deduplicated BED12 junction
file. The BED is supplied directly to Minimap2 with `--junc-bed`. Each guided BAM
is evaluated before and after GLASS with IsoQuant, Bambu, StringTie2, and
StringTie3 in free reconstruction mode.

This differs from the 2passtools workflow because the junction guide comes from
the reference annotation rather than first-pass alignments.

## Files

- `gtf_to_junction_bed12.py`: GTF to annotated-junction BED12 conversion.
- `prepare_junction_beds.sh`: reference GTF to BED12 preparation.
- `align_sample.sh`: annotation-guided Minimap2 alignment for one manifest row.
- `run_glass_sample.sh`: GLASS filtering for one manifest row.
- `run_stringtie2.sh`, `run_stringtie3.sh`, `run_isoquant.sh`, and
  `run_bambu.sh`: reconstruction and gffcompare evaluation.
- `collect_results.py`: paired metric collection and mean differences.
- `run_pipeline.sh`: sequential command-line driver.

Copy `config/annotated_junction_samples.example.tsv` to `samples.tsv`, replace all
placeholder paths, and run:

```bash
bash run_pipeline.sh samples.tsv /path/to/GLASS_code /path/to/results
```

Set each `sample_outdir` in the manifest to a subdirectory of the supplied
results root so that the collector can discover all gffcompare summaries.
The individual stage scripts can also be wrapped by any workflow engine for
parallel execution.
