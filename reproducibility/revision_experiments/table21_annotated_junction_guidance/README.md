# Supplementary Table 21: direct annotated-junction guidance

Species-matched reference GTF exons are converted to a deduplicated BED12 junction
file. The BED is supplied directly to Minimap2 with `--junc-bed`. Each guided BAM
is evaluated before and after GLASS with IsoQuant, Bambu, StringTie2, and
StringTie3 in free reconstruction mode.

This differs from the 2passtools workflow because the junction guide comes from
the reference annotation rather than first-pass alignments.

## Files

- `gtf_to_junction_bed12.py`: GTF to annotated-junction BED12 conversion.
- `01_align_array.sbatch`: annotation-guided Minimap2 alignment.
- `02_glass_array.sbatch`: GLASS filtering of guided BAMs.
- `03_*_array.sbatch`: transcript reconstruction and gffcompare evaluation.
- `collect_results.py`: paired metric collection and mean differences.
- `submit_pipeline.sh`: dependency-aware Slurm submission.

Copy `config/annotated_junction_samples.example.tsv` to `samples.tsv`, replace all
placeholder paths, set `GLASS_CODE_DIR`, and run `bash submit_pipeline.sh`. The
driver calculates the array sizes and submits every compute stage through `sbatch`
with `afterok` dependencies.
