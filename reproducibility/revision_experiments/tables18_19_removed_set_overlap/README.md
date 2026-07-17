# Supplementary Tables 18-19: removed-set overlap

For each BAM, the script extracts unique query names and exact strand-resolved
splice junctions from GLASS-usable alignment records. It then forms operational
set differences between raw/corrected inputs and their downstream outputs.

For sets A and B it reports:

- intersection size;
- intersection divided by A;
- intersection divided by B;
- Jaccard index, `|A intersection B| / |A union B|`.

The manuscript table uses the eight human and mouse datasets for which all six BAM
conditions were available. These set differences should not be interpreted as
independently verified error sets.

