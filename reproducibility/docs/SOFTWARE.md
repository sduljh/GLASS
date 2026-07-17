# Software and execution notes

Versions explicitly reported or retained in the revision archive include:

| Software | Version or requirement | Use |
|---|---|---|
| SQANTI3 | 6.0.1 | FSM/NIC/NNC structural classification |
| gffcompare | 0.12.6 | transcript reconstruction evaluation |
| IsoQuant | 3.7.1 | transcript reconstruction |
| Bambu | 3.8.3 | transcript reconstruction |
| StringTie2 | 2.x; 2.2.1 in the added guided workflow | transcript reconstruction |
| StringTie3 | 3.0.3 in the added guided workflow | transcript reconstruction |
| Minimap2 | 2.29 or later for `--spsc` | long-read spliced alignment |
| minisplice | pretrained vertebrate/insect model | splice-site score prediction |
| 2passtools | command-line `score` and `filter` workflow | first-pass junction selection |
| samtools | compatible current release | BAM sorting, validation, and indexing |

GLASS itself also requires the Python, PyTorch, DGL, pandas, NumPy, scikit-learn,
and pysam dependencies described by the parent repository. External tools are not
vendored here and retain their own licenses.

The historical scripts predate this packaging pass and may use older defaults.
For a new run, prefer the parameterized files under `revision_experiments/`.

