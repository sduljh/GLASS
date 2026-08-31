import importlib.util
import sys
import types
from pathlib import Path


sys.modules.setdefault("pysam", types.SimpleNamespace(AlignedSegment=object))
module_path = Path(__file__).with_name("matched_multi_intron_validation.py")
spec = importlib.util.spec_from_file_location("multi", module_path)
multi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(multi)


def candidate(name, intron_count, mapq, softclip):
    junctions = tuple(("chr1", index * 100, index * 100 + 50) for index in range(intron_count))
    return multi.Candidate("chr1", junctions, intron_count, mapq, softclip)


candidates = {
    "a": candidate("a", 2, 5, 0.90),
    "b": candidate("b", 2, 10, 0.80),
    "c": candidate("c", 2, 20, 0.20),
    "d": candidate("d", 2, 30, 0.10),
    "e": candidate("e", 3, 5, 0.90),
    "f": candidate("f", 3, 10, 0.80),
    "g": candidate("g", 3, 20, 0.20),
    "h": candidate("h", 3, 30, 0.10),
}
glass_removed = {"a", "e"}
bad_junction_count = {
    "a": 2,
    "b": 1,
    "c": 0,
    "d": 0,
    "e": 3,
    "f": 1,
    "g": 0,
    "h": 0,
}

rows, diagnostics = multi.evaluate_cohort(
    "synthetic",
    0,
    "multi_ge2",
    candidates,
    glass_removed,
    bad_junction_count,
    20260825,
    10000,
)

assert len(rows) == 4
assert diagnostics["glass_removed_counts_by_intron_count"] == {2: 1, 3: 1}
assert {int(row["matched_removed_reads"]) for row in rows} == {2}
assert {int(row["matched_removed_junctions"]) for row in rows} == {5}
glass = rows[0]
assert glass["method"] == "GLASS"
assert glass["removed_adverse_read_rate_percent"] == "100.0000"
assert glass["removed_adverse_junction_rate_percent"] == "100.0000"
assert glass["matched_removal_counts_by_intron_count"] == '{"2":1,"3":1}'
assert float(rows[1]["removed_adverse_read_rate_percent"]) < 100.0
print("synthetic evaluator test: PASS")
