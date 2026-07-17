#!/usr/bin/env python3
"""Create a deterministic SHA-256 manifest for public package files."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "MANIFEST.tsv"
EXCLUDED = {OUTPUT, ROOT / ".git"}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    rows = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path == OUTPUT or ".git" in path.parts:
            continue
        rows.append((path.relative_to(ROOT).as_posix(), path.stat().st_size, digest(path)))
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("path\tsize_bytes\tsha256\n")
        for name, size, sha256 in rows:
            handle.write(f"{name}\t{size}\t{sha256}\n")
    print(f"Wrote {len(rows)} entries to {OUTPUT}")


if __name__ == "__main__":
    main()

