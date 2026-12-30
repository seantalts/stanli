#!/usr/bin/env python3
"""Verify legacy bounded-container symbols have been retired from production code."""
from __future__ import annotations

import pathlib
import sys

FORBIDDEN = (
    "matrix_bounded",
    "OP_BOUNDED_",
    "try_bounded_",
    "kMaxBoundedCap",
    "RuntimeSliceCtx",
    "bounded_zero_container",
)

SCAN_DIRS = (
    "runtime",
    "libs",
    "tools",
    "harnesses",
    "CMakeLists.txt",
)

SUFFIXES = {".h", ".hpp", ".c", ".cc", ".cpp", ".txt", ".cmake", ".py"}


def iter_files(root: pathlib.Path):
    for rel in SCAN_DIRS:
        p = root / rel
        if p.is_file():
            yield p
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix in SUFFIXES:
                    yield child


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    hits: list[str] = []
    for path in iter_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(root).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in FORBIDDEN:
                if pat in line:
                    hits.append(f"{rel}:{lineno}: contains forbidden symbol {pat!r}")
    if hits:
        print("FAIL: legacy bounded-container references remain:", file=sys.stderr)
        for h in hits[:50]:
            print(f"  {h}", file=sys.stderr)
        if len(hits) > 50:
            print(f"  ... and {len(hits) - 50} more", file=sys.stderr)
        return 1
    print(f"test_dyn_retirement: PASS (0 hits for {len(FORBIDDEN)} symbols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
