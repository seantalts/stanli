#!/usr/bin/env python3
"""Verify legacy bounded-container symbols have been retired from production code."""
from __future__ import annotations

import pathlib
import re
import sys

FORBIDDEN_PATTERNS = (
    ("matrix_bounded", re.compile(r"\bmatrix_bounded\b")),
    ("OP_BOUNDED_", re.compile(r"\bOP_BOUNDED_\w*")),
    ("try_bounded_", re.compile(r"\btry_bounded_\w*")),
    ("kMaxBoundedCap", re.compile(r"\bkMaxBoundedCap\b")),
    ("RuntimeSliceCtx", re.compile(r"\bRuntimeSliceCtx\b")),
    ("bounded_zero_container", re.compile(r"\bbounded_zero_container\b")),
    ("cap_shape_of", re.compile(r"\bcap_shape_of\b")),
    ("may_contain_bounded", re.compile(r"\bmay_contain_bounded\b")),
    ("narrow_bounded_rhs", re.compile(r"\bnarrow_bounded_rhs\b")),
    ("runtime_slice_loop", re.compile(r"\bruntime_slice_loop\b")),
)

SCAN_DIRS = (
    "runtime",
    "libs",
    "tools",
    "harnesses",
    "cmake",
    "python",
    "compiler",
    "CMakeLists.txt",
)

SUFFIXES = {".h", ".hpp", ".c", ".cc", ".cpp", ".inc", ".txt", ".cmake", ".py"}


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
            for label, pat in FORBIDDEN_PATTERNS:
                if pat.search(line):
                    hits.append(f"{rel}:{lineno}: contains forbidden symbol {label!r}")
    if hits:
        print("FAIL: legacy bounded-container references remain:", file=sys.stderr)
        for h in hits[:50]:
            print(f"  {h}", file=sys.stderr)
        if len(hits) > 50:
            print(f"  ... and {len(hits) - 50} more", file=sys.stderr)
        return 1
    print(f"test_dyn_retirement: PASS (0 hits for {len(FORBIDDEN_PATTERNS)} symbols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
