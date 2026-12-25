#!/usr/bin/env python3
"""Shared Stan comment-stripping and top-level block scanner for repo tools.

Python 3.9+, standard library only.
"""
from __future__ import annotations

import re

BLOCK_RE = re.compile(
    r"\b(functions|transformed\s+data|data|transformed\s+"
    r"parameters|parameters|model|generated\s+quantities)"
    r"\s*\{"
)
OPEN, CLOSE = "([{", ")]}"


def _skip_string(text: str, i: int) -> int:
    """Return index just past the string literal starting at text[i] == '\"'."""
    j = i + 1
    n = len(text)
    while j < n:
        if text[j] == "\\":
            j += 2
            continue
        if text[j] == '"':
            return j + 1
        j += 1
    return n


def strip_comments(text: str) -> str:
    """Strip // and /* */ comments while preserving string literals."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text.startswith("//", i):
            end = text.find("\n", i)
            i = n if end < 0 else end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            out.append(" ")
        elif text[i] == '"':
            end = _skip_string(text, i)
            out.append(text[i:end])
            i = end
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def find_closing(text: str, i: int) -> int:
    """Index just past the bracket that closes the one at text[i]."""
    depth = 0
    j, n = i, len(text)
    while j < n:
        c = text[j]
        if c == '"':
            j = _skip_string(text, j)
            continue
        if c in OPEN:
            depth += 1
        elif c in CLOSE:
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    raise ValueError(f"unbalanced bracket in {text[i:i + 40]!r}")


def blocks(stan_text: str) -> dict[str, str]:
    """Top-level blocks of a Stan program, mapped by normalized block name."""
    text, out, pos = strip_comments(stan_text), {}, 0
    while m := BLOCK_RE.search(text, pos):
        end = find_closing(text, m.end() - 1)
        out[" ".join(m.group(1).split())] = text[m.end():end - 1]
        pos = end
    return out
