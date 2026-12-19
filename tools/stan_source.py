#!/usr/bin/env python3
"""Shared Stan source, block, and declaration parser for repository tools.

Python 3.9+, standard library only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

IDENT = r"[A-Za-z_]\w*"
VECTOR_TYPES = {
    "vector",
    "row_vector",
    "simplex",
    "unit_vector",
    "sum_to_zero_vector",
    "ordered",
    "positive_ordered",
    "complex_vector",
    "complex_row_vector",
}
MATRIX_TYPES = {
    "matrix",
    "complex_matrix",
    "sum_to_zero_matrix",
    "column_stochastic_matrix",
    "row_stochastic_matrix",
}
SQUARE_TYPES = {"cov_matrix", "corr_matrix", "cholesky_factor_corr"}
BASETYPES = (
    {"int", "real", "complex", "cholesky_factor_cov"}
    | VECTOR_TYPES
    | MATRIX_TYPES
    | SQUARE_TYPES
)
BLOCK_NAMES = (
    "functions",
    "data",
    "transformed data",
    "parameters",
    "transformed parameters",
    "model",
    "generated quantities",
)
BLOCK_RE = re.compile(
    r"\b(functions|transformed\s+data|data|transformed\s+"
    r"parameters|parameters|model|generated\s+quantities)"
    r"\s*\{"
)
OPEN, CLOSE = "([{", ")]}"


@dataclass
class Decl:
    name: str
    basetype: str
    array_dims: list = field(default_factory=list)
    type_dims: list = field(default_factory=list)
    lower: str | None = None
    upper: str | None = None
    offset: str | None = None
    multiplier: str | None = None
    axes: list = field(default_factory=list)
    unsupported: str | None = None
    text: str = ""

    def bounds(self):
        return [
            b
            for b in (self.lower, self.upper, self.offset, self.multiplier)
            if b is not None
        ]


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


def split_top(text: str, sep: str = ",") -> list[str]:
    """Split text on sep at bracket depth 0, ignoring string literals."""
    parts, depth, start = [], 0, 0
    j, n = 0, len(text)
    while j < n:
        c = text[j]
        if c == '"':
            j = _skip_string(text, j)
            continue
        if c in OPEN:
            depth += 1
        elif c in CLOSE:
            depth -= 1
        elif c == sep and depth == 0:
            parts.append(text[start:j])
            start = j + 1
        j += 1
    parts.append(text[start:])
    return [" ".join(p.split()) for p in parts if p.strip()]


def blocks(stan_text: str) -> dict[str, str]:
    """Top-level blocks of a Stan program, mapped by normalized block name."""
    text, out, pos = strip_comments(stan_text), {}, 0
    while m := BLOCK_RE.search(text, pos):
        end = find_closing(text, m.end() - 1)
        out[" ".join(m.group(1).split())] = text[m.end():end - 1]
        pos = end
    return out


def split_angle(s: str) -> tuple[str, str]:
    """Split '<...>rest' at the '>' that closes the constraint list."""
    depth = 0
    j, n = 1, len(s)
    while j < n:
        c = s[j]
        if c == '"':
            j = _skip_string(s, j)
            continue
        if c in OPEN:
            depth += 1
        elif c in CLOSE:
            depth -= 1
        elif c == ">" and depth == 0:
            # Do not close on >= inside a ternary or comparison expression.
            if j + 1 < n and s[j + 1] == "=":
                j += 2
                continue
            return s[1:j], s[j + 1:].lstrip()
        j += 1
    raise ValueError(f"unclosed constraint in {s!r}")


def split_brackets(s: str) -> tuple[list[str], str]:
    """Split '[...]rest' into its comma-separated expressions and remainder."""
    end = find_closing(s, 0)
    return split_top(s[1:end - 1]), s[end:].lstrip()


def type_axes(basetype: str, dims: list[str]) -> list[str]:
    if basetype in SQUARE_TYPES or (
        basetype == "cholesky_factor_cov" and len(dims) == 1
    ):
        return [dims[0], dims[0]]
    return list(dims) + (["2"] if basetype.startswith("complex") else [])


def parse_decl(stmt: str) -> Decl | None:
    """Parse one Stan variable declaration statement."""
    s = " ".join(stmt.split())
    if not s:
        return None
    array_dims: list[str] = []
    if re.match(r"array\s*\[", s):
        array_dims, s = split_brackets(s[s.index("["):])
    m = re.match(IDENT, s)
    if not m:
        raise ValueError(f"cannot parse declaration {stmt.strip()!r}")
    basetype, s = m.group(), s[m.end():].lstrip()
    if basetype not in BASETYPES:
        rest = s
        if rest.startswith("("):
            end = find_closing(rest, 0)
            rest = rest[end:].lstrip()
        name_match = re.match(IDENT, rest)
        if name_match:
            name = name_match.group()
            after = rest[name_match.end():].lstrip()
            if after.startswith("[") and not array_dims:
                array_dims, _ = split_brackets(after)
        else:
            found = re.findall(IDENT, rest.split("=")[0])
            name = found[-1] if found else basetype
        return Decl(
            name,
            basetype,
            array_dims,
            unsupported=f"{basetype} types are not supported",
            text=stmt,
        )
    d = Decl("", basetype, array_dims, text=stmt)
    if s.startswith("<"):
        inner, s = split_angle(s)
        for part in split_top(inner):
            key, _, value = part.partition("=")
            k = key.strip()
            v = " ".join(value.split())
            if k in ("lower", "upper", "offset", "multiplier"):
                setattr(d, k, v)
            else:
                raise ValueError(
                    f"unknown constraint {k!r} in declaration {stmt.strip()!r}"
                )
    if s.startswith("["):
        d.type_dims, s = split_brackets(s)
    m = re.match(IDENT, s)
    if not m:
        raise ValueError(f"cannot parse declaration {stmt.strip()!r}")
    d.name, s = m.group(), s[m.end():].lstrip()
    if s.startswith("["):
        d.array_dims, s = split_brackets(s)
    d.axes = d.array_dims + type_axes(basetype, d.type_dims)
    return d


def parse_data_block(stan_text: str) -> list[Decl]:
    """Parse all variable declarations inside the data block."""
    body = blocks(stan_text).get("data", "")
    return [d for d in map(parse_decl, split_top(body, ";")) if d]


def parse_dims_elsewhere(stan_text: str) -> list[str]:
    """Dimension expressions declared outside the data block, best effort."""
    dims: list[str] = []
    for name, body in blocks(stan_text).items():
        if name in ("data", "functions"):
            continue
        for m in re.finditer(r"\barray\s*(?=\[)", body):
            dims += split_brackets(body[m.end():])[0]
        types = "|".join(sorted(BASETYPES - {"int", "real", "complex"}))
        for m in re.finditer(rf"\b(?:{types}|int|real|complex)\b", body):
            s = body[m.end():].lstrip()
            if s.startswith("<"):
                s = split_angle(s)[1]
            if s.startswith("["):
                found, s = split_brackets(s)
                dims += found
            m2 = re.match(rf"({IDENT})\s*(?=\[)", s)
            if m2 and m2.group(1) not in BASETYPES:
                dims += split_brackets(s[m2.end():])[0]
    return dims


def _mask_strings(text: str) -> str:
    """Replace string literals with spaces, preserving character indices."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i] == '"':
            end = _skip_string(text, i)
            out.append(" " * (end - i))
            i = end
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def function_body(functions: str, name: str) -> str:
    """Return the body inside `{ ... }` of the named function in functions."""
    masked = _mask_strings(functions)
    pattern = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for m in pattern.finditer(masked):
        params_end = find_closing(masked, m.end() - 1)
        tail = masked[params_end:].lstrip()
        if tail.startswith("{"):
            brace = params_end + (len(masked[params_end:]) - len(tail))
            end = find_closing(masked, brace)
            return functions[brace + 1:end - 1]
    return ""
