"""Pure-Python decoder for Stanli Portable MIR (STANLI5:/STANLI6:).

Wire tags, dataclasses, and structural decoding are generated in
tools/hp/portable_mir_wire.py from compiler/portable_ir/wire_spec.json so
Python stays locked to the OCaml and C++ implementations.
"""

from __future__ import annotations

import collections
import decimal
import pathlib
import re
import sys
from typing import Dict, Iterator, List, Optional, Tuple

_TOOLS_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import stan_source  # noqa: E402

try:
    from .portable_mir_wire import (  # noqa: E402, F401
        BLOCK_TAGS,
        DECL_TYPE,
        EXPR_TAGS,
        LEAF_TAGS,
        LIB_TAGS,
        MAGIC_SIZE,
        MAGIC_V5,
        MAGIC_V6,
        MIN_VERSION,
        PRINT_ITEM,
        STMT_PAYLOAD,
        STMT_TAGS,
        SUFFIX_TAGS,
        TRANSFORM_TAGS,
        VERSION,
        DeclType,
        Expr,
        FunAnnotation,
        FunDef,
        FunctionType,
        OutputVar,
        PrintItem,
        Program,
        Reader as _Reader,
        SizedType,
        Stmt,
        Transform,
        TupleLeaf,
        TupleSlot,
        UnsizedView,
        decode_envelope as _decode_envelope,
        decode_program,
        encode_program,
    )
except ImportError:
    from portable_mir_wire import (  # noqa: E402, F401
        BLOCK_TAGS,
        DECL_TYPE,
        EXPR_TAGS,
        LEAF_TAGS,
        LIB_TAGS,
        MAGIC_SIZE,
        MAGIC_V5,
        MAGIC_V6,
        MIN_VERSION,
        PRINT_ITEM,
        STMT_PAYLOAD,
        STMT_TAGS,
        SUFFIX_TAGS,
        TRANSFORM_TAGS,
        VERSION,
        DeclType,
        Expr,
        FunAnnotation,
        FunDef,
        FunctionType,
        OutputVar,
        PrintItem,
        Program,
        Reader as _Reader,
        SizedType,
        Stmt,
        Transform,
        TupleLeaf,
        TupleSlot,
        UnsizedView,
        decode_envelope as _decode_envelope,
        decode_program,
        encode_program,
    )


_REAL_LIT_RE = re.compile(
    r"(?<![A-Za-z0-9_.\])])"
    r"(?:\d[\d_]*\.[\d_]*|\.\d[\d_]*|\d[\d_]*(?=[eE][+-]?[\d_]+))"
    r"(?:[eE][+-]?[\d_]+)?"
    r"(?![A-Za-z0-9_])"
)
_INCLUDE_RE = re.compile(r'^\s*#include\s+[<"]([^>"]+)[>"]', re.MULTILINE)


def _strip_comments_and_strings(text: str) -> str:
    """Strip // and /* */ comments and blank out string literal bodies."""
    no_comments = stan_source.strip_comments(text)
    out: List[str] = []
    i = 0
    n = len(no_comments)
    while i < n:
        if no_comments[i] == '"':
            end = stan_source._skip_string(no_comments, i)
            out.append('""')
            i = end
        else:
            out.append(no_comments[i])
            i += 1
    return "".join(out)


def _expand_includes(
    text: str, include_dir: Optional[pathlib.Path], seen: set[pathlib.Path]
) -> str:
    if include_dir is None:
        return text

    def replace(match: re.Match[str]) -> str:
        rel = match.group(1)
        candidate = (include_dir / rel).resolve()
        if candidate in seen or not candidate.is_file():
            return match.group(0)
        seen.add(candidate)
        return _expand_includes(
            candidate.read_text(encoding="utf-8", errors="replace"),
            candidate.parent,
            seen,
        )

    return _INCLUDE_RE.sub(replace, text)


def _block_real_literals(code: str, include_dir: Optional[pathlib.Path] = None) -> Dict[str, List[str]]:
    """Extract real literal spellings in source order per Stan block."""
    expanded = _expand_includes(code, include_dir, set())
    cleaned = _strip_comments_and_strings(expanded)
    blocks: Dict[str, List[str]] = collections.defaultdict(list)
    pos = 0
    n = len(cleaned)
    while pos < n:
        m = stan_source.BLOCK_RE.search(cleaned, pos)
        if not m:
            break
        name = " ".join(m.group(1).split())
        brace = m.end() - 1
        end = stan_source.find_closing(cleaned, brace)
        body = cleaned[brace + 1 : max(brace + 1, end - 1)]
        for lit in _REAL_LIT_RE.finditer(body):
            blocks[name].append(lit.group(0).replace("_", ""))
        pos = end
    return blocks


def _decimal_key(spelling: str) -> Optional[decimal.Decimal]:
    try:
        return decimal.Decimal(spelling)
    except decimal.InvalidOperation:
        return None


def _build_real_queues(spellings: List[str]) -> Tuple[Dict[float, List[str]], Dict[float, str]]:
    queues: Dict[float, List[str]] = collections.defaultdict(list)
    for s in spellings:
        try:
            key = float(s)
        except ValueError:
            continue
        queues[key].append(s)
    unambiguous: Dict[float, str] = {}
    for key, vals in queues.items():
        decs = {_decimal_key(v) for v in vals}
        if len(vals) == 1 or (len(decs) == 1 and None not in decs):
            unambiguous[key] = vals[0]
    return queues, unambiguous


def _assign_real_literals(
    stmts: List[Stmt],
    queues: Dict[float, List[str]],
    unambiguous: Dict[float, str],
) -> None:
    cursors: Dict[float, int] = {}

    def visit_expr(node: Optional[Expr]) -> None:
        if node is None:
            return
        if node.kind == "LitReal":
            key = node.lit_f
            vals = queues.get(key)
            if vals:
                idx = cursors.get(key, 0)
                if idx < len(vals):
                    node.lit_s = vals[idx]
                    cursors[key] = idx + 1
                elif key in unambiguous:
                    node.lit_s = unambiguous[key]
            return
        for child in node.args:
            visit_expr(child)

    def visit_sized(st: Optional[SizedType]) -> None:
        if st is None:
            return
        for dim in st.dims:
            visit_expr(dim)
        for comp in st.components:
            visit_sized(comp)

    def visit_transform(tr: Optional[Transform]) -> None:
        if tr is None:
            return
        for arg in tr.args:
            visit_expr(arg)

    def copy_real_lits(src: Optional[Transform], dst_args: List[Expr]) -> None:
        if src is None:
            return
        src_lits = [n for a in src.args for n in walk_expr(a) if n.kind == "LitReal"]
        dst_lits = [n for a in dst_args for n in walk_expr(a) if n.kind == "LitReal"]
        for s_node, d_node in zip(src_lits, dst_lits):
            if s_node.lit_s and s_node.lit_f == d_node.lit_f:
                d_node.lit_s = s_node.lit_s

    def visit_stmt(stmt: Stmt) -> None:
        if stmt.kind == "Decl":
            if stmt.decl_type and stmt.decl_type.sized:
                visit_sized(stmt.decl_type.sized)
            visit_expr(stmt.init)
            visit_transform(stmt.read_transform)
            for d in stmt.read_dims:
                visit_expr(d)
        elif stmt.kind == "Assignment":
            for idx in stmt.lhs_indices:
                visit_expr(idx)
            visit_expr(stmt.rhs)
        elif stmt.kind == "TargetPE":
            visit_expr(stmt.target)
        elif stmt.kind in ("Block", "SList"):
            for child in stmt.body:
                visit_stmt(child)
        elif stmt.kind == "For":
            visit_expr(stmt.lower)
            visit_expr(stmt.upper)
            for child in stmt.body:
                visit_stmt(child)
        elif stmt.kind in ("IfElse", "While"):
            visit_expr(stmt.cond)
            for child in stmt.body:
                visit_stmt(child)
        elif stmt.kind == "NRFunApp":
            if stmt.fn_name == "FnCheck" and stmt.check_transform is not None:
                visit_transform(stmt.check_transform)
                copy_real_lits(stmt.check_transform, stmt.args[1:])
            else:
                for arg in stmt.args:
                    visit_expr(arg)
                visit_transform(stmt.check_transform)
                visit_transform(stmt.write_transform)
        elif stmt.kind == "Return":
            for v in stmt.values:
                visit_expr(v)
        elif stmt.kind == "MultiAssign":
            visit_expr(stmt.call)

    for s in stmts:
        visit_stmt(s)


def attach_real_literals(
    prog: Program, code: str | bytes, include_dir: Optional[pathlib.Path] = None
) -> Program:
    """Attach exact Stan source spellings to LitReal nodes on a decoded Program."""
    text = code.decode("utf-8", errors="replace") if isinstance(code, bytes) else code
    blocks = _block_real_literals(text, include_dir=include_dir)
    sections = (
        ([s for fn in prog.fun_defs for s in fn.body], blocks.get("functions", [])),
        (prog.prepare_data, blocks.get("data", []) + blocks.get("transformed data", [])),
        (
            prog.log_prob,
            blocks.get("parameters", [])
            + blocks.get("transformed parameters", [])
            + blocks.get("model", []),
        ),
        (prog.transform_inits, blocks.get("parameters", [])),
        (
            prog.generate_quantities,
            blocks.get("parameters", [])
            + blocks.get("transformed parameters", [])
            + blocks.get("generated quantities", []),
        ),
    )
    for stmts, spellings in sections:
        if not stmts or not spellings:
            continue
        queues, unambiguous = _build_real_queues(spellings)
        _assign_real_literals(stmts, queues, unambiguous)
    return prog


def walk_expr(expr: Expr) -> Iterator[Expr]:
    yield expr
    for arg in expr.args:
        yield from walk_expr(arg)


def walk_stmt(stmt: Stmt) -> Iterator[Stmt]:
    yield stmt
    for child in stmt.body:
        yield from walk_stmt(child)


def iter_stmt_exprs(stmt: Stmt) -> Iterator[Expr]:
    for expr in (stmt.init, stmt.rhs, stmt.target, stmt.lower, stmt.upper, stmt.cond, stmt.call):
        if expr is not None:
            yield from walk_expr(expr)
    for expr in stmt.lhs_indices:
        yield from walk_expr(expr)
    for expr in stmt.args:
        yield from walk_expr(expr)
    for expr in stmt.values:
        yield from walk_expr(expr)
    for expr in stmt.read_dims:
        yield from walk_expr(expr)
    if stmt.read_transform is not None:
        for expr in stmt.read_transform.args:
            yield from walk_expr(expr)
    if stmt.check_transform is not None:
        for expr in stmt.check_transform.args:
            yield from walk_expr(expr)
    if stmt.write_transform is not None:
        for expr in stmt.write_transform.args:
            yield from walk_expr(expr)
