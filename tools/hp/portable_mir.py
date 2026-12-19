"""Pure-Python decoder for Stanli Portable MIR (STANLI5:/STANLI6:).

Reads tag and version definitions directly from
compiler/portable_ir/wire_spec.json so Python stays locked to the OCaml and
C++ implementations.
"""

from __future__ import annotations

import base64
import collections
import dataclasses
import decimal
import json
import pathlib
import re
import struct
import sys
from typing import Dict, Iterator, List, Optional, Tuple

_TOOLS_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import stan_source  # noqa: E402

_SPEC_PATH = pathlib.Path(__file__).resolve().parents[2] / "compiler" / "portable_ir" / "wire_spec.json"
_SPEC = json.loads(_SPEC_PATH.read_text(encoding="utf-8"))

MAGIC_SIZE: int = _SPEC["magic_size"]
MAGIC_V5: str = _SPEC["magic_v5"]
MAGIC_V6: str = _SPEC["magic_v6"]
MIN_VERSION: int = _SPEC["min_version"]
VERSION: int = _SPEC["version"]


def _table(name: str) -> Tuple[str, ...]:
    entries = sorted(_SPEC["tables"][name], key=lambda item: item["tag"])
    return tuple(item["name"] for item in entries)


def _by_name(name: str) -> dict[str, int]:
    return {item["name"]: item["tag"] for item in _SPEC["tables"][name]}


LEAF_TAGS = _table("leaf")
LIB_TAGS = _table("library")
SUFFIX_TAGS = _table("suffix")
EXPR_TAGS = _table("expr")
TRANSFORM_TAGS = _table("transform")
STMT_TAGS = _table("stmt")
BLOCK_TAGS = _table("block")

DECL_TYPE = _by_name("decl_type")
PRINT_ITEM = _by_name("print_item")
STMT_PAYLOAD = _by_name("stmt_payload")


@dataclasses.dataclass(frozen=True)
class UnsizedView:
    depth: int
    leaf: str


@dataclasses.dataclass
class FunctionType:
    args: List[UnsizedView]
    suffix: str
    propto: bool


@dataclasses.dataclass
class Expr:
    kind: str
    unsized: UnsizedView
    data_only: bool
    promoted: bool
    raw: str
    name: str = ""
    lit_i: int = 0
    lit_f: float = 0.0
    lit_s: str = ""
    fn_lib: str = ""
    fn_suffix: str = ""
    fn_propto: bool = False
    fn_type: Optional[FunctionType] = None
    args: List["Expr"] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Transform:
    kind: str
    args: List[Expr]
    raw: str


@dataclasses.dataclass
class SizedType:
    base: str
    dims: List[Expr]
    elem_base: str
    raw: str
    components: List["SizedType"] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class DeclType:
    is_sized: bool
    sized: Optional[SizedType] = None
    unsized: Optional[UnsizedView] = None
    raw: str = ""


@dataclasses.dataclass
class PrintItem:
    is_tuple: bool
    depth: int = 0
    components: List["PrintItem"] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Stmt:
    kind: str
    raw: str = ""
    jacobian: bool = False
    # Decl
    decl_id: str = ""
    decl_type: Optional[DeclType] = None
    decl_data_only: bool = False
    has_init: bool = False
    init: Optional[Expr] = None
    read_transform: Optional[Transform] = None
    read_dims: List[Expr] = dataclasses.field(default_factory=list)
    # Assignment
    lhs: str = ""
    lhs_indices: List[Expr] = dataclasses.field(default_factory=list)
    rhs: Optional[Expr] = None
    # TargetPE / JacobianPE
    target: Optional[Expr] = None
    # Block / SList / For / IfElse / While
    body: List["Stmt"] = dataclasses.field(default_factory=list)
    # For
    loopvar: str = ""
    lower: Optional[Expr] = None
    upper: Optional[Expr] = None
    # IfElse / While
    cond: Optional[Expr] = None
    # NRFunApp
    fn_lib: str = ""
    fn_name: str = ""
    fn_suffix: str = ""
    args: List[Expr] = dataclasses.field(default_factory=list)
    check_transform: Optional[Transform] = None
    check_var_name: str = ""
    write_transform: Optional[Transform] = None
    print_layout: List[PrintItem] = dataclasses.field(default_factory=list)
    # Return
    values: List[Expr] = dataclasses.field(default_factory=list)
    # MultiAssign
    targets: List[str] = dataclasses.field(default_factory=list)
    call: Optional[Expr] = None


@dataclasses.dataclass
class FunAnnotation:
    name: str
    args: List[str]


@dataclasses.dataclass
class FunDef:
    name: str
    arg_names: List[str]
    arg_views: List[UnsizedView]
    arg_data_only: List[bool]
    results: List[UnsizedView]
    body: List[Stmt]
    annotations: List[FunAnnotation]


@dataclasses.dataclass
class OutputVar:
    name: str
    block: str
    constrained_type: SizedType
    annotations: List[str]


@dataclasses.dataclass(frozen=True)
class TupleSlot:
    before: int
    component: int


@dataclasses.dataclass
class TupleLeaf:
    variable: str
    base: str
    path: List[TupleSlot]


@dataclasses.dataclass
class Program:
    input_vars: List[Tuple[str, SizedType]]
    prepare_data: List[Stmt]
    log_prob: List[Stmt]
    generate_quantities: List[Stmt]
    transformed_parameters_begin: int
    generated_quantities_begin: int
    fun_defs: List[FunDef]
    output_vars: List[OutputVar]
    transform_inits: List[Stmt]
    tuple_leaves: List[TupleLeaf]


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def fail(self, message: str) -> None:
        raise ValueError(f"portable mir at byte {self.pos}: {message}")

    def _take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            self.fail("truncated input")
        chunk = self.data[self.pos:end]
        self.pos = end
        return chunk

    def u8(self) -> int:
        return self._take(1)[0]

    def boolean(self) -> bool:
        value = self.u8()
        if value > 1:
            self.fail("boolean is not 0 or 1")
        return value == 1

    def u32(self) -> int:
        return struct.unpack("<I", self._take(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self._take(4))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self._take(8))[0]

    def string(self) -> str:
        length = self.u32()
        try:
            return self._take(length).decode("utf-8")
        except UnicodeDecodeError as exc:
            self.fail(f"invalid UTF-8 string: {exc}")

    def read_list(self, item_fn):
        count = self.u32()
        return [item_fn() for _ in range(count)]

    def tag(self, table: Tuple[str, ...], label: str) -> str:
        value = self.u8()
        if value >= len(table):
            self.fail(f"unknown {label} tag {value}")
        return table[value]

    def finish(self) -> None:
        if self.pos != len(self.data):
            self.fail(f"trailing bytes ({len(self.data) - self.pos})")


def _decode_envelope(text: str) -> Tuple[int, bytes]:
    if len(text) < MAGIC_SIZE:
        raise ValueError("portable mir: missing STANLI5 or STANLI6 header")
    prefix = text[:MAGIC_SIZE]
    if prefix == MAGIC_V6:
        version = 6
    elif prefix == MAGIC_V5:
        version = 5
    else:
        raise ValueError(f"portable mir: unsupported header {prefix!r}")
    encoded = text[MAGIC_SIZE:]
    if len(encoded) % 4 != 0:
        raise ValueError("portable mir: base64 length is not a multiple of 4")
    try:
        payload = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (UnicodeEncodeError, ValueError) as exc:
        raise ValueError(f"portable mir: invalid base64 payload: {exc}") from exc
    if base64.b64encode(payload).decode("ascii") != encoded:
        raise ValueError("portable mir: non-canonical base64 payload")
    return version, payload


def _read_view(r: _Reader) -> UnsizedView:
    depth = r.u8()
    leaf = r.tag(LEAF_TAGS, "unsized-view")
    return UnsizedView(depth, leaf)


def _read_function_type(r: _Reader) -> FunctionType:
    args = r.read_list(lambda: _read_view(r))
    suffix = r.tag(SUFFIX_TAGS, "function-suffix")
    propto = r.boolean()
    return FunctionType(args, suffix, propto)


def _read_expr(r: _Reader) -> Expr:
    kind = r.tag(EXPR_TAGS, "expression")
    name = ""
    lit_i = 0
    lit_f = 0.0
    lit_s = ""
    fn_lib = ""
    fn_suffix = ""
    fn_propto = False
    fn_type = None
    args: List[Expr] = []
    if kind == "Var":
        name = r.string()
        if r.boolean():
            fn_type = _read_function_type(r)
            fn_propto = fn_type.propto
    elif kind == "LitInt":
        lit_i = r.i32()
        lit_f = float(lit_i)
    elif kind == "LitReal":
        lit_f = r.f64()
    elif kind == "LitStr":
        lit_s = r.string()
    elif kind == "FunApp":
        fn_lib = r.tag(LIB_TAGS, "function-library")
        name = r.string()
        fn_suffix = r.tag(SUFFIX_TAGS, "function-suffix")
        fn_propto = r.boolean()
        args = r.read_list(lambda: _read_expr(r))
    elif kind == "Promotion":
        r.fail("expression tag 5 (Promotion) is not written by any compiler")
    elif kind == "Unsupported":
        pass
    else:
        args = r.read_list(lambda: _read_expr(r))
    unsized = _read_view(r)
    data_only = r.boolean()
    promoted = r.boolean()
    raw = r.string()
    return Expr(
        kind=kind,
        unsized=unsized,
        data_only=data_only,
        promoted=promoted,
        raw=raw,
        name=name,
        lit_i=lit_i,
        lit_f=lit_f,
        lit_s=lit_s,
        fn_lib=fn_lib,
        fn_suffix=fn_suffix,
        fn_propto=fn_propto,
        fn_type=fn_type,
        args=args,
    )


def _read_transform(r: _Reader) -> Transform:
    kind = r.tag(TRANSFORM_TAGS, "transform")
    args = r.read_list(lambda: _read_expr(r))
    raw = r.string()
    return Transform(kind, args, raw)


def _read_optional_transform(r: _Reader) -> Optional[Transform]:
    if r.boolean():
        return _read_transform(r)
    return None


def _is_tuple_sized(sized: SizedType) -> bool:
    return sized.base == "STuple" or sized.elem_base == "STuple"


def _read_sized(r: _Reader, allow_tuple: bool) -> SizedType:
    base = r.string()
    dims = r.read_list(lambda: _read_expr(r))
    elem_base = r.string()
    raw = r.string()
    result = SizedType(base, dims, elem_base, raw)
    if _is_tuple_sized(result):
        if not allow_tuple:
            r.fail("a tuple type outside the input and output variables")
        result.components = r.read_list(lambda: _read_sized(r, allow_tuple=True))
    return result


def _read_decl_type(r: _Reader) -> DeclType:
    tag = r.u8()
    if tag == DECL_TYPE["Sized"]:
        return DeclType(is_sized=True, sized=_read_sized(r, allow_tuple=False))
    if tag == DECL_TYPE["Unsized"]:
        return DeclType(is_sized=False, unsized=_read_view(r), raw=r.string())
    r.fail(f"unknown declaration-type tag {tag}")


def _read_print_item(r: _Reader) -> PrintItem:
    tag = r.u8()
    if tag == PRINT_ITEM["Arg"]:
        return PrintItem(is_tuple=False)
    if tag == PRINT_ITEM["Tuple"]:
        depth = r.u8()
        components = r.read_list(lambda: _read_print_item(r))
        return PrintItem(is_tuple=True, depth=depth, components=components)
    r.fail(f"unknown print-item tag {tag}")


def _read_stmt(r: _Reader) -> Stmt:
    kind = r.tag(STMT_TAGS, "statement")
    if kind == "JacobianPE":
        target = _read_expr(r)
        return Stmt(kind="TargetPE", jacobian=True, target=target, raw=r.string())
    if kind == "Decl":
        decl_id = r.string()
        decl_type = _read_decl_type(r)
        data_only = r.boolean()
        has_init = r.boolean()
        init = _read_expr(r) if has_init else None
        read_transform = _read_optional_transform(r)
        read_dims = r.read_list(lambda: _read_expr(r))
        return Stmt(
            kind=kind,
            decl_id=decl_id,
            decl_type=decl_type,
            decl_data_only=data_only,
            has_init=has_init,
            init=init,
            read_transform=read_transform,
            read_dims=read_dims,
            raw=r.string(),
        )
    if kind == "Assignment":
        lhs = r.string()
        lhs_indices = r.read_list(lambda: _read_expr(r))
        rhs = _read_expr(r)
        return Stmt(kind=kind, lhs=lhs, lhs_indices=lhs_indices, rhs=rhs, raw=r.string())
    if kind == "TargetPE":
        target = _read_expr(r)
        return Stmt(kind=kind, target=target, raw=r.string())
    if kind in ("Block", "SList"):
        body = r.read_list(lambda: _read_stmt(r))
        return Stmt(kind=kind, body=body, raw=r.string())
    if kind == "For":
        loopvar = r.string()
        lower = _read_expr(r)
        upper = _read_expr(r)
        body = r.read_list(lambda: _read_stmt(r))
        return Stmt(
            kind=kind, loopvar=loopvar, lower=lower, upper=upper, body=body, raw=r.string()
        )
    if kind in ("IfElse", "While"):
        cond = _read_expr(r)
        body = r.read_list(lambda: _read_stmt(r))
        return Stmt(kind=kind, cond=cond, body=body, raw=r.string())
    if kind == "NRFunApp":
        fn_lib = r.tag(LIB_TAGS, "function-library")
        fn_name = r.string()
        fn_suffix = r.tag(SUFFIX_TAGS, "function-suffix")
        args = r.read_list(lambda: _read_expr(r))
        payload = r.u8()
        check_transform = None
        check_var_name = ""
        write_transform = None
        print_layout: List[PrintItem] = []
        internal = fn_name if fn_lib == "Internal" else ""
        prints = internal in ("FnPrint", "FnReject", "FnFatalError")
        expected = (
            STMT_PAYLOAD["Check"]
            if internal == "FnCheck"
            else STMT_PAYLOAD["WriteParam"]
            if internal == "FnWriteParam"
            else STMT_PAYLOAD["PrintLayout"]
            if prints and payload == STMT_PAYLOAD["PrintLayout"]
            else STMT_PAYLOAD["None"]
        )
        if payload != expected:
            r.fail("statement payload does not match its function")
        if payload == STMT_PAYLOAD["PrintLayout"]:
            print_layout = r.read_list(lambda: _read_print_item(r))
        elif payload == STMT_PAYLOAD["Check"]:
            check_transform = _read_transform(r)
            check_var_name = r.string()
            args.insert(0, _read_expr(r))
        elif payload == STMT_PAYLOAD["WriteParam"]:
            write_transform = _read_optional_transform(r)
            args.insert(0, _read_expr(r))
        return Stmt(
            kind=kind,
            fn_lib=fn_lib,
            fn_name=fn_name,
            fn_suffix=fn_suffix,
            args=args,
            check_transform=check_transform,
            check_var_name=check_var_name,
            write_transform=write_transform,
            print_layout=print_layout,
            raw=r.string(),
        )
    if kind == "Return":
        values = r.read_list(lambda: _read_expr(r))
        return Stmt(kind=kind, values=values, raw=r.string())
    if kind == "MultiAssign":
        targets = r.read_list(lambda: r.string())
        call = _read_expr(r)
        return Stmt(kind=kind, targets=targets, call=call, raw=r.string())
    if kind in ("Break", "Continue"):
        return Stmt(kind=kind)
    return Stmt(kind=kind, raw=r.string())


def _read_fun(r: _Reader, version: int) -> FunDef:
    name = r.string()
    arg_names = r.read_list(lambda: r.string())
    arg_views = r.read_list(lambda: _read_view(r))
    arg_data_only = r.read_list(lambda: r.boolean())
    if not (len(arg_names) == len(arg_views) == len(arg_data_only)):
        r.fail("function argument field lengths disagree")
    results = r.read_list(lambda: _read_view(r))
    body = r.read_list(lambda: _read_stmt(r))
    annotations: List[FunAnnotation] = []
    if version >= VERSION:
        annotations = r.read_list(
            lambda: FunAnnotation(r.string(), r.read_list(lambda: r.string()))
        )
    return FunDef(name, arg_names, arg_views, arg_data_only, results, body, annotations)


def _read_output_var(r: _Reader) -> OutputVar:
    name = r.string()
    block = r.tag(BLOCK_TAGS, "output-block")
    constrained_type = _read_sized(r, allow_tuple=True)
    annotations = r.read_list(lambda: r.string())
    return OutputVar(name, block, constrained_type, annotations)


def _read_tuple_leaf(r: _Reader) -> TupleLeaf:
    variable = r.string()
    base = r.string()
    path = r.read_list(lambda: TupleSlot(r.u32(), r.u32()))
    return TupleLeaf(variable, base, path)


def decode_program(text: str) -> Program:
    """Decode a STANLI5:/STANLI6: portable MIR string into a Program tree."""
    version, payload = _decode_envelope(text)
    r = _Reader(payload)
    input_vars = r.read_list(lambda: (r.string(), _read_sized(r, allow_tuple=True)))
    prepare_data = r.read_list(lambda: _read_stmt(r))
    log_prob = r.read_list(lambda: _read_stmt(r))
    generate_quantities = r.read_list(lambda: _read_stmt(r))
    tp_begin = r.u32()
    gq_begin = r.u32()
    if tp_begin > gq_begin or gq_begin > len(generate_quantities):
        r.fail("write_array section boundaries out of order")
    fun_defs = r.read_list(lambda: _read_fun(r, version))
    output_vars = r.read_list(lambda: _read_output_var(r))
    transform_inits = r.read_list(lambda: _read_stmt(r))
    tuple_leaves = r.read_list(lambda: _read_tuple_leaf(r))
    r.finish()
    return Program(
        input_vars=input_vars,
        prepare_data=prepare_data,
        log_prob=log_prob,
        generate_quantities=generate_quantities,
        transformed_parameters_begin=tp_begin,
        generated_quantities_begin=gq_begin,
        fun_defs=fun_defs,
        output_vars=output_vars,
        transform_inits=transform_inits,
        tuple_leaves=tuple_leaves,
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
