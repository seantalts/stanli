#!/usr/bin/env python3
"""Dumb 1-to-1 StanLIR-Core -> C++17 printer (WASM / JIT-off fallback).

Zero optimization heuristics: consumes already-optimized StanLIR-Core IR from
`execution_manifest --program --messages --adj-cells` (after M1-M4 passes +
Joint FwdBwd) and prints every StanLIR-Core op 1-to-1 into portable C++17
backed by `runtime/kernels/stdlib_core_emit.hpp`.
"""
import json
import pathlib
import re
import struct
import sys

_IR_SCHEMA_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "ir_schema")
if _IR_SCHEMA_DIR not in sys.path:
    sys.path.insert(0, _IR_SCHEMA_DIR)
import ops as _ir_ops  # noqa: E402

VAL_RE = re.compile(r'%(\d+):e(\d)r(\d)l\d+f(\d+)s\d+(?:\[(\d+(?:x\d+)*)\])?')
OP_RE = re.compile(
    r'^(\s*)(.*?)=\s*(\w+)\.(\d+) law=(\d+) flags=(\d+) aux=(\d+)'
    r'(?: \((OP_\w+)\))?(.*)$')
REG_RE = re.compile(r'^(\s*)region \d+ args(.*)$')
FN_RE = re.compile(
    r'^function (\d+) role=(\d+) params(.*?) results(.*?)\n'
    r'(.*?)(?=^function |^site |^pool)', re.S | re.M)
SITE_RE = re.compile(
    r'^site (\d+) (OP_\w+) variant=(\d+) mask=(\d+) unit=(\d+) udata=(\d+)'
    r' in(.*?) out (\d+) idata(.*)$', re.M)

CMP_OPS = ("<", "<=", ">", ">=", "==", "!=")
MSG_ERR = ("Domain", "Runtime", "InvalidArgument", "OutOfRange")
NON_CORE_OPS = frozenset(("Reduce", "Copy"))
KNOWN_CORE_OPS = frozenset((
    "Const", "Arg", "Unary", "Binary", "Ternary", "Cmp", "Select", "Cast",
    "Extract", "Insert", "Gather", "ScatterAdd", "Broadcast", "Reshape",
    "Concat", "CallKernel", "For", "While", "If", "Yield", "TargetAdd",
    "Reject", "FatalError", "Print", "Rng", "TapePushF64", "TapePopF64",
    "TapePushBit", "TapePopBit", "TapePushTrip", "TapePopTrip", "TapeReadF64",
    "TapeReadBit", "TapeReadTrip", "AdjAccum", "AdjZero", "AdjRead",
    "CheckIndex", "DotRun"))
BLOCK_UNARY = {
    sub: bc.c_fn for sub, bc in _ir_ops.BLOCK_UNARY_BY_SUB.items()
    if bc.checked_cond is None
}
BLOCK_UNARY_SUBS = frozenset(_ir_ops.BLOCK_UNARY_BY_SUB.keys())
BLOCK_BINARY_SUBS = frozenset(_ir_ops.BLOCK_BINARY_BY_SUB.keys())
VEC_SAFE_UNARY = frozenset((0, 8, 9, 10, 20, 21, 22, 23, 24, 28))
VEC_SAFE_BINARY = frozenset((0, 1, 2, 3, 5, 6, 9, 10, 11, 14, 15))
KERNEL_FWD = {
    "OP_ADD": ("{0} + {1}", True), "OP_SUB": ("{0} - {1}", True),
    "OP_MUL": ("{0} * {1}", True), "OP_DIV": ("{0} / {1}", True),
    "OP_NEG": ("-({0})", True), "OP_SQUARE": ("({0} * {0})", True),
    "OP_SQRT": ("std::sqrt({0})", True), "OP_EXPV": ("std::exp({0})", False),
    "OP_LOGV": ("std::log({0})", False),
    "OP_LGAMMA": ("stan::math::lgamma({0})", False),
    "OP_DIGAMMA": ("stan::math::digamma({0})", False),
    "OP_ERFC": ("std::erfc({0})", False),
    "OP_LOG1P_EXP": ("stan::math::log1p_exp({0})", False),
    "OP_INV_LOGIT": ("stan::math::inv_logit({0})", False),
    "OP_LBETA": ("stan::math::lbeta({0}, {1})", False),
    "OP_LCHOOSE": ("stan::math::binomial_coefficient_log({0}, {1})", False),
}


def lit(x):
    if x != x:
        return "std::numeric_limits<double>::quiet_NaN()"
    if x in (float("inf"), float("-inf")):
        return ("" if x > 0 else "-") + "std::numeric_limits<double>::infinity()"
    return float.hex(x)


def _parse_val(m):
    dims = [int(d) for d in m.group(5).split("x")] if m.group(5) else []
    sz = 1
    for d in dims:
        sz *= d
    return int(m.group(1)), dict(elem=int(m.group(2)), rank=int(m.group(3)),
                                 flags=int(m.group(4)), dims=dims, size=sz)


def parse_core_program(text):
    """Parse `execution_manifest --program --messages [--adj-cells]` output."""
    wa = text.find("program write_array")
    if wa != -1:
        text = text[:wa]
    sm = re.search(r'^program \S+ .*?slots ?(.*)$', text, re.M)
    slots = [int(x) for x in sm.group(1).split()] if sm else []
    pm = re.search(r'^pool ?(.*)$', text, re.M)
    pool = [struct.unpack('>d', bytes.fromhex(h))[0]
            for h in (pm.group(1).split() if pm else [])]
    messages = {}
    for m in re.finditer(r'^message (\d+) (.*)$', text, re.M):
        k, rest = int(m.group(1)), m.group(2)
        t = re.match(r'text=(".*")$', rest)
        if t:
            messages[k] = dict(error=0, integer=[], fixed6=[],
                               chunks=[json.loads(t.group(1))])
        else:
            t = re.match(r'error=(\d+) integer=([\d,]*) fixed6=([\d,]*) '
                         r'chunks=(\[.*\])$', rest)
            messages[k] = dict(
                error=int(t.group(1)),
                integer=[int(i) for i in t.group(2).split(",") if i],
                fixed6=[int(i) for i in t.group(3).split(",") if i],
                chunks=json.loads(t.group(4)))
    sites = {
        int(m.group(1)): dict(opc=m.group(2), variant=int(m.group(3)),
                              mask=int(m.group(4)), unit=int(m.group(5)),
                              in_lens=[int(x) for x in m.group(7).split()],
                              out_len=int(m.group(8)),
                              idata=[int(x) for x in m.group(9).split()])
        for m in SITE_RE.finditer(text)
    }
    fns, types = {}, {}
    if slots:
        types[0] = dict(elem=0, rank=1, flags=3, dims=[slots[0]], size=slots[0])
    for m in FN_RE.finditer(text):
        role, body = int(m.group(2)), m.group(5)
        am = re.search(r'^adj_cells n=\d+(.*)$', body, re.M)
        cm = re.search(r'^comp_cells(.*)$', body, re.M)
        v2c = {int(a): int(b) for a, b in (p.split(":") for p in am.group(1).split())} if am else {}
        cc = {int(a): int(b) for a, b in (p.split(":") for p in cm.group(1).split())} if cm else {}
        fns[role] = dict(
            role=role, params=[int(v) for v in re.findall(r'%(\d+)', m.group(3))],
            results=[int(v) for v in re.findall(r'%(\d+)', m.group(4))],
            ops=_parse_region(body, types), val_to_cell=v2c,
            has_adj_cells=(am is not None), comp_cells=cc)
    return dict(slots=slots, pool=pool, messages=messages, sites=sites,
                fns=fns, types=types)


def _parse_region(body, types):
    root = []
    stack, last = [(-1, root)], {}
    for line in body.splitlines():
        r = REG_RE.match(line)
        if r:
            ind = len(r.group(1))
            while stack and stack[-1][0] >= ind:
                stack.pop()
            rargs = []
            for vm in VAL_RE.finditer(r.group(2)):
                vid, ty = _parse_val(vm)
                types[vid] = ty
                rargs.append(vid)
            if len(stack) == 1 and not root and ind == 2:
                stack.append((ind, root))
            else:
                ops = []
                last[ind - 2]["regions"].append((rargs, ops))
                stack.append((ind, ops))
            continue
        o = OP_RE.match(line)
        if not o:
            continue
        ind = len(o.group(1))
        while stack[-1][0] >= ind:
            stack.pop()
        outs = []
        for vm in VAL_RE.finditer(o.group(2)):
            vid, ty = _parse_val(vm)
            types[vid] = ty
            outs.append(vid)
        op = dict(outs=outs, kind=o.group(3), sub=int(o.group(4)),
                  law=int(o.group(5)), flags=int(o.group(6)),
                  aux=int(o.group(7)), opc=o.group(8),
                  ins=[int(x) for x in re.findall(r'%(\d+)', o.group(9))],
                  regions=[])
        stack[-1][1].append(op)
        last[ind] = op
    return root


class CoreCppPrinter:
    """1-to-1 StanLIR-Core -> C++17 emitter."""

    def __init__(self, prog, fn_role=7, fn_name="core_kernel"):
        self.prog = prog
        self.fn = prog["fns"][fn_role]
        self.fn_name = fn_name
        self.types, self.pool = prog["types"], prog["pool"]
        self.val_to_cell = self.fn.get("val_to_cell", {})
        self.comp_of = dict(self.fn.get("comp_cells", {}))
        self.consts, self.vec_consts, self.reshapes = {}, {}, set()
        self.defined = set(self.fn["params"])
        self.has_ad_ops = False
        self.adj_cells, self.cell_size, self.cell_vec, self.cell_vals = set(), {}, set(), {}
        self._scan(self.fn["ops"])
        if (self.has_ad_ops or self.fn["role"] in (5, 7)) and not self.val_to_cell:
            raise ValueError("missing --adj-cells map for AD function")
        for v, c in self.val_to_cell.items():
            self.cell_vals.setdefault(c, set()).add(v)
            self.cell_size[c] = max(self.cell_size.get(c, 1), self._size(v))
            if self._is_vec(v):
                self.cell_vec.add(c)
        for c in self.adj_cells:
            if c not in self.cell_size:
                self.cell_size[c] = self._size(c) if c in self.types else 1
                if self._is_vec(c):
                    self.cell_vec.add(c)

    def _cell(self, v):
        if not self.val_to_cell:
            raise ValueError("missing --adj-cells map for AD function")
        if v not in self.val_to_cell:
            raise ValueError(f"missing --adj-cells entry for value %{v}")
        return self.val_to_cell[v]

    def _size(self, v):
        return self.types[v]["size"] if v in self.types else 1

    def _is_vec(self, v):
        return v in self.types and self.types[v]["rank"] > 0

    def _c_is_vec(self, c):
        return c in self.cell_vec or self.cell_size.get(c, 1) > 1

    def _c_ptr(self, c):
        if self.cell_size.get(c, 1) > 256:
            return f"a{c}.data()"
        return f"a{c}" if self._c_is_vec(c) else f"&a{c}"

    def _as(self, c):
        return f"a{c}[0]" if self._c_is_vec(c) else f"a{c}"

    def _v(self, vid, lane=None, local=None):
        if vid in self.consts:
            return lit(self.pool[self.consts[vid]])
        if vid == 0:
            return "params" if self._is_vec(0) else "params[0]"
        return f"v{vid}[{lane}]" if (local is not None and vid in local) else f"v{vid}"

    def _elem(self, vid, idx_expr, lane=None, local=None):
        if self._is_vec(vid):
            return f"{self._v(vid)}[{idx_expr if self._size(vid) > 1 else '0'}]"
        return self._v(vid, lane, local)

    def _decl_vec(self, name, n, zero=False):
        if n <= 256:
            return f"double {name}[{max(n, 1)}]" + (" = {};" if zero else ";")
        return f"std::vector<double> {name}({n}" + (", 0.0);" if zero else ");")

    def _ptr(self, vid):
        if vid == 0:
            return "params"
        if not self._is_vec(vid):
            return f"&v{vid}"
        return f"v{vid}.data()" if self._size(vid) > 256 else f"v{vid}"

    def _flat_idx(self, dst, idx_ids, lane=None, local=None):
        dims = self.types[dst]["dims"] if dst in self.types else [1]
        parts, stride = [f"(int64_t)({self._v(idx_ids[0], lane, local)})"], (dims[0] if dims else 1)
        for k in range(1, len(idx_ids)):
            parts.append(f"(int64_t)({self._v(idx_ids[k], lane, local)}) * {stride}")
            stride *= dims[k] if k < len(dims) else 1
        return " + ".join(parts)

    def _scan(self, ops):
        for i, op in enumerate(ops):
            k = op["kind"]
            if k in NON_CORE_OPS:
                raise ValueError(f"non-Core op {k} is forbidden in StanLIR-Core")
            if k not in KNOWN_CORE_OPS:
                raise ValueError(f"unknown StanLIR op: {k}")
            self.defined.update(op["outs"])
            if k == "Const":
                if self._is_vec(op["outs"][0]):
                    self.vec_consts[op["outs"][0]] = op["aux"]
                else:
                    self.consts[op["outs"][0]] = op["aux"]
            elif k == "Reshape":
                self.reshapes.add(op["outs"][0])
            elif k == "AdjZero":
                self.has_ad_ops = True
                if not (op["law"] & 4) and op["ins"]:
                    self.adj_cells.add(self._cell(op["ins"][0]))
            elif k == "AdjRead":
                self.has_ad_ops = True
                self.adj_cells.add(self._cell(op["ins"][0]))
            elif k == "AdjAccum":
                self.has_ad_ops = True
                sub = op["sub"]
                if sub == 10:
                    for j in range(2):
                        if (op["aux"] >> (16 + j)) & 1:
                            self.adj_cells.add(self._cell(op["ins"][j]))
                elif sub == 11:
                    for j in range(3):
                        if (op["aux"] >> (16 + j)) & 1:
                            self.adj_cells.add(self._cell(op["ins"][j]))
                elif sub in (6, 13):
                    self.adj_cells.update(self._cell(x) for x in op["ins"][:2])
                else:
                    self.adj_cells.add(self._cell(op["ins"][0]))
            elif k == "CallKernel" and op["sub"] in (2, 3, 4, 5):
                self.has_ad_ops = True
                if not self.val_to_cell:
                    raise ValueError("missing --adj-cells map for AD function")
                n = op["law"]
                mask = self.prog["sites"][op["aux"]]["mask"]
                m_out = (len(op["ins"]) - 2 * n) // 2
                for j in range(n):
                    if ((mask >> j) & 1) and op["ins"][j] in self.val_to_cell:
                        self.adj_cells.add(self._cell(op["ins"][j]))
                self.adj_cells.update(self._cell(x) for x in op["ins"][2 * n:2 * n + m_out])
            if (not self.comp_of and k == "AdjRead" and i + 2 < len(ops) and
                    ops[i + 1]["kind"] == "AdjAccum" and ops[i + 1]["sub"] == 0 and
                    ops[i + 2]["kind"] == "AdjZero" and
                    ops[i + 1]["ins"][1] == op["outs"][0] and
                    ops[i + 2]["ins"] and ops[i + 2]["ins"][0] == op["ins"][0]):
                self.comp_of[self._cell(ops[i + 1]["ins"][0])] = self._cell(op["ins"][0])
            for rargs, rops in op["regions"]:
                self.defined.update(rargs)
                self._scan(rops)

    def _is_straight_block(self, op):
        if op["kind"] != "For" or not (op["law"] & 4) or (op["law"] & 1):
            return False
        rargs, rops = op["regions"][0]
        if len(rargs) != 1 or op["outs"]:
            return False
        bad = {"If", "For", "While", "Reject", "FatalError", "CallKernel",
               "TapePushF64", "TapePopF64", "TapePushBit", "TapePopBit",
               "TapePushTrip", "TapePopTrip"}
        return all(o["kind"] not in bad and not any(self._is_vec(x) for x in o["outs"])
                   for o in rops)

    def _block_local_vals(self, ops):
        s = set()
        for op in ops:
            if self._is_straight_block(op):
                rargs, rops = op["regions"][0]
                s.update(rargs)
                for o in rops:
                    s.update(o["outs"])
            else:
                for _, rops in op["regions"]:
                    s.update(self._block_local_vals(rops))
        return s

    def emit(self):
        param_len = self._size(0)
        pcell = self._cell(0) if (self.has_ad_ops or self.val_to_cell) else 0
        local_vals = self._block_local_vals(self.fn["ops"])
        self._local_cells = {c for c in self.adj_cells
                             if c != pcell and self.cell_vals.get(c, {c}) <= local_vals}
        L = [
            f"inline void {self.fn_name}(const double* params, double* lp_out,",
            "    double* grad_out) {",
            "  using namespace stanli;",
            "  using namespace stanli::stdlib_core;",
            "  CoreContext ctx;",
            (f"  {self._decl_vec(f'a{pcell}', param_len, zero=True)}" if self._is_vec(0)
             else f"  double a{pcell} = 0.0;"),
        ]
        for v in sorted(self.defined):
            if v == 0 or v in self.consts or v in local_vals:
                continue
            if v in self.vec_consts:
                n = self._size(v)
                vals = ", ".join(lit(self.pool[self.vec_consts[v] + i]) for i in range(n))
                L.append(f"  static const double v{v}[{n}] = {{{vals}}};")
            elif v in self.reshapes:
                L.append(f"  const double* v{v} = nullptr;")
            elif self._is_vec(v):
                L.append(f"  {self._decl_vec(f'v{v}', self._size(v), zero=True)}")
            else:
                L.append(f"  double v{v} = 0.0;")
        for c in sorted(self.adj_cells):
            if c == pcell or c in self._local_cells:
                continue
            sz = self.cell_size.get(c, 1)
            L.append("  " + (self._decl_vec(f"a{c}", sz, zero=True)
                             if (sz > 1 or self._c_is_vec(c)) else f"double a{c} = 0.0;"))
        self._emit_ops(self.fn["ops"], "  ", L)
        L += [
            "  if (ctx.any_oos) {",
            "    *lp_out = -std::numeric_limits<double>::infinity();",
            "    return;",
            "  }",
            "  *lp_out += ctx.finalized_lp();",
            "  if (grad_out) {",
            (f"    for (int64_t _i = 0; _i < {param_len}; ++_i) grad_out[_i] += a{pcell}[_i];"
             if self._is_vec(0) else f"    grad_out[0] += a{pcell};"),
            "  }",
            "}",
        ]
        return "\n".join(L) + "\n"

    def _is_vec_safe(self, op):
        k, sub = op["kind"], op["sub"]
        if k == "Unary":
            return sub in VEC_SAFE_UNARY
        if k == "Binary":
            return sub in VEC_SAFE_BINARY
        return k in ("Cmp", "Select", "Cast") or (k == "Ternary" and sub == 0)

    def _scalar_expr(self, op, args):
        k, sub, aux = op["kind"], op["sub"], op["aux"]
        if k == "Unary":
            if sub == 31:
                return (f"ir::table_value_of<{op['opc']}>({args[0]})" if op["opc"]
                        else f"ir::table_value({aux}u, {args[0]})")
            return f"ir::unary_value_of<(ir::UnaryOp){sub}>({aux}u, {args[0]})"
        if k == "Binary":
            return f"ir::binary_value_of<(ir::BinaryOp){sub}>({args[0]}, {args[1]})"
        if k == "Ternary":
            a, b, c = args
            if sub == 1:
                return f"ir::special_value(STANLI_JIT_SPECIAL_LOG_MIX, {a}, {b}, {c})"
            if aux & 1:
                a = f"-({a})" if aux & 2 else a
                c = f"-({c})" if aux & 4 else c
                return f"ir::contracted_fma({a}, {b}, {c})"
            return f"std::fma({a}, {b}, {c})"
        if k == "Cmp":
            return f"(({args[0]} {CMP_OPS[sub]} {args[1]}) ? 1.0 : 0.0)"
        if k == "Select":
            return f"(({args[0]} != 0.0) ? ({args[1]}) : ({args[2]}))"
        if k == "Cast":
            return {0: f"(double)({args[0]})", 1: f"(double)(int32_t)({args[0]})",
                    2: f"(({args[0]} != 0.0) ? 1.0 : 0.0)"}[sub]
        raise ValueError(f"unexpected value op {k}")

    def _emit_ops(self, ops, ind, L):
        for op in ops:
            k = op["kind"]
            if k in ("Const", "Arg", "Yield"):
                continue
            elif k in ("Unary", "Binary", "Ternary", "Cmp", "Select", "Cast"):
                o = op["outs"][0]
                if self._is_vec(o):
                    n = self._size(o)
                    if self._is_vec_safe(op):
                        L.append(f"{ind}STANLI_LANES")
                    L.append(f"{ind}for (int64_t _i = 0; _i < {n}; ++_i) "
                             f"v{o}[_i] = {self._scalar_expr(op, [self._elem(x, '_i') for x in op['ins']])};")
                else:
                    L.append(f"{ind}v{o} = {self._scalar_expr(op, [self._v(x) for x in op['ins']])};")
            elif k == "Extract":
                o = op["outs"][0]
                L.append(f"{ind}v{o} = {self._v(op['ins'][0])}[{self._flat_idx(op['ins'][0], op['ins'][1:])}];")
            elif k == "Insert":
                o, x, v = op["outs"][0], op["ins"][0], op["ins"][-1]
                n = self._size(o)
                L.append(f"{ind}std::copy_n({self._ptr(x)}, {n}, {self._ptr(o)});")
                if op["law"] & 2:
                    L.append(f"{ind}std::copy_n({self._ptr(v)}, {self._size(v)}, "
                             f"{self._ptr(o)} + (int64_t)({self._v(op['ins'][1])}));")
                else:
                    L.append(f"{ind}v{o}[{self._flat_idx(x, op['ins'][1:-1])}] = {self._v(v)};")
            elif k == "Gather":
                o, src, idx = op["outs"][0], op["ins"][0], op["ins"][1]
                n = self._size(o)
                if not self._is_vec(src):
                    L.append(f"{ind}std::fill_n({self._ptr(o)}, {n}, {self._v(src)});")
                elif op["law"] & 2:
                    L.append(f"{ind}std::copy_n({self._ptr(src)} + (int64_t)({self._v(idx)}), {n}, {self._ptr(o)});")
                else:
                    L.append(f"{ind}for (int64_t _i = 0; _i < {n}; ++_i) "
                             f"v{o}[_i] = {self._v(src)}[(int64_t){self._elem(idx, '_i')}];")
            elif k == "Broadcast":
                o, n = op["outs"][0], self._size(op["outs"][0])
                L.append(f"{ind}std::fill_n({self._ptr(o)}, {n}, {self._v(op['ins'][0])});")
            elif k == "Reshape":
                L.append(f"{ind}v{op['outs'][0]} = {self._ptr(op['ins'][0])};")
            elif k == "TargetAdd":
                x, comp = op["ins"][0], "true" if (op["flags"] & 32) else "false"
                if self._is_vec(x):
                    n = self._size(x)
                    L.append(f"{ind}for (int64_t _i = 0; _i < {n}; ++_i) "
                             f"ctx.add_target({self._v(x)}[_i], {comp});")
                else:
                    L.append(f"{ind}ctx.add_target({self._v(x)}, {comp});")
            elif k == "For":
                self._emit_for(op, ind, L)
            elif k == "If":
                cond = self._v(op["ins"][0])
                if op["law"] & 2:
                    L.append(f"{ind}ctx.push_bit({cond} != 0.0);")
                L.append(f"{ind}if ({cond} != 0.0) {{")
                for idx, (_, rops) in enumerate(op["regions"]):
                    if idx == 1:
                        L.append(f"{ind}}} else {{")
                    self._emit_ops(rops, ind + "  ", L)
                    if op["outs"] and rops and rops[-1]["kind"] == "Yield":
                        for o, y in zip(op["outs"], rops[-1]["ins"]):
                            L.append(f"{ind}  v{o} = {self._v(y)};")
                L.append(f"{ind}}}")
            elif k in ("Reject", "FatalError"):
                msg = self.prog["messages"][op["aux"]]
                chunks = ", ".join(json.dumps(c, ensure_ascii=True) for c in msg["chunks"])
                ints = ", ".join("true" if i else "false" for i in msg["integer"])
                f6 = ", ".join("true" if i else "false" for i in msg["fixed6"])
                vals = ", ".join(self._v(i) for i in op["ins"])
                L.append(f"{ind}reject_scalars(MessageError::{MSG_ERR[msg['error']]}, "
                         f"{{{chunks}}}, {{{ints}}}, {{{f6}}}, {{{vals}}});")
            elif k == "AdjZero":
                if op["law"] & 4:
                    L.append(f"{ind}if (ctx.any_oos) {{ *lp_out = -std::numeric_limits<double>::infinity(); return; }}")
                else:
                    v, c = op["ins"][0], self._cell(op["ins"][0])
                    if len(op["ins"]) == 1:
                        sz = self.cell_size.get(c, 1)
                        L.append(f"{ind}std::fill_n({self._c_ptr(c)}, {sz}, 0.0);"
                                 if (sz > 1 or self._c_is_vec(c)) else f"{ind}a{c} = 0.0;")
                    else:
                        L.append(f"{ind}a{c}[{self._flat_idx(v, op['ins'][1:])}] = 0.0;")
            elif k == "AdjRead":
                o, v = op["outs"][0], op["ins"][0]
                c = self._cell(v)
                if len(op["ins"]) == 1 and self._is_vec(o):
                    n = self._size(o)
                    L.append(f"{ind}std::copy_n({self._c_ptr(c)}, {n}, {self._ptr(o)});")
                elif len(op["ins"]) == 1:
                    L.append(f"{ind}v{o} = {self._as(c)};")
                else:
                    L.append(f"{ind}v{o} = a{c}[{self._flat_idx(v, op['ins'][1:])}];")
            elif k == "AdjAccum":
                self._emit_adj_accum(op, ind, L)
            elif k == "CallKernel":
                self._emit_call_kernel(op, ind, L)
            elif k == "TapePushF64":
                for x in op["ins"]:
                    L.append(f"{ind}ctx.push_f64({self._ptr(x) if self._is_vec(x) else '&' + self._v(x)}, {self._size(x)});")
            elif k in ("TapePopF64", "TapeReadF64"):
                for o in reversed(op["outs"]):
                    n = self._size(o)
                    if self._is_vec(o):
                        L.append(f"{ind}ctx.pop_f64({self._ptr(o)}, {n});")
                    else:
                        L.append(f"{ind}ctx.pop_f64(&v{o}, 1);")
            elif k == "TapePushBit":
                L.append(f"{ind}ctx.push_bit({self._v(op['ins'][0])} != 0.0);")
            elif k in ("TapePopBit", "TapeReadBit"):
                L.append(f"{ind}v{op['outs'][0]} = ctx.pop_bit();")
            elif k == "TapePushTrip":
                L.append(f"{ind}ctx.push_trip((int64_t){self._v(op['ins'][0])});")
            elif k in ("TapePopTrip", "TapeReadTrip"):
                L.append(f"{ind}v{op['outs'][0]} = ctx.pop_trip();")
            else:
                raise ValueError(f"unsupported Core op in C++ printer: {k}")

    def _emit_for(self, op, ind, L):
        rargs, rops = op["regions"][0]
        if op["law"] & 1:  # kForReverse
            L.append(f"{ind}for (int64_t _t = (int64_t)({self._v(op['ins'][0])}); _t-- > 0; ) {{")
            self._emit_ops(rops, ind + "  ", L)
            L.append(f"{ind}}}")
            return
        if self._is_straight_block(op):
            self._emit_block_for(op, ind, L)
            return
        lo, hi, carried = self._v(op["ins"][0]), self._v(op["ins"][1]), rargs[1:]
        for c, init in zip(carried, op["ins"][2:]):
            L.append(f"{ind}v{c} = {self._v(init)};")
        L.append(f"{ind}for (int64_t _iv{rargs[0]} = (int64_t)({lo}); "
                 f"_iv{rargs[0]} <= (int64_t)({hi}); ++_iv{rargs[0]}) {{")
        L.append(f"{ind}  v{rargs[0]} = (double)_iv{rargs[0]};")
        self._emit_ops(rops, ind + "  ", L)
        if carried and rops and rops[-1]["kind"] == "Yield":
            for c, y in zip(carried, rops[-1]["ins"]):
                L.append(f"{ind}  v{c} = {self._v(y)};")
        L.append(f"{ind}}}")
        for o, c in zip(op["outs"], carried):
            L.append(f"{ind}v{o} = v{c};")
        if op["law"] & 2:
            L.append(f"{ind}ctx.push_trip(std::max<int64_t>(0, (int64_t)({hi}) - (int64_t)({lo}) + 1));")

    def _emit_block_for(self, op, ind, L):
        rargs, rops = op["regions"][0]
        iv, lo, hi = rargs[0], self._v(op["ins"][0]), self._v(op["ins"][1])
        chunk_reduce = bool(op["law"] & 8)  # kForChunkReduce
        local = {iv} | {x for o in rops for x in o["outs"]}
        bcells = {c for c in self._local_cells if self.cell_vals.get(c, {c}) <= local}
        L.append(f"{ind}for (int64_t _b = (int64_t)({lo}), _hi = (int64_t)({hi}); _b <= _hi; _b += 64) {{")
        bi = ind + "  "
        L.append(f"{bi}const int _nb = (int)std::min<int64_t>(64, _hi - _b + 1);")
        L.append(f"{bi}alignas(64) double v{iv}[64];")
        L.append(f"{bi}STANLI_LANES")
        L.append(f"{bi}for (int _i = 0; _i < _nb; ++_i) v{iv}[_i] = (double)(_b + _i);")
        for c in sorted(bcells):
            L.append(f"{bi}alignas(64) double a{c}[64] = {{}};")
        for o in rops:
            k = o["kind"]
            if k in ("Const", "Yield"):
                continue
            if k == "Extract":
                out = o["outs"][0]
                L.append(f"{bi}alignas(64) double v{out}[64];")
                L.append(f"{bi}STANLI_LANES")
                L.append(f"{bi}for (int _i = 0; _i < _nb; ++_i) "
                         f"v{out}[_i] = {self._v(o['ins'][0])}[{self._flat_idx(o['ins'][0], o['ins'][1:], '_i', local)}];")
            elif k == "Unary" and o["sub"] in BLOCK_UNARY_SUBS and o["ins"][0] in local:
                out, x, sub = o["outs"][0], o["ins"][0], o["sub"]
                L.append(f"{bi}alignas(64) double v{out}[64];")
                fn = _ir_ops.resolve_block_cpp_fn(
                    "Unary", sub, o["aux"], o["flags"], check_may_throw_for_log1p=True)
                L.append(f"{bi}{fn}(v{x}, v{out}, _nb);")
            elif k == "Binary" and o["sub"] in BLOCK_BINARY_SUBS and all(x in local for x in o["ins"]):
                out = o["outs"][0]
                L.append(f"{bi}alignas(64) double v{out}[64];")
                fn = _ir_ops.resolve_block_cpp_fn(
                    "Binary", o["sub"], o["aux"], o["flags"], check_may_throw_for_log1p=True)
                L.append(f"{bi}{fn}(v{o['ins'][0]}, v{o['ins'][1]}, v{out}, _nb);")
            elif k in ("Unary", "Binary", "Ternary", "Cmp", "Select", "Cast"):
                out = o["outs"][0]
                L.append(f"{bi}alignas(64) double v{out}[64];")
                if self._is_vec_safe(o):
                    L.append(f"{bi}STANLI_LANES")
                L.append(f"{bi}for (int _i = 0; _i < _nb; ++_i) "
                         f"v{out}[_i] = {self._scalar_expr(o, [self._v(x, '_i', local) for x in o['ins']])};")
            elif k == "TargetAdd":
                x, comp = o["ins"][0], "true" if (o["flags"] & 32) else "false"
                if x in local and chunk_reduce:
                    L.append(f"{bi}ctx.add_target_block(v{x}, _nb, {comp});")
                elif x in local:
                    L.append(f"{bi}for (int _i = 0; _i < _nb; ++_i) ctx.add_target(v{x}[_i], {comp});")
                else:
                    L.append(f"{bi}for (int _i = 0; _i < _nb; ++_i) ctx.add_target({self._v(x)}, {comp});")
            elif k == "AdjZero":
                c = self._cell(o["ins"][0])
                L.append(f"{bi}std::fill_n(a{c}, _nb, 0.0);" if c in bcells else f"{bi}{self._as(c)} = 0.0;")
            elif k == "AdjRead":
                out, c = o["outs"][0], self._cell(o["ins"][0])
                L.append(f"{bi}alignas(64) double v{out}[64];")
                L.append(f"{bi}STANLI_LANES")
                L.append(f"{bi}for (int _i = 0; _i < _nb; ++_i) v{out}[_i] = {f'a{c}[_i]' if c in bcells else self._as(c)};")
            elif k == "AdjAccum":
                self._emit_adj_accum(o, bi, L, local=local, bcells=bcells, chunk_reduce=chunk_reduce)
            else:
                raise ValueError(f"unsupported op {k} in kForBlock")
        L.append(f"{ind}}}")

    def _emit_adj_accum(self, op, ind, L, local=None, bcells=None, chunk_reduce=False):
        """Unified 1-to-1 AdjAccum emission for both scalar/vector and kForBlock."""
        blk = local is not None
        sub, aux, flags = op["sub"], op["aux"], op["flags"]
        ow, comp = bool(flags & 8), bool(flags & 32)
        op_s = "=" if ow else "+="

        def is_lane_dst(dv, dc):
            return (dc in bcells) if blk else self._is_vec(dv)

        def val(v):
            return self._v(v, "_i", local) if blk else self._elem(v, "_i")

        def acc_sc(dc, expr, force_add=False):
            ds, cc = self._as(dc), self.comp_of.get(dc)
            if comp and (force_add or not ow) and cc is not None:
                return f"fold_add({ds}, ({expr}), {self._as(cc)});"
            return f"{ds} {'+=' if force_add else op_s} ({expr});"

        def reduce_blk(dc, buf):
            ds, cc = self._as(dc), self.comp_of.get(dc)
            if chunk_reduce:
                if comp and cc is not None:
                    cs = self._as(cc)
                    L.append(f"{ind}{{ if (_nb == 64) {{ const double _cs = chunk_reduce_64_plain({buf}); "
                             f"if (!try_combine_chunk_comp({ds}, {cs}, _cs, {ds}, {cs})) "
                             f"{{ for (int _i = 0; _i < 64; ++_i) fold_add({ds}, {buf}[_i], {cs}); }} "
                             f"}} else {{ for (int _i = 0; _i < _nb; ++_i) "
                             f"{{ fold_add({ds}, {buf}[_i], {cs}); }} }} }}")
                else:
                    L.append(f"{ind}{ds} += block_sum({buf}, _nb);")
            else:
                L.append(f"{ind}for (int _i = 0; _i < _nb; ++_i) {{ {acc_sc(dc, f'{buf}[_i]', True)} }}")

        if sub in (0, 1):  # Whole / Assign
            dv, src = op["ins"][0], op["ins"][1]
            dc = self._cell(dv)
            if blk:
                if dc in bcells:
                    L.append(f"{ind}STANLI_LANES")
                    L.append(f"{ind}for (int _i = 0; _i < _nb; ++_i) a{dc}[_i] {'=' if (ow or sub == 1) else '+='} {val(src)};")
                else:
                    L.append(f"{ind}{{ alignas(64) double _d[64]; for (int _i = 0; _i < _nb; ++_i) _d[_i] = {val(src)};")
                    reduce_blk(dc, "_d")
                    L.append(f"{ind}}}")
            else:
                ld, ls = self._size(dv), self._size(src)
                if self._is_vec(dv):
                    L.append(f"{ind}STANLI_LANES")
                    L.append(f"{ind}for (int64_t _i = 0; _i < {ld}; ++_i) "
                             f"a{dc}[_i] {'=' if (ow or sub == 1) else '+='} {self._elem(src, '_i')};")
                elif not self._is_vec(src):
                    L.append(f"{ind}{self._as(dc) + ' = ' + self._v(src) + ';' if sub == 1 else acc_sc(dc, self._v(src))}")
                else:
                    L.append(f"{ind}for (int64_t _i = 0; _i < {ls}; ++_i) {acc_sc(dc, f'{self._v(src)}[_i]', True)}")
        elif sub == 2:  # Index
            dv, src = op["ins"][0], op["ins"][1]
            dc = self._cell(dv)
            if blk:
                L.append(f"{ind}for (int _i = 0; _i < _nb; ++_i) "
                         f"a{dc}[{self._flat_idx(dv, op['ins'][2:], '_i', local)}] += {val(src)};")
            else:
                L.append(f"{ind}a{dc}[{self._flat_idx(dv, op['ins'][2:])}] += {self._v(src)};")
        elif sub == 3:  # Slice
            dv, src = op["ins"][0], op["ins"][1]
            L.append(f"{ind}for (int64_t _i = 0; _i < {self._size(dv)}; ++_i) "
                     f"a{self._cell(dv)}[_i] {op_s} {self._v(src)}[{aux} + _i];")
        elif sub == 4:  # Scatter
            dv, src, idx = op["ins"][:3]
            dc, ls = self._cell(dv), self._size(src)
            if op["law"] & 2:
                L.append(f"{ind}for (int64_t _i = 0; _i < {ls}; ++_i) "
                         f"a{dc}[(int64_t)({self._v(idx)}) + _i] += {self._elem(src, '_i')};")
            else:
                n_idx = self._size(idx)
                rng = f"int64_t _i = {n_idx} - 1; _i >= 0; --_i" if op["law"] & 1 else f"int64_t _i = 0; _i < {n_idx}; ++_i"
                body = (f"a{dc}[(int64_t){self._elem(idx, '_i')}] += {self._elem(src, '_i')};"
                        if self._is_vec(dv) else acc_sc(dc, self._elem(src, "_i"), True))
                L.append(f"{ind}for ({rng}) {body}")
        elif sub == 7:  # Lp
            dv, dc = op["ins"][0], self._cell(op["ins"][0])
            if blk:
                L.append(f"{ind}for (int _i = 0; _i < _nb; ++_i) a{dc}[_i] {op_s} ctx.lp_adj;")
            elif self._is_vec(dv):
                L.append(f"{ind}for (int64_t _i = 0; _i < {self._size(dv)}; ++_i) a{dc}[_i] {op_s} ctx.lp_adj;")
            else:
                L.append(f"{ind}{acc_sc(dc, 'ctx.lp_adj')}")
        elif sub == 8:  # SelectRoute
            dv, cond, seed = op["ins"][:3]
            dc, want = self._cell(dv), "true" if aux != 0 else "false"
            if blk and chunk_reduce and dc not in bcells:
                L.append(f"{ind}{{ alignas(64) double _d[64]; bool _any = false; "
                         f"for (int _i = 0; _i < _nb; ++_i) {{ const bool _tk = ({val(cond)} != 0.0) == {want}; "
                         f"_any |= _tk; _d[_i] = _tk ? {val(seed)} : 0.0; }} if (_any) {{")
                reduce_blk(dc, "_d")
                L.append(f"{ind}}} }}")
            elif blk or self._is_vec(seed):
                n = "_nb" if blk else str(self._size(seed))
                body = f"a{dc}[_i] += {val(seed)};" if is_lane_dst(dv, dc) else acc_sc(dc, val(seed), True)
                L.append(f"{ind}for (int64_t _i = 0; _i < {n}; ++_i) if (({val(cond)} != 0.0) == {want}) {body}")
            else:
                L.append(f"{ind}if (({self._v(cond)} != 0.0) == {want}) {acc_sc(dc, self._v(seed))}")
        elif sub == 9:  # UnaryRule
            dv, x, y, seed = op["ins"][:4]
            dc, uop, uaux = self._cell(dv), aux & 0xFFFF, aux >> 16
            if blk and dc not in bcells:
                L.append(f"{ind}{{ alignas(64) double _d[64]; for (int _i = 0; _i < _nb; ++_i) {{ "
                         f"double _t = -0.0; ir::unary_pullback_of<(ir::UnaryOp){uop}>({uaux}u, "
                         f"{val(x)}, {val(y)}, {val(seed)}, _t); _d[_i] = _t; }}")
                reduce_blk(dc, "_d")
                L.append(f"{ind}}}")
            elif blk or self._is_vec(seed):
                n = "_nb" if blk else str(self._size(seed))
                if ow and not is_lane_dst(dv, dc):
                    L.append(f"{ind}{self._as(dc)} = 0.0;")
                w = f"a{dc}[_i] {op_s} _t;" if is_lane_dst(dv, dc) else acc_sc(dc, "_t", True)
                L.append(f"{ind}for (int64_t _i = 0; _i < {n}; ++_i) {{ double _t = -0.0; "
                         f"ir::unary_pullback_of<(ir::UnaryOp){uop}>({uaux}u, {val(x)}, {val(y)}, {val(seed)}, _t); {w} }}")
            else:
                L.append(f"{ind}{{ double _t = -0.0; ir::unary_pullback_of<(ir::UnaryOp){uop}>({uaux}u, "
                         f"{self._v(x)}, {self._v(y)}, {self._v(seed)}, _t); {acc_sc(dc, '_t')} }}")
        elif sub == 10:  # BinaryRule
            dvs, a, b, y, seed = op["ins"][:2], *op["ins"][2:6]
            bop, acts = aux & 0xFFFF, [bool((aux >> (16 + k)) & 1) for k in range(2)]
            dcs = [self._cell(v) if act else None for v, act in zip(dvs, acts)]
            if blk:
                L.append(f"{ind}{{ alignas(64) double _d0[64], _d1[64]; "
                         f"for (int _i = 0; _i < _nb; ++_i) {{ double _ta = -0.0, _tb = -0.0; "
                         f"ir::binary_pullback_of<(ir::BinaryOp){bop}>({op['law']}u, {val(a)}, {val(b)}, {val(y)}, {val(seed)}, _ta, _tb); "
                         f"_d0[_i] = _ta; _d1[_i] = _tb; }}")
                for k, (act, dc) in enumerate(zip(acts, dcs)):
                    if not act:
                        continue
                    if dc in bcells:
                        L.append(f"{ind}  STANLI_LANES")
                        L.append(f"{ind}  for (int _i = 0; _i < _nb; ++_i) a{dc}[_i] {op_s} _d{k}[_i];")
                    else:
                        reduce_blk(dc, f"_d{k}")
                L.append(f"{ind}}}")
            elif self._is_vec(seed):
                for act, dv, dc in zip(acts, dvs, dcs):
                    if ow and act and not self._is_vec(dv):
                        L.append(f"{ind}{self._as(dc)} = 0.0;")
                L.append(f"{ind}for (int64_t _i = 0; _i < {self._size(seed)}; ++_i) {{ double _t0 = -0.0, _t1 = -0.0; "
                         f"ir::binary_pullback_of<(ir::BinaryOp){bop}>({op['law']}u, {val(a)}, {val(b)}, {val(y)}, {val(seed)}, _t0, _t1);")
                for k, (act, dv, dc) in enumerate(zip(acts, dvs, dcs)):
                    if act:
                        L.append(f"{ind}  {f'a{dc}[_i] {op_s} _t{k};' if self._is_vec(dv) else acc_sc(dc, f'_t{k}', True)}")
                L.append(f"{ind}}}")
            else:
                L.append(f"{ind}{{ double _t0 = -0.0, _t1 = -0.0; "
                         f"ir::binary_pullback_of<(ir::BinaryOp){bop}>({op['law']}u, "
                         f"{self._v(a)}, {self._v(b)}, {self._v(y)}, {self._v(seed)}, _t0, _t1);")
                for k, (act, dc) in enumerate(zip(acts, dcs)):
                    if act:
                        L.append(f"{ind}  {acc_sc(dc, f'_t{k}')}")
                L.append(f"{ind}}}")
        elif sub == 11:  # TernaryRule
            dvs, (a, b, c, y, seed) = op["ins"][:3], op["ins"][3:8]
            acts = [bool((aux >> (16 + k)) & 1) for k in range(3)]
            dcs = [self._cell(v) if act else None for v, act in zip(dvs, acts)]
            mix, sp, sc = (aux & 0xFFFF) == 1, ("-" if aux & (1 << 19) else "+"), ("-" if aux & (1 << 20) else "+")
            if blk:
                L.append(f"{ind}{{ alignas(64) double _d0[64], _d1[64], _d2[64];")
                if mix:
                    L.append(f"{ind}  for (int _i = 0; _i < _nb; ++_i) {{ double _t[3] = {{-0.0, -0.0, -0.0}}; "
                             f"ir::special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, {val(a)}, {val(b)}, {val(c)}, {val(y)}, {val(seed)}, _t); "
                             f"_d0[_i] = _t[0]; _d1[_i] = _t[1]; _d2[_i] = _t[2]; }}")
                else:
                    L.append(f"{ind}  STANLI_LANES")
                    L.append(f"{ind}  for (int _i = 0; _i < _nb; ++_i) {{ const double _s = {val(seed)}; "
                             f"_d0[_i] = -0.0 {sp} _s * {val(b)}; _d1[_i] = -0.0 {sp} _s * {val(a)}; _d2[_i] = -0.0 {sc} _s; }}")
                for k, (act, dc) in enumerate(zip(acts, dcs)):
                    if not act:
                        continue
                    if dc in bcells:
                        L.append(f"{ind}  STANLI_LANES")
                        L.append(f"{ind}  for (int _i = 0; _i < _nb; ++_i) a{dc}[_i] {op_s} _d{k}[_i];")
                    else:
                        reduce_blk(dc, f"_d{k}")
                L.append(f"{ind}}}")
            else:
                L.append(f"{ind}{{ double _d[3] = {{-0.0, -0.0, -0.0}};")
                if mix:
                    L.append(f"{ind}  ir::special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, "
                             f"{self._v(a)}, {self._v(b)}, {self._v(c)}, {self._v(y)}, {self._v(seed)}, _d);")
                else:
                    L.append(f"{ind}  const double _s = {self._v(seed)}; _d[0] = -0.0 {sp} _s * {self._v(b)}; "
                             f"_d[1] = -0.0 {sp} _s * {self._v(a)}; _d[2] = -0.0 {sc} _s;")
                for k, (act, dc) in enumerate(zip(acts, dcs)):
                    if act:
                        L.append(f"{ind}  {acc_sc(dc, f'_d[{k}]')}")
                L.append(f"{ind}}}")
        else:
            raise ValueError(f"unsupported AdjAccum mode {sub}")

    def _emit_call_kernel(self, op, ind, L):
        site = self.prog["sites"][op["aux"]]
        opc, sub, ow = site["opc"], op["sub"], bool(op["flags"] & 8)
        if sub in (0, 1):
            o, n = op["outs"][0], self._size(op["outs"][0])
            if opc == "OP_SPECIAL_ELEMENTWISE":
                if not site["idata"]:
                    raise ValueError("OP_SPECIAL_ELEMENTWISE missing idata")
                sid = site["idata"][0]
                if self._is_vec(o):
                    args = [self._elem(op["ins"][k], "_i") if k < len(op["ins"]) else "0.0"
                            for k in range(3)]
                    L.append(f"{ind}for (int64_t _i = 0; _i < {n}; ++_i) "
                             f"v{o}[_i] = ir::special_value({sid}u, {args[0]}, {args[1]}, {args[2]});")
                else:
                    args = [self._v(op["ins"][k]) if k < len(op["ins"]) else "0.0"
                            for k in range(3)]
                    L.append(f"{ind}v{o} = ir::special_value({sid}u, {args[0]}, {args[1]}, {args[2]});")
                return
            if opc == "OP_GATHER":
                src, idata, gv = op["ins"][0], site["idata"], site["variant"]
                if gv == 2:
                    if not idata:
                        raise ValueError("OP_GATHER variant 2 missing idata")
                    fi = idata[0]
                    val = f"{self._v(src)}[{fi}]" if self._is_vec(src) else self._v(src)
                    L.append(f"{ind}std::fill_n({self._ptr(o)}, {n}, {val});")
                    return
                if gv not in (0, 1, 6):
                    raise ValueError(f"unsupported OP_GATHER variant {gv}")
                if len(idata) < n:
                    raise ValueError(f"OP_GATHER variant {gv} idata length {len(idata)} < {n}")
                if not self._is_vec(src) or self._size(src) == 1:
                    L.append(f"{ind}std::fill_n({self._ptr(o)}, {n}, {self._elem(src, '0')});")
                else:
                    idx_s = ", ".join(str(x) for x in idata[:n])
                    L.append(f"{ind}{{ static const int64_t _gidx[{n}] = {{{idx_s}}}; "
                             f"for (int64_t _i = 0; _i < {n}; ++_i) v{o}[_i] = {self._v(src)}[_gidx[_i]]; }}")
                return
            if opc not in KERNEL_FWD:
                raise ValueError(f"unsupported CallKernel forward {opc}")
            tmpl, vec_safe = KERNEL_FWD[opc]
            if self._is_vec(o):
                if vec_safe:
                    L.append(f"{ind}STANLI_LANES")
                expr = tmpl.format(*(self._elem(x, "_i") for x in op["ins"]))
                L.append(f"{ind}for (int64_t _i = 0; _i < {n}; ++_i) v{o}[_i] = {expr};")
            else:
                L.append(f"{ind}v{o} = {tmpl.format(*(self._v(x) for x in op['ins']))};")
            return
        if sub not in (2, 3):
            raise ValueError(f"unsupported CallKernel sub {sub} ({opc})")
        n_in, mask = op["law"], site["mask"]
        orig_in, val_in = op["ins"][:n_in], op["ins"][n_in:2 * n_in]
        orig_out, val_out = op["ins"][2 * n_in], op["ins"][2 * n_in + 1]
        out_c, n, op_s = self._cell(orig_out), self._size(orig_out), ("=" if ow else "+=")
        if ow:
            for k in range(n_in):
                if ((mask >> k) & 1) and orig_in[k] in self.val_to_cell:
                    d = self._cell(orig_in[k])
                    if d in self.adj_cells and self._size(orig_in[k]) == 1:
                        L.append(f"{ind}{self._as(d)} = 0.0;")
        L.append(f"{ind}for (int64_t _i = 0; _i < {n}; ++_i) {{")
        L.append(f"{ind}  const double _s = {f'a{out_c}[_i]' if self._size(orig_out) > 1 else self._as(out_c)};")
        a0 = self._elem(val_in[0], "_i")
        a1 = self._elem(val_in[1], "_i") if n_in > 1 else "0.0"
        a2 = self._elem(val_in[2], "_i") if n_in > 2 else "0.0"
        yo = self._elem(val_out, "_i")
        if opc == "OP_SPECIAL_ELEMENTWISE":
            if not site["idata"]:
                raise ValueError("OP_SPECIAL_ELEMENTWISE missing idata")
            sid = site["idata"][0]
            L.append(f"{ind}  double _adj[3] = {{-0.0, -0.0, -0.0}};")
            L.append(f"{ind}  ir::special_pullback({sid}u, {a0}, {a1}, {a2}, {yo}, _s, _adj);")
            for k in range(min(n_in, 3)):
                if ((mask >> k) & 1) and orig_in[k] in self.val_to_cell:
                    d = self._cell(orig_in[k])
                    if d in self.adj_cells:
                        L.append(f"{ind}  {f'a{d}[_i] {op_s}' if self._size(orig_in[k]) > 1 else f'{self._as(d)} +='} _adj[{k}];")
            L.append(f"{ind}}}")
            return
        if opc == "OP_GATHER":
            gv, idata = site["variant"], site["idata"]
            if gv not in (0, 1, 2, 6):
                raise ValueError(f"unsupported OP_GATHER backward variant {gv}")
            if gv == 2 and not idata:
                raise ValueError("OP_GATHER backward variant 2 missing idata")
            if gv in (0, 1, 6) and len(idata) < n:
                raise ValueError(f"OP_GATHER backward variant {gv} idata length {len(idata)} < {n}")
            if ((mask >> 0) & 1) and orig_in[0] in self.val_to_cell:
                d = self._cell(orig_in[0])
                if d in self.adj_cells:
                    comp, cc = bool(op["flags"] & 32), self.comp_of.get(d)
                    if gv == 2 or self._size(orig_in[0]) == 1:
                        fi = idata[0] if gv == 2 else 0
                        ds = f"a{d}[{fi}]" if self._c_is_vec(d) else self._as(d)
                        cs = f"a{cc}[{fi}]" if (cc is not None and self._c_is_vec(cc)) else (self._as(cc) if cc is not None else "")
                        if comp and cc is not None:
                            L.append(f"{ind}  fold_add({ds}, _s, {cs});")
                        else:
                            L.append(f"{ind}  {ds} += _s;")
                    else:
                        idx_s = ", ".join(str(x) for x in idata[:n])
                        L.append(f"{ind}  static const int64_t _gidx[{n}] = {{{idx_s}}};")
                        L.append(f"{ind}  a{d}[_gidx[_i]] += _s;")
            L.append(f"{ind}}}")
            return
        bwd = {
            "OP_ADD": ("_s", "_s"), "OP_SUB": ("_s", "-_s"),
            "OP_MUL": (f"_s * {a1}", f"_s * {a0}"), "OP_NEG": ("-_s",),
            "OP_SQUARE": (f"_s * 2.0 * {a0}",),
            "OP_SQRT": (f"({yo} != 0.0 ? _s / (2.0 * {yo}) : 0.0)",),
            "OP_EXPV": (f"_s * {yo}",), "OP_LOGV": (f"_s / {a0}",),
            "OP_LGAMMA": (f"_s * stan::math::digamma({a0})",),
            "OP_LOG1P_EXP": (f"_s * stan::math::inv_logit({a0})",),
            "OP_INV_LOGIT": (f"_s * ir::logistic_slope({a0}, {yo})",),
            "OP_LBETA": (
                f"_s * (stan::math::digamma({a0}) - stan::math::digamma({a0} + {a1}))",
                f"_s * (stan::math::digamma({a1}) - stan::math::digamma({a0} + {a1}))",
            ),
            "OP_LCHOOSE": (
                f"_s * (stan::math::digamma({a0} + 1.0) - stan::math::digamma({a0} - {a1} + 1.0))",
                f"_s * (stan::math::digamma({a0} - {a1} + 1.0) - stan::math::digamma({a1} + 1.0))",
            ),
        }
        if opc not in bwd:
            raise ValueError(f"unsupported CallKernel backward {opc}")
        for k, expr in enumerate(bwd[opc]):
            if ((mask >> k) & 1) and orig_in[k] in self.val_to_cell:
                d = self._cell(orig_in[k])
                if d in self.adj_cells:
                    L.append(f"{ind}  {f'a{d}[_i] {op_s}' if self._size(orig_in[k]) > 1 else f'{self._as(d)} +='} ({expr});")
        L.append(f"{ind}}}")


def print_core_cpp(program_text, fn_name="core_kernel", fn_role=7):
    """Parse `execution_manifest --program --messages [--adj-cells]` and emit C++17."""
    prog = parse_core_program(program_text)
    if fn_role not in prog["fns"]:
        fn_role = next(iter(prog["fns"]))
    return CoreCppPrinter(prog, fn_role=fn_role, fn_name=fn_name).emit()
