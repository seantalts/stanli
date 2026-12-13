#!/usr/bin/env python3
"""Emit the C++ kernels of the Stan standard-library densities.

    tools/stdlib_emit/gen_stdlib.py BUILD_DIR [--check] [NAME ...]

Each runtime/stdlib/scalar/<name>.stanfunctions defines a density, CDF or
LPMF of scalar arguments under its Stan name. The build's splitter
(stdlib_mir.cpp: StdlibDensity) cuts it into Stan Math's argument checks,
its support guard and its terms, gated by include_summand;
`execution_manifest --stdlib-table` lists those parts, and
`execution_manifest --stdlib-probe` lowers each one through the build's own
pipeline (StanLIR passes and structural reverse AD). This tool prints each
program 1-to-1 as C++ that calls the interpreter's op semantics
(stanlir_semantics.hpp): runtime/stdlib/gen/<base>.inc, a kernel for the
calls that pass_inline_stdlib_densities leaves as kernel calls. The output is
committed; --check fails if it differs from what this build would emit (the
test_stdlib_generated ctest).
"""
import argparse
import os
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[2]
_IR_SCHEMA_DIR = str(REPO / "tools" / "ir_schema")
if _IR_SCHEMA_DIR not in sys.path:
    sys.path.insert(0, _IR_SCHEMA_DIR)
import ops as _ir_ops  # noqa: E402
VAL = re.compile(r'%(\d+):e(\d)r(\d)l\d+f(\d+)s\d+(?:\[(\d+(?:x\d+)*)\])?')
OPL = re.compile(r'^(\s*)(.*?)=\s*(\w+)\.(\d+) law=(\d+) flags=(\d+) aux=(\d+)'
                 r'(?: \((OP_\w+)\))?(.*)$')
REGION = re.compile(r'^(\s*)region \d+ args(.*)$')
CMP = ["<", "<=", ">", ">=", "==", "!="]
TABLE = 31          # UnaryOp::Table
# UnaryOps whose pullback stanlir_semantics.hpp takes from a table row.
TABLE_ROWS = {24: "OP_INV"}
MSG_ERROR = ["Domain", "Runtime", "InvalidArgument", "OutOfRange"]


def die(msg):
    sys.exit(f"gen_stdlib: {msg}")


def lit(x):
    if x != x:
        return "std::numeric_limits<double>::quiet_NaN()"
    if x in (float("inf"), float("-inf")):
        return ("" if x > 0 else "-") + "std::numeric_limits<double>::infinity()"
    return float.hex(x)


def cstr(s):
    return json.dumps(s, ensure_ascii=True)


# ---------------------------------------------------------------- the table

# Opcode names by number, from the build that lowers the families. A
# program holds a table row's opcode as a number; the generated C++ names
# it, so that it stays right when opcodes are renumbered.
_OPCODE_NAMES = {}


def opcode_name(number):
    name = _OPCODE_NAMES.get(number)
    if name is None:
        die(f"opcode {number} is not in the --stdlib-table listing")
    return name


def read_table(manifest):
    """The densities of runtime/stdlib/scalar, from the build's splitter."""
    return parse_table(subprocess.run([str(manifest), "--stdlib-table"],
                                      check=True, capture_output=True,
                                      text=True).stdout)


def parse_table(out):
    """The densities in the text of `execution_manifest --stdlib-table`."""
    table = {}
    for line in out.splitlines():
        mo = re.match(r'opcode (OP_\w+)=(\d+)$', line)
        if mo:
            _OPCODE_NAMES[int(mo.group(2))] = mo.group(1)
            continue
        m = re.match(r'family (\w+) opcode=(\w+) n_int=(\d+) no_propto=(\d) '
                     r'multiplicative=(\d) order=(\w+) propto=(\d+) args=(.*)$',
                     line)
        if m:
            name = m.group(1)
            base = re.sub(r'_(?:lpdf|lpmf)$', '', name)
            table[name] = dict(
                name=name, base=base, opcode=m.group(2),
                n_int=int(m.group(3)), no_propto=m.group(4) == "1",
                multiplicative=m.group(5) == "1", order=m.group(6),
                propto=int(m.group(7)), args=m.group(8).split(","),
                checks=[], support=None, gates=[], statements=[])
            continue
        m = re.match(r'(check|support|gate|statement) (\w+) (.*)$', line)
        if not m or m.group(2) not in table:
            die(f"unexpected table line: {line}")
        fam = table[m.group(2)]
        f = dict(kv.split("=") for kv in m.group(3).split())
        if m.group(1) == "check":
            fam["checks"].append((int(f["args"]), int(f["named"])))
        elif m.group(1) == "support":
            fam["support"] = int(f["args"])
        elif m.group(1) == "gate":
            fam["gates"].append((int(f["args"]), int(f["reads"])))
        else:
            fam["statements"].append(int(f["gates"]))
    for fam in table.values():
        # A gate's terms read its arguments and the ints in `reads`; a
        # statement that holds several gates runs whole or not at all.
        fam["masks"] = [a | r for a, r in fam["gates"]]
        fam["gate_args"] = [a for a, _ in fam["gates"]]
        fam["combined"] = sorted({s_ for s_ in fam["statements"]
                                  if bin(s_).count("1") > 1})
    return table


def arg_names(fam, mask):
    return [a for k, a in enumerate(fam["args"]) if (mask >> k) & 1]


# ------------------------------------------------------- lowering a probe

def probe_tool():
    named = os.environ.get("STANLI_VECTORIZE_PROBE")
    if named:
        return pathlib.Path(named)
    out = subprocess.check_output(
        ["bash", "-c", "source tools/stanc_embed/provenance.sh && stanc_embed_dir"],
        cwd=REPO, text=True).strip()
    return pathlib.Path(out) / "stanli-vectorize-probe"


def probe(fam, env, *what):
    """The text of `execution_manifest --stdlib-probe NAME what...`."""
    _, manifest, _ = env
    return subprocess.run([str(manifest), "--stdlib-probe", fam["name"],
                           *[str(w) for w in what]],
                          check=True, capture_output=True, text=True).stdout


def parse_program(text):
    pool = [struct.unpack('>d', bytes.fromhex(h))[0]
            for h in re.search(r'^pool ?(.*)$', text, re.M).group(1).split()]
    messages = {}
    for m in re.finditer(r'^message (\d+) (.*)$', text, re.M):
        k, rest = int(m.group(1)), m.group(2)
        t = re.match(r'text=(".*")$', rest)
        if t:
            messages[k] = dict(error=0, integer=[], fixed6=[],
                               chunks=[json.loads(t.group(1))])
            continue
        t = re.match(r'error=(\d+) integer=([\d,]*) fixed6=([\d,]*) '
                     r'chunks=(\[.*\])$', rest)
        messages[k] = dict(error=int(t.group(1)),
                           integer=[int(i) for i in t.group(2).split(",") if i],
                           fixed6=[int(i) for i in t.group(3).split(",") if i],
                           chunks=json.loads(t.group(4)))
    fns = {}
    for m in re.finditer(r'^function \d+ role=(\d+) .*?\n(.*?)(?=^function |^site |^pool)',
                         text, re.S | re.M):
        fns[int(m.group(1))] = parse_tree(m.group(2))
    return dict(pool=pool, messages=messages, fns=fns)


def parse_tree(body):
    """The ops of a function's region as nested lists: each op is a dict,
    an op with regions holds them as (args, ops) pairs."""
    root = []
    stack = [(-1, root)]          # (indent of the region header, its ops)
    last = {}
    for line in body.splitlines():
        r = REGION.match(line)
        if r:
            ind = len(r.group(1))
            while stack and stack[-1][0] >= ind:
                stack.pop()
            ops = []
            if len(stack) == 1 and not root and ind == 2:
                stack.append((ind, root))
                continue
            owner = last[ind - 2]
            owner["regions"].append(([int(v) for v in re.findall(r'%(\d+)', r.group(2))],
                                     ops))
            stack.append((ind, ops))
            continue
        o = OPL.match(line)
        if not o:
            continue
        ind = len(o.group(1))
        while stack[-1][0] >= ind:
            stack.pop()
        out_matches = list(VAL.finditer(o.group(2)))
        for v in out_matches:
            if v.group(5) or v.group(3) != "0":
                die(f"non-scalar value: {line.strip()}")
        op = dict(outs=[int(v.group(1)) for v in out_matches],
                  out_elems=[int(v.group(2)) for v in out_matches],
                  kind=o.group(3), sub=int(o.group(4)), law=int(o.group(5)),
                  flags=int(o.group(6)), aux=int(o.group(7)), opc=o.group(8),
                  ins=[int(x) for x in re.findall(r'%(\d+)', o.group(9))],
                  regions=[])
        stack[-1][1].append(op)
        last[ind] = op
    return root


def param_map(ops, params, args):
    """Value id -> argument index for the probe's parameters."""
    consts = {}

    def walk(ops):
        for op in ops:
            if op["kind"] == "Const":
                consts[op["outs"][0]] = op["aux"]
            for _, rops in op["regions"]:
                walk(rops)
    walk(ops)
    at = {}
    if len(params) == 1:
        at[0] = args.index(params[0])   # one parameter: %0 is it
    return consts, at


# ------------------------------------------------------ straight-line code

class Code:
    """Names of values while emitting: arguments x[k], constants as
    literals, prologue values pre[j], the rest locals."""

    def __init__(self, pool, consts, argat, ops=(), preat=None):
        self.pool, self.consts, self.argat = pool, consts, argat
        self.preat = preat or {}
        self.names = {}
        # Values that are 0 or 1: comparisons, and casts of them.
        self.bools = set()

        def walk(ops):
            for op in ops:
                if op["kind"] == "Cmp" or (op["kind"] == "Cast" and
                                           op["ins"][0] in self.bools):
                    self.bools.update(op["outs"])
                for _, rops in op["regions"]:
                    walk(rops)
        walk(ops)

    def __call__(self, i):
        if i in self.names:
            return self.names[i]
        if i in self.consts:
            return lit(self.pool[self.consts[i]])
        if i in self.preat:
            return f"pre[{self.preat[i]}]"
        if i in self.argat:
            return f"x[{self.argat[i]}]"
        return f"v{i}"


def value_op(op, V):
    """The C++ of a pure op of values, or None."""
    k, ins, o = op["kind"], op["ins"], (op["outs"][0] if op["outs"] else None)
    if k == "Unary" and op["sub"] == TABLE:
        # A row of the scalar unary table, its opcode known here: inlined.
        opc = op["opc"] or opcode_name(op["aux"])
        return f"const double v{o} = ir::table_value_of<{opc}>({V(ins[0])});"
    if k == "Unary":
        return (f"const double v{o} = ir::unary_value_of<(ir::UnaryOp){op['sub']}>("
                f"{op['aux']}u, {V(ins[0])});")
    if k == "Binary":
        return (f"const double v{o} = ir::binary_value_of<(ir::BinaryOp){op['sub']}>("
                f"{V(ins[0])}, {V(ins[1])});")
    if k == "Ternary" and op["sub"] == 0:
        a, b, c = (V(i) for i in ins)
        if op["aux"] & 1:
            # A multiply-add that the passes contracted: two roundings here
            # on every platform (the build compiles with -ffp-contract=off).
            # Fusing it would call libm's fma in the baseline x86-64 build;
            # the library's StanLIR, once inlined, must be lowered without
            # contraction to match.
            a = f"-({a})" if op["aux"] & 2 else a
            c = f"-({c})" if op["aux"] & 4 else c
            return f"const double v{o} = ({a}) * ({b}) + ({c});"
        return f"const double v{o} = std::fma({a}, {b}, {c});"
    if k == "Cmp":
        return (f"const double v{o} = ({V(ins[0])} {CMP[op['sub']]} {V(ins[1])}) "
                "? 1.0 : 0.0;")
    if k == "Cast":
        if op["sub"] == 1 and ins[0] not in getattr(V, "bools", ()) and \
                ins[0] not in getattr(V, "argat", ()):
            # ToI32 rejects NaN and values out of int's range; only a cast
            # of a comparison, which is 0 or 1, or of an argument (a probe
            # casts its int arguments, which the kernel holds as doubles),
            # is emitted.
            die(f"a cast to int of a value that is not a comparison")
        x = V(ins[0])
        return {0: f"const double v{o} = {x};",
                # A comparison is 0 or 1 already: the cast to int is it.
                1: f"const double v{o} = {x};",
                2: f"const double v{o} = ({x} != 0.0) ? 1.0 : 0.0;"}[op["sub"]]
    if k == "Select":
        c, a, b = (V(i) for i in ins)
        return f"const double v{o} = ({c} != 0.0) ? {a} : {b};"
    if k == "Reshape":
        return f"const double v{o} = {V(ins[0])};"
    if k == "CallKernel" and op["sub"] == 0:
        if op["opc"] == "OP_LBETA":
            return f"const double v{o} = stan::math::lbeta({V(ins[0])}, {V(ins[1])});"
        if op["opc"] == "OP_LCHOOSE":
            return f"const double v{o} = stan::math::binomial_coefficient_log({V(ins[0])}, {V(ins[1])});"
        if op["opc"] == "OP_LOG_MODIFIED_BESSEL_1":
            return f"const double v{o} = stan::math::log_modified_bessel_first_kind({V(ins[0])}, {V(ins[1])});"
    return None


def used_values(ops, acc):
    for op in ops:
        acc.update(op["ins"])
        for _, rops in op["regions"]:
            used_values(rops, acc)
    return acc


def emit_block(ops, V, prog, fam, ind, sink, for_depth=0, select=True):
    """Control flow of a check or support function, as C++ lines into
    sink; returns the operands of its Yield or TargetAdd, if any. With
    select, an if whose arms only compute values runs both arms and
    selects, so that a check's loop over elements has no branch. An
    element keeps its branches (only a @vjp function's value and pullback
    have them): its kernel runs one element at a time, and selecting would
    run every arm. Selecting std_normal_lcdf's four derivative corrections
    cost 1.5 ns of 18 per call for y in [-1, -0.6]."""
    used = used_values(ops, set())
    result = None
    for op in ops:
        k = op["kind"]
        if k == "Extract" and op["ins"][0] != 0:
            die(f"{fam['name']}: Extract from a value other than the parameters")
        if k in ("Const", "Extract"):
            continue
        if k not in ("If", "For", "Reject") and op["outs"] and \
                not any(o in used for o in op["outs"]):
            continue
        line = value_op(op, V)
        if line is not None:
            sink.append(ind + line)
        elif select and k == "If" and op["outs"] and \
                all(pure(r) for _, r in op["regions"]):
            arms = [emit_block(r, V, prog, fam, ind, sink, for_depth) for _, r in op["regions"]]
            for j, o in enumerate(op["outs"]):
                sink.append(f"{ind}const double v{o} = ({V(op['ins'][0])} != 0.0) ? "
                            f"{V(arms[0][j])} : {V(arms[1][j])};")
        elif k == "If":
            for o in op["outs"]:
                sink.append(f"{ind}double v{o};")
            sink.append(f"{ind}if ({V(op['ins'][0])} != 0.0) {{")
            for r, (_, rops) in enumerate(op["regions"]):
                if r == 1:
                    sink.append(f"{ind}}} else {{")
                ys = emit_block(rops, V, prog, fam, ind + "  ", sink, for_depth, select)
                for o, y in zip(op["outs"], ys or []):
                    sink.append(f"{ind}  v{o} = {V(y)};")
            sink.append(f"{ind}}}")
        elif k == "For":
            # The probe's loop over idx (and any integer check args): one trip
            # of its body is one call.
            rargs, rops = op["regions"][0]
            fv = getattr(V, "for_vars", None)
            V.names[rargs[0]] = fv[for_depth] if fv else "idx"
            emit_block(rops, V, prog, fam, ind, sink, for_depth + 1, select)
        elif k == "Reject":
            msg = prog["messages"][op["aux"]]
            if len(msg["chunks"]) != len(op["ins"]) + 1:
                die(f"{fam['name']}: reject message {op['aux']} has no template")
            sink.append(
                f"{ind}reject_scalars(MessageError::{MSG_ERROR[msg['error']]}, {{"
                + ", ".join(cstr(c) for c in msg["chunks"]) + "}, {"
                + ", ".join("true" if i else "false" for i in msg["integer"])
                + "}, {"
                + ", ".join("true" if i else "false" for i in msg["fixed6"])
                + "}, {" + ", ".join(V(i) for i in op["ins"]) + "});")
        elif k == "Yield":
            result = op["ins"]
        elif k == "TargetAdd":
            result = op["ins"]
        else:
            die(f"{fam['name']}: unsupported op {k} in a check or support")
    return result


def pure(ops):
    """Only value ops (and pure ifs) and a yield: safe to run speculatively."""
    for op in ops:
        k = op["kind"]
        if k in ("Const", "Yield", "Extract", "Unary", "Binary", "Ternary", "Cmp", "Cast", "Select"):
            if k == "Unary" and op["sub"] not in (0, 10, 9):   # Neg, Fabs, Square
                return False
            continue
        if k == "If" and all(pure(r) for _, r in op["regions"]):
            continue
        return False
    return True


def rejects(ops):
    """Whether running these ops always reaches a Reject."""
    for op in ops:
        if op["kind"] == "Reject":
            return True
        if op["kind"] == "For" and rejects(op["regions"][0][1]):
            return True
    return False


def emit_fails(ops, V, prog, fam, ind, sink, for_depth=0):
    """The predicate of a check: true where the check would reject, as
    straight-line code, or None when the check is not of that form (an if
    whose then-arm always rejects and whose else-arm never does)."""
    used = used_values(ops, set())
    cond = None
    for op in ops:
        k = op["kind"]
        if k in ("Const", "Extract", "Yield"):
            continue
        if k == "For":
            fv = getattr(V, "for_vars", None)
            V.names[op["regions"][0][0][0]] = fv[for_depth] if fv else "0.0"
            c = emit_fails(op["regions"][0][1], V, prog, fam, ind, sink, for_depth + 1)
            if c is None:
                return None
            cond = c if cond is None else f"({cond}) | ({c})"
            continue
        if k == "If" and not op["outs"]:
            (_, then), (_, other) = op["regions"]
            if not rejects(then):
                return None
            c = f"({V(op['ins'][0])} != 0.0)"
            if any(o["kind"] in ("Reject", "For", "If") for o in other):
                oc = emit_fails(other, V, prog, fam, ind, sink, for_depth)
                if oc is None:
                    return None
                c = f"({c}) | ({oc})"
            cond = c if cond is None else f"({cond}) | {c}"
            continue
        if op["outs"] and not any(o in used for o in op["outs"]):
            continue
        if k == "If" and op["outs"] and all(pure(r) for _, r in op["regions"]):
            arms = [emit_block(r, V, prog, fam, ind, sink) for _, r in op["regions"]]
            for j, o in enumerate(op["outs"]):
                sink.append(f"{ind}const double v{o} = ({V(op['ins'][0])} != 0.0) ? "
                            f"{V(arms[0][j])} : {V(arms[1][j])};")
            continue
        line = value_op(op, V)
        if line is None:
            return None
        sink.append(ind + line)
    return cond or "false"


def fwd_bwd_ops(prog):
    """Return (fwd_ops, bwd_ops) for either split Fwd/Bwd (4/5) or joint FwdBwd (7)."""
    if 7 in prog["fns"]:
        ops = prog["fns"][7]
        for i, op in enumerate(ops):
            if op["kind"] == "TargetAdd":
                return [o for o in ops[:i + 1] if not (o["kind"] == "AdjZero" and o.get("law", 0) == 4)], ops[i + 1:]
        # No target (a check): the pullback of the parameters (and any deferred
        # entry AdjZero prefix), which adds nothing, trails the forward ops.
        adj = ("AdjZero", "AdjRead", "AdjAccum")
        return ([op for op in ops if op["kind"] not in adj],
                [op for op in ops if op["kind"] in adj])
    return prog["fns"][4], prog["fns"].get(5, [])


def emit_check(fam, c, env, L):
    mask, _ = fam["checks"][c]
    fn = f"check{c + 1}"
    n_int = fam["n_int"]
    params = arg_names(fam, mask)
    real_params = arg_names(fam, mask & ~((1 << n_int) - 1))
    int_params = arg_names(fam, mask & ((1 << n_int) - 1))
    # The probe loops over idx from 0 and over each int argument from -10,
    # so that the passes know neither.
    prog = parse_program(probe(fam, env, "check", c))
    ops, _ = fwd_bwd_ops(prog)
    consts, argat = param_map(ops, real_params, fam["args"])
    for op in ops:
        if op["kind"] == "Extract" and op["ins"][0] == 0:
            argat[op["outs"][0]] = fam["args"].index(
                real_params[int(prog["pool"][consts[op["ins"][1]]])])
    int_for_names = [f"x[{fam['args'].index(p)}]" for p in int_params]
    V = Code(prog["pool"], consts, argat, ops)
    V.for_vars = ["idx"] + list(int_for_names)
    pv = Code(prog["pool"], consts, argat, ops)
    pv.for_vars = ["0.0"] + list(int_for_names)
    pbody = []
    pcond = emit_fails(ops, pv, prog, fam, "    ", pbody)
    L.append(f"  // Whether {fn} rejects at x (true when that is not straight-line).")
    L.append(f"  [[gnu::always_inline]] static bool {fn}_fails(const double* x) {{")
    if pcond is None:
        L.append("    (void)x;")
        L.append("    return true;")
    else:
        L += pbody
        L.append("    (void)x;")
        L.append(f"    return {pcond};")
    L.append("  }")
    emit_any_lane(L, f"{fn}_fails_block", pbody, pcond)
    L.append(f"  // {fn}({', '.join(params)}, idx)")
    L.append(f"  [[gnu::always_inline]] static void {fn}(const double* x, double idx) {{")
    body = []
    emit_block(ops, V, prog, fam, "    ", body)
    L += body
    L.append("    (void)x;")
    L.append("    (void)idx;")
    L.append("  }")


def lower_support(fam, env):
    params = arg_names(fam, fam["support"])
    prog = parse_program(probe(fam, env, "support"))
    ops, _ = fwd_bwd_ops(prog)
    consts, argat = param_map(ops, params, fam["args"])
    for op in ops:
        if op["kind"] == "Extract" and op["ins"][0] == 0:
            argat[op["outs"][0]] = fam["args"].index(
                params[int(prog["pool"][consts[op["ins"][1]]])])
    return dict(fn="support", params=params, prog=prog, ops=ops,
                consts=consts, argat=argat)


def emit_support(fam, env, L, sup=None):
    if sup is None:
        sup = lower_support(fam, env)
    fn, params, prog, ops = sup["fn"], sup["params"], sup["prog"], sup["ops"]
    V = Code(prog["pool"], sup["consts"], sup["argat"], ops)
    L.append(f"  // -inf where ({', '.join(params)}) is outside the support, else 0.")
    L.append("  [[gnu::always_inline]] static double support(const double* x) {")
    body = []
    res = emit_block(ops, V, prog, fam, "    ", body)
    L += body
    L.append(f"    return {V(res[0])};")
    L.append("  }")
    emit_any_lane(L, "outside_support_block", body,
                  f"({V(res[0])} == -std::numeric_limits<double>::infinity())")


def emit_any_lane(L, name, body, cond):
    """Whether cond holds at any of a block's first nb lanes."""
    if cond is None:
        L.append(f"  static bool {name}(const double* const*, int) {{ return true; }}")
        return
    straight = not any(re.match(r'\s*(if|double v\d+;|\})', b) or "} else {" in b for b in body)
    L.append(f"  static bool {name}(const double* const* xb, int nb) {{")
    L.append("    int any = 0;")
    if straight:
        L.append("    STANLI_LANES")
    L.append("    for (int i = 0; i < nb; ++i) {")
    L.append("      double x[kArgs] = {};")
    L.append("      for (int k = 0; k < kArgs; ++k) x[k] = xb[k] ? xb[k][i] : 0.0;")
    L += ["  " + b for b in body]
    L.append(f"      any |= ({cond}) ? 1 : 0;")
    L.append("    }")
    L.append("    return any != 0;")
    L.append("  }")


# ------------------------------------------------------------- the terms


def _extract_elem_dict(name, keep, prog, fam, n_pre=0, grad_slots=None,
                       prologue=None, bcast_mask=0):
    args = fam["args"]
    K = len(args)
    fwd, bwd = fwd_bwd_ops(prog)
    consts, argat = param_map(fwd + bwd, args, args)
    preat = {}
    if K == 1 and fam["n_int"] == 0 and not any(op["kind"] == "Extract" and op["ins"][0] == 0 for op in fwd):
        argat[0] = 0
    for op in fwd:
        if op["kind"] == "Extract" and op["ins"][0] in (0, 1):
            idx = int(prog["pool"][consts[op["ins"][1]]])
            if op["ins"][0] == 1:
                argat[op["outs"][0]] = idx
            elif idx < K:
                argat[op["outs"][0]] = idx
            else:
                preat[op["outs"][0]] = idx - K
    return dict(name=name, keep=keep, prog=prog, fwd=fwd, bwd=bwd,
                consts=consts, argat=argat, preat=preat, n_pre=n_pre,
                grad_slots=grad_slots or [], prologue=prologue,
                bcast_mask=bcast_mask)


def lower_element(fam, keep, env):
    """The terms of the gates in `keep`, one element."""
    name = f"{fam['base']}_element_{keep}"
    prog = parse_program(probe(fam, env, "element", keep, 0))
    return _extract_elem_dict(name, keep, prog, fam)


def lower_element_bcast(fam, keep, smask, env):
    """The terms of `keep` with the arguments in `smask` broadcast, their
    work hoisted by the build's passes, or None."""
    name = f"{fam['base']}_element_{keep}"
    text = probe(fam, env, "element", keep, smask)
    if text.strip() == "no_hoist":
        return None
    # Split sections: bcast_meta + program prologue_val + (bcast_grad_slot* + program prologue_grad_j)* + program log_prob
    m_meta = re.match(r'^bcast_meta k=(\d+) n_pre=(\d+) guard=(-?\d+) pre (.*)$', text, re.M)
    if not m_meta:
        die(f"{name}: malformed bcast_meta from execution_manifest")
    n_pre = int(m_meta.group(2))
    guard_id = int(m_meta.group(3))
    pre_val_ids = [int(x) for x in m_meta.group(4).split()]
    m_lmul = re.search(r'^bcast_lmul_pos (.*)$', text, re.M)
    lmul_pos = [int(x) for x in m_lmul.group(1).split()] if m_lmul else []

    # Find each "program <pname>" block
    prog_starts = [(m.start(), m.group(1)) for m in re.finditer(r'^program (\S+) ', text, re.M)]
    progs = {}
    for idx, (pos, pname) in enumerate(prog_starts):
        end = prog_starts[idx + 1][0] if idx + 1 < len(prog_starts) else len(text)
        # Trim any trailing bcast_grad_slot lines belonging to the next section
        chunk = text[pos:end]
        cut = re.search(r'^bcast_grad_slot ', chunk, re.M)
        if cut:
            chunk = chunk[:cut.start()]
        progs[pname] = parse_program(chunk)

    grad_slots = []
    for m in re.finditer(r'^bcast_grad_slot pre_idx=(\d+) arg=(\d+) slot=(\d+)$', text, re.M):
        grad_slots.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))

    pro_val = progs["prologue_val"]
    pro_ops = pro_val["fns"][0]
    pro_consts, _ = param_map(pro_ops, fam["args"], fam["args"])
    pro_argat = {}
    used_sc = 0
    for op in pro_ops:
        if op["kind"] == "Extract" and op["ins"][0] == 0:
            k_ = int(pro_val["pool"][pro_consts[op["ins"][1]]])
            pro_argat[op["outs"][0]] = k_
    # Determine which scalar args are actually used by prologue_val ops (after C++ DCE)
    pro_used_vals = set(pre_val_ids)
    if guard_id >= 0:
        pro_used_vals.add(guard_id)
    used_values(pro_ops, pro_used_vals)
    for vid_, k_ in pro_argat.items():
        if vid_ in pro_used_vals:
            used_sc |= (1 << k_)
    for k_ in lmul_pos:
        used_sc |= (1 << k_)

    pro_grads = {}
    for pname, pg in progs.items():
        if pname.startswith("prologue_grad_"):
            j_ = int(pname[len("prologue_grad_"):])
            pro_grads[j_] = _extract_elem_dict(f"{name}_pg{j_}", keep, pg, fam)

    prologue = dict(val_prog=pro_val, val_ops=pro_ops, val_consts=pro_consts,
                    val_argat=pro_argat, guard_id=guard_id, lmul_pos=lmul_pos,
                    pre_val_ids=pre_val_ids,
                    grad_progs=pro_grads, grad_slots=grad_slots,
                    n_slots=max([n_pre] + [s + 1 for _, _, s in grad_slots]))
    return _extract_elem_dict(f"{name}_s{used_sc}", keep, progs["log_prob"], fam,
                              n_pre=n_pre, grad_slots=grad_slots,
                              prologue=prologue, bcast_mask=used_sc)


_SIMD_UNARY = frozenset((0, 8, 9, 10, 20, 21, 22, 23, 24, 28))
_SIMD_BINARY = frozenset((0, 1, 2, 3, 5, 6))
_SIMD_UNARY_PB = frozenset((0, 1, 2, 3, 8, 9, 10, 20, 21, 22, 23, 24, 26, 28))


def is_simd_loop(ops):
    """True when every op in a straight-line chunk is pure arithmetic (safe for
    STANLI_LANES without Clang -Wpass-failed=transform-warning)."""
    for op in ops:
        k, sub = op["kind"], op["sub"]
        if k in ("Const", "Extract", "TargetAdd", "Ternary", "Cmp", "Cast",
                 "Select", "AdjRead", "AdjZero"):
            continue
        if k == "Unary" and sub in _SIMD_UNARY:
            continue
        if k == "Binary" and sub in _SIMD_BINARY:
            continue
        if k == "AdjAccum":
            if sub in (0, 2, 7, 8, 11):
                continue
            if sub == 9 and (op["aux"] & 0xFFFF) in _SIMD_UNARY_PB:
                continue
            if sub == 10 and (op["aux"] & 0xFFFF) in _SIMD_BINARY:
                continue
        return False
    return True


def block_op(op, consts, preat=None):
    """Return (fn_name, in_ids) if a forward op dispatches to a block_* SIMD
    helper in stdlib_density.hpp, else None."""
    preat = preat or {}
    k, sub, ins = op["kind"], op["sub"], op["ins"]
    if k == "Unary" and ins[0] not in consts and ins[0] not in preat:
        if sub == TABLE and (op.get("opc") or _OPCODE_NAMES.get(op["aux"])) == "OP_LGAMMA":
            return ("block_lgamma", (ins[0],))
        fn = _ir_ops.resolve_block_cpp_fn(
            "Unary", sub, op["aux"], op["flags"], check_may_throw_for_log1p=False)
        if fn is not None:
            return (fn, (ins[0],))
    if (k == "Binary" and ins[0] not in consts and ins[1] not in consts
            and ins[0] not in preat and ins[1] not in preat):
        fn = _ir_ops.resolve_block_cpp_fn(
            "Binary", sub, op["aux"], op["flags"], check_may_throw_for_log1p=False)
        if fn is not None:
            return (fn, (ins[0], ins[1]))
    return None


class BlockCode:
    """Lane-indexed names of values inside v<id>_block."""

    def __init__(self, pool, consts, argat, bools, fwd_defs, need_buf, track=None, preat=None):
        self.pool, self.consts, self.argat = pool, consts, argat
        self.preat = preat or {}
        self.bools, self.fwd_defs, self.need_buf = bools, fwd_defs, need_buf
        self.track = track

    def __call__(self, i):
        if i in self.consts:
            return lit(self.pool[self.consts[i]])
        if i in self.preat:
            return f"pre[{self.preat[i]}]"
        if i in self.argat:
            return f"xb[{self.argat[i]}][i]"
        if self.track is not None and i in self.fwd_defs:
            self.track.add(i)
            return f"v{i}[i]"
        if i in self.need_buf:
            return f"v{i}[i]"
        return f"v{i}"


def emit_bwd_ops(el, V, prog):
    """Emit straight-line pullback statements using value lookup V."""
    decl, grad, reads = set(), [], {}

    preat = el.get("preat") or {}
    def cell(i):
        if i in preat:
            return f"apre[{preat[i]}]"
        if i in el["argat"]:
            return f"g[{el['argat'][i]}]"
        decl.add(i)
        return f"a{i}"

    T = lambda i: cell(reads[i]) if i in reads else V(i)
    for op in el["bwd"]:
        k, ins, sub = op["kind"], op["ins"], op["sub"]
        if k == "AdjRead":
            reads[op["outs"][0]] = ins[0]
            continue
        if k == "AdjZero" and op.get("law", 0) == 4:  # kAdjZeroPrefix
            continue
        if k == "Const":
            continue
        line = value_op(op, T)
        if line is not None:
            grad.append(line)
            continue
        if k == "If":
            # A @vjp function's pullback, as control flow of values.
            emit_block([op], T, prog, el, "", grad, select=False)
            continue
        if k == "CallKernel" and sub == 2:    # KernelCall::Backward
            a_, b_, da, db, y_, dy = ins
            if op["opc"] == "OP_LBETA":
                grad.append(
                    f"if ({cell(dy)} != 0.0) {{ "
                    f"const double d_ab_{dy} = stdlib_digamma({V(a_)} + {V(b_)}); "
                    f"{cell(da)} += {cell(dy)} * (stdlib_digamma({V(a_)}) - d_ab_{dy}); "
                    f"{cell(db)} += {cell(dy)} * (stdlib_digamma({V(b_)}) - d_ab_{dy}); }}")
                continue
            if op["opc"] == "OP_LCHOOSE":
                grad.append(
                    f"if ({cell(dy)} != 0.0) {{ "
                    f"const double d_ab_{dy} = stdlib_digamma({V(a_)} - {V(b_)} + 1.0); "
                    f"{cell(da)} += {cell(dy)} * (stdlib_digamma({V(a_)} + 1.0) - d_ab_{dy}); "
                    f"{cell(db)} += {cell(dy)} * (d_ab_{dy} - stdlib_digamma({V(b_)} + 1.0)); }}")
                continue
            if op["opc"] == "OP_LOG_MODIFIED_BESSEL_1":
                if V(a_) != "0x0.0p+0":
                    die(f"{el['name']}: OP_LOG_MODIFIED_BESSEL_1 pullback only supports order 0")
                grad.append(
                    f"if ({cell(dy)} != 0.0) {{ "
                    f"{cell(db)} += {cell(dy)} * stanli::log_bessel_i0_deriv({V(b_)}); }}")
                continue
            die(f"{el['name']}: unsupported pullback CallKernel {op['opc']}")
        if k != "AdjAccum":
            die(f"{el['name']}: unsupported pullback op {k}")
        if sub == 0:                          # Whole (dst, delta)
            dst, delta = ins
            grad.append(f"{cell(dst)} += {T(delta)};")
        elif sub == 7:                        # Lp: the seed
            grad.append(f"{cell(ins[0])} += 1.0;")
        elif sub == 8:                        # SelectRoute (dst, c, seed)
            dst, c, seed = ins
            cmp_op = "!=" if op["aux"] != 0 else "=="
            grad.append(f"{cell(dst)} += ({V(c)} {cmp_op} 0.0) ? {T(seed)} : 0.0;")
        elif sub == 2:                        # Index into the parameters
            r_ = reads.get(ins[1])
            if r_ not in el["argat"] and r_ not in preat:
                k_ = int(prog["pool"][el["consts"][ins[2]]])
                n_args = el.get("n_args")
                if n_args is not None and k_ >= n_args:
                    grad.append(f"apre[{k_ - n_args}] += {T(ins[1])};")
                else:
                    grad.append(f"g[{k_}] += {T(ins[1])};")
        elif sub == 9:                        # UnaryRule (dst, x, y, seed)
            dst, x, y, seed = ins
            if (op["aux"] & 0xFFFF) == TABLE:
                grad.append(f"ir::table_pullback_of<{opcode_name(op['aux'] >> 16)}>("
                            f"{V(x)}, {V(y)}, {T(seed)}, {cell(dst)});")
            elif (op["aux"] & 0xFFFF) in TABLE_ROWS:
                grad.append(f"ir::table_pullback_of<{TABLE_ROWS[op['aux'] & 0xFFFF]}>("
                            f"{V(x)}, {V(y)}, {T(seed)}, {cell(dst)});")
            else:
                grad.append(f"ir::unary_pullback_of<(ir::UnaryOp){op['aux'] & 0xFFFF}>("
                            f"{op['aux'] >> 16}u, {V(x)}, {V(y)}, {T(seed)}, {cell(dst)});")
        elif sub == 10:                       # BinaryRule (da, db, a, b, y, seed)
            da, db, a, b, y, seed = ins
            ca = cell(da) if (op["aux"] >> 16) & 1 else "sink"
            cb = cell(db) if (op["aux"] >> 17) & 1 else "sink"
            grad.append(f"ir::binary_pullback_of<(ir::BinaryOp){op['aux'] & 0xFFFF}>("
                        f"{op['law']}, {V(a)}, {V(b)}, {V(y)}, {T(seed)}, {ca}, {cb});")
        elif sub == 11:                       # TernaryRule, Fma
            da, db, dc, a, b, c, y, seed = ins
            aux = op["aux"]
            s = "-=" if aux & (1 << 19) else "+="
            t = T(seed)
            for bit, line in ((16, f"{cell(da)} {s} {t} * {V(b)};"),
                              (17, f"{cell(db)} {s} {t} * {V(a)};"),
                              (18, f"{cell(dc)} {'-=' if aux & (1 << 20) else '+='} {t};")):
                if (aux >> bit) & 1:
                    grad.append(line)
        else:
            die(f"{el['name']}: unsupported AdjAccum mode {sub}")
    for j_, arg_k, slot_ in el.get("grad_slots") or ():
        grad.append(f"g[{arg_k}] += apre[{j_}] * pre[{slot_}];")
    return decl, grad


def emit_prologue(fam, el, vid, L):
    """Dumb 1-to-1 C++17 emission of v<vid>_prologue<kGrad>(x, pre) from C++ IR."""
    pro = el["prologue"]
    pv = pro["val_prog"]
    V = Code(pv["pool"], pro["val_consts"], pro["val_argat"], pro["val_ops"])
    L.append("  template <bool kGrad>")
    L.append(f"  static bool v{vid}_prologue(const double* x, double* pre) {{")
    L.append("    (void)x;")
    for k_ in pro.get("lmul_pos", ()):
        L.append(f"    if (!(x[{k_}] > 0.0)) return false;")
    guard_emitted = False
    for op in pro["val_ops"]:
        k, ins = op["kind"], op["ins"]
        if k == "Const" or (k == "Extract" and ins[0] == 0):
            continue
        line = value_op(op, V)
        if line is None:
            die(f"{el['name']}: unsupported prologue op {k}")
        L.append("    " + line)
        if pro["guard_id"] >= 0 and not guard_emitted and pro["guard_id"] in op["outs"]:
            L.append(f"    if (!({V(pro['guard_id'])} != 0.0)) return false;")
            guard_emitted = True
    if pro["guard_id"] >= 0 and not guard_emitted:
        L.append(f"    if (!({V(pro['guard_id'])} != 0.0)) return false;")
    for j, pid in enumerate(pro["pre_val_ids"]):
        L.append(f"    pre[{j}] = {V(pid)};")
    fin_checks = " || ".join(f"!std::isfinite(pre[{j}])" for j in range(len(pro["pre_val_ids"])))
    L.append(f"    if ({fin_checks}) return false;")
    if pro["grad_slots"]:
        L.append("    if constexpr (kGrad) {")
        by_j = {}
        for j_, arg_k, slot_ in pro["grad_slots"]:
            by_j.setdefault(j_, []).append((arg_k, slot_))
        for j_, pairs in sorted(by_j.items()):
            pg = pro["grad_progs"][j_]
            pg["n_args"] = len(fam["args"])
            Vg = Code(pg["prog"]["pool"], pg["consts"], pg["argat"], pg["fwd"] + pg["bwd"])
            L.append("      {")
            for op in pg["fwd"]:
                k, ins = op["kind"], op["ins"]
                if k == "Const" or (k == "Extract" and ins[0] in (0, 1)) or k == "TargetAdd":
                    continue
                line = value_op(op, Vg)
                if line is None:
                    die(f"{el['name']}: unsupported prologue_grad op {k}")
                L.append("        " + line)
            decl, grad = emit_bwd_ops(pg, Vg, pg["prog"])
            L.append("        double g[kArgs] = {};")
            if any("sink" in g_ for g_ in grad):
                L.append("        double sink = 0.0;")
            for i in sorted(decl):
                L.append(f"        double a{i} = 0.0;")
            L += ["        " + g_ for g_ in grad]
            for arg_k, slot_ in pairs:
                L.append(f"        pre[{slot_}] = g[{arg_k}];")
                L.append(f"        if (!std::isfinite(pre[{slot_}])) return false;")
            L.append("      }")
        L.append("    }")
    L.append("    return true;")
    L.append("  }")


def emit_variant(fam, el, vid, L):
    """Dumb 1-to-1 C++17 emission of one lowered element (value + pullback)
    and its block loop (dispatching transcendental forward ops to block_*)."""
    el["n_args"] = len(fam["args"])
    preat = el.get("preat") or {}
    n_pre = el.get("n_pre", 0)
    prog = el["prog"]
    V = Code(prog["pool"], el["consts"], el["argat"], el["fwd"] + el["bwd"], preat=preat)
    body, fwd_ops, res_id = [], [], None
    for op in el["fwd"]:
        k, ins = op["kind"], op["ins"]
        if k == "Const" or (k == "Extract" and ins[0] in (0, 1)):
            continue
        if k == "TargetAdd":
            res_id = ins[0]
            continue
        if k == "If":
            # A @vjp function's value, as control flow of values.
            emit_block([op], V, prog, el, "", body, select=False)
            fwd_ops.append(op)
            continue
        line = value_op(op, V)
        if line is None:
            die(f"{el['name']}: unsupported forward op {k}")
        body.append(line)
        fwd_ops.append(op)
    result = V(res_id)
    decl, grad = emit_bwd_ops(el, V, prog)
    fn = f"v{vid}"
    L.append("  template <bool kGrad>")
    L.append(f"  [[gnu::always_inline]] static inline double {fn}(const double* x, const double* pre,")
    L.append("                                                 double* g, unsigned act) {")
    L.append("    (void)pre;")
    L.append("    (void)act;")
    L += ["    " + b for b in body]
    L.append("    if constexpr (kGrad) {")
    if n_pre > 0 and any("apre[" in g_ for g_ in grad):
        L.append(f"      double apre[{n_pre}] = {{}};")
    if any("sink" in g_ for g_ in grad):
        L.append("      double sink = 0.0;")
    for i in sorted(decl):
        L.append(f"      double a{i} = 0.0;")
    L += ["      " + g_ for g_ in grad]
    L.append("    } else {")
    L.append("      (void)g;")
    L.append("    }")
    L.append(f"    return {result};")
    L.append("  }")
    L.append("  template <bool kGrad>")
    L.append(f"  static void {fn}_block(const double* const* xb, const double* pre,")
    L.append("                         double* __restrict lpb, double (*__restrict gb)[kB],")
    L.append("                         unsigned act, int nb) {")
    L.append("    (void)pre;")
    L.append("    (void)gb;")
    L.append("    (void)act;")
    stages, def_stage, need_buf = [], {}, set()
    fwd_defs = {op["outs"][0] for op in fwd_ops if op["outs"]}
    for op in fwd_ops:
        bop = block_op(op, el["consts"], preat)
        if bop is not None:
            bfn, bins = bop
            out_id = op["outs"][0]
            si = len(stages)
            stages.append(("block", bfn, bins, out_id))
            def_stage[out_id] = si
            need_buf.add(out_id)
            for x in bins:
                if x in fwd_defs:
                    need_buf.add(x)
        else:
            if not stages or stages[-1][0] != "loop":
                stages.append(("loop", []))
            si = len(stages) - 1
            stages[-1][1].append(op)
            if op["outs"]:
                def_stage[op["outs"][0]] = si
            for x in op["ins"]:
                if x in def_stage and def_stage[x] != si:
                    need_buf.add(x)
    # Control flow runs one lane at a time, through the element.
    has_block = any(st[0] == "block" for st in stages) and \
        not any(op["regions"] for op in fwd_ops + el["bwd"])
    if not has_block:
        if is_simd_loop(fwd_ops) and is_simd_loop(el["bwd"]):
            L.append("    STANLI_LANES")
        L.append("    for (int i = 0; i < nb; ++i) {")
        L.append("      double x[kArgs];")
        L.append("      for (int k = 0; k < kArgs; ++k) x[k] = xb[k][i];")
        L.append("      double g[kArgs] = {};")
        L.append(f"      lpb[i] = {fn}<kGrad>(x, pre, g, act);")
        L.append("      if constexpr (kGrad) {")
        L.append(f"        for (int k = {fam['n_int']}; k < kArgs; ++k) gb[k][i] = g[k];")
        L.append("      }")
        L.append("    }")
        L.append("  }")
        return
    if stages[-1][0] == "loop" and res_id in def_stage and def_stage[res_id] != len(stages) - 1:
        need_buf.add(res_id)
    Vb_bwd = BlockCode(prog["pool"], el["consts"], el["argat"], V.bools,
                       fwd_defs, need_buf, track=need_buf, preat=preat)
    bwd_decl, bwd_grad = emit_bwd_ops(el, Vb_bwd, prog)
    Vb = BlockCode(prog["pool"], el["consts"], el["argat"], V.bools, fwd_defs, need_buf, preat=preat)
    for i in sorted(need_buf):
        L.append(f"    alignas(64) double v{i}[kB];")
    for si, st in enumerate(stages):
        if st[0] == "block":
            _, bfn, bins, out_id = st
            ptrs = ", ".join(
                f"xb[{el['argat'][x]}]" if x in el["argat"] else f"v{x}"
                for x in bins)
            L.append(f"    {bfn}({ptrs}, v{out_id}, nb);")
        else:
            if is_simd_loop(st[1]):
                L.append("    STANLI_LANES")
            L.append("    for (int i = 0; i < nb; ++i) {")
            for op in st[1]:
                o = op["outs"][0]
                line = value_op(op, Vb)
                if o in need_buf:
                    prefix = f"const double v{o} = "
                    line = f"v{o}[i] = " + line[len(prefix):]
                L.append("      " + line)
            if si == len(stages) - 1:
                L.append(f"      lpb[i] = {Vb(res_id)};")
            L.append("    }")
    if stages[-1][0] != "loop":
        L.append("    STANLI_LANES")
        L.append("    for (int i = 0; i < nb; ++i) {")
        L.append(f"      lpb[i] = {Vb(res_id)};")
        L.append("    }")
    L.append("    if constexpr (kGrad) {")
    if is_simd_loop(el["bwd"]):
        L.append("      STANLI_LANES")
    L.append("      for (int i = 0; i < nb; ++i) {")
    L.append("        double g[kArgs] = {};")
    if n_pre > 0 and any("apre[" in g_ for g_ in bwd_grad):
        L.append(f"        double apre[{n_pre}] = {{}};")
    if any("sink" in g_ for g_ in bwd_grad):
        L.append("        double sink = 0.0;")
    for i in sorted(bwd_decl):
        L.append(f"        double a{i} = 0.0;")
    L += ["        " + g_ for g_ in bwd_grad]
    L.append(f"        for (int k = {fam['n_int']}; k < kArgs; ++k) gb[k][i] = g[k];")
    L.append("      }")
    L.append("    }")
    L.append("  }")


def emit_family(fam, env, lowered_out=None, sup_out=None):
    args, K = fam["args"], len(fam["args"])
    n_int = fam["n_int"]
    name = fam["name"]
    L = [f"// Generated by tools/stdlib_emit/gen_stdlib.py from "
         f"runtime/stdlib/scalar/{name}.stanfunctions.",
         "// Do not edit; edit the .stanfunctions file and run the tool.",
         f"struct {name}_family {{",
         f"  static constexpr const char* kName = \"{name}\";",
         f"  static constexpr int kArgs = {K};"]
    if n_int > 0:
        L.append(f"  static constexpr int kIntArgs = {n_int};")
    if fam["no_propto"]:
        L.append("  static constexpr bool kNoPropto = true;")
        if fam["multiplicative"]:
            L.append("  static constexpr bool kMultiplicative = true;")
    L.append("  // Where Stan Math runs the checks relative to its two returns of 0,")
    L.append("  // and the arguments of the return for a propto call with none")
    L.append("  // autodiff.")
    L.append(f"  static constexpr StdlibDensity::Order kChecksOrder = "
             f"StdlibDensity::Order::{fam['order']};")
    L.append(f"  static constexpr unsigned kProptoArgs = {hex(fam['propto'])}u;")
    # A term is the statements of one include_summand set (a gate): masks
    # are the arguments that they read, gate_args those that the set names.
    masks = fam["masks"]
    L.append(f"  static constexpr int kTerms = {len(masks)};")
    L.append("  // The arguments that each term's include_summand names.")
    L.append(f"  static constexpr unsigned kTermArgs[{len(masks)}] = {{"
             + ", ".join(hex(m) for m in fam["gate_args"]) + "};")
    nc = len(fam["checks"])
    L.append(f"  static constexpr int kChecks = {nc};")
    L.append("  // The arguments that each check reads, and the one it names.")
    cm = [m for m, _ in fam["checks"]]
    L.append(f"  static constexpr unsigned kCheckArgs[{max(nc, 1)}] = {{"
             + ", ".join(hex(m) for m in cm or [0]) + "};")
    L.append(f"  static constexpr int kCheckNames[{max(nc, 1)}] = {{"
             + ", ".join(str(n) for _, n in fam["checks"] or [(0, 0)])
             + "};")
    L.append(f"  static constexpr bool kSupport = {'true' if fam['support'] is not None else 'false'};")
    for c in range(nc):
        emit_check(fam, c, env, L)
    L.append("  template <int c>")
    L.append("  [[gnu::always_inline]] static bool fails(const double* x) {")
    for c in range(nc):
        L.append(f"    {'if' if c == 0 else 'else if'} constexpr (c == {c}) return check{c + 1}_fails(x);")
    L.append("    (void)x;")
    L.append("    return false;")
    L.append("  }")
    L.append("  template <int c>")
    L.append("  static bool fails_block(const double* const* xb, int nb) {")
    for c in range(nc):
        L.append(f"    {'if' if c == 0 else 'else if'} constexpr (c == {c}) return check{c + 1}_fails_block(xb, nb);")
    L.append("    (void)xb;")
    L.append("    (void)nb;")
    L.append("    return false;")
    L.append("  }")
    L.append("  template <int c>")
    L.append("  [[gnu::always_inline]] static void check(const double* x, double idx) {")
    for c in range(nc):
        L.append(f"    {'if' if c == 0 else 'else if'} constexpr (c == {c}) check{c + 1}(x, idx);")
    L.append("    (void)x;")
    L.append("    (void)idx;")
    L.append("  }")
    L.append("  static void check(int c, const double* x, double idx) {")
    L.append("    switch (c) {")
    for c in range(nc):
        L.append(f"      case {c}:")
        L.append(f"        return check{c + 1}(x, idx);")
    L.append("    }")
    L.append("    (void)x;")
    L.append("    (void)idx;")
    L.append("  }")
    sup = None
    if fam["support"] is not None:
        sup = lower_support(fam, env)
        emit_support(fam, env, L, sup)
    else:
        L.append("  static double support(const double*) { return 0.0; }")
        L.append("  static bool outside_support_block(const double* const*, int) { return false; }")
    if sup_out is not None:
        sup_out.append(sup)
    # The sets of terms that a call keeps: all of them, or with propto the
    # terms whose include_summand names an autodiff argument, for every
    # activity mask.
    all_terms = (1 << len(masks)) - 1
    if fam["no_propto"]:
        keeps = [all_terms]
    else:
        keeps = {all_terms}
        for real_act in range(1 << (K - n_int)):
            active = real_act << n_int
            keeps.add(sum(1 << t for t, m in enumerate(fam["gate_args"])
                          if m & active))
        keeps = sorted(k for k in keeps if k)
    # Restrict scalar-broadcast hoisting (once_keeps + C++ LICM/div-hoist
    # variants) to the 18 high-ROI Stan LPDF/LPMF families: trims libstanli.a
    # growth from +1.68 MB (all 36 families) to +467 KB while retaining 3.4x-8.5x
    # broadcast speedups on normal/student_t/exponential/gamma/poisson.
    BCAST_FAMILIES = frozenset({
        "normal", "std_normal", "student_t", "exponential", "gamma", "beta",
        "lognormal", "cauchy", "poisson", "poisson_log", "bernoulli",
        "bernoulli_logit", "binomial", "binomial_logit", "weibull",
        "double_exponential", "logistic", "inv_gamma",
    })
    enable_bcast = (not fam["no_propto"]) and K > 1 and (fam["base"] in BCAST_FAMILIES)
    is_mult = fam["multiplicative"]
    all_scalar = (1 << K) - 1
    combined_masks = fam["combined"]
    # Collect reachable once_keeps and loop_keeps when scalar-only parameter
    # terms hoist out of the block loop via call_variant (y=arg 0 is vector,
    # i.e. (sc & 1) == 0). Never split a cancellation-sensitive combined term.
    once_keeps, loop_keeps = set(), set()
    if enable_bcast and not is_mult:
        for keep in keeps:
            for sc in range(0, all_scalar, 2):  # (sc & 1) == 0: y is vector
                ko = sum(1 << t for t, m in enumerate(masks)
                         if ((keep >> t) & 1) and (m & ~sc) == 0)
                for cm in combined_masks:
                    if (keep & cm) == cm and (ko & cm) != cm:
                        ko &= ~cm
                kl = keep & ~ko
                if ko:
                    once_keeps.add(ko)
                if kl:
                    loop_keeps.add(kl)
    all_keeps = sorted(set(keeps) | once_keeps | loop_keeps)

    NONE = 0xFFFF
    lowered, variants = {}, {}
    next_vid = 0
    for keep in all_keeps:
        el = lower_element(fam, keep, env)
        lowered[keep] = el
        vid = next_vid
        next_vid += 1
        variants[keep] = vid
        L.append(f"  // {el['name']}")
        emit_variant(fam, el, vid, L)

    # C++-pass-driven broadcast-hoisted variants for loop_keeps (high-ROI LPDF/LPMF).
    bcast_variants = {}  # keep -> list of (used_sc, vid)
    fallbacks = {}       # vid -> base_vid
    prologues = []       # list of vid with prologue_fn
    max_pre = 1
    if enable_bcast:
        cand_keeps = sorted(loop_keeps) if loop_keeps else list(keeps)
        for keep in cand_keeps:
            keep_args = 0
            for t, m in enumerate(masks):
                if (keep >> t) & 1:
                    keep_args |= m
            param_bits = keep_args & ~1  # parameters 1..K-1 (y=arg 0 is vector)
            if not param_bits:
                continue
            # Probe the full parameter-broadcast mask; C++ DCE shrinks
            # bel["bcast_mask"] to the exact subset of scalar params actually
            # hoisted (e.g. sigma alone for normal/cauchy/logistic, nu+sigma
            # for student_t), covering both all-scalar and regression patterns
            # without emitting redundant partial-subset variants.
            seen_sc = set()
            for smask in (param_bits,):
                if any(((keep >> t) & 1) and (m & ~smask) == 0
                       for t, m in enumerate(masks)):
                    continue
                bel = lower_element_bcast(fam, keep, smask, env)
                if bel is None:
                    continue
                usc = bel["bcast_mask"]
                if usc == 0 or usc in seen_sc:
                    continue
                seen_sc.add(usc)
                vid = next_vid
                next_vid += 1
                max_pre = max(max_pre, bel["prologue"]["n_slots"])
                L.append(f"  // {bel['name']} (broadcast-hoisted via C++ StanLIR)")
                emit_prologue(fam, bel, vid, L)
                emit_variant(fam, bel, vid, L)
                bcast_variants.setdefault(keep, []).append((usc, vid))
                fallbacks[vid] = variants[keep]
                prologues.append(vid)

    L.append(f"  static constexpr int kPre = {max_pre};")
    L.append(f"  static constexpr unsigned kNone = {NONE};")
    L.append("  static unsigned base_variant(unsigned keep) {")
    L.append("    switch (keep) {")
    for keep, vid in variants.items():
        L.append(f"      case {keep}u:")
        L.append(f"        return {vid}u;")
    L.append("    }")
    L.append("    return kNone;")
    L.append("  }")
    L.append("  static unsigned variant(unsigned keep, unsigned scalars) {")
    if not is_mult and once_keeps:
        L.append(f"    if ((scalars & 1u) == 0u && scalars != 0u && scalars != {all_scalar}u) {{")
        L.append("      unsigned ko = 0u;")
        for t, m in enumerate(masks):
            L.append(f"      if (((keep >> {t}) & 1u) && ({hex(m)}u & ~scalars) == 0u) ko |= {1 << t}u;")
        for cm in combined_masks:
            L.append(f"      if ((keep & {hex(cm)}u) == {hex(cm)}u && (ko & {hex(cm)}u) != {hex(cm)}u) ko &= ~{hex(cm)}u;")
        L.append("      keep &= ~ko;")
        L.append("      if (keep == 0u) return kNone;")
        L.append("    }")
    else:
        L.append("    (void)scalars;")
    if bcast_variants:
        L.append(f"    if ((scalars & 1u) == 0u && scalars != 0u && scalars != {all_scalar}u) {{")
        L.append("      switch (keep) {")
        for keep, items in sorted(bcast_variants.items()):
            L.append(f"        case {keep}u:")
            # Match highest-popcount used_sc subset of scalars first.
            for usc, vid in sorted(items, key=lambda kv: (-bin(kv[0]).count("1"), kv[0])):
                L.append(f"          if ((scalars & {hex(usc)}u) == {hex(usc)}u) return {vid}u;")
            L.append("          break;")
        L.append("      }")
        L.append("    }")
    L.append("    return base_variant(keep);")
    L.append("  }")
    if not is_mult and once_keeps:
        L.append("  static unsigned call_variant(unsigned keep, unsigned scalars) {")
        L.append(f"    if ((scalars & 1u) != 0u || scalars == 0u || scalars == {all_scalar}u) return kNone;")
        L.append("    unsigned ko = 0u;")
        for t, m in enumerate(masks):
            L.append(f"    if (((keep >> {t}) & 1u) && ({hex(m)}u & ~scalars) == 0u) ko |= {1 << t}u;")
        for cm in combined_masks:
            L.append(f"    if ((keep & {hex(cm)}u) == {hex(cm)}u && (ko & {hex(cm)}u) != {hex(cm)}u) ko &= ~{hex(cm)}u;")
        L.append("    return ko ? base_variant(ko) : kNone;")
        L.append("  }")
    else:
        L.append("  static unsigned call_variant(unsigned, unsigned) { return kNone; }")
    L.append("  template <bool kGrad>")
    L.append("  static bool prologue(unsigned, const double*, double*) { return true; }")
    if fallbacks:
        L.append("  static unsigned fallback(unsigned v) {")
        L.append("    switch (v) {")
        for vid, bvid in sorted(fallbacks.items()):
            L.append(f"      case {vid}u:")
            L.append(f"        return {bvid}u;")
        L.append("    }")
        L.append("    return v;")
        L.append("  }")
    else:
        L.append("  static unsigned fallback(unsigned v) { return v; }")
    L.append("  template <bool kGrad>")
    L.append("  static double element(unsigned v, const double* x, const double* pre,")
    L.append("                        double* g, unsigned act) {")
    L.append("    switch (v) {")
    for vid in range(next_vid):
        L.append(f"      case {vid}u:")
        L.append(f"        return v{vid}<kGrad>(x, pre, g, act);")
    L.append("    }")
    L.append("    return 0.0;")
    L.append("  }")
    L.append("  template <bool kGrad>")
    L.append("  static BlockFn block_fn(unsigned v) {")
    L.append("    switch (v) {")
    for vid in range(next_vid):
        L.append(f"      case {vid}u:")
        L.append(f"        return &v{vid}_block<kGrad>;")
    L.append("    }")
    L.append("    return nullptr;")
    L.append("  }")
    L.append("  template <bool kGrad>")
    if prologues:
        L.append("  static PrologueFn prologue_fn(unsigned v) {")
        L.append("    switch (v) {")
        for vid in prologues:
            L.append(f"      case {vid}u:")
            L.append(f"        return &v{vid}_prologue<kGrad>;")
        L.append("    }")
        L.append("    return nullptr;")
        L.append("  }")
    else:
        L.append("  static PrologueFn prologue_fn(unsigned) { return nullptr; }")
    L.append("};")
    if lowered_out is not None:
        lowered_out.update(lowered)
    return "\n".join(L) + "\n"


def emit_family_core(fam, env, n_elems=128, int_data=None, fn_name=None):
    """A loop of scalar calls of the density, lowered through StanLIR-Core
    and printed 1-to-1 as C++17 by core_cpp_printer.py."""
    import core_cpp_printer
    tool, manifest, work = env
    args, n_int = fam["args"], fam["n_int"]
    decls_d = ["  int<lower=1> stanli_N;"] + [
        f"  array[stanli_N] int {a};" for a in args[:n_int]]
    decls_p = [f"  vector[stanli_N] {a};" for a in args[n_int:]]
    elems = [f"{a}[stanli_i]" for a in args]
    call = elems[0] + (" | " + ", ".join(elems[1:]) if len(elems) > 1 else "")
    stan = work / f"core_{fam['base']}.stan"
    stan.write_text(
        "data {\n" + "\n".join(decls_d) + "\n}\nparameters {\n" +
        "\n".join(decls_p) + "\n}\nmodel {\n" +
        f"  for (stanli_i in 1:stanli_N) target += {fam['name']}({call});\n}}\n")
    sexp = work / f"core_{fam['base']}.sexp"
    subprocess.run([str(tool), "--vectorize-loops", "off", "--output",
                    str(sexp), str(stan)], check=True)
    dj = work / f"core_{fam['base']}.json"
    d = {"stanli_N": n_elems}
    for a in args[:n_int]:
        d[a] = (list(int_data[a]) if (int_data and a in int_data)
                else [i % 2 for i in range(n_elems)])
    dj.write_text(json.dumps(d))
    text = subprocess.run([str(manifest), str(sexp), str(dj), "--program",
                           "--messages", "--cse-regroup", "--adj-cells"],
                          check=True, capture_output=True, text=True).stdout
    return core_cpp_printer.print_core_cpp(
        text, fn_name=fn_name or f"core_{fam['name']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build", type=pathlib.Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--core-printer", action="store_true",
                    help="Emit 1-to-1 StanLIR-Core C++ via core_cpp_printer.py")
    ap.add_argument("names", nargs="*",
                    help="densities to emit (default: all)")
    a = ap.parse_intermixed_args()
    manifest = a.build.resolve() / "execution_manifest"
    table = read_table(manifest)
    gen = REPO / "runtime" / "stdlib" / "gen"
    for n in a.names:
        if n not in table:
            die(f"{n} is not a density of runtime/stdlib/scalar")
    fams = [table[n] for n in (a.names or sorted(table))]
    if not a.names:
        # Every kernel that the build includes has a density, and back.
        made = {f["base"] for f in fams}
        stale = sorted(p.stem for p in gen.glob("*.inc")
                       if p.stem not in made and
                       p.name not in ("stdlib_mir.inc", "stdlib_names.inc"))
        if stale:
            die("runtime/stdlib/gen has kernels of no density: "
                + ", ".join(stale))
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        env = (probe_tool(), manifest, pathlib.Path(tmp))
        if a.core_printer:
            for fam in fams:
                print(emit_family_core(fam, env))
            return 0
        for fam in fams:
            out = gen / (fam["base"] + ".inc")
            text = emit_family(fam, env)
            if a.check:
                if not out.is_file() or out.read_text() != text:
                    print(f"gen_stdlib: {out.relative_to(REPO)} is out of date; "
                          "run tools/stdlib_emit/gen_stdlib.py BUILD_DIR",
                          file=sys.stderr)
                    bad += 1
            else:
                out.write_text(text)
                print(f"wrote {out.relative_to(REPO)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
