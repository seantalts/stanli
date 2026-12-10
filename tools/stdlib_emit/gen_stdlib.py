#!/usr/bin/env python3
"""Emit the C++ of the Stan standard-library densities (runtime/stdlib).

    tools/stdlib_emit/gen_stdlib.py BUILD_DIR [--check] [FAMILY.stan ...]

Each runtime/stdlib/<base>.stan is a density <base>_lpdf written as Stan
functions of one element, found by name:

  <base>_t<k>(args...)            term k; the density sums the terms over
                                  the elements
  <base>_check<k>(args..., int idx)
                                  Stan Math's k-th argument check, which
                                  rejects with its message; idx is the
                                  1-based index of an element of the first
                                  argument when that is a vector, else 0
  <base>_support(args...)         negative infinity where an element is
                                  outside the support (optional)

runtime/stdlib/pending/ holds the sources of families that are written but
not registered (their grid kernel is still the faster one); this tool does
not read it.

The family's arguments and the order of its checks against Stan Math's
early returns come from the table in optable.hpp, which this reads with
`execution_manifest --stdlib-table`; any mismatch between the table and the
functions is an error.

Each function is lowered by the build's own pipeline (the embedded stanc's
vectorize probe, then `execution_manifest --program`: StanLIR passes and
structural reverse AD) and printed as C++ that calls the interpreter's op
semantics (stanlir_semantics.hpp). The terms are emitted per set of kept
terms (propto) and per pattern of length-1 arguments: an op whose operands
are all known once per call (constants and length-1 arguments) runs in a
prologue once per call, the rest once per element, in the same order as
the lowered element. The output, runtime/stdlib/gen/<base>.inc, is
committed; --check fails if it differs from what this build would emit
(the test_stdlib_generated ctest).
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

def read_table(manifest):
    out = subprocess.run([str(manifest), "--stdlib-table"], check=True,
                         capture_output=True, text=True).stdout
    table, bounds = {}, []
    for line in out.splitlines():
        b = re.match(r'bound (\w+) check=(\d+) format=(\w+)$', line)
        if b:
            bounds.append((b.group(1), int(b.group(2)), b.group(3)))
            continue
        if line.startswith("unlisted "):
            die(f"{line.split()[1]} has an args row but is not in "
                "STANLI_STDLIB_DENSITY_LIST")
        m = re.match(r'family (\w+) opcode=\w+ arity=(\d+) '
                     r'(?:checks=(\w+) args=(.*)|no-args-row)$', line)
        if not m:
            die(f"unexpected table line: {line}")
        fn, arity = m.group(1), int(m.group(2))
        if not m.group(3):
            die(f"{fn} has no row in STANLI_STDLIB_DENSITY_ARGS")
        args = [a.strip() for a in m.group(4).split(",")]
        if len(args) != arity:
            die(f"{fn}: {len(args)} argument names for arity {arity}")
        table[fn] = dict(args=args, checks=m.group(3), bounds={})
    for fn, check, fmt in bounds:
        # A row for a family not registered (its source in runtime/stdlib/
        # pending) waits for it.
        if fn in table:
            table[fn]["bounds"][check] = fmt
    return table


def parse_source(path, table):
    base = path.stem
    name = base + "_lpdf"
    if name not in table:
        die(f"{path.name}: {name} is not in the table in optable.hpp")
    args = table[name]["args"]
    text = path.read_text()
    funcs = text[text.index("functions {"):]
    terms, checks, support = {}, {}, None
    for ret, fn, sig in re.findall(r'^\s*(real|void) (\w+)\(([^)]*)\)\s*\{',
                                   funcs, re.M):
        params = [p.split() for p in sig.split(",")] if sig.strip() else []
        pnames = [p[-1] for p in params]
        m = re.fullmatch(re.escape(base) + r'_(t|check)(\d+)', fn)
        if m and m.group(1) == "t" and ret == "real":
            terms[int(m.group(2))] = (fn, pnames)
            real = pnames
        elif m and m.group(1) == "check" and ret == "void":
            if params[-1] != ["int", "idx"]:
                die(f"{fn}: the last parameter must be `int idx`")
            checks[int(m.group(2))] = (fn, pnames[:-1])
            real = pnames[:-1]
            params = params[:-1]
        elif fn == base + "_support" and ret == "real":
            support = (fn, pnames)
            real = pnames
        else:
            die(f"{path.name}: {ret} {fn} is not a term, check or support "
                f"function of {name}")
        for p, pn in zip(params, real):
            if p[0] != "real":
                die(f"{fn}: parameter {pn} must be real")
            if pn not in args:
                die(f"{fn}: {pn} is not an argument of {name} "
                    f"({', '.join(args)})")
    for kind, d in (("term", terms), ("check", checks)):
        if sorted(d) != list(range(1, len(d) + 1)):
            die(f"{path.name}: {kind}s must be numbered 1..n, found "
                f"{sorted(d)}")
    if not terms:
        die(f"{path.name}: no terms")
    for k in table[name]["bounds"]:
        if k not in checks:
            die(f"{path.name}: the table formats the bound of check {k}, which "
                f"{base}_check{k} does not define")
    return dict(base=base, name=name, args=args, checks_order=table[name]["checks"],
                bounds=table[name]["bounds"],
                terms=[terms[k] for k in sorted(terms)],
                checks=[checks[k] for k in sorted(checks)],
                support=support, functions=funcs)


# ------------------------------------------------------- lowering a probe

def probe_tool():
    named = os.environ.get("STANLI_VECTORIZE_PROBE")
    if named:
        return pathlib.Path(named)
    out = subprocess.check_output(
        ["bash", "-c", "source tools/stanc_embed/provenance.sh && stanc_embed_dir"],
        cwd=REPO, text=True).strip()
    return pathlib.Path(out) / "stanli-vectorize-probe"


def lower(fam, extra, body, params, data, env):
    """The log density program of a probe model: the family's functions
    plus `extra`, real parameters `params`, `data`, and model `body`."""
    tool, manifest, work = env
    stan = work / "probe.stan"
    funcs = fam["functions"].rstrip()[:-1] + extra + "}\n"
    stan.write_text(funcs + ("data {\n  int N;\n}\n" if data else "") +
                    "parameters {\n" + "".join(f"  real {a};\n" for a in params) +
                    "}\nmodel {\n" + body + "}\n")
    sexp = work / "probe.sexp"
    subprocess.run([str(tool), "--vectorize-loops", "on", "--output", str(sexp),
                    str(stan)], check=True)
    dj = work / "probe.json"
    dj.write_text(json.dumps(data or {}))
    text = subprocess.run([str(manifest), str(sexp), str(dj), "--program",
                           "--messages"],
                          check=True, capture_output=True, text=True).stdout
    return parse_program(text[:text.find("program write_array")])


def parse_program(text):
    pool = [struct.unpack('>d', bytes.fromhex(h))[0]
            for h in re.search(r'^pool ?(.*)$', text, re.M).group(1).split()]
    messages = {}
    for m in re.finditer(r'^message (\d+) (.*)$', text, re.M):
        k, rest = int(m.group(1)), m.group(2)
        t = re.match(r'text=(".*")$', rest)
        if t:
            messages[k] = dict(error=0, integer=[], chunks=[json.loads(t.group(1))])
            continue
        t = re.match(r'error=(\d+) integer=([\d,]*) chunks=(\[.*\])$', rest)
        messages[k] = dict(error=int(t.group(1)),
                           integer=[int(i) for i in t.group(2).split(",") if i],
                           chunks=json.loads(t.group(3)))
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
        for v in VAL.finditer(o.group(2)):
            if v.group(5) or v.group(3) != "0":
                die(f"non-scalar value: {line.strip()}")
        op = dict(outs=[int(v.group(1)) for v in VAL.finditer(o.group(2))],
                  kind=o.group(3), sub=int(o.group(4)), law=int(o.group(5)),
                  aux=int(o.group(7)), opc=o.group(8),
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

    def __init__(self, pool, consts, argat, ops=()):
        self.pool, self.consts, self.argat = pool, consts, argat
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
        if i in self.argat:
            return f"x[{self.argat[i]}]"
        return f"v{i}"


def value_op(op, V):
    """The C++ of a pure op of values, or None."""
    k, ins, o = op["kind"], op["ins"], (op["outs"][0] if op["outs"] else None)
    if k == "Unary" and op["sub"] == TABLE:
        # A row of the scalar unary table, its opcode known here: inlined.
        return f"const double v{o} = ir::table_value_of<{op['aux']}u>({V(ins[0])});"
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
        if op["sub"] == 1 and ins[0] not in getattr(V, "bools", ()):
            # ToI32 rejects NaN and values out of int's range; only a cast
            # of a comparison, which is 0 or 1, is emitted.
            die(f"a cast to int of a value that is not a comparison")
        x = V(ins[0])
        return {0: f"const double v{o} = {x};",
                # A comparison is 0 or 1 already: the cast to int is it.
                1: f"const double v{o} = {x};",
                2: f"const double v{o} = ({x} != 0.0) ? 1.0 : 0.0;"}[op["sub"]]
    if k == "Select":
        c, a, b = (V(i) for i in ins)
        return f"const double v{o} = ({c} != 0.0) ? {a} : {b};"
    return None


def used_values(ops, acc):
    for op in ops:
        acc.update(op["ins"])
        for _, rops in op["regions"]:
            used_values(rops, acc)
    return acc


def emit_block(ops, V, prog, fam, ind, sink):
    """Control flow of a check or support function, as C++ lines into
    sink; returns the operands of its Yield or TargetAdd, if any."""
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
        elif k == "If" and op["outs"] and all(pure(r) for _, r in op["regions"]):
            # Both arms only compute values: both run, and a select picks,
            # so that a loop over elements has no branch.
            arms = [emit_block(r, V, prog, fam, ind, sink) for _, r in op["regions"]]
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
                ys = emit_block(rops, V, prog, fam, ind + "  ", sink)
                for o, y in zip(op["outs"], ys or []):
                    sink.append(f"{ind}  v{o} = {V(y)};")
            sink.append(f"{ind}}}")
        elif k == "For":
            # The probe's loop over idx: one trip of its body is one call.
            rargs, rops = op["regions"][0]
            V.names[rargs[0]] = "idx"
            emit_block(rops, V, prog, fam, ind, sink)
        elif k == "Reject":
            msg = prog["messages"][op["aux"]]
            if len(msg["chunks"]) != len(op["ins"]) + 1:
                die(f"{fam['name']}: reject message {op['aux']} has no template")
            sink.append(
                f"{ind}reject(MessageError::{MSG_ERROR[msg['error']]}, {{"
                + ", ".join(cstr(c) for c in msg["chunks"]) + "}, {"
                + ", ".join("true" if i else "false" for i in msg["integer"])
                + "}, {" + ", ".join(V(i) for i in op["ins"]) + "}"
                + (", true" if getattr(V, "bound_to_string", False) else "") + ");")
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


def emit_fails(ops, V, prog, fam, ind, sink):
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
            V.names[op["regions"][0][0][0]] = "0.0"
            c = emit_fails(op["regions"][0][1], V, prog, fam, ind, sink)
            if c is None:
                return None
            cond = c if cond is None else f"({cond}) | ({c})"
            continue
        if k == "If" and not op["outs"]:
            (_, then), (_, other) = op["regions"]
            if not rejects(then) or any(o["kind"] in ("Reject", "For", "If") for o in other):
                return None
            c = f"({V(op['ins'][0])} != 0.0)"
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


def emit_check(fam, c, env, L):
    fn, params = fam["checks"][c]
    prog = lower(fam, "", "  for (i in 1:N)\n    " + fn + "(" +
                 ", ".join(params + ["i"]) + ");\n", params, {"N": 1000}, env)
    ops = prog["fns"][4]
    consts, argat = param_map(ops, params, fam["args"])
    for op in ops:
        if op["kind"] == "Extract" and op["ins"][0] == 0:
            argat[op["outs"][0]] = fam["args"].index(params[int(prog["pool"][consts[op["ins"][1]]])])
    V = Code(prog["pool"], consts, argat, ops)
    # The table's typed format of this check's bound (Stan Math's message).
    V.bound_to_string = fam["bounds"].get(c + 1) == "ToString"
    pv = Code(prog["pool"], consts, argat, ops)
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


def emit_support(fam, env, L):
    fn, params = fam["support"]
    prog = lower(fam, "", f"  target += {fn}({', '.join(params)});\n", params,
                 None, env)
    ops = prog["fns"][4]
    consts, argat = param_map(ops, params, fam["args"])
    for op in ops:
        if op["kind"] == "Extract" and op["ins"][0] == 0:
            argat[op["outs"][0]] = fam["args"].index(params[int(prog["pool"][consts[op["ins"][1]]])])
    V = Code(prog["pool"], consts, argat, ops)
    L.append(f"  // {fn}({', '.join(params)})")
    L.append("  [[gnu::always_inline]] static double support(const double* x) {")
    body = []
    res = emit_block(ops, V, prog, fam, "    ", body)
    L += body
    L.append(f"    return {V(res[0])};")
    L.append("  }")
    emit_any_lane(L, "outside_support_block", body,
                  f"({V(res[0])} == -std::numeric_limits<double>::infinity())")


def emit_any_lane(L, name, body, cond):
    """Whether cond holds at any of a block's first nb lanes: the
    straight-line body as one loop over the lanes, an OR reduction."""
    if cond is None:
        L.append(f"  static bool {name}(const double* const*, int) {{ return true; }}")
        return
    if any(re.match(r'\s*(if|double v\d+;|\})', b) or "} else {" in b for b in body):
        # Not straight-line: the lanes one at a time.
        L.append(f"  static bool {name}(const double* const* xb, int nb) {{")
        L.append("    bool any = false;")
        L.append("    for (int i = 0; i < nb; ++i) {")
        L.append("      double x[kArgs] = {};")
        L.append("      for (int k = 0; k < kArgs; ++k) x[k] = xb[k] ? xb[k][i] : 0.0;")
        L += ["    " + b for b in body]
        L.append(f"      any |= {cond};")
        L.append("    }")
        L.append("    return any;")
        L.append("  }")
        return
    local = set(re.findall(r'const double (v\d+) = ', " ".join(body)))
    L.append(f"  static bool {name}(const double* const* xb, int nb) {{")
    L.append("    int any = 0;")
    L.append("    STANLI_LANES")
    L.append("    for (int i = 0; i < nb; ++i) {")
    for b in body:
        t = to_lanes(b.strip(), local)
        if re.match(r'v\d+ = ', t):
            t = "const double " + t
        L.append(f"      {t}")
    L.append(f"      any |= ({to_lanes(cond, local)}) ? 1 : 0;")
    L.append("    }")
    L.append("    return any != 0;")
    L.append("  }")


# ------------------------------------------------------------- the terms

ELEM = 1 << 30      # a value that changes per element whatever the pattern


def lower_element(fam, keep, env):
    name = f"{fam['base']}_element_{keep}"
    calls = [f"{t}({', '.join(ta)})" for k, (t, ta) in enumerate(fam["terms"])
             if (keep >> k) & 1]
    args = fam["args"]
    elem = (f"  real {name}({', '.join('real ' + a for a in args)}) {{\n"
            f"    return {' + '.join(calls)};\n  }}\n")
    prog = lower(fam, elem, f"  target += {name}({', '.join(args)});\n", args,
                 None, env)
    fwd, bwd = prog["fns"][4], prog["fns"][5]
    for op in fwd + bwd:
        if op["regions"]:
            die(f"{name}: a term has control flow ({op['kind']}); terms must "
                "be straight-line")
    consts, argat = param_map(fwd + bwd, args, args)
    for op in fwd:
        if op["kind"] == "Extract" and op["ins"][0] == 0:
            argat[op["outs"][0]] = int(prog["pool"][consts[op["ins"][1]]])
    return dict(name=name, keep=keep, prog=prog, fwd=fwd, bwd=bwd,
                consts=consts, argat=argat)


def deps(el):
    """Per value: the bits of the arguments that it reads, ELEM for an
    adjoint."""
    d = {i: 1 << k for i, k in el["argat"].items()}
    for op in el["fwd"] + el["bwd"]:
        if op["kind"] == "AdjRead":
            d[op["outs"][0]] = ELEM
            continue
        if any(o in el["argat"] for o in op["outs"]):
            continue
        m = 0
        for i in op["ins"]:
            m |= d.get(i, 0)
        for o in op["outs"]:
            d[o] = m
    return d


def hoisted(el, d, scalars):
    """The value ops of the element that run once per call when the
    arguments in `scalars` have length 1: those whose operands are."""
    h = []
    for op in el["fwd"] + el["bwd"]:
        if op["kind"] in ("Const", "Extract", "TargetAdd", "AdjRead",
                          "AdjAccum") or not op["outs"]:
            continue
        m = d[op["outs"][0]]
        if m and not (m & ELEM) and (m & ~scalars) == 0:
            h.append(op["outs"][0])
    return frozenset(h)


def emit_variant(fam, el, vid, hoist, L):
    """The prologue and the element of one (kept terms, hoisted ops)."""
    prog, args = el["prog"], fam["args"]
    V = Code(prog["pool"], el["consts"], el["argat"], el["fwd"] + el["bwd"])
    in_bwd = {o for op in el["bwd"] for o in op["outs"]}
    pre_slots = {}
    pro_fwd, pro_bwd = [], []
    for op in el["fwd"] + el["bwd"]:
        if op["outs"] and op["outs"][0] in hoist:
            line = value_op(op, V)
            if line is None:
                die(f"{el['name']}: cannot hoist {op['kind']}")
            j = pre_slots.setdefault(op["outs"][0], len(pre_slots))
            (pro_bwd if op["outs"][0] in in_bwd else pro_fwd).append(
                (line, f"pre[{j}] = v{op['outs'][0]};"))
    # In the element, a hoisted value is read from the prologue's slot.
    for i, j in pre_slots.items():
        V.names[i] = f"pre[{j}]"
    body, result = [], None
    for op in el["fwd"]:
        k, ins = op["kind"], op["ins"]
        if k == "Const" or (k == "Extract" and ins[0] == 0):
            continue
        if op["outs"] and op["outs"][0] in hoist:
            continue
        if k == "TargetAdd":
            result = V(ins[0])
            continue
        line = value_op(op, V)
        if line is None:
            die(f"{el['name']}: unsupported forward op {k}")
        body.append(line)
    decl, grad, reads = set(), [], {}

    def cell(i):
        if i in el["argat"]:
            return f"g[{el['argat'][i]}]"
        decl.add(i)
        return f"a{i}"
    T = lambda i: cell(reads[i]) if i in reads else V(i)
    # Per pullback line: the cells and values it writes and reads, to find
    # the arguments that it feeds (see `reach` below).
    meta = []
    vals = set()

    def note(op, writes_cells, writes_val=None):
        rc = {reads[i] for i in op["ins"] if i in reads}
        rv = {i for i in op["ins"] if i in vals}
        meta.append((set(writes_cells), writes_val, rc, rv))
    for op in el["bwd"]:
        k, ins, sub = op["kind"], op["ins"], op["sub"]
        if k == "AdjRead":
            reads[op["outs"][0]] = ins[0]
            continue
        if k == "Const" or (op["outs"] and op["outs"][0] in hoist):
            continue
        # Values that the pullback computes (seed times a primal, ...).
        line = value_op(op, T)
        if line is not None:
            grad.append(line)
            vals.add(op["outs"][0])
            note(op, (), op["outs"][0])
            continue
        if k != "AdjAccum":
            die(f"{el['name']}: unsupported pullback op {k}")
        if sub == 0:                          # Whole (dst, delta)
            dst, delta = ins
            grad.append(f"{cell(dst)} += {T(delta)};")
            note(op, [dst])
        elif sub == 7:                        # Lp: the seed
            grad.append(f"{cell(ins[0])} += 1.0;")
            note(op, [ins[0]])
        elif sub == 2:                        # Index into the parameters
            # The element's cell already is g[k]: the pullback added to it.
            if reads.get(ins[1]) not in el["argat"]:
                k_ = int(prog["pool"][el["consts"][ins[2]]])
                grad.append(f"g[{k_}] += {T(ins[1])};")
                note(op, [("arg", k_)])
        elif sub == 9:                        # UnaryRule (dst, x, y, seed)
            dst, x, y, seed = ins
            if (op["aux"] & 0xFFFF) == TABLE:
                grad.append(f"ir::table_pullback_of<{op['aux'] >> 16}u>("
                            f"{V(x)}, {V(y)}, {T(seed)}, {cell(dst)});")
            elif (op["aux"] & 0xFFFF) in TABLE_ROWS:
                # unary_pullback takes these from the table row of their
                # opcode, out of line; the row inlined is the same rule.
                grad.append(f"ir::table_pullback_of<{TABLE_ROWS[op['aux'] & 0xFFFF]}>("
                            f"{V(x)}, {V(y)}, {T(seed)}, {cell(dst)});")
            else:
                grad.append(f"ir::unary_pullback_of<(ir::UnaryOp){op['aux'] & 0xFFFF}>("
                            f"{op['aux'] >> 16}u, {V(x)}, {V(y)}, {T(seed)}, {cell(dst)});")
            note(op, [dst])
        elif sub == 10:                       # BinaryRule (da, db, a, b, y, seed)
            da, db, a, b, y, seed = ins
            ca = cell(da) if (op["aux"] >> 16) & 1 else "sink"
            cb = cell(db) if (op["aux"] >> 17) & 1 else "sink"
            grad.append(f"ir::binary_pullback_of<(ir::BinaryOp){op['aux'] & 0xFFFF}>("
                        f"{op['law']}, {V(a)}, {V(b)}, {V(y)}, {T(seed)}, {ca}, {cb});")
            note(op, [c for c, bit in ((da, 16), (db, 17)) if (op["aux"] >> bit) & 1])
        elif sub == 11:                       # TernaryRule, Fma
            da, db, dc, a, b, c, y, seed = ins
            aux = op["aux"]
            s = "-=" if aux & (1 << 19) else "+="
            t = T(seed)
            for d_, bit, line in ((da, 16, f"{cell(da)} {s} {t} * {V(b)};"),
                                  (db, 17, f"{cell(db)} {s} {t} * {V(a)};"),
                                  (dc, 18, f"{cell(dc)} {'-=' if aux & (1 << 20) else '+='} {t};")):
                if (aux >> bit) & 1:
                    grad.append(line)
                    note(op, [d_])
        else:
            die(f"{el['name']}: unsupported AdjAccum mode {sub}")
    # The arguments that each line's result flows to, from the last line
    # back. A line runs only when one of them is autodiff (`act`); the
    # partials of autodiff arguments are computed as before.
    full = (1 << len(args)) - 1
    reach_cell, reach_val, guarded = {}, {}, []
    for line, (wc, wv, rc, rv) in reversed(list(zip(grad, meta))):
        r = reach_val.get(wv, 0) if wv is not None else 0
        for c in wc:
            if isinstance(c, tuple):
                r |= 1 << c[1]
            elif c in el["argat"]:
                r |= 1 << el["argat"][c]
            else:
                r |= reach_cell.get(c, 0)
        for c in rc:
            reach_cell[c] = reach_cell.get(c, 0) | r
        for v in rv:
            reach_val[v] = reach_val.get(v, 0) | r
        if r == 0:
            continue
        if r != full:
            m = re.match(r'const double (v\d+) = (.*);$', line)
            line = (f"const double {m.group(1)} = (act & {hex(r)}u) ? ({m.group(2)}) : 0.0;"
                    if m else f"if (act & {hex(r)}u) {line}")
        guarded.append(line)
    grad = list(reversed(guarded))
    # The seed's cell, when the seed is all that is added into it, is 1.0:
    # its reads become the literal (x * 1.0 is x, so the bits stay).
    for i in sorted(decl):
        seeds = [g_ for g_ in grad if g_ == f"a{i} += 1.0;"]
        writes = [g_ for g_ in grad if re.search(rf'\ba{i}\b(?=\s*[-+]?=)|, a{i}\)', g_)]
        if len(seeds) == 1 and writes == seeds:
            grad = [g_ for g_ in grad if g_ != seeds[0]]
            grad = [re.sub(rf'\ba{i}\b', "1.0", g_) for g_ in grad]
    fn = f"v{vid}"
    if pre_slots:
        L.append("  template <bool kGrad>")
        L.append(f"  static void {fn}_prologue(const double* x, double* pre) {{")
        for line, store in pro_fwd:
            L += ["    " + line, "    " + store]
        if pro_bwd:
            L.append("    if constexpr (kGrad) {")
            for line, store in pro_bwd:
                L += ["      " + line, "      " + store]
            L.append("    }")
        L.append("  }")
    L.append("  template <bool kGrad>")
    L.append(f"  [[gnu::always_inline]] static inline double {fn}(const double* x, const double* pre,")
    L.append("                                                 double* g, unsigned act) {")
    L.append("    (void)pre;")
    L.append("    (void)act;")
    L += ["    " + b for b in body]
    L.append("    if constexpr (kGrad) {")
    if any("sink" in g_ for g_ in grad):
        L.append("      double sink = 0.0;")
    for i in sorted(decl):
        if any(re.search(rf'\ba{i}\b', g_) for g_ in grad):
            L.append(f"      double a{i} = 0.0;")
    L += ["      " + g_ for g_ in grad]
    L.append("    } else {")
    L.append("      (void)g;")
    L.append("    }")
    L.append(f"    return {result};")
    L.append("  }")
    emit_block_schedule(L, fn, body, grad, decl, result, len(args))
    return len(pre_slots)


HEX = re.compile(r'-?0x[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?p[+-]?\d+')
UNARY_PACKET = {1: "block_exp", 2: "block_log"}
# Packet forms whose op carries an aux: (UnaryOp, aux) -> function.
UNARY_PACKET_AUX = {(3, 1): "block_log1p"}   # Log1p, kLog1pChecked


def to_lanes(stmt, local=frozenset()):
    """A statement of one element as the statement of lane i of a block:
    values, adjoint cells, arguments and partials become lane arrays, except
    the values in `local`, which live in one loop iteration."""
    lits = []

    def keep(m):
        lits.append(m.group(0))
        return f"@{len(lits) - 1}@"
    t = HEX.sub(keep, stmt)
    t = re.sub(r'\bconst double (v\d+) = ',
               lambda m: f"{m.group(1)} = " if m.group(1) in local else f"{m.group(1)}[i] = ", t)
    t = re.sub(r'\b([va]\d+)\b(?!\[)',
               lambda m: m.group(1) if m.group(1) in local else f"{m.group(1)}[i]", t)
    t = re.sub(r'\bx\[(\d+)\]', r'xb[\1][i]', t)
    t = re.sub(r'\bg\[(\d+)\]', r'gb[\1][i]', t)
    return re.sub(r'@(\d+)@', lambda m: lits[int(m.group(1))], t)


CHEAP_VALUE = {0, 9, 10, 24}           # Neg, Square, Fabs, Inv
CHEAP_PULLBACK = {0, 1, 2, 9, 10}  # and Exp, Log: a multiply or divide


def lanes_ok(st):
    """Whether a statement is arithmetic that vectorizes across lanes (no
    libm call of a scalar special function)."""
    # A table row calls libm, except Inv's, which is arithmetic.
    if re.search(r'table_(value|pullback)_of<(?!OP_INV>)', st):
        return False
    for op in re.findall(r'unary_value_of<\(ir::UnaryOp\)(\d+)>', st):
        if int(op) not in CHEAP_VALUE:
            return False
    for op in re.findall(r'unary_pullback_of<\(ir::UnaryOp\)(\d+)>', st):
        if int(op) not in CHEAP_PULLBACK:
            return False
    # pow, atan2, hypot call libm; a division's pullback picks between two
    # forms, both of which a vector loop would compute.
    return not (re.search(r'binary_(value|pullback)_of<\(ir::BinaryOp\)(4|7|8)>', st) or
                re.search(r'binary_pullback_of<\(ir::BinaryOp\)3>', st))


def emit_block_schedule(L, fn, body, grad, decl, result, K):
    """The block schedule of an element function: every statement as a loop
    over the kB lanes of structure-of-arrays buffers, which the C++
    compiler vectorizes, and log and exp through Eigen's packet functions.
    The element function stays the meaning; only log and exp round
    differently (packet versus libm), which both engines share."""
    names = set()
    for st in body + grad:
        names.update(re.findall(r'\bconst double (v\d+) = ', st))
    cells = sorted(i for i in decl if any(re.search(rf'\ba{i}\b', g_) for g_ in grad))
    L.append("  template <bool kGrad>")
    L.append(f"  static void {fn}_block(const double* const* xb, const double* pre,")
    L.append("                         double* __restrict lpb, double (*__restrict gb)[kB],")
    L.append("                         unsigned act, int nb) {")
    L.append("    (void)pre;")
    L.append("    (void)act;")
    decl_at = len(L)

    def loops(stmts, ind):
        # Consecutive statements under the same guard share one loop over
        # the lanes, so that a lane's values stay in registers between
        # them; a packet log or exp is a loop of its own. A value that only
        # one loop reads lives in that loop's iteration, not in an array.
        plan = []
        group, guard = [], None

        def flush():
            if group:
                plan.append(("group", guard, list(group)))
            group.clear()
        # Each statement with its guard (None: always), or a packet call.
        items = []
        for st in stmts:
            tag = ""
            if st.startswith("GRAD:"):
                tag, st = "GRAD:", st[5:]
            m = re.match(r'const double (v\d+) = ir::unary_value_of<\(ir::UnaryOp\)(\d+)>\((\d+)u, (\w+(?:\[\d+\])?)\);$', st)
            packet = None
            if m:
                key = (int(m.group(2)), int(m.group(3)))
                packet = (UNARY_PACKET.get(key[0]) if key[1] == 0
                          else UNARY_PACKET_AUX.get(key))
            if packet:
                src = re.sub(r'^x\[(\d+)\]$', r'xb[\1]', m.group(4))
                pk = f"{packet}({src}, {m.group(1)}, nb);"
                items.append(("packet", f"if constexpr (kGrad) {pk}" if tag else pk, st))
                continue
            g = re.match(r'if \((act & 0x[0-9a-f]+u)\) (.*)$', st)
            gv = re.match(r'const double (v\d+) = \((act & 0x[0-9a-f]+u)\) \? \((.*)\) : 0\.0;$', st)
            # A line keeps its guard only when it feeds one argument (that
            # argument's partial, often data's); a line that feeds several
            # runs unguarded, so that fewer loops split.
            # Lines run unguarded, so that each stretch between packet calls
            # is one loop; a line that feeds no autodiff argument writes a
            # partial that the kernel does not read. The one exception is a
            # line that feeds only the first argument, the variate, which is
            # data in most calls: the instantiation with kSkip = 1 drops it.
            only_first = lambda gd: int(re.search(r'0x([0-9a-f]+)', gd).group(1), 16) == 1
            if gv:
                items.append(("v" if only_first(gv.group(2)) else None,
                              tag + f"const double {gv.group(1)} = {gv.group(3)};", st))
            elif g:
                items.append(("v" if only_first(g.group(1)) else None, tag + g.group(2), st))
            else:
                items.append((None, tag + st, st))
        # Schedule them so that statements under the same guard are
        # adjacent, keeping every dependence: a value is read after it is
        # written, and the accesses to each adjoint cell (accumulators, so
        # their order fixes the bits) stay in their order.
        def toks(st):
            vals_w = set(re.findall(r'\bconst double (v\d+) = ', st))
            vals = set(re.findall(r'\bv\d+\b', st)) - vals_w
            cells = set(re.findall(r'\ba\d+\b|\bg\[\d+\]|\bsink\b', st))
            return vals_w, vals, cells
        info = [toks(full) for _, _, full in items]
        n = len(items)
        deps = [set() for _ in range(n)]
        for j in range(n):
            wj, rj, cj = info[j]
            for i in range(j):
                wi, ri, ci = info[i]
                if (wi & rj) or (ci & cj) or items[i][0] == "packet" and (wi & rj):
                    deps[j].add(i)
        done, order = set(), []
        guard_now = object()
        while len(order) < n:
            ready = [j for j in range(n) if j not in done and deps[j] <= done]
            same = [j for j in ready if items[j][0] == guard_now]
            pick = same[0] if same else ready[0]
            guard_now = items[pick][0]
            done.add(pick)
            order.append(pick)
        for j in order:
            kind, st, _ = items[j]
            if kind == "packet":
                flush()
                plan.append(("packet", None, [st]))
                continue
            if kind != guard:
                flush()
                guard = kind
            group.append(st)
        flush()
        refs = [set(re.findall(r'\bv\d+\b', " ".join(sts))) for _, _, sts in plan]
        arrays = set()
        for n_, (what, gd, sts) in enumerate(plan):
            if what == "packet":
                L.append(f"{ind}{sts[0]}")
                arrays |= refs[n_]
                continue
            defined = set()
            for st in sts:
                defined |= set(re.findall(r'const double (v\d+) = ', st))
            others = set().union(*(refs[m] for m in range(len(plan)) if m != n_))
            local = defined - others
            arrays |= refs[n_] - local
            pad = ind
            if gd:
                L.append(f"{ind}if (act & 1u) {{")
                pad = ind + "  "
            if all(lanes_ok(st[5:] if st.startswith("GRAD:") else st) for st in sts):
                L.append(f"{pad}STANLI_LANES")
            L.append(f"{pad}for (int i = 0; i < nb; ++i) {{")
            grad_local = sorted({v for st in sts if st.startswith("GRAD:")
                                 for v in re.findall(r'const double (v\d+) = ', st)} & local,
                                key=lambda v_: int(v_[1:]))
            for v in grad_local:
                L.append(f"{pad}  [[maybe_unused]] double {v} = 0.0;")
            if any(re.search(r'\bsink\b', st) for st in sts):
                # The partial of an operand that is a constant: discarded.
                L.append(f"{pad}  [[maybe_unused]] double sink = 0.0;")
            for st in sts:
                if st.startswith("GRAD:"):
                    t = to_lanes(st[5:], local)
                    t = re.sub(r'^const double (v\d+) = ', r'\1 = ', t)
                    L.append(f"{pad}  if constexpr (kGrad) {t}")
                else:
                    t = to_lanes(st, local)
                    if re.match(r'v\d+ = ', t):
                        t = "const double " + t
                    L.append(f"{pad}  {t}")
            L.append(f"{pad}}}")
            if gd:
                L.append(f"{ind}}}")
        return arrays
    # The forward and the pullback in one schedule, so that a loop runs both
    # where it can (a pullback line only when kGrad).
    for i in cells:
        L.append(f"    [[maybe_unused]] alignas(64) double a{i}[kB] = {{}};")
    L.append("    (void)gb;")
    arrays = loops(body + [f"lpb[i] = {result};"] + ["GRAD:" + g_ for g_ in grad], "    ")
    L[decl_at:decl_at] = [f"    [[maybe_unused]] alignas(64) double {v}[kB];"
                          for v in sorted(arrays & names, key=lambda n: int(n[1:]))]
    L.append("  }")


def emit_family(fam, env):
    args, K = fam["args"], len(fam["args"])
    name = fam["name"]
    L = [f"// Generated by tools/stdlib_emit/gen_stdlib.py from runtime/stdlib/{fam['base']}.stan.",
         "// Do not edit; edit the .stan file and run the tool.",
         f"struct {name}_family {{",
         f"  static constexpr const char* kName = \"{name}\";",
         f"  static constexpr int kArgs = {K};",
         f"  static constexpr int kTerms = {len(fam['terms'])};"]
    masks = [sum(1 << args.index(a) for a in ta) for _, ta in fam["terms"]]
    L.append("  // The arguments that each term reads, as bits of the family's.")
    L.append(f"  static constexpr unsigned kTermArgs[{len(masks)}] = {{"
             + ", ".join(hex(m) for m in masks) + "};")
    nc = len(fam["checks"])
    L.append(f"  static constexpr int kChecks = {nc};")
    L.append("  // The arguments that each check reads, and the one it names.")
    cm = [sum(1 << args.index(a) for a in pa) for _, pa in fam["checks"]]
    L.append(f"  static constexpr unsigned kCheckArgs[{max(nc, 1)}] = {{"
             + ", ".join(hex(m) for m in cm or [0]) + "};")
    L.append(f"  static constexpr int kCheckNames[{max(nc, 1)}] = {{"
             + ", ".join(str(args.index(pa[0])) for _, pa in fam["checks"] or [(0, [args[0]])])
             + "};")
    L.append(f"  static constexpr bool kSupport = {'true' if fam['support'] else 'false'};")
    for c in range(nc):
        emit_check(fam, c, env, L)
    L.append("  template <int c>")
    L.append("  [[gnu::always_inline]] static bool fails(const double* x) {")
    for c, (fn, _) in enumerate(fam["checks"]):
        L.append(f"    {'if' if c == 0 else 'else if'} constexpr (c == {c}) return {fn}_fails(x);")
    L.append("    (void)x;")
    L.append("    return false;")
    L.append("  }")
    L.append("  template <int c>")
    L.append("  static bool fails_block(const double* const* xb, int nb) {")
    for c, (fn, _) in enumerate(fam["checks"]):
        L.append(f"    {'if' if c == 0 else 'else if'} constexpr (c == {c}) return {fn}_fails_block(xb, nb);")
    L.append("    (void)xb;")
    L.append("    (void)nb;")
    L.append("    return false;")
    L.append("  }")
    L.append("  template <int c>")
    L.append("  [[gnu::always_inline]] static void check(const double* x, double idx) {")
    for c, (fn, _) in enumerate(fam["checks"]):
        L.append(f"    {'if' if c == 0 else 'else if'} constexpr (c == {c}) {fn}(x, idx);")
    L.append("    (void)x;")
    L.append("    (void)idx;")
    L.append("  }")
    L.append("  static void check(int c, const double* x, double idx) {")
    L.append("    switch (c) {")
    for c, (fn, _) in enumerate(fam["checks"]):
        L.append(f"      case {c}:")
        L.append(f"        return {fn}(x, idx);")
    L.append("    }")
    L.append("    (void)x;")
    L.append("    (void)idx;")
    L.append("  }")
    if fam["support"]:
        emit_support(fam, env, L)
    else:
        L.append("  static double support(const double*) { return 0.0; }")
        L.append("  static bool outside_support_block(const double* const*, int) { return false; }")
    # The sets of terms that a call keeps: all of them, or with propto the
    # terms that read an autodiff argument, for every activity mask.
    keeps = set()
    for active in range(1 << K):
        keeps.add((1 << len(masks)) - 1)
        keeps.add(sum(1 << t for t, m in enumerate(masks) if m & active))
    keeps = sorted(k for k in keeps if k)
    # A call with more than one element splits its kept terms by stage
    # (P1): a term that reads only arguments of length 1 is the same at
    # every element, so it runs once and counts N times, as Stan Math's
    # sum(...) * N / size(...) does; the other terms run per element. Each
    # set of terms is one function of one element, summed in order and
    # lowered together, so the pipeline shares what the terms have in
    # common and the pullback combines every path to an argument within
    # the element. Per element, the ops that read only arguments of length
    # 1 move to a prologue, one variant per distinct set of such ops. A
    # call of one element, and each element of an elementwise call, runs
    # every kept term per element.
    full = (1 << K) - 1
    NONE = 0xFFFF
    lowered, variants, n_pre = {}, {}, 0
    # The variants a call of one element (and the terms counted N times) run
    # one element at a time, and those a summed call runs in blocks: each
    # dispatch lists only its own, so that the other form is not compiled.
    scalar_used, block_used = set(), set()
    etab, ctab = {}, {}

    def variant_of(terms, scalars):
        nonlocal n_pre
        if terms not in lowered:
            lowered[terms] = lower_element(fam, terms, env)
            lowered[terms]["deps"] = deps(lowered[terms])
        el = lowered[terms]
        h = hoisted(el, el["deps"], scalars) if scalars != full else frozenset()
        key = (terms, h)
        if key not in variants:
            variants[key] = len(variants)
            L.append(f"  // {el['name']}, " +
                     (f"{len(h)} ops once per call" if h else "every op per element"))
            n_pre = max(n_pre, emit_variant(fam, el, variants[key], h, L))
        return variants[key]
    for keep in keeps:
        for scalars in range(1 << K):
            if scalars == full:
                etab[(keep, scalars)], ctab[(keep, scalars)] = variant_of(keep, full), NONE
                scalar_used.add(etab[(keep, scalars)])
                continue
            once = sum(1 << t for t, m in enumerate(masks) if (m & ~scalars) == 0)
            ek, ck = keep & ~once, keep & once
            etab[(keep, scalars)] = variant_of(ek, scalars) if ek else NONE
            ctab[(keep, scalars)] = variant_of(ck, full) if ck else NONE
            if ek:
                block_used.add(etab[(keep, scalars)])
            if ck:
                scalar_used.add(ctab[(keep, scalars)])
    L.append(f"  static constexpr int kPre = {max(n_pre, 1)};")
    L.append(f"  static constexpr unsigned kNone = {NONE};")
    for fn_, tab, what in (("variant", etab, "the terms that run per element"),
                           ("call_variant", ctab, "the terms that run once per call")):
        L.append(f"  // The variant of {what}, for the kept terms and the")
        L.append("  // arguments of length 1 (all of them: a call of one element).")
        L.append(f"  static unsigned {fn_}(unsigned keep, unsigned scalars) {{")
        L.append("    switch (keep) {")
        for keep in keeps:
            L.append(f"      case {keep}u: {{")
            row = [tab[(keep, s_)] for s_ in range(1 << K)]
            L.append(f"        static constexpr unsigned v[{len(row)}] = {{"
                     + ", ".join(map(str, row)) + "};")
            L.append("        return v[scalars];")
            L.append("      }")
        L.append("    }")
        L.append("    return kNone;")
        L.append("  }")
    L.append("  // Once per call: the values of the variant that read only arguments")
    L.append("  // of length 1, at x.")
    L.append("  template <bool kGrad>")
    L.append("  static void prologue(unsigned v, const double* x, double* pre) {")
    L.append("    switch (v) {")
    for (keep, h), vid in variants.items():
        if h:
            L.append(f"      case {vid}u:")
            L.append(f"        return v{vid}_prologue<kGrad>(x, pre);")
    L.append("    }")
    L.append("    (void)x;")
    L.append("    (void)pre;")
    L.append("  }")
    L.append("  // The kept terms of one element at x, the partials of the autodiff")
    L.append("  // arguments (bits of act) added into g.")
    L.append("  template <bool kGrad>")
    L.append("  static double element(unsigned v, const double* x, const double* pre,")
    L.append("                        double* g, unsigned act) {")
    L.append("    switch (v) {")
    for vid in sorted(scalar_used):
        L.append(f"      case {vid}u:")
        L.append(f"        return v{vid}<kGrad>(x, pre, g, act);")
    L.append("    }")
    L.append("    return 0.0;")
    L.append("  }")
    L.append("  // The block function and the prologue of a variant that a summed")
    L.append("  // call runs in blocks; one loop over the blocks calls them.")
    L.append("  template <bool kGrad>")
    L.append("  static BlockFn block_fn(unsigned v) {")
    L.append("    switch (v) {")
    for vid in sorted(block_used):
        L.append(f"      case {vid}u:")
        L.append(f"        return &v{vid}_block<kGrad>;")
    L.append("    }")
    L.append("    return nullptr;")
    L.append("  }")
    L.append("  template <bool kGrad>")
    L.append("  static PrologueFn prologue_fn(unsigned v) {")
    L.append("    switch (v) {")
    for (terms, h), vid in variants.items():
        if vid in block_used and h:
            L.append(f"      case {vid}u:")
            L.append(f"        return &v{vid}_prologue<kGrad>;")
    L.append("    }")
    L.append("    return nullptr;")
    L.append("  }")
    L.append("};")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build", type=pathlib.Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("families", nargs="*", type=pathlib.Path)
    a = ap.parse_args()
    manifest = a.build.resolve() / "execution_manifest"
    table = read_table(manifest)
    found = sorted((REPO / "runtime" / "stdlib").glob("*.stan"))
    names = {p.stem + "_lpdf" for p in found}
    for fn in table:
        if fn not in names:
            die(f"{fn} is in the table but runtime/stdlib has no "
                f"{fn[:-len('_lpdf')]}.stan")
    fams = [p.resolve() for p in a.families] or found
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        env = (probe_tool(), manifest, pathlib.Path(tmp))
        for path in fams:
            out = path.parent / "gen" / (path.stem + ".inc")
            text = emit_family(parse_source(path, table), env)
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
