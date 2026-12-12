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
structural reverse AD) and printed 1-to-1 as C++ that calls the interpreter's
op semantics (stanlir_semantics.hpp). The output, runtime/stdlib/gen/<base>.inc,
is committed; --check fails if it differs from what this build would emit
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
    out = subprocess.run([str(manifest), "--stdlib-table"], check=True,
                         capture_output=True, text=True).stdout
    table, bounds = {}, []
    for line in out.splitlines():
        mo = re.match(r'opcode (OP_\w+)=(\d+)$', line)
        if mo:
            _OPCODE_NAMES[int(mo.group(2))] = mo.group(1)
            continue
        b = re.match(r'bound (\w+) check=(\d+) format=(\w+)$', line)
        if b:
            bounds.append((b.group(1), int(b.group(2)), b.group(3)))
            continue
        if line.startswith("unlisted "):
            die(f"{line.split()[1]} has an args row but is not in "
                "STANLI_STDLIB_DENSITY_LIST")
        m = re.match(r'family (\w+) opcode=(\w+) arity=(\d+) '
                     r'(?:n_int=(\d+) )?'
                     r'(?:no_propto=(\d+) )?'
                     r'(?:(inline-only )?checks=(\w+) args=(.*)|no-args-row)$',
                     line)
        if not m:
            die(f"unexpected table line: {line}")
        fn, opcode, arity = m.group(1), m.group(2), int(m.group(3))
        n_int = int(m.group(4)) if m.group(4) else 0
        no_propto = bool(m.group(5))
        if not m.group(7):
            die(f"{fn} has no row in STANLI_STDLIB_DENSITY_ARGS")
        args = [a.strip() for a in m.group(8).split(",")]
        if len(args) != arity:
            die(f"{fn}: {len(args)} argument names for arity {arity}")
        table[fn] = dict(opcode=opcode, inline_only=bool(m.group(6)),
                         n_int=n_int, no_propto=no_propto, args=args,
                         checks=m.group(7), bounds={})
    for fn, check, fmt in bounds:
        # A row for a family not registered (its source in runtime/stdlib/
        # pending) waits for it.
        if fn in table:
            table[fn]["bounds"][check] = fmt
    return table


def parse_source(path, table):
    base = path.stem
    if base in table and re.search(r'_(?:cdf|lcdf|lccdf)$', base):
        name = base
    else:
        name = next((base + sfx for sfx in ("_lpdf", "_lpmf")
                     if base + sfx in table), None)
    if name is None:
        die(f"{path.name}: {base} / {base}_lpdf / {base}_lpmf is not in the table in optable.hpp")
    args = table[name]["args"]
    n_int = table[name]["n_int"]
    no_propto = table[name]["no_propto"]
    int_args = set(args[:n_int])
    text = path.read_text()
    funcs = text[text.index("functions {"):]
    terms, combined, checks, support = {}, {}, {}, None
    for ret, fn, sig in re.findall(r'^\s*(real|void) (\w+)\(([^)]*)\)\s*\{',
                                   funcs, re.M):
        params = [p.split() for p in sig.split(",")] if sig.strip() else []
        pnames = [p[-1] for p in params]
        is_check = False
        m = re.fullmatch(re.escape(base) + r'_(t|check)(\d+)', fn)
        mc = re.fullmatch(re.escape(base) + r'_t(\d+(?:_\d+)+)', fn)
        if m and m.group(1) == "t" and ret == "real":
            terms[int(m.group(2))] = (fn, pnames)
            real = pnames
        elif mc and ret == "real":
            mask = sum(1 << (int(k) - 1) for k in mc.group(1).split("_"))
            combined[mask] = (fn, pnames)
            real = pnames
        elif m and m.group(1) == "check" and ret == "void":
            if params[-1] != ["int", "idx"]:
                die(f"{fn}: the last parameter must be `int idx`")
            checks[int(m.group(2))] = (fn, pnames[:-1])
            real = pnames[:-1]
            params = params[:-1]
            is_check = True
        elif fn == base + "_support" and ret == "real":
            support = (fn, pnames)
            real = pnames
        elif ret == "real" and not re.fullmatch(
                re.escape(base) + r'_(t\d*|check\d*|support)', fn):
            # Private helper function (e.g. log_erfc): preserved in probe
            # Stan programs, not registered as a term/check/support.
            continue
        else:
            die(f"{path.name}: {ret} {fn} is not a term, check or support "
                f"function of {name}")
        for p, pn in zip(params, real):
            want_type = "int" if (is_check and pn in int_args) else "real"
            if p[0] != want_type:
                die(f"{fn}: parameter {pn} must be {want_type}")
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
    return dict(base=base, name=name, opcode=table[name]["opcode"],
                inline_only=table[name]["inline_only"], n_int=n_int,
                no_propto=no_propto, args=args,
                checks_order=table[name]["checks"],
                bounds=table[name]["bounds"],
                terms=[terms[k] for k in sorted(terms)],
                combined=combined,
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
    data_decl = ("data {\n" +
                 "".join(f"  int {k};\n" for k in data) +
                 "}\n") if data else ""
    stan.write_text(funcs + data_decl +
                    "parameters {\n" + "".join(f"  real {a};\n" for a in params) +
                    "}\nmodel {\n" + body + "}\n")
    sexp = work / "probe.sexp"
    subprocess.run([str(tool), "--vectorize-loops", "on", "--output", str(sexp),
                    str(stan)], check=True)
    dj = work / "probe.json"
    dj.write_text(json.dumps(data or {}))
    # --cse-regroup: a value that two terms share has one pullback with
    # the summed seed (a density's grouping is its own, not CmdStan's).
    text = subprocess.run([str(manifest), str(sexp), str(dj), "--program",
                           "--messages", "--cse-regroup",
                           "--stdlib-primitives"],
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


def emit_block(ops, V, prog, fam, ind, sink, for_depth=0):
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
                ys = emit_block(rops, V, prog, fam, ind + "  ", sink, for_depth)
                for o, y in zip(op["outs"], ys or []):
                    sink.append(f"{ind}  v{o} = {V(y)};")
            sink.append(f"{ind}}}")
        elif k == "For":
            # The probe's loop over idx (and any integer check args): one trip
            # of its body is one call.
            rargs, rops = op["regions"][0]
            fv = getattr(V, "for_vars", None)
            V.names[rargs[0]] = fv[for_depth] if fv else "idx"
            emit_block(rops, V, prog, fam, ind, sink, for_depth + 1)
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
    fn, params = fam["checks"][c]
    int_args = set(fam["args"][:fam["n_int"]])
    int_params = [p for p in params if p in int_args]
    real_params = [p for p in params if p not in int_args]
    # Loop from 0 (scalar) through _N (1-based vector indices) so data-stage
    # loop specialization cannot fold `idx > 0` to a constant. Integer check
    # arguments loop over -10:_N so negative, zero and positive values all have
    # multiple representatives and cannot specialize to a constant (e.g. -1).
    call_args = []
    for p in params:
        if p in int_args:
            call_args.append(f"stanli_a{int_params.index(p)}")
        else:
            call_args.append(p)
    call_args.append("stanli_i")
    body_lines = ["  for (stanli_i in 0:stanli_N)"]
    for j in range(len(int_params)):
        body_lines.append("  " * (j + 2) + f"for (stanli_a{j} in -10:stanli_N)")
    body_lines.append("  " * (len(int_params) + 2) +
                      f"{fn}({', '.join(call_args)});")
    prog = lower(fam, "", "\n".join(body_lines) + "\n",
                 real_params, {"stanli_N": 1000}, env)
    ops, _ = fwd_bwd_ops(prog)
    consts, argat = param_map(ops, real_params, fam["args"])
    for op in ops:
        if op["kind"] == "Extract" and op["ins"][0] == 0:
            argat[op["outs"][0]] = fam["args"].index(
                real_params[int(prog["pool"][consts[op["ins"][1]]])])
    int_for_names = [f"x[{fam['args'].index(p)}]" for p in int_params]
    V = Code(prog["pool"], consts, argat, ops)
    V.for_vars = ["idx"] + list(int_for_names)
    # The table's typed format of this check's bound (Stan Math's message).
    V.bound_to_string = fam["bounds"].get(c + 1) == "ToString"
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
    fn, params = fam["support"]
    prog = lower(fam, "", f"  target += {fn}({', '.join(params)});\n", params,
                 None, env)
    ops, _ = fwd_bwd_ops(prog)
    consts, argat = param_map(ops, params, fam["args"])
    for op in ops:
        if op["kind"] == "Extract" and op["ins"][0] == 0:
            argat[op["outs"][0]] = fam["args"].index(
                params[int(prog["pool"][consts[op["ins"][1]]])])
    return dict(fn=fn, params=params, prog=prog, ops=ops, consts=consts,
                argat=argat)


def emit_support(fam, env, L, sup=None):
    if sup is None:
        sup = lower_support(fam, env)
    fn, params, prog, ops = sup["fn"], sup["params"], sup["prog"], sup["ops"]
    V = Code(prog["pool"], sup["consts"], sup["argat"], ops)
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


def _compile_element_probe(fam, keep, env):
    """Compile the scalar probe for (fam, keep) once; return (name, sexp, dj)."""
    tool, _, work = env
    name = f"{fam['base']}_element_{keep}"
    rem = keep
    calls = []
    for mask, (fn, ta) in sorted(fam.get("combined", {}).items(),
                                 key=lambda kv: -bin(kv[0]).count("1")):
        if (rem & mask) == mask:
            calls.append(f"{fn}({', '.join(ta)})")
            rem &= ~mask
    for k, (t, ta) in enumerate(fam["terms"]):
        if (rem >> k) & 1:
            calls.append(f"{t}({', '.join(ta)})")
    args = fam["args"]
    elem = (f"  real {name}({', '.join('real ' + a for a in args)}) {{\n"
            f"    return {' + '.join(calls)};\n  }}\n")
    funcs = fam["functions"].rstrip()[:-1] + elem + "}\n"
    stan = work / f"{name}.stan"
    stan.write_text(funcs +
                    "parameters {\n" + "".join(f"  real {a};\n" for a in args) +
                    "}\nmodel {\n" + f"  target += {name}({', '.join(args)});\n" + "}\n")
    sexp = work / f"{name}.sexp"
    subprocess.run([str(tool), "--vectorize-loops", "on", "--output", str(sexp),
                    str(stan)], check=True)
    dj = work / f"{name}.json"
    dj.write_text("{}")
    return name, sexp, dj


def _extract_elem_dict(name, keep, prog, fam, n_pre=0, grad_slots=None,
                       prologue=None, bcast_mask=0):
    args = fam["args"]
    K = len(args)
    fwd, bwd = fwd_bwd_ops(prog)
    for op in fwd + bwd:
        if op["regions"]:
            die(f"{name}: a term has control flow ({op['kind']}); terms must "
                "be straight-line")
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


def lower_element(fam, keep, env, probe_cache=None):
    _, manifest, _ = env
    if probe_cache is not None and keep in probe_cache:
        name, sexp, dj = probe_cache[keep]
    else:
        name, sexp, dj = _compile_element_probe(fam, keep, env)
        if probe_cache is not None:
            probe_cache[keep] = (name, sexp, dj)
    text = subprocess.run(
        [str(manifest), str(sexp), str(dj), "--stdlib-bcast",
         str(fam["n_int"]), "0"],
        check=True, capture_output=True, text=True).stdout
    prog = parse_program(text)
    return _extract_elem_dict(name, keep, prog, fam)


def lower_element_bcast(fam, keep, smask, env, probe_cache):
    """Run C++ StanLIR broadcast-hoisting passes via execution_manifest --stdlib-bcast."""
    _, manifest, _ = env
    if keep not in probe_cache:
        probe_cache[keep] = _compile_element_probe(fam, keep, env)
    name, sexp, dj = probe_cache[keep]
    text = subprocess.run(
        [str(manifest), str(sexp), str(dj), "--stdlib-bcast",
         str(fam["n_int"]), str(smask)],
        check=True, capture_output=True, text=True).stdout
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
    has_block = any(st[0] == "block" for st in stages)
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


# ------------------------------------------------ high-stage StanLIR inline


def pure_inline(ops):
    """Pure, non-throwing ops safe to evaluate speculatively in StanLIR."""
    for op in ops:
        if op["flags"] & 3:   # kEffect | kMayThrow
            return False
        k = op["kind"]
        if k in ("Const", "Yield", "Extract", "Cmp", "Cast", "Select"):
            continue
        if k == "Unary" and op["sub"] in (0, 9, 10, 29):  # Neg, Square, Fabs, Not
            continue
        if k == "Binary" and op["sub"] not in (12, 13):   # not IDiv, IMod
            continue
        if k == "If" and all(pure_inline(r) for _, r in op["regions"]):
            continue
        return False
    return True


def used_values_inline(ops, acc, skip_for_bounds=False):
    for op in ops:
        if op["kind"] == "Extract" and op["ins"][0] == 0:
            continue
        if not (skip_for_bounds and op["kind"] == "For"):
            acc.update(op["ins"])
        for _, rops in op["regions"]:
            used_values_inline(rops, acc, skip_for_bounds)
    return acc


def emit_inline_block(ops, argat, prog, fam, ind, sink, outer_used=None,
                      for_args=None, for_depth=0, arg_fmt=None):
    """Emit StanLIR Builder calls for `ops` into `sink`; returns operands of
    its Yield or TargetAdd, if any."""
    used = used_values_inline(ops, set(outer_used) if outer_used else set(),
                              skip_for_bounds=for_args is not None)
    if arg_fmt is None:
        arg_fmt = lambda a: f"args[{a}]"
    V = lambda i: arg_fmt(argat[i]) if i in argat else f"v{i}"
    result = None
    for op in ops:
        k, ins = op["kind"], op["ins"]
        o = op["outs"][0] if op["outs"] else None
        if k == "Extract":
            if o not in argat:
                die(f"{fam['name']}: Extract from a value other than the parameters")
            continue
        if k == "Const":
            if o not in used:
                continue
            val = prog["pool"][op["aux"]]
            elem = op["out_elems"][0]
            if elem == 0:
                sink.append(f"{ind}const ValueId v{o} = b.constant({lit(val)});")
            elif elem == 1:
                sink.append(f"{ind}const ValueId v{o} = b.constant_i32({int(val)});")
            elif elem == 2:
                sink.append(
                    f"{ind}const ValueId v{o} = inline_const_i1(b, "
                    f"{'true' if val != 0.0 else 'false'});")
            else:
                die(f"{fam['name']}: unsupported Const elem {elem}")
            continue
        if k not in ("If", "For", "Reject", "Yield", "TargetAdd") and op["outs"] and \
                not any(out in used for out in op["outs"]):
            continue
        may_throw = "kMayThrow" if (op["flags"] & 2) else "0u"
        if k == "Unary":
            aux_expr = (op["opc"] or opcode_name(op["aux"])) if op["sub"] == TABLE \
                else f"{op['aux']}u"
            sink.append(
                f"{ind}const ValueId v{o} = inline_unary(b, (UnaryOp){op['sub']}, "
                f"{V(ins[0])}, {aux_expr}, {op['law']}u, {may_throw});")
        elif k == "Binary":
            sink.append(
                f"{ind}const ValueId v{o} = inline_binary(b, (BinaryOp){op['sub']}, "
                f"{V(ins[0])}, {V(ins[1])}, {op['law']}u, {may_throw});")
        elif k == "Ternary" and op["sub"] == 0:
            a, x, c = V(ins[0]), V(ins[1]), V(ins[2])
            if op["aux"] & 1:
                neg_prod = bool(op["aux"] & 2)
                neg_add = bool(op["aux"] & 4)
                sink.append(
                    f"{ind}const ValueId v{o}_p = b.binary(BinaryOp::Mul, {a}, {x});")
                if neg_prod and neg_add:
                    sink.append(
                        f"{ind}const ValueId v{o} = b.binary(BinaryOp::Sub, "
                        f"b.unary(UnaryOp::Neg, v{o}_p), {c});")
                elif neg_prod:
                    sink.append(
                        f"{ind}const ValueId v{o} = b.binary(BinaryOp::Sub, {c}, v{o}_p);")
                elif neg_add:
                    sink.append(
                        f"{ind}const ValueId v{o} = b.binary(BinaryOp::Sub, v{o}_p, {c});")
                else:
                    sink.append(
                        f"{ind}const ValueId v{o} = b.binary(BinaryOp::Add, v{o}_p, {c});")
            else:
                sink.append(f"{ind}const ValueId v{o} = b.fma({a}, {x}, {c});")
        elif k == "Cmp":
            sink.append(
                f"{ind}const ValueId v{o} = b.cmp((CmpOp){op['sub']}, "
                f"{V(ins[0])}, {V(ins[1])});")
        elif k == "Cast":
            sink.append(
                f"{ind}const ValueId v{o} = inline_cast(b, (CastOp){op['sub']}, "
                f"{V(ins[0])}, {may_throw});")
        elif k == "Select":
            sink.append(
                f"{ind}const ValueId v{o} = b.select({V(ins[0])}, {V(ins[1])}, "
                f"{V(ins[2])});")
        elif k == "CallKernel" and op["sub"] == 0 and op["opc"] in (
                "OP_LBETA", "OP_LCHOOSE", "OP_LOG_MODIFIED_BESSEL_1"):
            sink.append(
                f"{ind}const ValueId v{o} = inline_scalar_binary(b, {op['opc']}, "
                f"{V(ins[0])}, {V(ins[1])}, {may_throw});")
        elif k == "If" and op["outs"] and all(pure_inline(r) for _, r in op["regions"]):
            arms = [emit_inline_block(r, argat, prog, fam, ind, sink, used,
                                      for_args, for_depth, arg_fmt)
                    for _, r in op["regions"]]
            for j, out in enumerate(op["outs"]):
                sink.append(
                    f"{ind}const ValueId v{out} = b.select({V(ins[0])}, "
                    f"{V(arms[0][j])}, {V(arms[1][j])});")
        elif k == "If":
            (_, then_ops), (_, else_ops) = op["regions"]
            if op["outs"]:
                sink.append(
                    f"{ind}const std::vector<ValueId> if_{o} = b.if_else(")
            else:
                sink.append(f"{ind}b.if_else(")
            sink.append(f"{ind}    {V(ins[0])},")
            sink.append(f"{ind}    [&]() -> std::vector<ValueId> {{")
            ty = emit_inline_block(then_ops, argat, prog, fam, ind + "      ",
                                   sink, None, for_args, for_depth, arg_fmt)
            sink.append(
                f"{ind}      return {{{', '.join(V(y) for y in (ty or []))}}};")
            sink.append(f"{ind}    }},")
            sink.append(f"{ind}    [&]() -> std::vector<ValueId> {{")
            ey = emit_inline_block(else_ops, argat, prog, fam, ind + "      ",
                                   sink, None, for_args, for_depth, arg_fmt)
            sink.append(
                f"{ind}      return {{{', '.join(V(y) for y in (ey or []))}}};")
            sink.append(f"{ind}    }});")
            for j, out in enumerate(op["outs"]):
                sink.append(f"{ind}const ValueId v{out} = if_{o}[{j}];")
        elif k == "For" and for_args is not None:
            rargs, rops = op["regions"][0]
            argat[rargs[0]] = for_args[for_depth]
            emit_inline_block(rops, argat, prog, fam, ind, sink, outer_used,
                              for_args, for_depth + 1, arg_fmt)
        elif k == "Reject":
            msg = prog["messages"][op["aux"]]
            if len(msg["chunks"]) != len(ins) + 1:
                die(f"{fam['name']}: reject message {op['aux']} has no template")
            sink.append(
                f"{ind}inline_reject(b, MessageError::{MSG_ERROR[msg['error']]}, {{"
                + ", ".join(cstr(c) for c in msg["chunks"]) + "}, {"
                + ", ".join("true" if i else "false" for i in msg["integer"])
                + "}, {" + ", ".join(V(i) for i in ins) + "});")
        elif k in ("Yield", "TargetAdd"):
            result = ins
        else:
            die(f"{fam['name']}: unsupported op {k} in scalar inline")
    return result


def lower_inline_check(fam, c, env):
    fn, params = fam["checks"][c]
    int_args = set(fam["args"][:fam["n_int"]])
    int_params = [p for p in params if p in int_args]
    real_params = [p for p in params if p not in int_args]
    call_args = [f"stanli_a{int_params.index(p)}" if p in int_args else p
                 for p in params] + ["stanli_i"]
    lines = ["  for (stanli_i in 0:stanli_N)"]
    for j in range(len(int_params)):
        lines.append("  " * (j + 2) + f"for (stanli_a{j} in -10:stanli_N)")
    lines.append("  " * (len(int_params) + 2) +
                 f"{fn}({', '.join(call_args)});")
    prog = lower(fam, "", "\n".join(lines) + "\n",
                 real_params, {"stanli_N": 1000}, env)
    ops, _ = fwd_bwd_ops(prog)
    consts, argat = param_map(ops, real_params, fam["args"])
    for op in ops:
        if op["kind"] == "Extract" and op["ins"][0] == 0:
            argat[op["outs"][0]] = fam["args"].index(
                real_params[int(prog["pool"][consts[op["ins"][1]]])])
    for_args = ["idx_val"] + [fam["args"].index(p) for p in int_params]
    return prog, ops, argat, for_args


def emit_family_inline_pair(fam, env, lowered, sup, L, emit_scalar, emit_vec):
    """Emit shared dumb StanLIR builders (checks, support, body) plus thin
    scalar (`emit_<name>_inline`) and/or vectorized (`emit_<name>_vec_inline`)
    wrappers for `fam`. Zero IR/pattern analysis in Python."""
    args, K = fam["args"], len(fam["args"])
    n_int = fam["n_int"]
    name = fam["name"]
    masks = [sum(1 << args.index(a) for a in ta) for _, ta in fam["terms"]]
    all_terms = (1 << len(masks)) - 1
    if fam["no_propto"]:
        keeps = [all_terms]
    else:
        keeps = set()
        keeps.add(all_terms)
        for real_act in range(1 << (K - n_int)):
            active = real_act << n_int
            keeps.add(sum(1 << t for t, m in enumerate(masks) if m & active))
        keeps = sorted(k for k in keeps if k)
    for keep in keeps:
        if keep not in lowered:
            lowered[keep] = lower_element(fam, keep, env)

    arg_fmt = lambda a: a if isinstance(a, str) else f"args[{a}]"

    # 1. Shared dumb check helpers (called by both scalar and vector wrappers).
    for c in range(len(fam["checks"])):
        fn, params = fam["checks"][c]
        prog, ops, argat, for_args = lower_inline_check(fam, c, env)
        L.append(f"// {fn}({', '.join(params)}, idx)")
        L.append(f"void emit_{name}_check_{c}(Builder& b, const std::vector<ValueId>& args,")
        L.append("                          ValueId idx_val) {")
        L.append("  (void)args;")
        L.append("  (void)idx_val;")
        emit_inline_block(ops, argat, prog, fam, "  ", L, None, for_args, 0, arg_fmt)
        L.append("}")

    # 2. Shared dumb support helper (raw 0.0 / -inf value; C++ extracts predicate).
    sup_mask = 0
    if fam["support"]:
        if sup is None:
            sup = lower_support(fam, env)
        sup_mask = sum(1 << args.index(p) for p in sup["params"])
        L.append(f"// {sup['fn']}({', '.join(sup['params'])})")
        L.append(f"ValueId emit_{name}_support(Builder& b, const std::vector<ValueId>& args) {{")
        L.append("  (void)args;")
        res = emit_inline_block(sup["ops"], sup["argat"], sup["prog"], fam,
                                "  ", L, None, None, 0, arg_fmt)
        Vs = lambda i: arg_fmt(sup["argat"][i]) if i in sup["argat"] else f"v{i}"
        L.append(f"  return {Vs(res[0])};")
        L.append("}")

    # 3. Shared dumb body helper (single copy of keep-mask switch for scalar + vec).
    L.append(f"ValueId emit_{name}_body(Builder& b, const std::vector<ValueId>& args,")
    L.append("                         unsigned keep) {")
    L.append("  (void)args;")
    L.append("  switch (keep) {")
    for keep in keeps:
        el = lowered[keep]
        L.append(f"    case {keep}u: {{")
        res = emit_inline_block(el["fwd"], el["argat"], el["prog"], fam,
                                "      ", L, None, None, 0, arg_fmt)
        Vb = lambda i: arg_fmt(el["argat"][i]) if i in el["argat"] else f"v{i}"
        L.append(f"      return {Vb(res[0])};")
        L.append("    }")
    L.append("    default:")
    L.append("      return b.constant(0.0);")
    L.append("  }")
    L.append("}")

    def emit_keep_calc(ind):
        if fam["no_propto"]:
            L.append(f"{ind}(void)active_mask;")
            L.append(f"{ind}(void)propto;")
            L.append(f"{ind}const unsigned keep = {all_terms}u;")
        else:
            L.append(f"{ind}static constexpr unsigned kTermArgs[{len(masks)}] = {{"
                     + ", ".join(hex(m) for m in masks) + "};")
            L.append(f"{ind}unsigned keep = 0;")
            L.append(f"{ind}for (int t = 0; t < {len(masks)}; ++t)")
            L.append(f"{ind}  if (!propto || (kTermArgs[t] & active_mask) != 0) keep |= 1u << t;")

    # 4. Thin scalar (N == 1) wrapper.
    if emit_scalar:
        L.append(f"ValueId emit_{name}_inline(Builder& b, const std::vector<ValueId>& args,")
        L.append("                          uint8_t active_mask, bool propto) {")
        emit_keep_calc("  ")
        if fam["checks_order"] == "AfterBoth":
            L.append("  if (keep == 0) return b.constant(0.0);")
        if fam["checks"]:
            L.append("  const ValueId idx0 = b.constant_i32(0);")
            for c in range(len(fam["checks"])):
                L.append(f"  emit_{name}_check_{c}(b, args, idx0);")
        if fam["checks_order"] != "AfterBoth":
            L.append("  if (keep == 0) return b.constant(0.0);")
        if n_int > 0:
            L.append("  std::vector<ValueId> rargs = args;")
            for k in range(n_int):
                L.append(f"  rargs[{k}] = inline_cast(b, CastOp::ToF64, args[{k}], 0u);")
            body_args = "rargs"
        else:
            body_args = "args"
        if fam["support"]:
            L.append(f"  const ValueId outside = inline_outside_from_support(")
            L.append(f"      b, emit_{name}_support(b, {body_args}));")
            L.append("  return b.if_else(")
            L.append("      outside,")
            L.append("      [&]() -> std::vector<ValueId> {")
            L.append("        return {b.constant(-std::numeric_limits<double>::infinity())};")
            L.append("      },")
            L.append(f"      [&]() -> std::vector<ValueId> {{ return {{emit_{name}_body(b, {body_args}, keep)}}; }})[0];")
        else:
            L.append(f"  return emit_{name}_body(b, {body_args}, keep);")
        L.append("}")

    # 5. Thin vectorized (N > 1) wrapper delegating all IR rewriting to C++.
    if emit_vec:
        L.append(f"void emit_{name}_vec_inline(Builder& b, const std::vector<ValueId>& args,")
        L.append("                            int64_t N, uint8_t active_mask, bool propto,")
        L.append("                            uint8_t target_add_flags, uint32_t data_mask) {")
        emit_keep_calc("  ")
        if fam["checks_order"] == "AfterBoth":
            L.append("  if (keep == 0) return;")
        L.append("  StdlibVecLoopSpec spec;")
        L.append("  spec.args = &args;")
        L.append(f"  spec.n_int = {n_int};")
        L.append("  spec.N = N;")
        L.append("  spec.data_mask = data_mask;")
        L.append("  spec.target_add_flags = target_add_flags;")
        for c, (_, params) in enumerate(fam["checks"]):
            chk_mask = sum(1 << args.index(p) for p in params)
            name_idx = args.index(params[0])
            L.append(f"  spec.checks.push_back({{{hex(chk_mask)}u, {name_idx}, emit_{name}_check_{c}}});")
        if fam["checks_order"] != "AfterBoth":
            L.append("  if (keep == 0) {")
            L.append("    emit_stdlib_vec_checked_loop(b, spec);")
            L.append("    return;")
            L.append("  }")
        if fam["support"]:
            L.append(f"  spec.support_arg_mask = {hex(sup_mask)}u;")
            L.append(f"  spec.emit_support = emit_{name}_support;")
        L.append(f"  spec.emit_body = [keep](Builder& b, const std::vector<ValueId>& rargs) -> ValueId {{")
        L.append(f"    return emit_{name}_body(b, rargs, keep);")
        L.append("  };")
        L.append("  emit_stdlib_vec_checked_loop(b, spec);")
        L.append("}")


def emit_inline_file(emitted_fams):
    L = ["// Generated by tools/stdlib_emit/gen_stdlib.py from runtime/stdlib/*.stan.",
         "// Do not edit; edit the .stan files and run the tool.",
         ""]
    for fam, body, _, _ in emitted_fams:
        L.extend(body)
        L.append("")
    scalar_fams = [fam for fam, _, es, _ in emitted_fams if es]
    vec_fams = [fam for fam, _, _, ev in emitted_fams if ev]
    L.append("bool has_stdlib_density_inline(uint16_t opcode) {")
    L.append("  switch (opcode) {")
    for fam in scalar_fams:
        L.append(f"    case {fam['opcode']}:")
    if scalar_fams:
        L.append("      return true;")
    L.append("    default:")
    L.append("      return false;")
    L.append("  }")
    L.append("}")
    L.append("")
    L.append("bool has_stdlib_density_vec_inline(uint16_t opcode) {")
    L.append("  switch (opcode) {")
    for fam in vec_fams:
        L.append(f"    case {fam['opcode']}:")
    if vec_fams:
        L.append("      return true;")
    L.append("    default:")
    L.append("      return false;")
    L.append("  }")
    L.append("}")
    L.append("")
    L.append("int stdlib_inline_n_int(uint16_t opcode) {")
    L.append("  switch (opcode) {")
    for fam, _, _, _ in emitted_fams:
        if fam["n_int"] > 0:
            L.append(f"    case {fam['opcode']}:")
            L.append(f"      return {fam['n_int']};")
    L.append("    default:")
    L.append("      return 0;")
    L.append("  }")
    L.append("}")
    L.append("")
    L.append("ValueId emit_stdlib_density_inline(uint16_t opcode, Builder& b,")
    L.append("                                   const std::vector<ValueId>& args,")
    L.append("                                   uint8_t active_mask, bool propto) {")
    L.append("  switch (opcode) {")
    for fam in scalar_fams:
        L.append(f"    case {fam['opcode']}:")
        L.append(f"      if (args.size() == {len(fam['args'])})")
        L.append(
            f"        return emit_{fam['name']}_inline(b, args, active_mask, propto);")
        L.append("      break;")
    L.append("    default:")
    L.append("      break;")
    L.append("  }")
    L.append("  return ValueId{};")
    L.append("}")
    L.append("")
    L.append("bool emit_stdlib_density_vec_inline(uint16_t opcode, Builder& b,")
    L.append("                                    const std::vector<ValueId>& args,")
    L.append("                                    int64_t N, uint8_t active_mask,")
    L.append("                                    bool propto, uint8_t target_add_flags,")
    L.append("                                    uint32_t data_mask) {")
    L.append("  switch (opcode) {")
    for fam in vec_fams:
        L.append(f"    case {fam['opcode']}:")
        L.append(f"      if (args.size() == {len(fam['args'])}) {{")
        L.append(
            f"        emit_{fam['name']}_vec_inline(b, args, N, active_mask, propto,")
        L.append("                                      target_add_flags, data_mask);")
        L.append("        return true;")
        L.append("      }")
        L.append("      break;")
    L.append("    default:")
    L.append("      break;")
    L.append("  }")
    L.append("  return false;")
    L.append("}")
    return "\n".join(L) + "\n"


def emit_family(fam, env, lowered_out=None, sup_out=None):
    args, K = fam["args"], len(fam["args"])
    n_int = fam["n_int"]
    int_mask = (1 << n_int) - 1
    name = fam["name"]
    L = [f"// Generated by tools/stdlib_emit/gen_stdlib.py from runtime/stdlib/{fam['base']}.stan.",
         "// Do not edit; edit the .stan file and run the tool.",
         f"struct {name}_family {{",
         f"  static constexpr const char* kName = \"{name}\";",
         f"  static constexpr int kArgs = {K};"]
    if n_int > 0:
        L.append(f"  static constexpr int kIntArgs = {n_int};")
    if fam["no_propto"]:
        L.append("  static constexpr bool kNoPropto = true;")
        if name.endswith("_cdf"):
            L.append("  static constexpr bool kMultiplicative = true;")
    L.append(f"  static constexpr int kTerms = {len(fam['terms'])};")
    masks = [sum(1 << args.index(a) for a in ta) for _, ta in fam["terms"]]
    norm_terms = (sum(1 << t for t, m in enumerate(masks)
                      if m and (m & ~int_mask) == 0)
                  if n_int > 0 else 0)
    if norm_terms:
        norm_sign = -1.0 if name in ("poisson_lpmf", "poisson_log_lpmf") else 1.0
        L.append(f"  static constexpr unsigned kNormTerms = {hex(norm_terms)}u;")
        L.append(f"  static constexpr double kNormSign = {norm_sign};")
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
    sup = None
    if fam["support"]:
        sup = lower_support(fam, env)
        emit_support(fam, env, L, sup)
    else:
        L.append("  static double support(const double*) { return 0.0; }")
        L.append("  static bool outside_support_block(const double* const*, int) { return false; }")
    if sup_out is not None:
        sup_out.append(sup)
    # The sets of terms that a call keeps: all of them, or with propto the
    # terms that read an autodiff argument, for every activity mask.
    all_terms = (1 << len(masks)) - 1
    if fam["no_propto"]:
        keeps = [all_terms]
    else:
        keeps = {all_terms}
        if norm_terms:
            keeps.add(all_terms & ~norm_terms)
        for real_act in range(1 << (K - n_int)):
            active = real_act << n_int
            keeps.add(sum(1 << t for t, m in enumerate(masks) if m & active))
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
    is_mult = fam["no_propto"] and name.endswith("_cdf")
    all_scalar = (1 << K) - 1
    combined_masks = sorted(fam.get("combined", {}).keys())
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
    probe_cache = {}
    lowered, variants = {}, {}
    next_vid = 0
    for keep in all_keeps:
        el = lower_element(fam, keep, env, probe_cache=probe_cache)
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
                bel = lower_element_bcast(fam, keep, smask, env, probe_cache)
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
    """Lower a canonical looped For(1, stanli_N) stdlib density through StanLIR-Core
    and print 1-to-1 C++17 via core_cpp_printer.py."""
    import core_cpp_printer
    tool, manifest, work = env
    args = fam["args"]
    int_args = set(args[:fam["n_int"]])
    decls_d = ["  int<lower=1> stanli_N;"] + [
        f"  array[stanli_N] int {a};" for a in args if a in int_args]
    decls_p = [f"  vector[stanli_N] {a};" for a in args if a not in int_args]
    body = []
    for cfn, cargs in fam["checks"]:
        cins = ", ".join(f"{a}[stanli_i]" for a in cargs)
        body.append(f"  for (stanli_i in 1:stanli_N) {cfn}({cins}, stanli_i);")
    terms = " + ".join(
        f"{tfn}({', '.join(f'{a}[stanli_i]' for a in targs)})"
        for tfn, targs in fam["terms"])
    if fam["support"]:
        sfn, sargs = fam["support"]
        sins = ", ".join(f"{a}[stanli_i]" for a in sargs)
        body.append("  real stanli_oos = 0.0;")
        body.append("  for (stanli_i in 1:stanli_N) {")
        body.append(f"    if ({sfn}({sins}) < 0.0) stanli_oos = 1.0;")
        body.append("  }")
        body.append("  if (stanli_oos != 0.0) {")
        body.append("    target += negative_infinity();")
        body.append("  } else {")
        body.append(f"    for (stanli_i in 1:stanli_N) target += {terms};")
        body.append("  }")
    else:
        body.append(f"  for (stanli_i in 1:stanli_N) target += {terms};")
    stan = work / f"core_{fam['base']}.stan"
    stan.write_text(
        fam["functions"] + "\ndata {\n" + "\n".join(decls_d) +
        "\n}\nparameters {\n" + "\n".join(decls_p) +
        "\n}\nmodel {\n" + "\n".join(body) + "\n}\n")
    sexp = work / f"core_{fam['base']}.sexp"
    subprocess.run([str(tool), "--vectorize-loops", "off", "--output",
                    str(sexp), str(stan)], check=True)
    dj = work / f"core_{fam['base']}.json"
    d = {"stanli_N": n_elems}
    for a in args:
        if a in int_args:
            d[a] = (list(int_data[a]) if (int_data and a in int_data)
                    else [i % 2 for i in range(n_elems)])
    dj.write_text(json.dumps(d))
    text = subprocess.run([str(manifest), str(sexp), str(dj), "--program",
                           "--messages", "--cse-regroup", "--adj-cells",
                           "--stdlib-primitives"],
                          check=True, capture_output=True, text=True).stdout
    return core_cpp_printer.print_core_cpp(
        text, fn_name=fn_name or f"core_{fam['name']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build", type=pathlib.Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--core-printer", action="store_true",
                    help="Emit 1-to-1 StanLIR-Core C++ via core_cpp_printer.py")
    ap.add_argument("families", nargs="*", type=pathlib.Path)
    a = ap.parse_args()
    manifest = a.build.resolve() / "execution_manifest"
    table = read_table(manifest)
    # stdlib.stan is the Stan library that gen_stdlib_mir.py compiles to
    # portable MIR, not a density family.
    found = sorted(p for p in (REPO / "runtime" / "stdlib").glob("*.stan")
                   if p.name != "stdlib.stan")
    names = {p.stem for p in found} | {
        p.stem + sfx for p in found for sfx in ("_lpdf", "_lpmf")}
    for fn in table:
        if fn not in names:
            stem = re.sub(r'_(?:lpdf|lpmf)$', '', fn)
            die(f"{fn} is in the table but runtime/stdlib has no {stem}.stan")
    fams = [p.resolve() for p in a.families] or found
    full_run = not a.families
    bad = 0
    emitted_fams = []
    with tempfile.TemporaryDirectory() as tmp:
        env = (probe_tool(), manifest, pathlib.Path(tmp))
        if a.core_printer:
            for path in fams:
                fam = parse_source(path, table)
                print(emit_family_core(fam, env))
            return 0
        for path in fams:
            fam = parse_source(path, table)
            lowered = {}
            sup_box = []
            if not fam["inline_only"]:
                out = path.parent / "gen" / (path.stem + ".inc")
                text = emit_family(fam, env, lowered_out=lowered, sup_out=sup_box)
                if a.check:
                    if not out.is_file() or out.read_text() != text:
                        print(f"gen_stdlib: {out.relative_to(REPO)} is out of date; "
                              "run tools/stdlib_emit/gen_stdlib.py BUILD_DIR",
                              file=sys.stderr)
                        bad += 1
                else:
                    out.write_text(text)
                    print(f"wrote {out.relative_to(REPO)}")
            if full_run and not fam["bounds"]:
                all_terms = (1 << len(fam["terms"])) - 1
                fwd_ops = lowered[all_terms]["fwd"] if all_terms in lowered else []
                # Skip scalar inlining for heavy asymptotic bodies (> 45 forward ops,
                # e.g. lognormal_lcdf/lccdf's log_Phi_std series). Measured on
                # epinow2_estimate_secondary (122 scalar lognormal_lcdf calls):
                # raising the cutoff to 96 bloated IR 4.8x (3283 -> 15772 ops/run),
                # tripled prep time (19.5 -> 57.7 ms), and slowed JIT grad 1.26x.
                sup = sup_box[0] if sup_box else None
                emit_scalar = (
                    fam["name"].endswith(("_lpdf", "_lpmf")) or
                    len(fwd_ops) <= 45
                )

                emit_vec = (
                    fam["name"].endswith("_lpdf") or
                    fam["name"].endswith("_lpmf") or
                    (fam["name"].endswith(("_lcdf", "_lccdf")) and len(fwd_ops) <= 45)
                )
                if emit_scalar or emit_vec:
                    ibody = []
                    emit_family_inline_pair(fam, env, lowered, sup, ibody,
                                            emit_scalar, emit_vec)
                    emitted_fams.append((fam, ibody, emit_scalar, emit_vec))
        if full_run:
            iout = REPO / "runtime" / "stdlib" / "gen" / "stdlib_inline.inc"
            itext = emit_inline_file(emitted_fams)
            if a.check:
                if not iout.is_file() or iout.read_text() != itext:
                    print(f"gen_stdlib: {iout.relative_to(REPO)} is out of date; "
                          "run tools/stdlib_emit/gen_stdlib.py BUILD_DIR",
                          file=sys.stderr)
                    bad += 1
            else:
                iout.write_text(itext)
                print(f"wrote {iout.relative_to(REPO)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
