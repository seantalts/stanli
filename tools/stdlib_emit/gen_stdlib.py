#!/usr/bin/env python3
"""Emit the C++ of the Stan standard-library densities (runtime/stdlib).

    tools/stdlib_emit/gen_stdlib.py BUILD_DIR [--check] [FAMILY.stan ...]

Each runtime/stdlib/<family>.stan states a separable density as scalar term
functions of one element (see weibull.stan). For each term this builds a
probe model whose parameters are the term's arguments, lowers it with the
build's own pipeline (the embedded stanc's vectorize probe, then
`execution_manifest --program`: StanLIR passes and structural reverse AD),
and prints the term's forward and pullback as straight-line C++ that calls
the interpreter's op semantics (stanlir_semantics.hpp). The family's header
lines (@family, @args, @check, @support) give the rest of the kernel
(runtime/kernels/stdlib_density.hpp). The output, runtime/stdlib/gen/
<family>.inc, is committed; --check fails if it differs from what this
build would emit (the test_stdlib_generated ctest).
"""
import argparse
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[2]
VAL = re.compile(r'%(\d+):e(\d)r(\d)l\d+f(\d+)s\d+(?:\[(\d+(?:x\d+)*)\])?')
OPL = re.compile(r'^\s*(.*?)=\s*(\w+)\.(\d+) law=(\d+) flags=(\d+) aux=(\d+)'
                 r'(?: \((OP_\w+)\))?(.*)$')
CHECKS = {"finite": "check_finite", "positive_finite": "check_positive_finite",
          "positive": "check_positive", "nonnegative": "check_nonnegative",
          "not_nan": "check_not_nan"}
SUPPORT = {"nonnegative": "{x} < 0", "positive": "!({x} > 0)"}


def die(msg):
    sys.exit(f"gen_stdlib: {msg}")


def probe_tool():
    out = subprocess.check_output(
        ["bash", "-c", "source tools/stanc_embed/provenance.sh && stanc_embed_dir"],
        cwd=REPO, text=True).strip()
    return pathlib.Path(out) / "stanli-vectorize-probe"


def parse_family(path):
    text = path.read_text()
    head = {}
    checks, support = [], []
    for m in re.finditer(r'^// @(\w+) (.*)$', text, re.M):
        key, val = m.group(1), m.group(2).strip()
        if key == "check":
            a, kind, label = re.match(r'(\w+) (\w+) "(.*)"', val).groups()
            checks.append((a, kind, label))
        elif key == "support":
            support.append(val.split())
        else:
            head[key] = val
    name, opcode = head["family"].split()
    args = head["args"].split()
    funcs = text[text.index("functions {"):]
    terms = re.findall(r'real (\w+)\(([^)]*)\)', funcs)
    terms = [(t, [a.split()[-1] for a in sig.split(",")]) for t, sig in terms]
    return dict(name=name, opcode=opcode, args=args, checks=checks,
                support=support, terms=terms, functions=funcs)


def lower_term(fam, term, targs, tool, manifest, work):
    stan = work / f"{term}.stan"
    stan.write_text(fam["functions"] + "parameters {\n" +
                    "".join(f"  real {a};\n" for a in targs) +
                    "}\nmodel {\n  target += " + term + "(" + ", ".join(targs) +
                    ");\n}\n")
    sexp = work / f"{term}.sexp"
    subprocess.run([str(tool), "--vectorize-loops", "on", "--output", str(sexp),
                    str(stan)], check=True)
    data = work / "empty.json"
    data.write_text("{}")
    text = subprocess.run([str(manifest), str(sexp), str(data), "--program"],
                          check=True, capture_output=True, text=True).stdout
    return text[:text.find("program write_array")]


def fn_ops(lp, role):
    m = re.search(r'^function \d+ role=%d .*?\n(.*?)(?=^function |^site |^pool)'
                  % role, lp, re.S | re.M)
    if not m:
        die(f"no function of role {role}")
    ops = []
    for line in m.group(1).splitlines():
        o = OPL.match(line)
        if not o:
            continue
        outs = [int(v.group(1)) for v in VAL.finditer(o.group(1))]
        for v in VAL.finditer(o.group(1)):
            if v.group(5) or v.group(3) != "0":
                die(f"non-scalar value in a term: {line.strip()}")
        ops.append(dict(outs=outs, kind=o.group(2), sub=int(o.group(3)),
                        law=int(o.group(4)), aux=int(o.group(6)), opc=o.group(7),
                        ins=[int(x) for x in re.findall(r'%(\d+)', o.group(8))]))
    return ops


def lit(x):
    if x != x:
        return "std::numeric_limits<double>::quiet_NaN()"
    if x in (float("inf"), float("-inf")):
        return ("" if x > 0 else "-") + "std::numeric_limits<double>::infinity()"
    return float.hex(x)


def emit_term(fam, term, targs, lp):
    pool = [struct.unpack('>d', bytes.fromhex(h))[0]
            for h in re.search(r'^pool ?(.*)$', lp, re.M).group(1).split()]
    fwd, bwd = fn_ops(lp, 4), fn_ops(lp, 5)
    consts, argat, val = {}, {}, {}
    for op in fwd:
        if op["kind"] == "Const":
            consts[op["outs"][0]] = pool[op["aux"]]
    for op in fwd:
        if op["kind"] == "Extract" and op["ins"][0] == 0:
            k = int(consts[op["ins"][1]])
            argat[op["outs"][0]] = fam["args"].index(targs[k])
    if len(targs) == 1:
        # One parameter: %0 is the argument itself, not a vector of them.
        argat[0] = fam["args"].index(targs[0])
    V = lambda i: (lit(consts[i]) if i in consts else
                   f"x[{argat[i]}]" if i in argat else f"v{i}")
    body, decl, result = [], set(), None

    def value_op(op, V):
        # A pure op of values, in the forward or in the pullback; None if it
        # is not one.
        k, ins, o = op["kind"], op["ins"], (op["outs"][0] if op["outs"] else None)
        if k == "Const":
            return f"const double v{o} = {lit(pool[op['aux']])};"
        if k == "Unary":
            return (f"const double v{o} = ir::unary_value((ir::UnaryOp){op['sub']}, "
                    f"{op['aux']}u, {V(ins[0])});")
        if k == "Binary":
            return (f"const double v{o} = ir::binary_value((ir::BinaryOp){op['sub']}, "
                    f"{V(ins[0])}, {V(ins[1])});")
        if k == "Ternary" and op["sub"] == 0:
            a, b, c = (V(i) for i in ins)
            if op["aux"] & 1:
                # A multiply-add that the passes contracted: two roundings
                # here on every platform. Fusing it would call libm's fma in
                # the baseline x86-64 build; the library's StanLIR, once
                # inlined, must be lowered without contraction to match.
                a = f"-({a})" if op["aux"] & 2 else a
                c = f"-({c})" if op["aux"] & 4 else c
                return f"const double v{o} = ({a}) * ({b}) + ({c});"
            return f"const double v{o} = std::fma({a}, {b}, {c});"
        return None
    for op in fwd:
        k, ins = op["kind"], op["ins"]
        if k == "Const" or (k == "Extract" and ins[0] == 0):
            continue
        if k == "TargetAdd":
            result = V(ins[0])
            continue
        line = value_op(op, V)
        if line is None:
            die(f"{term}: unsupported forward op {k}")
        body.append(line)
    adj = lambda i: f"a{i}"
    grad, reads = [], {}

    def cell(i):
        if i in argat:
            return f"g[{argat[i]}]"
        decl.add(i)
        return f"a{i}"
    for op in bwd:
        k, ins, sub = op["kind"], op["ins"], op["sub"]
        if k == "AdjRead":
            reads[op["outs"][0]] = ins[0]
            continue
        # Values that the pullback computes (seed times a primal, ...).
        line = value_op(op, lambda i: cell(reads[i]) if i in reads else V(i))
        if line is not None:
            grad.append(line)
            continue
        if k != "AdjAccum":
            die(f"{term}: unsupported pullback op {k}")
        T = lambda i: cell(reads[i]) if i in reads else V(i)
        if sub == 7:                          # Lp: the seed
            grad.append(f"{cell(ins[0])} += 1.0;")
        elif sub == 2:                        # Index into the parameters
            # The element's cell already is g[k]: the pullback added to it.
            if reads.get(ins[1]) not in argat:
                grad.append(f"g[{fam['args'].index(targs[int(consts[ins[2]])])}] += "
                            f"{T(ins[1])};")
        elif sub == 9:                        # UnaryRule (dst, x, y, seed)
            dst, x, y, seed = ins
            grad.append(f"ir::unary_pullback((ir::UnaryOp){op['aux'] & 0xFFFF}, "
                        f"{op['aux'] >> 16}u, {V(x)}, {V(y)}, {T(seed)}, {cell(dst)});")
        elif sub == 10:                       # BinaryRule (da, db, a, b, y, seed)
            da, db, a, b, y, seed = ins
            ca = cell(da) if (op["aux"] >> 16) & 1 else "sink"
            cb = cell(db) if (op["aux"] >> 17) & 1 else "sink"
            grad.append(f"ir::binary_pullback((ir::BinaryOp){op['aux'] & 0xFFFF}, "
                        f"{op['law']}, {V(a)}, {V(b)}, {V(y)}, {T(seed)}, {ca}, {cb});")
        elif sub == 11:                       # TernaryRule, Fma
            da, db, dc, a, b, c, y, seed = ins
            aux = op["aux"]
            s = "-=" if aux & (1 << 19) else "+="
            t = T(seed)
            if (aux >> 16) & 1:
                grad.append(f"{cell(da)} {s} {t} * {V(b)};")
            if (aux >> 17) & 1:
                grad.append(f"{cell(db)} {s} {t} * {V(a)};")
            if (aux >> 18) & 1:
                grad.append(f"{cell(dc)} {'-=' if aux & (1 << 20) else '+='} {t};")
        else:
            die(f"{term}: unsupported AdjAccum mode {sub}")
    out = [f"  // {term}({', '.join(targs)})",
           "  template <bool kGrad>",
           f"  static double {term}(const double* x, double* g) {{"]
    out += ["    " + b for b in body]
    out.append("    if constexpr (kGrad) {")
    if any("sink" in g_ for g_ in grad):
        out.append("      double sink = 0.0;")
    for i in sorted(decl):
        out.append(f"      double a{i} = 0.0;")
    out += ["      " + g_ for g_ in grad]
    out.append("    } else {")
    out.append("      (void)g;")
    out.append("    }")
    out.append(f"    return {result};")
    out.append("  }")
    return out


def emit_family(path, tool, manifest):
    fam = parse_family(path)
    args = fam["args"]
    L = [f"// Generated by tools/stdlib_emit/gen_stdlib.py from runtime/stdlib/{path.name}.",
         "// Do not edit; edit the .stan file and run the tool.",
         f"struct {fam['name']}_family {{",
         f"  static constexpr const char* kName = \"{fam['name']}\";",
         f"  static constexpr uint16_t kOpcode = {fam['opcode']};",
         f"  static constexpr int kArgs = {len(args)};",
         f"  static constexpr int kTerms = {len(fam['terms'])};"]
    masks = [sum(1 << args.index(a) for a in t[1]) for t in fam["terms"]]
    L.append("  // The arguments that each term reads, as bits of the family's.")
    L.append(f"  static constexpr unsigned kTermArgs[{len(masks)}] = {{"
             + ", ".join(hex(m) for m in masks) + "};")
    L.append("  // Stan Math's argument checks, in its order.")
    L.append("  static void check(const ArgView* a) {")
    for a, kind, label in fam["checks"]:
        k = args.index(a)
        L.append(f"    if (a[{k}].len == 1)")
        L.append(f"      stan::math::{CHECKS[kind]}(kName, \"{label}\", a[{k}].data[0]);")
        L.append("    else")
        L.append(f"      stan::math::{CHECKS[kind]}(kName, \"{label}\", a[{k}].vec());")
    L.append("  }")
    L.append("  // The same checks on one element's arguments (the elementwise mode).")
    L.append("  static void check_element(const double* x) {")
    for a, kind, label in fam["checks"]:
        L.append(f"    stan::math::{CHECKS[kind]}(kName, \"{label}\", x[{args.index(a)}]);")
    L.append("  }")
    L.append("  // Elements outside the support make the density -inf.")
    L.append("  static bool outside_support(const double* x) {")
    conds = [SUPPORT[kind].format(x=f"x[{args.index(a)}]") for a, kind in fam["support"]]
    L.append("    return " + (" || ".join(conds) if conds else "false") + ";")
    L.append("  }")
    # The sets of terms that a call keeps: all of them, or with propto the
    # terms that read an autodiff argument, for every activity mask.
    keeps = set()
    for active in range(1 << len(args)):
        keeps.add((1 << len(masks)) - 1)
        keeps.add(sum(1 << t for t, m in enumerate(masks) if m & active))
    keeps = sorted(k for k in keeps if k)
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        for keep in keeps:
            # One function per kept set: the terms of one element, summed in
            # order and lowered together, so the pipeline shares what the
            # terms have in common and the pullback combines every path to
            # an argument within the element.
            name = f"{fam['name']}_element_{keep}"
            calls = [f"{t}({', '.join(ta)})" for k, (t, ta) in enumerate(fam["terms"])
                     if (keep >> k) & 1]
            elem = (f"  real {name}({', '.join('real ' + a for a in args)}) {{\n"
                    f"    return {' + '.join(calls) if calls else '0'};\n  }}\n")
            fam2 = dict(fam, functions=fam["functions"].rstrip()[:-1] + elem + "}\n")
            L += emit_term(fam2, name, args,
                           lower_term(fam2, name, args, tool, manifest, work))
    L.append("  // The kept terms of one element at x, partials added into g.")
    L.append("  template <bool kGrad>")
    L.append("  static double element(unsigned keep, const double* x, double* g) {")
    L.append("    switch (keep) {")
    for keep in keeps:
        L.append(f"      case {keep}u:")
        L.append(f"        return {fam['name']}_element_{keep}<kGrad>(x, g);")
    L.append("    }")
    L.append("    return 0.0;")
    L.append("  }")
    L.append("};")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build", type=pathlib.Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("families", nargs="*", type=pathlib.Path)
    a = ap.parse_args()
    tool, manifest = probe_tool(), a.build.resolve() / "execution_manifest"
    fams = a.families or sorted((REPO / "runtime" / "stdlib").glob("*.stan"))
    bad = 0
    for path in fams:
        path = path.resolve()
        out = path.parent / "gen" / (path.stem + ".inc")
        text = emit_family(path, tool, manifest)
        if a.check:
            if not out.is_file() or out.read_text() != text:
                print(f"gen_stdlib: {out.relative_to(REPO)} is out of date; run "
                      f"tools/stdlib_emit/gen_stdlib.py BUILD_DIR", file=sys.stderr)
                bad += 1
        else:
            out.write_text(text)
            print(f"wrote {out.relative_to(REPO)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
