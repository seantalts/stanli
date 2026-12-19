#!/usr/bin/env python3
"""Vocabulary census of the corpus MIR: functions, densities, constraints.

  tools/hp/census.py deps/posteriordb --out census.json

The MIR comes from stanli-compile --passes none (common.pinned_compiler());
--stanc names another stanli-compile executable, which is not checked against
the pins.
"""
import argparse
import collections
import concurrent.futures
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from corpus_inventory import corpus_cases  # noqa: E402
from common import mir_text, pinned_compiler  # noqa: E402
from portable_mir import decode_program, iter_stmt_exprs, walk_stmt  # noqa: E402

SECTIONS = ("prepare_data", "log_prob", "generate_quantities")
PROB = re.compile(r"_(lpdf|lpmf|lupdf|lupmf|cdf|lcdf|lccdf)$")


def norm(name):
    return re.sub(r"_lu(p[dm]f)$", r"_l\1", name)


def scan(stmts):
    funcs, cons, stmts_count = collections.Counter(), collections.Counter(), collections.Counter()
    for top in stmts:
        for s in walk_stmt(top):
            stmts_count[s.kind] += 1
            if s.read_transform is not None:
                cons[s.read_transform.kind] += 1
            if s.kind == "NRFunApp":
                if s.fn_lib == "StanLib":
                    funcs[s.fn_name] += 1
                elif s.fn_lib == "UserDefined":
                    funcs["user:" + s.fn_name] += 1
            for e in iter_stmt_exprs(s):
                if e.kind == "FunApp":
                    if e.fn_lib == "StanLib":
                        funcs[e.name] += 1
                    elif e.fn_lib == "UserDefined":
                        funcs["user:" + e.name] += 1
    return funcs, cons, stmts_count


def one(case, compiler):
    try:
        prog = decode_program(mir_text(pathlib.Path(case.source).read_bytes(), compiler))
    except (RuntimeError, ValueError):
        return case.name, None
    out = {}
    for s in SECTIONS:
        out[s] = scan(getattr(prog, s))
    fn_stmts = [s for fd in prog.fun_defs for s in fd.body]
    out["functions_block"] = scan(fn_stmts)
    return case.name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdb", type=pathlib.Path)
    ap.add_argument("--stanc", type=pathlib.Path)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    cases = corpus_cases(a.pdb, "all", include_language=True)
    compiler = a.stanc.resolve() if a.stanc else pinned_compiler()
    rows = {}
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        futs = [pool.submit(one, c, compiler) for c in cases.values()]
        for f in futs:
            name, out = f.result()
            rows[name] = out
    dump = {}
    for name, out in rows.items():
        if out is None:
            dump[name] = None
            continue
        dump[name] = {s: {"funcs": dict(f), "constrain": dict(c), "stmts": dict(t)}
                      for s, (f, c, t) in out.items()}
    a.out.write_text(json.dumps({"collection": {n: c.collection for n, c in cases.items()},
                                 "models": dump}))
    print(len(cases), "models,", sum(v is None for v in dump.values()), "failed")


if __name__ == "__main__":
    main()
