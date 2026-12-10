#!/usr/bin/env python3
"""Print, compare and take interpreter op profiles (bench_grad --profile).

  profile_report.py run MODEL [--bench build-rel/bench_grad] [--evals N]
                    [--out FILE] [--fast-math]
  profile_report.py show PROFILE.jsonl [--top N] [--role ROLE]
  profile_report.py diff BASE.jsonl CAND.jsonl [--top N] [--role ROLE]

run profiles a corpus model (any name in tools/corpus_inventory.py) or a
tests/fixtures/NAME.stan at its reference point: it compiles the source with
the vectorize probe, as the corpus benchmark does, takes the first point of
the model's reference run from the benchmark points file (the fixed first
point when there is none), runs `bench_grad MIR DATA --profile` and prints
its report. show prints the main tables of a saved profile. diff compares two
profiles of the same model function by function and op key by op key (kind,
sub-op or kernel), sorted by the change in self time: the tool for finding
what a regression added. Counts and times are per run of the function.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict

REPO = pathlib.Path(__file__).resolve().parent.parent
STAGES = ("build", "data", "grad")


def load(path):
    """{(program, program_id, role): {"fn": line, "ops": [...], "loops": [...]}}"""
    fns = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["program"], row["program_id"], row["role"])
            if row["type"] == "function":
                fns[key] = {"fn": row, "ops": [], "loops": []}
            elif row["type"] == "op":
                fns[key]["ops"].append(row)
            elif row["type"] == "loop":
                fns[key]["loops"].append(row)
    return fns


def by_key(ops):
    keyed = defaultdict(lambda: defaultdict(float))
    for op in ops:
        k = keyed[op["key"]]
        for field in ("count", "self_ns", "incl_ns", "elems", "push_f64", "pop_f64"):
            k[field] += op[field]
    return keyed


def name(key):
    program, program_id, role = key
    return f"{program} p{program_id} {role}"


def show(fns, top, role=None):
    for key, f in fns.items():
        if role and key[2] != role:
            continue
        fn = f["fn"]
        runs = max(fn["runs"], 1)
        total = max(fn["ns"], 1e-9)
        ops = sum(op["count"] for op in f["ops"])
        print(f"{name(key)} (fn {fn['fn']}): {fn['runs']} runs, "
              f"{fn['ns'] / runs / 1e3:.3f} us/run, {ops / runs:.1f} ops/run")
        head = (f"{'count/run':>11} {'self us/run':>11} {'share':>6} "
                f"{'elems/run':>11} {'f64 push':>9} {'f64 pop':>9}")
        print(f"  {'by key':36} {head}")

        def cells(r):
            return (f"{r['count'] / runs:11.1f} {r['self_ns'] / runs / 1e3:11.3f} "
                    f"{100 * r['self_ns'] / total:5.1f}% {r['elems'] / runs:11.0f} "
                    f"{r['push_f64'] / runs:9.1f} {r['pop_f64'] / runs:9.1f}")

        keyed = sorted(by_key(f["ops"]).items(), key=lambda kv: -kv[1]["self_ns"])
        for k, r in keyed[:top]:
            print(f"  {k[:36]:36} {cells(r)}")
        staged = fn["has_stage"]

        def op_head(op):
            loop = f"L{op['loop']}" if op["loop"] >= 0 else "-"
            h = f"  {op['key'][:26]:26} {op['op']:6} {loop + '@' + str(op['depth']):>10}"
            if staged:
                stage = (f"{STAGES[op['stage']]}@{op['stage_depth']}"
                         if op["stage"] >= 0 else "-")
                h += f" {stage:8}"
            return h

        by_self = sorted(f["ops"], key=lambda o: -o["self_ns"])
        print(f"  {'top ops':26} {'op':>6} {'loop':>10}{' stage   ' if staged else ''} {head}")
        for op in by_self[:top]:
            print(f"{op_head(op)} {cells(op)}")
        if f["loops"]:
            parent = {l["op"]: l["parent"] for l in f["loops"]}

            def inside(op, loop):
                up = op["loop"]
                while up >= 0:
                    if up == loop:
                        return True
                    up = parent.get(up, -1)
                return False

            print(f"  {'loops':10} {'depth':>5} {'parent':>8} {'runs/run':>10} "
                  f"{'trips/run':>11} {'ops/run':>11} {'incl us/run':>11} {'share':>6}  "
                  "top keys inside (self us/run)")
            for l in sorted(f["loops"], key=lambda l: -l["incl_ns"])[:top]:
                within = sorted(by_key([o for o in f["ops"] if inside(o, l["op"])]).items(),
                                key=lambda kv: -kv[1]["self_ns"])[:3]
                keys = ", ".join(f"{k} {r['self_ns'] / runs / 1e3:.3f}" for k, r in within)
                par = f"L{l['parent']}" if l["parent"] >= 0 else "-"
                print(f"  {'L' + str(l['op']):10} {l['depth']:5} {par:>8} "
                      f"{l['runs'] / runs:10.1f} {l['trips'] / runs:11.1f} "
                      f"{l['ops'] / runs:11.1f} {l['incl_ns'] / runs / 1e3:11.3f} "
                      f"{100 * l['incl_ns'] / total:5.1f}%  {keys}")
        if staged:
            for what, rows in (
                    ("data-stage ops (build or data) at gradient rate",
                     [o for o in by_self if 0 <= o["stage"] <= 1]),
                    ("ops in a loop deeper than their stage's",
                     [o for o in by_self if o["stage"] >= 0 and o["depth"] > o["stage_depth"]])):
                ns = sum(o["self_ns"] for o in rows)
                print(f"  {what}: {sum(o['count'] for o in rows) / runs:.1f} ops/run, "
                      f"{ns / runs / 1e3:.3f} us/run ({100 * ns / total:.1f}%)")
                for op in rows[:top]:
                    print(f"{op_head(op)} {cells(op)}")
        print()


def diff(base, cand, top, role=None):
    for key in list(base) + [k for k in cand if k not in base]:
        if role and key[2] != role:
            continue
        b, c = base.get(key), cand.get(key)
        if not b or not c:
            side = "base" if b else "candidate"
            f = b or c
            print(f"{name(key)}: only in the {side}, "
                  f"{f['fn']['ns'] / max(f['fn']['runs'], 1) / 1e3:.3f} us/run\n")
            continue
        br, cr = max(b["fn"]["runs"], 1), max(c["fn"]["runs"], 1)
        bt, ct = b["fn"]["ns"] / br, c["fn"]["ns"] / cr
        speed = f"{bt / ct:.2f}x faster" if ct <= bt else f"{ct / bt:.2f}x slower"
        print(f"{name(key)}: base {bt / 1e3:.3f} us/run, candidate {ct / 1e3:.3f} "
              f"us/run ({speed})")
        bk, ck = by_key(b["ops"]), by_key(c["ops"])
        rows = []
        for k in set(bk) | set(ck):
            x, y = bk.get(k, {}), ck.get(k, {})
            rows.append((k, x.get("count", 0) / br, y.get("count", 0) / cr,
                         x.get("self_ns", 0) / br, y.get("self_ns", 0) / cr,
                         x.get("elems", 0) / br, y.get("elems", 0) / cr))
        rows.sort(key=lambda r: -abs(r[4] - r[3]))
        print(f"  {'key':36} {'base count':>11} {'cand count':>11} {'base us':>9} "
              f"{'cand us':>9} {'delta us':>9} {'base elems':>11} {'cand elems':>11}")
        for k, bc, cc, bs, cs, be, ce in rows[:top]:
            print(f"  {k[:36]:36} {bc:11.1f} {cc:11.1f} {bs / 1e3:9.3f} {cs / 1e3:9.3f} "
                  f"{(cs - bs) / 1e3:+9.3f} {be:11.0f} {ce:11.0f}")
        print()


def resolve(model, work):
    """The model's source, data and reference point file (or None)."""
    sys.path.insert(0, str(REPO / "tools"))
    import benchmark_points
    from corpus_inventory import corpus_cases, materialize_data
    cases = corpus_cases(REPO / "deps" / "posteriordb", "all")
    if model in cases:
        case = cases[model]
        stan = pathlib.Path(case.source)
        data = pathlib.Path(materialize_data(case, work))
    else:
        stan = REPO / "tests" / "fixtures" / f"{model}.stan"
        if not stan.is_file():
            sys.exit(f"profile_report: unknown model {model!r}: not in the corpus "
                     f"inventory and no tests/fixtures/{model}.stan")
        data = stan.with_suffix(".json")
        if not data.is_file():
            data = work / f"{model}_empty.json"
            data.write_text("{}")
    points = None
    try:
        doc = benchmark_points.load(benchmark_points.DEFAULT_PATH)
        entry = benchmark_points.entry_for(doc, model, benchmark_points.sha256(stan),
                                           benchmark_points.sha256(data))
        vectors = benchmark_points.points_of(entry)
    except Exception:  # no entry, or one for another source or data
        vectors = None
    if vectors:
        points = work / f"{model}.points.json"
        points.write_text(json.dumps(vectors[:1]))
    return stan, data, points


def run(args):
    sys.path.insert(0, str(REPO / "tools"))
    import toolchain
    work = pathlib.Path(tempfile.mkdtemp(prefix="profile-"))
    try:
        stan, data, points = resolve(args.model, work)
        src = work / f"{args.model}.stan"
        shutil.copyfile(stan, src)
        mir = work / f"{args.model}.mir"
        fast = ["--fast-math"] if args.fast_math else []
        subprocess.run([str(toolchain.vectorize_probe()), "--vectorize-loops", "on", *fast,
                        "--output", str(mir), str(src)], check=True)
        out = pathlib.Path(args.out) if args.out else work / "profile.jsonl"
        cmd = [str(args.bench), str(mir), str(data)]
        if args.evals:
            cmd.append(str(args.evals))
        cmd += ["--profile", "--profile-out", str(out), *fast]
        if points:
            cmd += ["--points-file", str(points)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("STANLI_")}
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit(f"profile_report: {' '.join(cmd)} failed:\n{p.stderr}")
        point = "the reference run's first point" if points else "the fixed first point"
        print(f"{args.model} at {point}")
        # bench_grad's report: the tables of show, and the tape, adjoint,
        # compensation and stage summaries.
        print(p.stderr, end="")
        if args.out:
            print(f"profile written to {out}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("model")
    r.add_argument("--bench", type=pathlib.Path, default=REPO / "build-rel" / "bench_grad")
    r.add_argument("--evals", type=int, help="gradients to profile (default: 0.25 s)")
    r.add_argument("--out", help="keep the JSON lines here")
    r.add_argument("--fast-math", action="store_true")
    s = sub.add_parser("show")
    s.add_argument("profile")
    d = sub.add_parser("diff")
    d.add_argument("base")
    d.add_argument("cand")
    for p in (s, d):
        p.add_argument("--top", type=int, default=12)
        p.add_argument("--role", help="forward, reverse, values or write_array")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args)
    elif args.cmd == "show":
        show(load(args.profile), args.top, args.role)
    else:
        diff(load(args.base), load(args.cand), args.top, args.role)


if __name__ == "__main__":
    main()
