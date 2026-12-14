#!/usr/bin/env python3
"""Summarize a directory of hp_eval.py JSON files as markdown tables.

  tools/hp/report.py DIR [--top 25]
"""
import argparse
import json
import pathlib
import sys

if __package__:
    from . import metrics
    from .. import numerical_gates
else:
    for _dir in (pathlib.Path(__file__).resolve().parent,
                 pathlib.Path(__file__).resolve().parent.parent):
        if str(_dir) not in sys.path:
            sys.path.insert(0, str(_dir))
    import metrics  # noqa: E402
    import numerical_gates  # noqa: E402

ARMS = ("cmdstan", "default")
DIAGNOSIS = numerical_gates.HP_DIAGNOSIS
EXCLUDED = numerical_gates.HP_EXCLUDED


def load(d):
    out = {}
    for p in sorted(pathlib.Path(d).glob("*.json")):
        r = json.loads(p.read_text())
        out[r["model"]] = r
    return out


def arm_max(res, arm, key):
    xs, rej = [], 0
    for pt, o in res.get("points", {}).items():
        if (res["model"], pt, key) in EXCLUDED:
            continue
        a = o.get("arms", {}).get(arm)
        if a is None:
            continue
        if a.get("rejected"):
            rej += 1
        elif key in a:
            xs.append(a[key])
    return (max(xs) if xs else None), rej


def scored(res):
    return [o for o in res.get("points", {}).values() if "arms" in o]


def summarize(results):
    rows = {}
    for m, r in results.items():
        row = {"model": m, "n": r.get("n"), "error": r.get("error")}
        sp = scored(r)
        row["points"] = len(sp)
        row["method"] = sorted({o.get("method") for o in sp if o.get("method")})
        for a in ARMS:
            for k in ("lp", "grad"):
                row[a, k], row[a, "rej"] = arm_max(r, a, k)
        row["rej_parity"] = sum(
            1 for o in sp if o["arms"].get("cmdstan", {}).get("rejected") != o["arms"].get("default", {}).get("rejected"))
        diffs = [o["lp_dps_diff"] for o in sp if "lp_dps_diff" in o]
        row["dps_diff"] = max(diffs) if diffs else None
        errs = lambda a: [x for x in (row[a, "lp"], row[a, "grad"]) if x is not None]
        row["validity"] = metrics.validity(errs("cmdstan"), errs("default"), m in numerical_gates.ILL_CONDITIONED) if sp else "unscored"
        rows[m] = row
    return rows


def fmt(x):
    return "-" if x is None else "%.2e" % x


def dist(xs):
    xs = [x for x in xs if x is not None]
    return [metrics.percentile(xs, q) for q in (50, 90, 99, 100)]


def table(head, body):
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join("---" for _ in head) + "|")
    for b in body:
        print("| " + " | ".join(str(c) for c in b) + " |")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    results = load(args.dir)
    rows = summarize(results)
    all_models = [l.strip() for l in open(pathlib.Path(args.dir).parent / "models.txt")] if (pathlib.Path(args.dir).parent / "models.txt").exists() else list(rows)

    print("## Coverage\n")
    unc = [(m, results[m].get("error", "no scored point") if m in results else "not run") for m in all_models
           if m not in rows or rows[m]["validity"] == "unscored"]
    cov = [m for m in rows if m not in dict(unc)]
    print("%d models in the corpus, %d scored, %d not.\n" % (len(all_models), len(cov), len(all_models) - len(cov)))
    table(["model", "reason"], [(m, str(e)[:110]) for m, e in unc])
    meth = {}
    for m in cov:
        for k in rows[m]["method"]:
            meth[k] = meth.get(k, 0) + 1
    print("Gradient reference: %s.\n" % ", ".join("%s %d models" % kv for kv in sorted(meth.items())))

    print("## Validity gate\n")
    counts = {}
    for m in cov:
        counts[rows[m]["validity"]] = counts.get(rows[m]["validity"], 0) + 1
    print(", ".join("%s %d" % kv for kv in sorted(counts.items())) + ".\n")
    bad = [rows[m] for m in cov if rows[m]["validity"] != "valid"]
    table(["model", "n", "status", "cmdstan lp", "cmdstan grad", "default lp", "default grad", "lp dps diff", "cause"],
          [(b["model"], b["n"], b["validity"], fmt(b["cmdstan", "lp"]), fmt(b["cmdstan", "grad"]),
            fmt(b["default", "lp"]), fmt(b["default", "grad"]),
            fmt(b["dps_diff"]), DIAGNOSIS.get(b["model"], "")) for b in sorted(bad, key=lambda b: b["model"])])

    valid = [rows[m] for m in cov if rows[m]["validity"] == "valid"]
    print("## Error distribution over %d valid models (max over points)\n" % len(valid))
    body = []
    for a in ARMS:
        for k in ("lp", "grad"):
            body.append([a, k] + [fmt(x) for x in dist([r[a, k] for r in valid])])
    table(["arm", "quantity", "median", "p90", "p99", "max"], body)

    par = [r for r in rows.values() if r["rej_parity"]]
    print("## Rejection parity breaks: %d models\n" % len(par))
    table(["model", "points differing"], [(r["model"], r["rej_parity"]) for r in par])


if __name__ == "__main__":
    main()
