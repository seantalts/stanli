#!/usr/bin/env python3
"""Score the true values of tests/ulp_ledger.json, and refresh them.

  tools/hp/ledger_accuracy.py [HP_DIR] [--check BIN] [--only MODEL ...]
      [--switch NAME ...] [--fast-math] [--json OUT]
      [--census] [--write-true-values] [--add-true-values]

With no mode, the script runs stanli_check at the points of each entry in
the ledger's true_values for the main corpus, and reports the value of the
entry that is farthest from its stored true value: how many ULPs of the
stored scale stanli and CmdStan are from it, and whether stanli is over the
entry's bound on this platform (OVER). It needs no HP_DIR.

HP_DIR holds hp_eval.py results (one MODEL.json per model, with full
finite-difference gradients, and with --wa for write_array values).

--census scores every value of the --only models at every point, against
HP_DIR, and counts how often stanli is closer to the true value than
CmdStan.

--write-true-values refreshes the existing true values of the main corpus
(TESTING.md, "True values") from HP_DIR: each entry keeps the values that it
lists, gets their 80-digit values again, and a bound that is the largest
distance of stanli from them over the points. A refresh never raises a
bound. It keeps the bounds that
other platforms measured (platform_bounds). An entry that cannot be
refreshed keeps what it had, and the run prints why. It adds no entries.

--add-true-values adds true values from HP_DIR for the values of the --only
models of the main corpus that have none: lp, the gradient entries that the
run has (all of them from a full finite difference, else the coordinates of
--grad-index and --coord-sample), and the write_array columns of a --wa run.
A value gets its true value at the points where stanli passes the default
contract against it; the run prints every value and point that it leaves
out, and why.

--switch NAME runs stanli_check once more per name with STANLI_NAME=1 set
(for example NO_REROLL, REGION_MAP=0 for a switch that needs a value, or
NO_REROLL+NO_PARTITION for several at once), and adds a column per switch.
--only limits the run to the named models.
"""
import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
from decimal import Decimal
from fractions import Fraction

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import contract  # noqa: E402
import metrics  # noqa: E402
from common import REPO, load_case, v  # noqa: E402


def run(check, stan, dj, pt, env_extra, fast):
    """lp and gradient, followed by {column: value} of the write_array row
    (None if it failed), or None if the run failed."""
    env = dict(os.environ)
    env.update(env_extra)
    cmd = [check, str(stan), str(dj), "--point", str(pt), "--wa-values"]
    if fast:
        cmd.append("--fast-math")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
    got = v.parse_status(p.stdout)
    if not got or got[0] != "OK":
        return None
    row = v.parse_wa(p.stdout)
    wa = dict(zip(row[0].split(","), [float(x) for x in row[1]])) if row else None
    return [float(x) for x in got[1:]] + [wa]


def wa_ref(rp):
    """{column: CmdStan value} of a recorded point, or {}."""
    if "wa" not in rp:
        return {}
    return dict(zip(rp["wa"]["names"].split(","), [float(x) for x in rp["wa"]["values"]]))


def wa_truth(h, column):
    w = h.get("wa") if h else None
    if not w or column not in w["names"]:
        return None
    return metrics.exact(w["values"][w["names"].index(column)])


def truth(h, i):
    if i == 0:
        return Fraction(Decimal(h["lp"])) if "lp" in h else None
    if h.get("method") == "fd" and "grad" in h:
        return Fraction(Decimal(h["grad"][i - 1]))
    if str(i) in h.get("grad_coord", {}):
        return Fraction(Decimal(h["grad_coord"][str(i)]))
    return None


def score(p, i, sc, rv, gv, h):
    """Distances of CmdStan and stanli from the truth at (p, i), in ULPs of the scale."""
    t = truth(h, i) if h else None
    if t is None or gv is None or not sc:
        return None
    return {"point": p, "index": i, "cmdstan": metrics.ulps_from_truth(rv[i], t, sc),
            "stanli": metrics.ulps_from_truth(gv[i], t, sc),
            "same_as_cmdstan": gv[i] == rv[i]}


ZERO_SCALE = "the scale is 0"


def true_value(name, hpt, rv, cw):
    """(decimal string, scale) of one value at one point, or (None, why)."""
    if hpt is None or "lp" not in hpt:
        return None, (hpt or {}).get("skipped") or "no 80-digit value at a point"
    if name == "lp":
        text, scale = hpt["lp"], abs(rv[0])
    elif name.startswith("grad["):
        coord = hpt.get("grad_coord", {}).get(name[5:-1])
        if coord is not None:
            text = coord
        elif hpt.get("method") != "fd" or "grad" not in hpt:
            return None, hpt.get("grad_skipped") or "directional derivatives only"
        else:
            text = hpt["grad"][int(name[5:-1]) - 1]
        scale = max([abs(x) for x in rv[1:] if math.isfinite(x)] or [0.0])
    else:
        column = name[3:]
        w = hpt.get("wa")
        if not w or column not in w["names"]:
            var = column.split(".")[0].split(":")[0]
            refused = hpt.get("wa_refused", {})
            return None, ("depends on " + refused[var] if var in refused else
                          hpt.get("wa_error") or "no 80-digit write_array")
        text = w["values"][w["names"].index(column)]
        scale = abs(cw.get(column, 0.0))
    t = metrics.exact(text)
    if t is None:
        return None, "the true value is not finite"
    if not math.isfinite(scale):
        return None, "the scale is not finite"
    if scale == 0 and t != 0 and not name.startswith("grad["):
        # CmdStan's value is exactly 0 and the true value is not, as where
        # lb + (ub - lb) * inv_logit(x) cancels: the true value's own size
        # is the scale. Like CmdStan's value, it does not depend on stanli.
        scale = abs(float(t))
    if scale == 0:
        return None, ZERO_SCALE
    return (text, float(scale)), None


def stanli_value(name, gv):
    if gv is None:
        return None
    if name.startswith("wa "):
        return (gv[-1] or {}).get(name[3:])
    return gv[0 if name == "lp" else int(name[5:-1])]


def cmdstan_value(name, rv, cw):
    return cw.get(name[3:]) if name.startswith("wa ") else rv[0 if name == "lp" else int(name[5:-1])]


# Models, or values of a model, that get no true value, each with the
# reason. --write-true-values does not refresh their entries. A model
# maps to one reason for all its values, or to {label: reason}, where a label
# that ends in "*" stands for every label that starts with the rest.
_CH14 = ("the gradient goes through the inverse of a 151 x 151 covariance, and "
         "its distance from the true value changes with the machine: one value "
         "measured at 8 scaled ULP on one Mac was 15 on Linux x86-64, and another "
         "measured at 12 was 16 on a second Mac and 28 on Linux aarch64")
NO_TRUE_VALUE = {
    "ch14_m14_10": _CH14,
    "ch14_m14_11": _CH14,
    "hmm_gaussian": {
        "wa *": "the forward recursion works on unnormalised log values, so "
                "outputs near 1e-16 keep few digits: both engines are tens of "
                "thousands of ULP from the true value, and one rounding of an "
                "input moves them by that much"},
}


def no_true_value(model, label):
    """Why `label` of `model` gets no true value, or None."""
    why = NO_TRUE_VALUE.get(model)
    if why is None or isinstance(why, str):
        return why
    for key, reason in why.items():
        if key == label or (key.endswith("*") and label.startswith(key[:-1])):
            return reason
    return None


def truth_entry(model, label, old, h, ref, got):
    """(refreshed true-value entry, None) for one entry of the ledger's
    true_values, or (None, why).

    The entry keeps the values that `old` lists at each point. Each gets its
    80-digit value and scale from h again, and the bound is the largest
    distance of stanli from them. A refresh never raises a bound: an entry
    where stanli is farther from a true value than the old bound, or more
    than 5 scaled ULP farther from it than CmdStan, is not refreshed.
    """
    excluded = no_true_value(model, label)
    if excluded is not None:
        return None, excluded
    if h is None:
        return None, "no 80-digit run"
    if h.get("error"):
        return None, h["error"][:80]
    points, dist = {}, {}
    for ps, names in sorted(old["points"].items()):
        rp = ref["points"].get(ps, {})
        if not rp.get("values"):
            return None, "CmdStan rejects point %s" % ps
        p = int(ps)
        rv = [float(x) for x in rp["values"]]
        cw = wa_ref(rp)
        for name in sorted(names):
            stored, missing = true_value(name, h.get("points", {}).get(ps), rv, cw)
            if stored is None:
                return None, "%s at point %d: %s" % (name, p, missing)
            x = stanli_value(name, got.get(p))
            if x is None:
                return None, "stanli gave no value"
            t = metrics.exact(stored[0])
            dist[p, name] = (metrics.ulps_from_truth(x, t, stored[1]),
                             metrics.ulps_from_truth(cmdstan_value(name, rv, cw), t, stored[1]))
            points.setdefault(ps, {})[name] = {"value": stored[0], "scale": stored[1]}
    for (p, n), (ds, dc) in sorted(dist.items()):
        if ds > dc + 5.0:
            return None, ("stanli is worse than CmdStan at point %d (%s: stanli %.1f vs "
                          "CmdStan %.1f scaled ULP from truth)" % (p, n, ds, dc))
    bound = math.ceil(max(d[0] for d in dist.values()))
    if bound > old["bound"]:
        return None, ("stanli is %d scaled ULP from the true value at some point, more "
                      "than the entry's bound of %d" % (bound, old["bound"]))
    entry = {"bound": bound,
             "method": old["method"], "platform": v.native_platform(), "points": points}
    # Bounds that a replay on another platform measured
    # (verify_refs.py --truth-bounds-from) stay with the entry.
    if old.get("platform_bounds"):
        entry["platform_bounds"] = dict(old["platform_bounds"])
    return entry, None


def value_names(hpt, rv):
    """The labels of the values at one point that have an 80-digit value:
    lp, the gradient entries (all of them from a full finite difference,
    else the sampled coordinates), and the write_array columns."""
    names = ["lp"]
    if hpt.get("method") == "fd" and "grad" in hpt:
        names += ["grad[%d]" % i for i in range(1, len(rv))]
    else:
        names += ["grad[%s]" % i for i in sorted(hpt.get("grad_coord", {}), key=int)]
    names += ["wa " + c for c in (hpt.get("wa") or {}).get("names", [])]
    return names


def new_truth_entries(model, have, h, ref, got):
    """({label: new true-value entry}, refused) for the values of `model`
    that no entry in `have` (the model's true_values) covers.

    lp gets an entry of its own; the gradient entries and the write_array
    columns get one kind entry each ("grad", "wa"), unless the model already
    has one. A value gets a true value at each point where the 80-digit run
    has one and stanli passes the default contract (tools/hp/contract.py)
    against it. The bound of an entry is stanli's largest distance from the
    true values that pass the contract's own bound; a value that passes only
    by being no farther than CmdStan passes that way on every platform. refused lists (value label,
    point, why) for every value or point left out, with None for all."""
    whole = no_true_value(model, "")
    if isinstance(NO_TRUE_VALUE.get(model), str):
        return {}, [(None, None, whole)]
    if h is None:
        return {}, [(None, None, "no 80-digit run")]
    if h.get("error"):
        return {}, [(None, None, h["error"][:80])]
    entries, dist, refused = {}, {}, []
    for ps, rp in sorted(ref["points"].items()):
        hpt = h.get("points", {}).get(ps)
        if not rp.get("values") or not hpt:
            continue
        p = int(ps)
        rv = [float(x) for x in rp["values"]]
        cw = wa_ref(rp)
        for name in value_names(hpt, rv):
            label = name if name == "lp" else v.output_kind(name)
            if name in have or label in have:
                continue
            why = no_true_value(model, name)
            if why is not None:
                if (name, None, why) not in refused:
                    refused.append((name, None, why))
                continue
            stored, missing = true_value(name, hpt, rv, cw)
            if stored is None:
                refused.append((name, p, missing))
                continue
            x = stanli_value(name, got.get(p))
            if x is None:
                refused.append((name, p, "stanli gave no value"))
                continue
            c = cmdstan_value(name, rv, cw)
            floor = stored[1] if label == "grad" else 0.0
            res = contract.check(x, stored[0], A=0.0, floor=floor, cmdstan=c)
            t = metrics.exact(stored[0])
            ds = metrics.ulps_from_truth(x, t, stored[1])
            if res["verdict"] not in ("pass", "cmdstan"):
                dc = (metrics.ulps_from_truth(c, t, stored[1]) if c is not None
                      else math.inf)
                refused.append((name, p, "fails the default contract: stanli %.1f, CmdStan "
                                "%.1f scaled ULP from the true value" % (ds, dc)))
                continue
            e = entries.setdefault(label, {
                "bound": 0, "method": "fd" if label == "grad" else "direct",
                "platform": v.native_platform(), "points": {}})
            e["points"].setdefault(ps, {})[name] = {"value": stored[0], "scale": stored[1]}
            # A value that passes only by CmdStan's distance passes that way
            # on every platform; its own distance is no bound.
            if res["verdict"] == "pass":
                dist[label] = max(dist.get(label, 0.0), ds)
    for label, e in entries.items():
        e["bound"] = math.ceil(dist.get(label, 0.0))
    return entries, refused


def add_true_values(a, refs, tmp):
    """Add true values from HP_DIR for the values of the --only models of the
    main corpus that have none."""
    path = pathlib.Path(a.ledger)
    ledger = v.load_ulp_ledger(path)
    section = ledger["true_values"].setdefault("main", {})
    added = 0
    for model in a.only:
        f = pathlib.Path(a.hp) / (model + ".json")
        h = json.loads(f.read_text()) if f.exists() else None
        stan, dj, ref = load_case(model, tmp, refs)
        got = ({int(p): run(a.check, stan, dj, int(p), {}, False)
                for p, rp in ref["points"].items() if rp.get("values")}
               if h and not h.get("error") else {})
        entries, refused = new_truth_entries(model, section.get(model, {}), h, ref, got)
        for label, e in sorted(entries.items()):
            n = sum(len(vals) for vals in e["points"].values())
            added += n
            section.setdefault(model, {})[label] = e
            print("%-40s %-6s %5d values, bound %d" % (model, label, n, e["bound"]))
        for name, p, why in refused:
            print("%-40s %-24s %s no true value: %s" % (
                model, name or "(all)", "" if p is None else "point %d" % p, why))
        sys.stdout.flush()
    path.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")
    v.load_ulp_ledger(path)
    print("\n%d values added" % added)


def write_true_values(a, refs, tmp):
    """Refresh the ledger's true_values for the main corpus from HP_DIR."""
    path = pathlib.Path(a.ledger)
    ledger = v.load_ulp_ledger(path)
    section = ledger["true_values"].get("main", {})
    refreshed, kept = 0, 0
    for model in sorted(section):
        if a.only and model not in a.only:
            continue
        f = pathlib.Path(a.hp) / (model + ".json")
        h = json.loads(f.read_text()) if f.exists() else None
        stan, dj, ref = load_case(model, tmp, refs)
        got = ({int(p): run(a.check, stan, dj, int(p), {}, False)
                for p, rp in ref["points"].items() if rp.get("values")} if h else {})
        for lab, old in sorted(section[model].items()):
            entry, why = truth_entry(model, lab, old, h, ref, got)
            if entry is None:
                kept += 1
                print("%-40s %-18s kept as it was: %s" % (model, lab, why))
            else:
                refreshed += 1
                section[model][lab] = entry
                print("%-40s %-18s bound %d" % (model, lab, entry["bound"]))
        sys.stdout.flush()
    path.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")
    v.load_ulp_ledger(path)
    print("\n%d entries refreshed, %d kept as they were" % (refreshed, kept))


def farthest(entry, ref, got):
    """The value of a true-value entry that stanli is farthest from its true
    value: {point, value, stanli, cmdstan}, in ULPs of the stored scale."""
    best = None
    for ps, values in sorted(entry["points"].items()):
        rp = ref["points"].get(ps, {})
        if not rp.get("values"):
            continue
        rv = [float(x) for x in rp["values"]]
        cw = wa_ref(rp)
        for name, stored in sorted(values.items()):
            t = metrics.exact(stored["value"])
            x = stanli_value(name, got.get(int(ps)))
            s = math.inf if x is None else metrics.ulps_from_truth(x, t, stored["scale"])
            c = metrics.ulps_from_truth(cmdstan_value(name, rv, cw), t, stored["scale"])
            if best is None or s > best["stanli"]:
                best = {"point": int(ps), "value": name, "stanli": s, "cmdstan": c}
    return best


def score_entries(a, truth_values, configs, refs, tmp):
    """One row per true-value entry, scored against its stored true values."""
    out = []
    for model in sorted(truth_values):
        if a.only and model not in a.only:
            continue
        stan, dj, ref = load_case(model, tmp, refs)
        pts = sorted({int(p) for e in truth_values[model].values() for p in e["points"]})
        got = {name: {p: run(a.check, stan, dj, p, env, a.fast_math) for p in pts}
               for name, env in configs}
        for lab, entry in sorted(truth_values[model].items()):
            row = {"model": model, "label": lab,
                   "bound": v.truth_bound(entry, v.native_platform())}
            for name, _ in configs:
                row[name] = farthest(entry, ref, got[name])
            out.append(row)
            d = row["default"]
            if d is None:
                print("%-40s %-18s no score" % (model, lab))
                continue
            cols = " ".join("%s=%.1f" % (n, row[n]["stanli"]) for n, _ in configs[1:] if row.get(n))
            print("%-40s %-18s p%d %-24s stanli %8.1f cmdstan %8.1f bound %4d %-4s %s" % (
                model, lab, d["point"], d["value"], d["stanli"], d["cmdstan"], row["bound"],
                "OVER" if d["stanli"] > row["bound"] else "ok", cols))
        sys.stdout.flush()
    return out


def census(a, configs, refs, tmp):
    """Score every value of the --only models at every point, not only the ledger's entries."""
    tot = {}
    for model in a.only:
        h = json.loads((pathlib.Path(a.hp) / (model + ".json")).read_text())
        stan, dj, ref = load_case(model, tmp, refs)
        for ps, rp in ref["points"].items():
            hpt = h.get("points", {}).get(ps)
            if not hpt or "lp" not in hpt or not rp.get("values"):
                continue
            p = int(ps)
            rv = [float(x) for x in rp["values"]]
            S = max([abs(x) for x in rv[1:] if math.isfinite(x)] or [0])
            for name, env in configs:
                gv = run(a.check, stan, dj, p, env, a.fast_math)
                for i in range(len(rv)):
                    r = score(p, i, abs(rv[0]) if i == 0 else S, rv, gv, hpt)
                    if r is None:
                        continue
                    t = tot.setdefault((model, name), [0, 0, 0, 0.0, 0.0])
                    t[0 if r["stanli"] < r["cmdstan"] else 1 if r["stanli"] > r["cmdstan"] else 2] += 1
                    t[3] += r["stanli"]
                    t[4] += r["cmdstan"]
    print("%-28s %-16s %6s %6s %6s %10s %10s" % ("model", "config", "closer", "farther", "tie",
                                                 "sum_stanli", "sum_cmdstan"))
    for (model, name), t in tot.items():
        print("%-28s %-16s %6d %6d %6d %10.1f %10.1f" % ((model, name) + tuple(t)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hp", nargs="?",
                    help="hp_eval.py results, for --census and --write-true-values")
    ap.add_argument("--check", default=str(REPO / "build-rel" / "stanli_check"))
    ap.add_argument("--ledger", default=str(REPO / "tests" / "ulp_ledger.json"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--switch", nargs="*", default=[])
    ap.add_argument("--fast-math", action="store_true")
    ap.add_argument("--census", action="store_true",
                    help="score every value of the --only models at every point and count, per "
                         "configuration, how often stanli is closer to the truth than CmdStan")
    ap.add_argument("--json")
    ap.add_argument("--write-true-values", action="store_true",
                    help="refresh the true values and bounds of the ledger's existing "
                         "true_values entries from HP_DIR")
    ap.add_argument("--add-true-values", action="store_true",
                    help="add true values from HP_DIR for the values of the --only "
                         "models that have none")
    a = ap.parse_args()
    if (a.census or a.write_true_values or a.add_true_values) and not a.hp:
        ap.error("--census, --write-true-values and --add-true-values need HP_DIR")
    if a.add_true_values and not a.only:
        ap.error("--add-true-values needs --only")
    refs, _ = v.replay_refs(v.native_platform(), "clang")
    tmp = tempfile.mkdtemp()
    configs = [("default", {})] + [(s, {"STANLI_" + x.split("=")[0]: (x.split("=") + ["1"])[1]
                                        for x in s.split("+")}) for s in a.switch]
    if a.census:
        return census(a, configs, refs, tmp)
    if a.write_true_values:
        return write_true_values(a, refs, tmp)
    if a.add_true_values:
        return add_true_values(a, refs, tmp)
    truth_values = v.truth_section(v.load_ulp_ledger(pathlib.Path(a.ledger)), "main")
    out = score_entries(a, truth_values, configs, refs, tmp)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
