#!/usr/bin/env python3
"""High-precision lp and gradient of corpus models, and the error of three arms.

  tools/hp/hp_eval.py MODEL [MODEL ...] [--dps 80] [--points 0,1,2] [--out DIR]
                      [--point-profile default|extended|near-mode|tail|all] [--center FILE]
                      [--full-grad-max 300] [--all-coords] [--dirs 4] [--coord-sample K]
                      [--nudges R] [--jobs J] [--timeout S] [--no-grad]
                      [--skip-stanli] [--check BIN] [--engine-values FILE] [--dps-check]
                      [--grad-index I,I,...] [--wa COLUMN_OR_VARIABLE ...] [-v]

For each recorded point the model is evaluated with mpmath at --dps digits.
The arms are the recorded CmdStan values and stanli (--check, by default
build-rel/stanli_check). Up to
--full-grad-max unconstrained parameters the reference gradient is by central
finite differences; above that it is --dirs directional derivatives along seeded unit vectors, compared with
the arm's gradient projected on the same vectors. --grad-index adds, for a
model above that size, central differences along the listed coordinates
(1-based gradient positions, as stanli_check prints them and the ULP ledger
names them), stored under "grad_coord".

--wa also evaluates the write_array row (transformed parameters and
generated quantities) and stores it under "wa", leaving out every variable
that depends on an `_rng` call ("wa_refused"). For each named column, or
each column of a named variable, it prints each arm's distance from the
80-digit value in ULPs of the magnitude of CmdStan's value, the scale of
the replay gate. With no names it only stores the row, which
ledger_accuracy.py reads.

Errors: log density |a-b| / max(|a|,|b|,1); full gradient max|g-r| / max(1,
max|g|, max|r|); directional |g.v - D| / max(1, |g_cmdstan|_2) with |v| = 1.
Per-model JSON goes to --out.

The default tier's gate (contract.py, TESTING.md#the-default-tier) scores
every arm at every point: each value's condition scale comes from the terms
of the target that the evaluation records ("cond" in the JSON), and from
--nudges R 1-ULP nudges of the point. "gate" holds each arm's verdicts.

Points: --point-profile picks named points (contract.PROFILES): "extended"
adds stanli_check's variants 3 and 4, "near-mode" three points 1e-3 from
--center (a JSON list of unconstrained values; zero without one), "tail"
points with coordinates up to 4 and 8. CmdStan has values only at 0 to 2,
stanli_check at 0 to 4; --engine-values FILE ({"POINT": [lp, g1, ...]})
scores another engine anywhere. Each point's theta is stored with it.

A MODEL ending in .stan is read with the .json file beside it, for models
outside the CmdStan references (the fixtures corpus); it has no CmdStan arm.

--all-coords takes the full finite-difference gradient whatever its size.
Above --full-grad-max, --coord-sample K adds K seeded coordinates to the
directions, since a projection dilutes the error of one coordinate by about
1/sqrt(n). --jobs runs the evaluations of a gradient in forked processes.
"""
import argparse
import json
import math
import re
import pathlib
import signal
import subprocess
import sys
import tempfile
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import contract  # noqa: E402
import metrics  # noqa: E402
from common import REPO, compile_mir, load_case, pinned_compiler, v  # noqa: E402
from mpmath import mp, mpf  # noqa: E402
from mpinterp import Interp  # noqa: E402
from mpvals import StanReject, Unsupported  # noqa: E402


point_value = contract.point_value


class Timeout(Exception):
    pass


def alarm(_s, _f):
    raise Timeout()


def stanli(check, stan, dj, point, wa=False):
    """(lp and gradient, {column: value} or None), or (None, None) if the run failed."""
    cmd = [check, str(stan), str(dj), "--point", str(point)]
    if wa:
        cmd.append("--wa-values")
    _, status = v.run_check(cmd, timeout=900)
    pt = int(point)
    lp_grad = status.point_lp_grad(pt)
    if not v.accepted(lp_grad):
        return None, None
    row = status.point_wa(pt) if wa else None
    return [float(x) for x in lp_grad], (wa_dict(*row) if row else None)


def wa_dict(names, values):
    cols = names.split(",") if isinstance(names, str) else names
    return dict(zip(cols, [float(x) for x in values]))


def wa_scores(entry, rp, arms, wanted):
    """{column: {arm: ULPs of the scale from the 80-digit value}} for the
    wanted columns that the reference row holds."""
    ref = wa_dict(rp["wa"]["names"], rp["wa"]["values"])
    out = {}
    for name, t in zip(entry["wa"]["names"], entry["wa"]["values"]):
        var = re.split(r"[.:]", name, maxsplit=1)[0]
        if name not in ref or not (name in wanted or var in wanted):
            continue
        t = metrics.exact(t)
        if t is None:
            continue
        scale = abs(ref[name])
        row = {"truth": float(t), "cmdstan": metrics.ulps_from_truth(ref[name], t, scale)}
        for label, got in arms.items():
            if got and name in got:
                row[label] = metrics.ulps_from_truth(got[name], t, scale)
        out[name] = row
    return out


def arm_errors(vals, hp_lp, hp_grad, dirs, scale):
    out = {}
    if vals is None:
        return {"rejected": True}
    out["lp"] = metrics.lp_error(vals[0], hp_lp)
    g = vals[1:]
    if hp_grad is not None:
        out["grad"] = metrics.grad_error(g, hp_grad)
    elif dirs is not None:
        out["grad"] = max(metrics.directional_error(g, d["v"], d["D"], scale) for d in dirs)
    return out


def exact_dot(g, v):
    """g.v without rounding, as an exact Fraction, or the float sum when an
    entry is not finite (NaN or an infinity, which the gate compares by
    class)."""
    if not all(metrics.finite(float(a)) for a in g):
        return metrics.dot(g, v)
    return sum((contract.to_fraction(float(a)) * contract.to_fraction(float(b))
                for a, b in zip(g, v)), contract.to_fraction(0))


def gate_arm(vals, ref, cmd, allow_cmdstan=True):
    """The default tier's verdicts of one arm's [lp, g1, ...] against the
    reference of a point. cmd is CmdStan's [lp, g1, ...] there, or None. Its
    gradient sets the floors of the directional and coordinate checks.
    allow_cmdstan=False scores CmdStan itself: the floors stay, but the gate
    drops the |c - t| allowance, which would pass CmdStan trivially."""
    if vals is None:
        return {"rejected": True}
    meth = bool(ref.get("method"))

    def check(y, t, A, floor, c):
        return contract.check(y, t, A, floor, c if allow_cmdstan else None, method=meth)
    out = {"lp": check(vals[0], ref["lp"], ref["A_lp"], 0.0, None if cmd is None else cmd[0])}
    g = vals[1:]
    if ref.get("grad") is not None:
        floor = max([abs(float(t)) for t in ref["grad"] if math.isfinite(float(t))] or [0.0])
        checks = [check(g[i], t, ref["A_grad"][i] or 0.0, floor, None if cmd is None else cmd[1 + i])
                  for i, t in enumerate(ref["grad"])]
        out["grad"] = contract.summarize(checks)
    # The floors of the directional and coordinate checks: CmdStan's finite
    # gradient entries, or without them the reference's own derivatives.
    cg = [abs(float(x)) for x in cmd[1:]] if cmd is not None else []
    cg = [x for x in cg if math.isfinite(x)]
    if ref.get("dirs") is not None:
        if cg:
            floor = math.sqrt(sum(x * x for x in cg))
        else:
            floor = max([abs(float(d["D_mp"])) for d in ref["dirs"]
                         if mp.isfinite(d["D_mp"])] or [0.0])
        checks = []
        for d in ref["dirs"]:
            c = None if cmd is None else exact_dot(cmd[1:], d["v"])
            checks.append(check(exact_dot(g, d["v"]), d["D_mp"], d["A"] or 0.0, floor, c))
        out["dirs"] = contract.summarize(checks)
    if ref.get("coords"):
        floor = max(cg) if cg else max([abs(float(t)) for t, _ in ref["coords"].values()
                                         if mp.isfinite(t)] or [0.0])
        checks = [check(g[j], t, a or 0.0, floor, None if cmd is None else cmd[1 + j])
                  for j, (t, a) in ref["coords"].items()]
        out["coords"] = contract.summarize(checks)
    return out


def hp_gradient(it, theta, h, model, pt, args, n, lp_s):
    """("fd", {coord: (derivative, A)}, None) for a full gradient, or
    ("directional", coords, dirs) with the sampled and listed coordinates."""
    jobs = max(1, args.jobs)
    full = args.all_coords or (n <= args.full_grad_max and
                               lp_s * (2 * n + 1) * 3 / jobs < 0.5 * args.timeout)
    if full:
        return "fd", contract.fd_gradient(it, theta, h, list(range(n)), jobs), None
    vecs, seeds = [], []
    for k in range(args.dirs):
        seed = "%s:%s:%d" % (model, pt, k)
        seeds.append(seed)
        vecs.append(metrics.direction(seed, n))
    res = contract.directional(it, theta, h, vecs, jobs)
    dirs = [{"seed": sd, "v": v, "D": float(D), "D_mp": D, "D_hp": mp.nstr(D, 55), "A": A}
            for sd, v, (D, A) in zip(seeds, vecs, res)]
    coords = sorted(set(contract.coordinate_sample(model, pt, n, args.coord_sample)) |
                    {i - 1 for i in args.grad_index})
    return "directional", contract.fd_gradient(it, theta, h, coords, jobs) if coords else {}, dirs


def coordinate_derivative(it, theta, h, j):
    tp, tm = list(theta), list(theta)
    tp[j] += h
    tm[j] -= h
    return (it.logp(tp) - it.logp(tm)) / (2 * h)


def point_ref(rp_values):
    return [float(x) for x in rp_values] if rp_values is not None else None


def case(model, tmp, refs):
    """(stan, data, reference) of a corpus model, or of a path to a .stan
    file with its data in the .json file beside it, which has no CmdStan
    values."""
    if model.endswith(".stan"):
        stan = pathlib.Path(model)
        dj = stan.with_suffix(".json")
        if not dj.exists():  # a model without data
            dj = pathlib.Path(tmp) / (stan.stem + ".json")
            dj.write_text("{}")
        return stan, dj, {"points": {}}
    return load_case(model, tmp, refs)


def run_model(model, args, refs, tmp, res):
    stan, dj, ref = case(model, tmp, refs)
    t0 = time.time()
    mir = compile_mir(stan)
    data = json.loads(pathlib.Path(dj).read_text())
    mp.dps = args.dps
    it = Interp(mir, data)
    n = it.nparams()
    res["n"] = n
    res["dps"] = args.dps
    res["prep_s"] = round(time.time() - t0, 3)
    res["points"] = {}
    h = mpf(10) ** (-(args.dps // 3))
    center = json.loads(pathlib.Path(args.center).read_text()) if args.center else None
    engine = json.loads(pathlib.Path(args.engine_values).read_text()) if args.engine_values else {}
    for pt in args.points:
        rp = ref["points"].get(str(pt))
        entry = {"status": rp["status"] if rp else "NO_CMDSTAN"}
        res["points"][str(pt)] = entry
        if rp is not None and ("values" not in rp or rp["status"] == "REJECTED_BOTH"):
            entry["skipped"] = "rejected by CmdStan"
            continue
        theta_f = contract.theta_of(str(pt), n, center, model)
        if not str(pt).isdigit():
            entry["theta"] = [repr(x) for x in theta_f]
        theta = [mpf(x) for x in theta_f]
        t1 = time.time()
        it.methods.clear()  # a method flag belongs to one point
        try:
            lp = it.logp(theta, record=True)
        except StanReject:
            entry["skipped"] = "rejected by the reference"
            if rp is not None:
                # CmdStan accepted this point, so the two disagree about the
                # model's support: a failure of whichever is wrong.
                entry["mismatch"] = "CmdStan accepts the point, the reference rejects it"
            continue
        terms = list(it.terms)
        lp_s = time.time() - t1
        if it.methods:
            entry["method_error"] = sorted(it.methods)
        entry["lp_s"] = round(lp_s, 3)
        entry["lp"] = mp.nstr(lp, 55)
        cond = {"lp": contract.term_scale(terms), "lp_terms": len(terms)}
        entry["cond"] = cond
        if args.nudges and mp.isfinite(lp):
            nudged = [contract.nudge(theta_f, "%s:%s:nudge%d" % (model, pt, r))
                      for r in range(args.nudges)]
            vals = [v for v, _ in contract.evaluate(it, nudged, args.jobs)]
            cond["lp_nudge"] = contract.nudge_scale(lp, vals)
        if args.dps_check and pt == args.points[0]:
            mp.dps = 2 * args.dps
            lp2 = Interp(mir, data).logp([mpf(x) for x in theta_f])
            mp.dps = args.dps
            entry["lp_dps_diff"] = float(abs(lp2 - lp) / max(abs(lp2), 1))
        hp_grad, dirs, method, coords = None, None, None, {}
        A_grad = None
        if not mp.isfinite(lp):
            entry["grad_skipped"] = "reference log density is not finite"
        elif not args.no_grad:
            t2 = time.time()
            method, got, dirs = hp_gradient(it, theta, h, model, pt, args, n, lp_s)
            entry["grad_s"] = round(time.time() - t2, 3)
            entry["method"] = method
            if method == "fd":
                g = [got[j][0] for j in range(n)]
                A_grad = [got[j][1] for j in range(n)]
                if args.nudges:
                    for r in range(args.nudges):
                        th = [mpf(x) for x in contract.nudge(theta_f, "%s:%s:nudge%d" % (model, pt, r))]
                        gn = contract.fd_gradient(it, th, h, list(range(n)), args.jobs)
                        A_grad = [max(a or 0.0, abs(float(gn[j][0] - g[j])) / contract.U)
                                  for j, a in enumerate(A_grad)]
                hp_grad = [float(x) for x in g]
                entry["grad"] = [mp.nstr(x, 55) for x in g]
                cond["grad"] = A_grad
            else:
                entry["dirs"] = [{k: d[k] for k in ("seed", "D_hp")} for d in dirs]
                cond["dirs"] = [d["A"] for d in dirs]
                coords = got
                if coords:
                    entry["grad_coord"] = {str(j + 1): mp.nstr(v, 55) for j, (v, _) in coords.items()}
                    cond["grad_coord"] = {str(j + 1): a for j, (_, a) in coords.items()}
        hp_lp = float(lp)
        rv = point_ref(rp["values"]) if rp is not None else None
        scale = metrics.l2(rv[1:]) if rv is not None else 0.0
        entry["grad_scale"] = scale
        entry["arms"] = {}
        if rv is not None:
            entry["arms"]["cmdstan"] = arm_errors(rv, hp_lp, hp_grad, dirs, scale)
        gref = {"lp": lp, "A_lp": max(cond["lp"], cond.get("lp_nudge", 0.0)),
                "method": entry.get("method_error"),
                "grad": g if method == "fd" else None, "A_grad": A_grad,
                "dirs": dirs, "coords": {j: (v, a) for j, (v, a) in coords.items()}}
        entry["gate"] = {}
        if rv is not None:
            entry["gate"]["cmdstan"] = gate_arm(rv, gref, rv, allow_cmdstan=False)
        if args.wa is not None:
            try:
                row = it.write_array(theta)
                entry["wa"] = {"names": [c for c, _ in row.columns],
                               "values": [mp.nstr(x, 55) for _, x in row.columns]}
                entry["wa_refused"] = row.refused
                if row.stopped:
                    entry["wa_stopped"] = row.stopped
            except Unsupported as e:
                entry["wa_error"] = "Unsupported: %s" % e
        wa_arms = {}
        if not args.skip_stanli and str(pt).isdigit() and int(pt) <= 4:
            vals, wa_arms["default"] = stanli(args.check, stan, dj, pt, args.wa is not None)
            entry["arms"]["default"] = arm_errors(vals, hp_lp, hp_grad, dirs, scale)
            entry["gate"]["default"] = gate_arm(vals, gref, rv)
        if str(pt) in engine:
            vals = [float(x) for x in engine[str(pt)]]
            entry["arms"]["engine"] = arm_errors(vals, hp_lp, hp_grad, dirs, scale)
            entry["gate"]["engine"] = gate_arm(vals, gref, rv)
        if rp is not None and "wa" in entry and "wa" in rp:
            entry["wa_scores"] = wa_scores(entry, rp, wa_arms, set(args.wa))
    res["total_s"] = round(time.time() - t0, 3)


def write(res, out, m):
    if out:
        p = pathlib.Path(out)
        p.mkdir(parents=True, exist_ok=True)
        (p / (m + ".json")).write_text(json.dumps(res))


def gate_line(o):
    """One line of the default tier's verdicts at a point: per arm, the log
    density's verdict and ratio |y - t| / (U S), and the worst gradient
    verdict with its largest ratio."""
    parts = []
    for a, g in o.get("gate", {}).items():
        if g.get("rejected"):
            parts.append("%s rejected" % a[:4])
            continue
        lp = g["lp"]
        txt = "%s lp %s %.1f" % (a[:4], lp["verdict"], lp.get("ratio", 0.0))
        for k in ("grad", "dirs", "coords"):
            if k in g:
                txt += " %s %s %.1f" % (k, g[k]["worst"], g[k]["max_ratio"])
        parts.append(txt)
    c = o.get("cond", {})
    return "  ".join(parts) + "  (kappa lp %.3g)" % (c.get("lp", 0.0) / max(abs(float(o["lp"])), 1e-300))


def fmt(x):
    return "%.2e" % x if isinstance(x, float) else "   -   "


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--dps", type=int, default=80)
    ap.add_argument("--points", default="0,1,2")
    ap.add_argument("--no-grad", action="store_true")
    ap.add_argument("--full-grad-max", type=int, default=300)
    ap.add_argument("--dirs", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1500)
    ap.add_argument("--out")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--skip-stanli", action="store_true")
    ap.add_argument("--dps-check", action="store_true")
    ap.add_argument("--grad-index", default="")
    ap.add_argument("--check", default=str(REPO / "build-rel" / "stanli_check"))
    ap.add_argument("--wa", nargs="*", metavar="COLUMN_OR_VARIABLE")
    ap.add_argument("--point-profile", help="named points, overriding --points: "
                    + ", ".join(sorted(contract.PROFILES)) + ", or point names")
    ap.add_argument("--center", help="JSON list of unconstrained values for the near-mode points")
    ap.add_argument("--all-coords", action="store_true",
                    help="full finite-difference gradient at any size")
    ap.add_argument("--coord-sample", type=int, default=0,
                    help="seeded coordinates to add to the directions above --full-grad-max")
    ap.add_argument("--nudges", type=int, default=0,
                    help="1-ULP nudges of the point for the condition scale")
    ap.add_argument("--jobs", type=int, default=1, help="processes for the gradient's evaluations")
    ap.add_argument("--engine-values", help='JSON {"POINT": [lp, g1, ...]} of another engine')
    args = ap.parse_args()
    args.points = contract.profile_points(args.point_profile or args.points)
    args.grad_index = [int(x) for x in args.grad_index.split(",") if x]
    # Check the compiler once, before any model runs, so that a stale stanc3
    # stops the run with the command that rebuilds it instead of writing an
    # error JSON for every model.
    try:
        pinned_compiler()
    except RuntimeError as e:
        sys.exit("hp_eval.py: %s" % e)
    refs, _ = v.replay_refs(v.native_platform(), "clang")
    signal.signal(signal.SIGALRM, alarm)
    tmp = tempfile.mkdtemp()
    for m in args.models:
        res = {"model": m}
        signal.alarm(args.timeout)
        try:
            run_model(m, args, refs, tmp, res)
        except Timeout:
            res["error"] = "timeout"
        except Exception as e:
            res["error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
            if args.v:
                traceback.print_exc()
        signal.alarm(0)
        write(res, args.out, pathlib.Path(m).stem if m.endswith(".stan") else m)
        if "error" in res:
            print(m, "ERROR", res["error"])
        for pt, o in res.get("points", {}).items():
            if "arms" not in o:
                print("%-28s pt%s %s %s" % (m, pt, o.get("skipped", ""), o.get("mismatch", "")))
                continue
            row = "%-28s n=%-5d pt%s %-11s" % (m, res["n"], pt, o.get("method", "-"))
            for a in ("cmdstan", "default"):
                e = o["arms"].get(a, {})
                row += "  %s lp %s grad %s" % (a[:4], fmt(e.get("lp")), fmt(e.get("grad")))
            print(row)
            print("%-28s pt%s gate %s" % (m, pt, gate_line(o)))
            for name, s in o.get("wa_scores", {}).items():
                print("%-28s pt%s wa %s truth %.17g  ULPs of scale from it: %s" % (
                    m, pt, name, s["truth"], "  ".join(
                        "%s %.1f" % (a[:4], s[a]) for a in ("cmdstan", "default") if a in s)))
            for name, fn in o.get("wa_refused", {}).items():
                if name in (args.wa or ()):
                    print("%-28s pt%s wa %s not scored: it depends on %s" % (m, pt, name, fn))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
