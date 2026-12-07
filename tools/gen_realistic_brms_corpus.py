#!/usr/bin/env python3
"""Writes brms-shaped multilevel data at 10^3, 10^4 and 10^5 rows.

The brms fixtures in tests/brms have 40 simulated rows, so they say little
about the size at which people fit these models. This script keeps their
Stan programs and writes data of realistic size: unbalanced groups, a mix of
skewed continuous and categorical covariates, and group-level standard
deviations small enough that the posterior is well conditioned. The data
files are not checked in and are not part of the corpus or CI; generate them
where you need them:

    python3 tools/gen_realistic_brms_corpus.py /tmp/q1_corpus_data
    build-rel/stanli_check /tmp/q1_corpus_data/sw_re_bern.stan \\
        /tmp/q1_corpus_data/sw_re_bern_N10000.json --point 0

Each model gets one .stan file and one data file per size
(<model>_N<size>.json), plus manifest.json with the parameters, the realized
sizes, a hash of every file and the true parameter values. A fixed seed per
(model, size) makes the output reproducible.

Models (the first four keep tests/brms programs; the rest are brms 2.23.0
output, written by tools/realistic_brms_stan/gen.R):
  sw_re_bern      Bernoulli with a logit link, wells covariates (dist, arsenic,
                  assoc, educ from posteriordb wells_data: N=3020, 57.5%
                  switched) and a random intercept.
  i319_pois_re    Epilepsy: count ~ zAge + zBase * Trt + (1 | patient),
                  Poisson.
                  brms::epilepsy has 236 rows, 59 patients, 4 visits each; the
                  patient fit gives sd = 0.53, zBase = 0.70.
  i319_negbin_re  The same data from a negative binomial, shape 2.5.
  s2_threading    Gaussian fixed effects through reduce_sum, six covariates.
  ml_threading    Gaussian multilevel model through reduce_sum, radon-like:
                  radon_all has 12573 rows, 386 counties, log county sizes with
                  sd 1.26. Added because s2_threading has no group terms.
  vb_item_bern    Collapsible case. VerbAgg: 316 persons answer 24 items; the
                  covariates are categorical and the grouping factor is item.
                  The predictor rows are (item, Gender): 48 distinct rows for
                  any N, because the number of persons grows, not the items.
  ss_slope_gauss  Non-collapsible case. sleepstudy: Reaction ~ Days +
                  (1 + Days | Subject), plus one continuous covariate that
                  varies from row to row, so no two rows are alike.

Group counts (--groups):
  anchored  G = 50, 200, 1000 for N = 10^3, 10^4, 10^5 (about 20, 50 and 100
            rows per group). Default.
  sqrt      G = round(sqrt(N)).
  domain    the shape of the source data: epilepsy 4 visits per patient
            (G = N/4), sleepstudy 10 days per subject (G = N/10), radon one
            county per 33 rows. Models without a domain rule keep the
            anchored count. vb_item_bern always has 24 items.
Group sizes are unbalanced (log-normal weights) except where the domain rule
says they are not. Rows are sorted by group, as in the source data sets; pass
--shuffle to randomize the order.

The script then checks every data file against the data block of its .stan
file: variable names, integer or real type, dimensions, bounds. It also checks
what a brms design must satisfy (a column of ones in X, every group level
present). This is a structural check. It does not load the model.
--check-fixtures runs the same structural check over tests/brms to show that
it accepts what brms writes.

Python 3.9, standard library only.
"""
import argparse
import hashlib
import json
import math
import pathlib
import random
import re
import shutil
import statistics
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import kernel_census  # noqa: E402  (unique-row counts of the generated data)

SEED = 20261206
SIZES = (1000, 10000, 100000)
ANCHORED_G = {1000: 50, 10000: 200, 100000: 1000}


# ---- sampling helpers ----------------------------------------------------
def inv_logit(x):
    return 1.0 / (1.0 + math.exp(-x))


def standardize(xs):
    m = statistics.fmean(xs)
    s = statistics.pstdev(xs)
    return [(x - m) / s for x in xs]


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def poisson(rng, lam):
    """Exact Poisson draw; sums pieces of mean <= 20 for a large lam."""
    total, pieces = 0, max(1, math.ceil(lam / 20.0))
    each = math.exp(-lam / pieces)
    for _ in range(pieces):
        k, p = 0, rng.random()
        while p > each:
            k += 1
            p *= rng.random()
        total += k
    return total


def group_sizes(rng, n, g, spread, balanced):
    """g sizes that add up to n, each at least 1.

    The extra n - g rows are shared out in proportion to log-normal weights
    (spread is the sd of the log); balanced gives equal sizes.
    """
    if balanced and n % g == 0:
        return [n // g] * g
    w = [rng.lognormvariate(0.0, spread) for _ in range(g)]
    total = sum(w)
    raw = [(n - g) * x / total for x in w]
    sizes = [1 + int(x) for x in raw]
    short = n - sum(sizes)
    order = sorted(range(g), key=lambda i: raw[i] - int(raw[i]), reverse=True)
    for i in order[:short]:
        sizes[i] += 1
    return sizes


def index_of(sizes):
    """1-based group index of each row, sorted by group."""
    return [i + 1 for i, k in enumerate(sizes) for _ in range(k)]


def categorical(rng, probs):
    u, acc = rng.random(), 0.0
    for level, p in enumerate(probs):
        acc += p
        if u < acc:
            return level
    return len(probs) - 1


def groups_for(rule, n, domain):
    if rule == "sqrt":
        return max(2, round(math.sqrt(n)))
    if rule == "domain" and domain is not None:
        return max(2, round(domain(n)))
    return ANCHORED_G.get(n, max(2, round(math.sqrt(n) * 3)))


# ---- the models ----------------------------------------------------------
# Each builder returns (data, truth, notes): data in the order of the brms
# program, truth the parameter values the response was drawn from.
def build_sw_re_bern(rng, n, g, opt):
    """Wells covariates plus a random intercept per group."""
    sizes = group_sizes(rng, n, g, 0.8, False)
    j = index_of(sizes)
    dist = standardize([rng.lognormvariate(0, 0.5) for _ in j])
    ars = standardize([rng.lognormvariate(0, 0.5) for _ in j])
    assoc = [1 if rng.random() < 0.42 else 0 for _ in j]
    educ = standardize([0.0 if rng.random() < 0.3 else
                        float(min(17, round(rng.lognormvariate(1.95, 0.5))))
                        for _ in j])
    beta = [0.30, -0.34, 0.53, -0.10, 0.17]
    sd_g = 0.6
    u = [rng.gauss(0, sd_g) for _ in range(g)]
    x = [[1, round(dist[i], 6), round(ars[i], 6), assoc[i],
          round(educ[i], 6)] for i in range(n)]
    y = [1 if rng.random() < inv_logit(
        sum(b * v for b, v in zip(beta, row)) + u[j[i] - 1]) else 0
        for i, row in enumerate(x)]
    data = {"N": n, "Y": y, "K": 5, "X": x, "Kc": 4, "N_1": g, "M_1": 1,
            "J_1": j, "Z_1_1": [1] * n, "NC_1": 0, "prior_only": 0}
    truth = {"b": beta, "sd_1": sd_g}
    return data, truth


def epilepsy_design(rng, n, g, opt):
    """zAge, zBase, Trt and zBase:Trt, constant within a patient."""
    sizes = group_sizes(rng, n, g, 0.8, opt["balanced"])
    j = index_of(sizes)
    age = [clip(rng.gauss(0, 1), -3, 3) for _ in range(g)]
    base = [rng.lognormvariate(0, 0.8) for _ in range(g)]
    zbase_rows = standardize([base[k - 1] for k in j])
    zbase = {}
    for k, z in zip(j, zbase_rows):
        zbase[k] = clip(z, -3.5, 3.5)
    trt = [1 if rng.random() < 0.5 else 0 for _ in range(g)]
    x = [[1, round(age[k - 1], 6), round(zbase[k], 6), trt[k - 1],
          round(zbase[k] * trt[k - 1], 6)] for k in j]
    return sizes, j, x


EPI_BETA = [1.75, 0.09, 0.70, -0.26, 0.05]
EPI_SD = 0.53


def epilepsy_mean(row, u):
    eta = sum(b * v for b, v in zip(EPI_BETA, row)) + u
    return math.exp(clip(eta, -3.0, 4.5))


def build_i319_pois_re(rng, n, g, opt):
    sizes, j, x = epilepsy_design(rng, n, g, opt)
    u = [rng.gauss(0, EPI_SD) for _ in range(g)]
    y = [poisson(rng, epilepsy_mean(row, u[j[i] - 1]))
         for i, row in enumerate(x)]
    data = {"N": n, "Y": y, "K": 5, "X": x, "Kc": 4, "N_1": g, "M_1": 1,
            "J_1": j, "Z_1_1": [1] * n, "NC_1": 0, "prior_only": 0}
    return data, {"b": EPI_BETA, "sd_1": EPI_SD}


NB_SHAPE = 2.5


def build_i319_negbin_re(rng, n, g, opt):
    sizes, j, x = epilepsy_design(rng, n, g, opt)
    u = [rng.gauss(0, EPI_SD) for _ in range(g)]
    y = []
    for i, row in enumerate(x):
        mu = epilepsy_mean(row, u[j[i] - 1])
        lam = rng.gammavariate(NB_SHAPE, mu / NB_SHAPE)
        y.append(poisson(rng, lam))
    data = {"N": n, "Y": y, "K": 5, "X": x, "Kc": 4, "N_1": g, "M_1": 1,
            "J_1": j, "Z_1_1": [1] * n, "NC_1": 0, "prior_only": 0}
    return data, {"b": EPI_BETA, "sd_1": EPI_SD, "shape": NB_SHAPE}


def build_s2_threading(rng, n, g, opt):
    """Six fixed effects: two continuous, one binary, one 3-level factor."""
    x1 = [clip(rng.gauss(0, 1), -4, 4) for _ in range(n)]
    x2 = standardize([rng.lognormvariate(0, 0.5) for _ in range(n)])
    b3 = [1 if rng.random() < 0.4 else 0 for _ in range(n)]
    c4 = [categorical(rng, (0.5, 0.3, 0.2)) for _ in range(n)]
    beta = [-0.3, 0.8, -0.5, 0.6, 0.4, -0.7]
    sigma = 1.5
    x = [[1, round(x1[i], 6), round(x2[i], 6), b3[i],
          1 if c4[i] == 1 else 0, 1 if c4[i] == 2 else 0] for i in range(n)]
    y = [round(sum(b * v for b, v in zip(beta, row)) + rng.gauss(0, sigma), 6)
         for row in x]
    data = {"N": n, "Y": y, "K": 6, "X": x, "Kc": 5,
            "grainsize": opt["grainsize"], "prior_only": 0}
    return data, {"b": beta, "sigma": sigma}


def build_ml_threading(rng, n, g, opt):
    """Radon-like: floor, a continuous covariate, a 3-level factor."""
    sizes = group_sizes(rng, n, g, 1.26, False)
    j = index_of(sizes)
    floor = [1 if rng.random() < 0.525 else 0 for _ in j]
    xc = standardize([rng.gauss(0, 1) for _ in j])
    c3 = [categorical(rng, (0.5, 0.3, 0.2)) for _ in j]
    beta = [1.25, -0.70, 0.25, 0.10, -0.15]
    sd_g, sigma = 0.33, 0.76
    u = [rng.gauss(0, sd_g) for _ in range(g)]
    x = [[1, floor[i], round(xc[i], 6), 1 if c3[i] == 1 else 0,
          1 if c3[i] == 2 else 0] for i in range(n)]
    y = [round(sum(b * v for b, v in zip(beta, row)) + u[j[i] - 1]
               + rng.gauss(0, sigma), 6) for i, row in enumerate(x)]
    data = {"N": n, "Y": y, "K": 5, "X": x, "Kc": 4,
            "grainsize": opt["grainsize"], "N_1": g, "M_1": 1, "J_1": j,
            "Z_1_1": [1] * n, "NC_1": 0, "prior_only": 0}
    return data, {"b": beta, "sd_1": sd_g, "sigma": sigma}


VB_ITEMS = 24     # 3 behaviours x 2 situations x 2 modes x 2 (VerbAgg)


def build_vb_item_bern(rng, n, g, opt):
    """persons x 24 items, all covariates categorical, group = item.

    n is rounded to a multiple of 24 (every person answers every item).
    Item-level covariates: btype (curse, scold, shout), situ (other, self),
    mode (want, do); person-level: Gender (23% M).
    """
    persons = max(1, round(n / VB_ITEMS))
    n = persons * VB_ITEMS
    items = [(b, s, m) for b in range(3) for s in range(2) for m in range(2)
             for _ in range(2)]
    beta = [1.70, 0.31, -1.06, -2.10, -1.05, -0.71]
    sd_item = 0.34
    u = [rng.gauss(0, sd_item) for _ in range(VB_ITEMS)]
    gender = [1 if rng.random() < 0.231 else 0 for _ in range(persons)]
    x, j, y = [], [], []
    for item in range(VB_ITEMS):          # sorted by item, as VerbAgg is
        b, s, m = items[item]
        for p in range(persons):
            row = [1, gender[p], 1 if b == 1 else 0, 1 if b == 2 else 0, s, m]
            x.append(row)
            j.append(item + 1)
            eta = sum(c * v for c, v in zip(beta, row)) + u[item]
            y.append(1 if rng.random() < inv_logit(eta) else 0)
    data = {"N": n, "Y": y, "K": 6, "X": x, "Kc": 5, "N_1": VB_ITEMS,
            "M_1": 1, "J_1": j, "Z_1_1": [1] * n, "NC_1": 0, "prior_only": 0}
    return data, {"b": beta, "sd_1": sd_item}


SS_BETA = [251.4, 10.47, 5.0]
SS_SD = (24.7, 5.9)
SS_COR = 0.1
SS_SIGMA = 25.6


def build_ss_slope_gauss(rng, n, g, opt):
    """Days 0..9, one continuous covariate z, random intercept and slope."""
    sizes = group_sizes(rng, n, g, 0.5, opt["balanced"])
    j = index_of(sizes)
    days = [rng.randrange(10) for _ in j]
    z = [clip(rng.gauss(0, 1), -4, 4) for _ in j]
    r1, r2 = [], []
    for _ in range(g):
        a, b = rng.gauss(0, 1), rng.gauss(0, 1)
        r1.append(SS_SD[0] * a)
        r2.append(SS_SD[1] * (SS_COR * a + math.sqrt(1 - SS_COR ** 2) * b))
    x = [[1, days[i], round(z[i], 6)] for i in range(n)]
    y = [round(SS_BETA[0] + SS_BETA[1] * days[i] + SS_BETA[2] * z[i]
               + r1[j[i] - 1] + r2[j[i] - 1] * days[i]
               + rng.gauss(0, SS_SIGMA), 6) for i in range(n)]
    data = {"N": n, "Y": y, "K": 3, "X": x, "Kc": 2, "N_1": g, "M_1": 2,
            "J_1": j, "Z_1_1": [1] * n, "Z_1_2": days, "NC_1": 1,
            "prior_only": 0}
    return data, {"b": SS_BETA, "sd_1": list(SS_SD), "cor_1": SS_COR,
                  "sigma": SS_SIGMA}


# name: (builder, program directory, domain group rule, balanced under the
#        domain rule, anchor in the source data)
MODELS = {
    "sw_re_bern": (build_sw_re_bern, "tests/brms", None, False,
                   "posteriordb wells_data: N=3020, mean(switched)=0.575; "
                   "glm fit on dist/100, arsenic, educ/4"),
    "i319_pois_re": (build_i319_pois_re, "tests/brms",
                     lambda n: n / 4, True,
                     "brms::epilepsy: N=236, 59 patients x 4 visits, "
                     "glmer sd=0.53, zBase=0.70"),
    "i319_negbin_re": (build_i319_negbin_re, "tests/brms",
                       lambda n: n / 4, True, "as i319_pois_re"),
    "s2_threading": (build_s2_threading, "tests/brms", None, False,
                     "fixed effects only; no group structure"),
    "ml_threading": (build_ml_threading, "tools/realistic_brms_stan",
                     lambda n: n / 33, False,
                     "posteriordb radon_all: N=12573, 386 counties, "
                     "log size sd 1.26, floor mean 0.525"),
    "vb_item_bern": (build_vb_item_bern, "tools/realistic_brms_stan",
                     lambda n: VB_ITEMS, False,
                     "lme4::VerbAgg: 7584 rows = 316 persons x 24 items, "
                     "glmer(r2 ~ Gender + btype + situ + mode + (1|item))"),
    "ss_slope_gauss": (build_ss_slope_gauss, "tools/realistic_brms_stan",
                       lambda n: n / 10, True,
                       "lme4::sleepstudy: 180 rows, 18 subjects x 10 days; "
                       "lmer sd 24.7 / 5.9, sigma 25.6"),
}


# ---- checking a data file against the Stan data block --------------------
DECL = re.compile(
    r"^(?:array\s*\[(?P<arr>[^\]]*)\]\s*)?"
    r"(?P<type>int|real|vector|row_vector|matrix|simplex|ordered|"
    r"positive_ordered|unit_vector|cov_matrix|corr_matrix|"
    r"cholesky_factor_cov|cholesky_factor_corr)"
    r"\s*(?:<(?P<bounds>[^>]*)>)?\s*(?:\[(?P<dims>[^\]]*)\])?\s+"
    r"(?P<name>[A-Za-z_]\w*)$")


def data_decls(stan):
    code = kernel_census.strip_comments(stan)
    block = kernel_census.split_blocks(code).get("data", "")
    out = []
    for stmt in block.split(";"):
        stmt = " ".join(stmt.split())
        if not stmt:
            continue
        m = DECL.match(stmt)
        if not m:
            out.append({"name": stmt, "unparsed": True})
            continue
        out.append({"name": m.group("name"), "type": m.group("type"),
                    "arr": split_top(m.group("arr")),
                    "dims": split_top(m.group("dims")),
                    "bounds": bounds_of(m.group("bounds"))})
    return out


def split_top(text):
    if not text:
        return []
    parts, depth, cur = [], 0, ""
    for c in text:
        depth += (c in "([") - (c in ")]")
        if c == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += c
    return parts + [cur.strip()]


def bounds_of(text):
    out = {}
    for part in split_top(text or ""):
        m = re.match(r"(lower|upper)\s*=\s*(.+)$", part)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def evaluate(expr, env):
    """Value of a dimension or bound expression, or None if unsupported."""
    if re.search(r"[^\w\s+\-*()]", expr) or re.search(r"\b\d+\.", expr):
        return None
    try:
        return eval(expr, {"__builtins__": {}}, env)  # names from the data
    except Exception:
        return None


def shape_of(value):
    dims = []
    while isinstance(value, list):
        dims.append(len(value))
        if not value:
            break
        value = value[0]
    return dims


def leaves(value):
    if isinstance(value, list):
        for v in value:
            yield from leaves(v)
    else:
        yield value


def check_data(stan, data):
    """(errors, notes) for names, types, dimensions and bounds."""
    errors, notes = [], []
    decls = data_decls(stan)
    env = {k: v for k, v in data.items()
           if isinstance(v, int) and not isinstance(v, bool)}
    declared = set()
    unchecked = 0
    for d in decls:
        if d.get("unparsed"):
            unchecked += 1
            notes.append("cannot parse declaration: " + d["name"])
            continue
        name = d["name"]
        declared.add(name)
        if name not in data:
            errors.append("missing variable " + name)
            continue
        val = data[name]
        want = [evaluate(e, env) for e in d["arr"]]
        if d["type"] == "matrix" or d["type"].endswith("_matrix") or \
                d["type"].startswith("cholesky"):
            want += [evaluate(e, env) for e in d["dims"][:2]] or [None, None]
        elif d["type"] in ("vector", "row_vector", "simplex", "ordered",
                           "positive_ordered", "unit_vector"):
            want += [evaluate(e, env) for e in d["dims"][:1]] or [None]
        have = shape_of(val)
        if val == [] and 0 in want:
            continue          # an empty array or matrix is written as []
        if len(have) != len(want):
            errors.append("%s: %d dimensions, declared %d"
                          % (name, len(have), len(want)))
            continue
        for k, (h, w) in enumerate(zip(have, want)):
            if w is None:
                unchecked += 1
            elif h != w:
                errors.append("%s: dimension %d is %d, declared %d"
                              % (name, k + 1, h, w))
        flat = list(leaves(val))
        if d["type"] == "int":
            if not all(isinstance(v, int) and not isinstance(v, bool)
                       for v in flat):
                errors.append("%s: declared int but holds non-integers" % name)
        elif not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                     for v in flat):
            errors.append("%s: non-numeric entries" % name)
        for side, test in (("lower", lambda a, b: a >= b),
                           ("upper", lambda a, b: a <= b)):
            if side in d["bounds"] and flat:
                limit = evaluate(d["bounds"][side], env)
                if limit is None:
                    unchecked += 1
                elif not all(test(v, limit) for v in flat
                             if isinstance(v, (int, float))):
                    errors.append("%s: violates %s=%s"
                                  % (name, side, d["bounds"][side]))
    extra = sorted(set(data) - declared)
    if extra:
        notes.append("not declared in the data block (Stan ignores them): "
                     + ", ".join(extra))
    if unchecked:
        notes.append("%d dimensions or bounds could not be evaluated"
                     % unchecked)
    return errors, notes


def check_design(data):
    """What a brms multilevel design must satisfy beyond the declarations."""
    errors = []
    n, k = data["N"], data["K"]
    if data["Kc"] != k - 1:
        errors.append("Kc != K - 1")
    if any(row[0] != 1 for row in data["X"]):
        errors.append("first column of X is not all ones")
    if any(len(row) != k for row in data["X"]):
        errors.append("a row of X does not have K entries")
    if "J_1" in data:
        j = data["J_1"]
        if sorted(set(j)) != list(range(1, data["N_1"] + 1)):
            errors.append("J_1 does not cover 1..N_1 exactly")
        if len(data["Z_1_1"]) != n or any(z != 1 for z in data["Z_1_1"]):
            errors.append("Z_1_1 is not all ones")
    if "N" in data and len(data["Y"]) != n:
        errors.append("len(Y) != N")
    return errors


def summarize(data):
    out = {"N": data["N"]}
    y = data["Y"]
    out["Y"] = {"mean": round(statistics.fmean(y), 4), "min": min(y),
                "max": max(y)}
    if "J_1" in data:
        sizes = {}
        for k in data["J_1"]:
            sizes[k] = sizes.get(k, 0) + 1
        s = sorted(sizes.values())
        out["G"] = data["N_1"]
        out["group_size"] = {"min": s[0], "median": s[len(s) // 2],
                             "max": s[-1]}
    info = kernel_census.collapsibility(
        data, {"dense": True, "gather": int("J_1" in data)})
    out["unique_predictor_rows"] = info["unique_rows"]
    out["unique_row_share"] = round(info["ratio"], 4)
    return out


# ---- driver --------------------------------------------------------------
def write_json(path, data):
    path.write_text(json.dumps(data, separators=(",", ":")))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate(args):
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "groups": args.groups,
                "grainsize": args.grainsize, "shuffle": args.shuffle,
                "files": {}}
    failures = 0
    for name in args.models:
        build, srcdir, domain, balanced, anchor = MODELS[name]
        src = REPO / srcdir / (name + ".stan")
        shutil.copyfile(src, out / (name + ".stan"))
        stan = src.read_text()
        for n in args.sizes:
            rng = random.Random("%d/%s/%d" % (args.seed, name, n))
            g = groups_for(args.groups, n, domain)
            opt = {"grainsize": args.grainsize,
                   "balanced": args.groups == "domain" and balanced}
            data, truth = build(rng, n, g, opt)
            if args.shuffle and "J_1" in data:
                data = shuffle_rows(rng, data)
            path = out / ("%s_N%d.json" % (name, n))
            write_json(path, data)
            # read back what was written, as a consumer would
            back = json.loads(path.read_text())
            errors, notes = check_data(stan, back)
            errors += check_design(back)
            info = summarize(back)
            manifest["files"][path.name] = {
                "model": name, "requested_N": n, "anchor": anchor,
                "truth": truth, "summary": info, "sha256": sha256(path),
                "bytes": path.stat().st_size, "errors": errors,
                "notes": notes}
            status = "ok" if not errors else "FAIL " + "; ".join(errors)
            failures += bool(errors)
            print("%-30s N=%-7d G=%-6s unique rows %-6d %s"
                  % (path.name, back["N"], info.get("G", "-"),
                     info["unique_predictor_rows"], status))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1,
                                                  sort_keys=True))
    print("wrote %d data files to %s" % (len(manifest["files"]), out))
    return failures


def shuffle_rows(rng, data):
    n = data["N"]
    order = list(range(n))
    rng.shuffle(order)
    out = dict(data)
    for key, v in data.items():
        if isinstance(v, list) and len(v) == n:
            out[key] = [v[i] for i in order]
    return out


def check_fixtures(directory):
    """Run the structural check over every .stan/.json pair in a directory."""
    bad, notes, total = [], 0, 0
    for stan in sorted(directory.glob("*.stan")):
        js = stan.with_suffix(".json")
        if not js.exists():
            continue
        total += 1
        errors, note = check_data(stan.read_text(), json.loads(js.read_text()))
        notes += bool(note)
        if errors:
            bad.append((stan.stem, errors))
    print("%d fixtures checked, %d rejected, %d with notes"
          % (total, len(bad), notes))
    for name, errors in bad:
        print("  %s: %s" % (name, "; ".join(errors)))
    return len(bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outdir", type=pathlib.Path, nargs="?",
                    default=pathlib.Path("/tmp/q1_corpus_data"))
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--models", nargs="+", default=list(MODELS),
                    choices=list(MODELS))
    ap.add_argument("--groups", choices=("anchored", "sqrt", "domain"),
                    default="anchored")
    ap.add_argument("--grainsize", type=int, default=100,
                    help="reduce_sum grain size (tests/brms uses 100)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--shuffle", action="store_true",
                    help="randomize the row order instead of grouping rows")
    ap.add_argument("--check-fixtures", type=pathlib.Path, metavar="DIR",
                    help="only check the .stan/.json pairs in DIR")
    args = ap.parse_args()
    if args.check_fixtures:
        return 1 if check_fixtures(args.check_fixtures) else 0
    return 1 if generate(args) else 0


if __name__ == "__main__":
    sys.exit(main())
