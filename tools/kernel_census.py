#!/usr/bin/env python3
"""Counts the kernel shapes in the brms and rstanarm fixtures.

A "kernel shape" is the tuple (likelihood, link, predictor form, reduction)
of one likelihood term of one model:

  likelihood      the density that scores the response, for example
                  normal_id_glm, poisson_log_glm, normal, bernoulli_logit_glm.
                  Censored terms get "[cens]"; a mixture is one term.
  link            identity, logit, log, probit, ... Taken from the name of
                  the density (poisson_log_glm) or from the inverse link that
                  the model block applies to mu.
  predictor form  dense (a design matrix times b) or intercept-only, then the
                  number of group gather terms (r_k_m[J_k[n]] * Z_k_m[n]),
                  then the structures that brms adds (splines, GP, AR, ...).
  reduction       reduce_sum, glm (a vectorized GLM primitive), vector (a
                  vectorized density) or loop (a scalar call inside a for
                  loop).

The shapes come from the Stan source only, with two exceptions. rstanarm
programs choose their family and link from data flags, so each is resolved
against its .json file (rstanarm_branch below transcribes the `can_do_*`
conditions of the programs). The collapsibility report for brms reads the
.json files: it counts the distinct predictor rows of each model.

Usage: python3 tools/kernel_census.py [--json OUT.json] [--csv OUT.csv]
           [--top N] [--threshold SHARE] [--brms DIR] [--rstanarm DIR]

Limits: this is a static parse. Two models whose source has the same shape
can still run very different code once the data are in (a loop over three
rows or three million). Shares of fixtures are not shares of real use: the
brms directory is a sweep that covers each feature once, on 40 simulated
rows.
"""
import argparse
import collections
import csv
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

BLOCK_NAMES = ("functions", "data", "transformed data", "parameters",
               "transformed parameters", "model", "generated quantities")
DENSITY = re.compile(r"\b([A-Za-z_]\w*?)_(lpdf|lpmf|lupdf|lupmf|lccdf|lcdf)"
                     r"\s*\(")
RESPONSE_TOKEN = re.compile(r"^(Y|y|Yl|Y_\w+|Yl_\w+)$")
SCALAR_INDEX = re.compile(r"^\s*\w+\s*\[\s*[A-Za-z_]\w*\s*\]\s*$")
GATHER = re.compile(r"\br_\d+_\w+\s*\[\s*(?:J|JMM)\w*\s*\[")
INV_LINK = re.compile(r"\b(exp|inv_logit|inv|inv_square|inv_sqrt|Phi|"
                      r"inv_cloglog|inv_tan_half)\(\s*-?\s*mu\w*")
# The inverse link that the program applies to mu, named by the link it
# undoes: inv_sqrt(eta) = 1 / sqrt(eta) undoes the 1/mu^2 link.
INV_LINK_NAME = {"exp": "log", "inv_logit": "logit", "inv": "inverse",
                 "inv_square": "inverse-sqrt", "inv_sqrt": "inverse-square",
                 "Phi": "probit", "inv_cloglog": "cloglog",
                 "inv_tan_half": "tan-half"}

# Structures that brms adds to the predictor, found by name in the program.
EXTRAS = (
    ("spline", re.compile(r"\bZs_\d+_\d+\b|\bXs\b")),
    ("gp", re.compile(r"\bXgp_\w+|\bzgp_\w+|\bgp_pred_\w+|\bgpa?\(|"
                      r"cov_exp_quad|spd_gp_\w+")),
    ("ar", re.compile(r"\bKar\b")),
    ("ma", re.compile(r"\bKma\b")),
    ("cor-time", re.compile(r"normal_time_hom|multi_normal_cholesky_lpdf\("
                            r"\s*stack_vectors")),
    ("car", re.compile(r"sparse_i?car_lpdf|\bzcar\b|\brcar\b")),
    ("sar", re.compile(r"normal_(lag|error)sar_lpdf")),
    ("fcor", re.compile(r"normal_fcor")),
    ("mo", re.compile(r"\bmo\(")),
    ("me", re.compile(r"\bXn_\d+\b")),
    ("mi", re.compile(r"\bJmi_\w+|\bYl_\w+|\bYmi_\w+")),
    ("nl", re.compile(r"\bnlp_\w+")),
    ("dpar", re.compile(r"\b(?:Intercept|b)_(?:sigma|phi|zi|hu|shape|nu|disc|"
                        r"ndt|bs|beta|alpha|quantile|kappa|zoi|coi)\b")),
    ("offset", re.compile(r"\boffsets?\b")),
    ("weights", re.compile(r"\bweights\b")),
    ("mm", re.compile(r"\bJMM_|\bW_\d+_\d+\b")),
    ("trunc", re.compile(r"_lc?cdf\(\s*(?:lb|ub)\b")),
)


def strip_comments(src):
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def split_blocks(src):
    """Top-level blocks of a Stan program, by name."""
    blocks, pos = {}, 0
    head = re.compile(r"(?m)^\s*(" + "|".join(BLOCK_NAMES) + r")\s*\{")
    while True:
        m = head.search(src, pos)
        if not m:
            return blocks
        depth, i = 1, m.end()
        while depth and i < len(src):
            depth += {"{": 1, "}": -1}.get(src[i], 0)
            i += 1
        blocks[m.group(1)] = src[m.end():i - 1]
        pos = i


def first_argument(text, open_paren):
    """Text of the first argument of the call whose '(' is at open_paren."""
    depth, i = 1, open_paren + 1
    while i < len(text) and depth:
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c in "|," and depth == 1:
            return text[open_paren + 1:i]
        i += 1
    return text[open_paren + 1:i - 1]


def function_body(functions, name):
    m = re.search(r"\b" + re.escape(name) + r"\s*\([^)]*\)\s*\{", functions)
    if not m:
        return ""
    depth, i = 1, m.end()
    while depth and i < len(functions):
        depth += {"{": 1, "}": -1}.get(functions[i], 0)
        i += 1
    return functions[m.end():i - 1]


def response_calls(text):
    """(base, suffix, first argument) of each density that scores Y."""
    out = []
    for m in DENSITY.finditer(text):
        arg = first_argument(text, m.end() - 1)
        if any(RESPONSE_TOKEN.match(t) for t in re.findall(r"[A-Za-z_]\w*",
                                                           arg)):
            out.append((m.group(1), m.group(2), arg))
    return out


def link_of(base, model_text, nonlinear):
    glm = {"normal_id_glm": "identity", "bernoulli_logit_glm": "logit",
           "poisson_log_glm": "log", "neg_binomial_2_log_glm": "log",
           "categorical_logit_glm": "logit", "ordered_logistic_glm": "logit"}
    if base in glm:
        return glm[base]
    for key, link in (("ordered_logistic", "logit"), ("probit", "probit"),
                      ("cauchit", "cauchit"), ("cloglog", "cloglog"),
                      ("logit", "logit")):
        if key in base:
            return link
    if re.search(r"_log$|_log_|_log\d", base) or base == "cox_log":
        return "log"
    m = INV_LINK.search(model_text)
    if m:
        return INV_LINK_NAME[m.group(1)]
    return "custom" if nonlinear else "identity"


def brms_terms(src):
    """Kernel-shape rows of one brms program: a list of dicts."""
    code = strip_comments(src)
    blocks = split_blocks(code)
    model = blocks.get("model", "")
    functions = blocks.get("functions", "")
    tparams = blocks.get("transformed parameters", "")
    scope = model + tparams
    calls = [(c, False) for c in response_calls(model)]
    rs = re.search(r"reduce_sum\(\s*(\w+)\s*,", model)
    if rs:
        calls += [(c, True) for c in
                  response_calls(function_body(functions, rs.group(1)))]
    nonlinear = bool(re.search(r"\bnlp_\w+", scope))
    mixture = bool(re.search(r"log_sum_exp\(\s*ps\s*\)", model))

    # one row per distinct (family, censoring, reduction)
    cens_bases = {b for (b, s, _), _ in calls if s in ("lccdf", "lcdf")}
    terms, seen = [], set()
    for (base, suffix, arg), in_reduce in calls:
        if suffix in ("lccdf", "lcdf"):
            continue          # folded into the family's own row below
        if in_reduce:
            red = "reduce_sum"
        elif "_glm" in base:
            red = "glm"
        elif SCALAR_INDEX.match(arg):
            red = "loop"
        else:
            red = "vector"
        name = base + ("[cens]" if base in cens_bases else "")
        key = (name, red)
        if key in seen:
            continue
        seen.add(key)
        terms.append({"likelihood": name,
                      "link": link_of(base, scope, nonlinear),
                      "reduction": red, "inner": base if in_reduce else ""})
    for base in sorted(cens_bases):      # a family seen only through its cdf
        if not any(t["likelihood"].startswith(base) for t in terms):
            terms.append({"likelihood": base + "[cens]",
                          "link": link_of(base, scope, nonlinear),
                          "reduction": "vector", "inner": ""})
    if mixture:
        comps = sorted({t["likelihood"] for t in terms})
        terms = [{"likelihood": "mixture[" + "+".join(comps) + "]",
                  "link": terms[0]["link"] if terms else "identity",
                  "reduction": "loop", "inner": ""}]
    return terms, predictor_form(code, blocks)


def predictor_form(code, blocks):
    model = blocks.get("model", "")
    tparams = blocks.get("transformed parameters", "")
    functions = blocks.get("functions", "")
    scope = model + tparams
    rs = re.search(r"reduce_sum\(\s*(\w+)\s*,", model)
    if rs:
        scope += function_body(functions, rs.group(1))
    dense = bool(re.search(r"\bXc?(?:_\w+)?\b\s*(?:\[[^\]]*\])?\s*\*\s*b|"
                           r"_glm_lp\w+\(\s*\w+(?:\[[^\]]*\])?\s*\|\s*Xc?"
                           r"(?:_\w+)?\b", scope))
    gather = len(set(re.findall(r"\b(r_\d+_\w+)\s*\[\s*(?:J|JMM)\w*\s*\[",
                                scope)))
    extras = [name for name, rx in EXTRAS if rx.search(code)]
    if "csr_matrix_times_vector" in scope:
        extras.append("csr")
    return {"dense": dense, "gather": gather, "extras": sorted(set(extras))}


def form_string(form, coarse=False):
    g = form["gather"]
    parts = ["dense" if form["dense"] else "intercept-only",
             "%dg" % g if g < 3 else "3+g"]
    if form["extras"]:
        parts.append("struct" if coarse else "+".join(form["extras"]))
    return "+".join(parts)


# ---- rstanarm -----------------------------------------------------------
# The programs pick a likelihood from data flags. These functions evaluate the
# same conditions on the .json file (continuous.stan, bernoulli.stan,
# count.stan, polr.stan in rstanarm 2.32.2) and name the branch that runs.
def rstanarm_branch(name, d):
    t = d.get("t", 0)
    g = {0: "0g", 1: "1g", 2: "2g"}.get(t, "3+g")
    csr = d.get("special_case", 0) == 0 and t > 0
    struct = "+csr" if csr else ""
    if name.endswith("glm_gaussian"):
        ols = (d["family"] == 1 and d["link"] == 1 and d.get("SSfun", 0) == 0
               and not d["has_offset"] and t == 0 and not d["prior_PD"]
               and d["dense_X"] and d["N"] > 2
               and d["len_y"] >= d["has_intercept"] + d["K"] + d["K_smooth"])
        assert ols, "rstanarm_glm_gaussian no longer takes the OLS branch"
        return ("mvn_ols", "identity", "dense+" + g, "vector",
                "can_do_OLS: normal likelihood through the X'X statistic")
    if name.endswith("glmer_bernoulli"):
        glm = (d["K"] != 0 and d["link"] == 1 and d["clogit"] == 0
               and not d["has_offset"] and not d["prior_PD"]
               and d["dense_X"] == 1 and not d["has_weights"] and t == 0)
        assert not glm and d["clogit"] == 0 and not d["has_weights"]
        return ("bern[logistic_lcdf+lccdf]", "logit",
                "dense+" + g + struct, "vector",
                "t=%d group terms through csr_matrix_times_vector" % t)
    if name.endswith("nb_count"):
        glm = (d["K"] != 0 and d["link"] == 1 and not d["prior_PD"]
               and d["dense_X"] == 1 and not d["has_weights"] and t == 0)
        assert not glm and d["family"] == 7 and d["link"] == 1
        gather = "+gather(b[V[i]])" if d["special_case"] else struct
        return ("neg_binomial_2_log", "log", "dense+" + g + gather, "vector",
                "special_case=%d, t=%d" % (d["special_case"], t))
    if name.endswith("polr"):
        assert d["link"] == 1 and not d["has_weights"]
        return ("pw_polr[ordered logistic]", "logit", "dense+0g", "loop",
                "likelihood is a Stan function that loops over n")
    raise KeyError(name)


# ---- collapsibility (brms .json data) ----------------------------------
def is_discrete(col, n):
    """A column of at most 20 distinct values (and at most n/2) is discrete."""
    return len(set(col)) <= min(20, n // 2)


def collapsibility(data, form):
    """Distinct predictor rows of one brms data set, from its .json.

    The predictor tuple of an observation holds every per-observation input
    except the response: the design matrix row, group indices, Z values,
    trials, weights. Rows with equal tuples differ only in Y, which a
    sufficient statistic can pool. Columns that are constant carry no
    information and are dropped; group indices (J_*) count as categorical.

    A multivariate or subsetted model has several observation counts (N,
    N_y, N_ypos, ...). Arrays are grouped by length, each group is counted
    against its own length, and the model takes the worst share. If the
    program has a design matrix or group terms but no column of such a
    length holds them, the result is "unresolved" and not collapsible.
    """
    n = data.get("N")
    if not isinstance(n, int):
        return None
    lengths = {n} | {v for k, v in data.items()
                     if re.fullmatch(r"N_[A-Za-z]\w*", k)
                     and isinstance(v, int) and v > 0}
    worst, continuous, design = 0.0, [], 0
    unique = 0
    for size in sorted(lengths):
        flat = {}
        for key, v in data.items():
            if not isinstance(v, list) or len(v) != size or key == "Y" or \
                    re.match(r"^(Y_|Yl_)", key):
                continue
            if v and isinstance(v[0], list):
                for j in range(len(v[0])):
                    flat["%s[%d]" % (key, j)] = [row[j] for row in v]
            else:
                flat[key] = v
        cols = {k: c for k, c in flat.items()
                if not any(isinstance(x, str) or x is None for x in c)}
        design += sum(bool(re.match(r"^(X|J|Z)", k)) for k in cols)
        cols = {k: c for k, c in cols.items() if len(set(c)) > 1}
        if not flat:
            continue
        rows = set(zip(*cols.values())) if cols else {()}
        if len(rows) / size >= worst:
            worst, unique = len(rows) / size, len(rows)
        continuous += sorted(k for k, c in cols.items()
                             if not re.match(r"^JM?M?_", k) and
                             not is_discrete(c, size))
    groups = [(k, data[k]) for k in data if re.fullmatch(r"N_\d+", k)]
    obs_level = [k for k, g in groups if isinstance(g, int) and g * 2 >= n]
    unresolved = design == 0 and bool(form["dense"] or form["gather"])
    return {"N": n, "unique_rows": unique, "ratio": worst,
            "continuous_columns": continuous, "obs_level_groups": obs_level,
            "unresolved": unresolved}


# mo() is left out: a monotonic predictor is an ordered factor, so its rows
# are discrete. Splines and GPs of a covariate are continuous.
STRUCTURAL = {"gp", "ar", "ma", "cor-time", "car", "sar", "fcor", "me", "mi",
              "nl", "spline"}


def verdict(info, form, threshold):
    """Two tiers, and the reasons for being in neither.

    by_value:    few distinct predictor rows (ratio <= threshold), no
                 observation-level groups, no brms structure.
    categorical: by_value, and every covariate column is discrete.
    """
    why = []
    if info["unresolved"]:
        why.append("unresolved: no design column found")
    if info["obs_level_groups"]:
        why.append("observation-level effects")
    blockers = sorted(set(form["extras"]) & STRUCTURAL)
    if blockers:
        why.append("structure: " + "+".join(blockers))
    if info["ratio"] > threshold:
        why.append("unique rows > %.0f%% of N" % (100 * threshold))
    by_value = not why
    return {"by_value": by_value,
            "categorical": by_value and not info["continuous_columns"],
            "reasons": why}


# ---- driver -------------------------------------------------------------
def census(brms_dir, rstanarm_dir, threshold):
    models = []
    for path in sorted(pathlib.Path(brms_dir).glob("*.stan")):
        terms, form = brms_terms(path.read_text())
        info = None
        jpath = path.with_suffix(".json")
        if jpath.exists():
            info = collapsibility(json.loads(jpath.read_text()), form)
        models.append({"suite": "brms", "model": path.stem, "terms": terms,
                       "form": form, "collapse": info})
    for path in sorted(pathlib.Path(rstanarm_dir).glob("*.stan")):
        d = json.loads(path.with_suffix(".json").read_text())
        lik, link, pform, red, note = rstanarm_branch(path.stem, d)
        models.append({"suite": "rstanarm", "model": path.stem,
                       "terms": [{"likelihood": lik, "link": link,
                                  "reduction": red, "inner": "",
                                  "form": pform, "note": note}],
                       "form": None, "collapse": None})
    for m in models:
        for t in m["terms"]:
            t.setdefault("form", form_string(m["form"]) if m["form"] else "")
            t["coarse"] = (t["likelihood"], t["link"],
                           form_string(m["form"], True) if m["form"]
                           else t["form"].split("+csr")[0].split("+gather")[0],
                           t["reduction"])
            t["fine"] = (t["likelihood"], t["link"], t["form"], t["reduction"])
            t["family"] = (t["likelihood"], t["link"])
        if m["collapse"] is not None:
            m["collapse"].update(verdict(m["collapse"], m["form"], threshold))
    return models


def shape_table(models, key, suites):
    """{shape: set(models)} over the chosen suites."""
    table = collections.defaultdict(set)
    for m in models:
        if m["suite"] in suites:
            for t in m["terms"]:
                table[t[key]].add(m["model"])
    return table


def coverage(models, shapes, key, suites):
    """(models with every term in shapes, with some term in it, total)."""
    chosen = [m for m in models if m["suite"] in suites]
    full = sum(all(t[key] in shapes for t in m["terms"]) for m in chosen)
    some = sum(any(t[key] in shapes for t in m["terms"]) for m in chosen)
    return full, some, len(chosen)


def report(models, top, threshold):
    suites = collections.Counter(m["suite"] for m in models)
    print("models: " + ", ".join("%s %d" % kv for kv in sorted(suites.items()))
          + ", total %d" % len(models))
    no_term = [m["model"] for m in models if not m["terms"]]
    multi = [(m["model"], [t["likelihood"] for t in m["terms"]])
             for m in models if len(m["terms"]) > 1]
    print("models with no response term found: %s" % (no_term or "none"))
    print("models with several terms (%d): %s" % (len(multi), multi))

    for key, title in (("fine", "FINE KEY (likelihood, link, predictor form, "
                                "reduction)"),
                       ("coarse", "COARSE KEY (structures folded into "
                                  "'struct')"),
                       ("family", "FAMILY KEY (likelihood, link only)")):
        table = shape_table(models, key, {"brms", "rstanarm"})
        ranked = sorted(table.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        print("\n== %s: %d distinct shapes" % (title, len(ranked)))
        print("%4s %4s %4s  %s" % ("all", "brms", "rsta", "shape"))
        brms_names = {m["model"] for m in models if m["suite"] == "brms"}
        for shape, names in ranked[:top]:
            b = len(names & brms_names)
            print("%4d %4d %4d  %s" % (len(names), b, len(names) - b,
                                       " | ".join(shape)))
        # ties at the sixth place are broken by name, so they are arbitrary
        top6 = {s for s, _ in ranked[:6]}
        print("-- top 6 shapes:")
        for s, names in ranked[:6]:
            print("   %3d  %s" % (len(names), " | ".join(s)))
        for label, st in (("brms", {"brms"}), ("rstanarm", {"rstanarm"}),
                          ("combined", {"brms", "rstanarm"})):
            full, some, n = coverage(models, top6, key, st)
            print("   %-9s every term in top 6: %3d/%d = %5.1f%%;  at least "
                  "one term: %3d/%d = %5.1f%%"
                  % (label, full, n, 100 * full / n, some, n,
                     100 * some / n))
    glm = [m for m in models if any(t["reduction"] in ("glm", "reduce_sum")
                                    for t in m["terms"])]
    print("\n== models that call a vectorized GLM primitive (directly or "
          "through reduce_sum): %d of %d" % (len(glm), len(models)))
    table = collections.defaultdict(set)
    for m in glm:
        for t in m["terms"]:
            if t["reduction"] in ("glm", "reduce_sum"):
                table[(t["likelihood"], t["link"],
                       t["form"].split("+")[0] + "+" +
                       t["form"].split("+")[1])].add(m["model"])
    for shape, names in sorted(table.items(), key=lambda kv: (-len(kv[1]),
                                                              kv[0])):
        print("  %3d  %s   %s" % (len(names), " | ".join(shape),
                                  ", ".join(sorted(names))))
    print("\n== collapsibility of tests/brms (from the .json data)")
    brms = [m for m in models if m["suite"] == "brms" and m["collapse"]]
    cat = sorted(m["model"] for m in brms if m["collapse"]["categorical"])
    val = sorted(m["model"] for m in brms if m["collapse"]["by_value"])
    print("threshold: unique predictor rows <= %.0f%% of N, no "
          "observation-level groups (N_k >= N/2), no brms structure"
          % (100 * threshold))
    print("collapsible, categorical covariates only: %d of %d: %s"
          % (len(cat), len(brms), ", ".join(cat)))
    print("collapsible by value (any covariates): %d of %d; the extra %d: %s"
          % (len(val), len(brms), len(val) - len(cat),
             ", ".join(sorted(set(val) - set(cat)))))
    print("non-collapsible: %d of %d" % (len(brms) - len(val), len(brms)))
    reasons = collections.Counter()
    for m in brms:
        if not m["collapse"]["by_value"]:
            for r in m["collapse"]["reasons"]:
                reasons[r.split(":")[0]] += 1
    print("  by reason (a model can have several): "
          + ", ".join("%s %d" % kv for kv in reasons.most_common()))
    cont = sum(1 for m in brms if not m["collapse"]["by_value"]
               and m["collapse"]["ratio"] > threshold
               and m["collapse"]["continuous_columns"])
    print("  of the 'unique rows' group, %d have a continuous covariate column"
          % cont)
    first = collections.Counter(
        (m["collapse"]["reasons"] + ["?"])[0].split(":")[0]
        if len(m["collapse"]["reasons"]) == 1 else "several"
        for m in brms if not m["collapse"]["by_value"])
    print("  by sole reason: " + ", ".join("%s %d" % kv
                                           for kv in first.most_common()))
    for t in (0.1, 0.25, 0.5, 0.75):
        n = sum(1 for m in brms if m["collapse"]["ratio"] <= t)
        print("  unique rows <= %3.0f%% of N (any structure): %3d models"
              % (100 * t, n))
    lg = [m["model"] for m in brms
          if any(t["likelihood"] in ("normal_id_glm", "normal") and
                 t["link"] == "identity" for t in m["terms"])
          and not (set(m["form"]["extras"]) & STRUCTURAL)]
    print("normal likelihood, identity link, no brms structure (candidates "
          "for the linear-Gaussian form whatever the rows): %d" % len(lg))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--brms", type=pathlib.Path, default=REPO / "tests/brms")
    ap.add_argument("--rstanarm", type=pathlib.Path,
                    default=REPO / "tests/rstanarm")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="largest unique-row share of N that counts as small")
    ap.add_argument("--json", type=pathlib.Path, help="write per-model rows")
    ap.add_argument("--csv", type=pathlib.Path, help="write one row per term")
    args = ap.parse_args()
    models = census(args.brms, args.rstanarm, args.threshold)
    n_stan = {"brms": len(list(args.brms.glob("*.stan"))),
              "rstanarm": len(list(args.rstanarm.glob("*.stan")))}
    got = collections.Counter(m["suite"] for m in models)
    assert dict(got) == n_stan, (got, n_stan)       # one entry per .stan file
    report(models, args.top, args.threshold)
    if args.json:
        args.json.write_text(json.dumps(models, indent=1, sort_keys=True))
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["suite", "model", "likelihood", "link",
                        "predictor_form", "reduction", "collapsible_by_value",
                        "collapsible_categorical",
                        "unique_rows", "N"])
            for m in models:
                c = m["collapse"] or {}
                for t in m["terms"]:
                    w.writerow([m["suite"], m["model"], t["likelihood"],
                                t["link"], t["form"], t["reduction"],
                                c.get("by_value", ""),
                                c.get("categorical", ""),
                                c.get("unique_rows", ""), c.get("N", "")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
