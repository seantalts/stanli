#!/usr/bin/env python3
"""Test points and true values for the standard-library densities.

One generator for every family of runtime/stdlib (registered or pending).
Each argument has a role, and the points cover by construction, each in a
named region:
  base         the family's moderate base point;
  sweep        each argument at small, moderate and large magnitudes, the
               others held at the base point;
  near         the arguments that the formula subtracts or divides close to
               each other (y near sigma, y near mu), at every magnitude;
  near_shape   the same with the shape parameters at 20 and 200;
  log_y        large shapes with large |log y| and y near the scale;
  edge         y near the edge of the support.
For each point it writes the log density and its partials, rounded to
double, and the condition scale A of each (the sum of the magnitudes of the
terms, or of the terms' partials) that the default tier's bound uses
(tools/hp/contract.py). Each value is computed twice, at 120 digits with a
central-difference step of 1e-35 of the argument and at 160 digits with a
step of 1e-50, and the two must agree to 1e-30 of the value's scale.

  python3 tools/stdlib_emit/density_points.py           # writes the table
  python3 tools/stdlib_emit/density_points.py --check   # fails if stale
  python3 tools/stdlib_emit/density_points.py --jobs 28 # in 28 processes

The table is tests/stdlib_density_points.inc, read by test_stdlib_density.
"""
import argparse
import itertools
import math
import multiprocessing
import pathlib
import sys

from mpmath import mp, mpf

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "tests" / "stdlib_density_points.inc"

def terms_of(fam, x):
    """The terms of the family's log density at x (mpf arguments)."""
    if fam == "weibull":
        y, a, s = x
        return [mp.log(a), (a - 1) * mp.log(y), -a * mp.log(s), -(y / s) ** a]
    if fam == "inv_gamma":
        y, a, b = x
        return [-mp.loggamma(a), a * mp.log(b), -(a + 1) * mp.log(y), -b / y]
    if fam == "exp_mod_normal":
        y, m, s, l = x
        return [-mp.log(2), mp.log(l), l * (m - y + l * s * s / 2),
                mp.log(mp.erfc((m - y + l * s * s) / (mp.sqrt(2) * s)))]
    if fam == "skew_normal":
        y, m, s, a = x
        z = (y - m) / s
        return [-mp.log(2 * mp.pi) / 2, -mp.log(s), -z * z / 2,
                mp.log(mp.erfc(-a * z / mp.sqrt(2)))]
    if fam == "skew_double_exponential":
        y, m, s, t = x
        e = (1 - t) * (m - y) / s if y < m else t * (y - m) / s
        return [mp.log(2), -mp.log(s), mp.log(t), mp.log1p(-t), -2 * e]
    if fam == "pareto_type_2":
        y, m, l, a = x
        return [mp.log(a), -mp.log(l), -(a + 1) * mp.log1p((y - m) / l)]
    if fam == "exponential":
        y, b = x
        return [mp.log(b), -b * y]
    if fam == "double_exponential":
        y, m, s = x
        return [-mp.log(2), -mp.log(s), -abs(y - m) / s]
    if fam == "logistic":
        y, m, s = x
        z = (y - m) / s
        return [-mp.log(s), -z, -2 * mp.log1p(mp.exp(-z))]
    if fam == "uniform":
        y, a, b = x
        return [-mp.log(b - a)]
    if fam == "chi_square":
        y, nu = x
        return [-nu * mp.log(2) / 2 - mp.loggamma(nu / 2),
                (nu / 2 - 1) * mp.log(y), -y / 2]
    if fam == "inv_chi_square":
        y, nu = x
        return [-nu * mp.log(2) / 2 - mp.loggamma(nu / 2),
                -(nu / 2 + 1) * mp.log(y), -mpf("0.5") / y]
    if fam == "scaled_inv_chi_square":
        y, nu, s = x
        h = nu / 2
        return [h * mp.log(h) - mp.loggamma(h), nu * mp.log(s),
                -(h + 1) * mp.log(y), -h * s * s / y]
    if fam == "frechet":
        y, a, s = x
        return [mp.log(a), -(a + 1) * mp.log(y), a * mp.log(s),
                -(s / y) ** a]
    if fam == "gumbel":
        y, m, b = x
        z = (y - m) / b
        return [-mp.log(b), -z, -mp.exp(-z)]
    if fam == "loglogistic":
        y, a, b = x
        return [mp.log(b), -b * mp.log(a),
                (b - 1) * mp.log(y), -2 * mp.log1p((y / a) ** b)]
    if fam == "pareto":
        y, ym, a = x
        return [mp.log(a), -(a + 1) * mp.log(y), a * mp.log(ym)]
    if fam == "rayleigh":
        y, s = x
        return [mp.log(y), -2 * mp.log(s), -mpf("0.5") * (y / s) ** 2]
    if fam == "beta_proportion":
        y, m, k = x
        mk = m * k
        return [mp.loggamma(k), -mp.loggamma(mk) - mp.loggamma(k - mk),
                (mk - 1) * mp.log(y) + (k - mk - 1) * mp.log1p(-y)]
    raise KeyError(fam)


# Argument roles, base point and support of each family.
POS = [1e-12, 1e-8, 1e-3, 0.3, 1.0, 3.0, 1e3, 1e8, 1e12]
REAL = [-1e12, -1e8, -1e3, -3.0, -0.5, -0.0, 0.0, 0.5, 3.0, 1e3, 1e8, 1e12]
SHAPE = [1e-3, 0.05, 0.5, 2.0, 7.0, 20.0, 100.0, 200.0]
UNIT = [1e-8, 0.01, 0.3, 0.5, 0.7, 0.99, 1 - 1e-8]
NEAR = [1e-12, 1e-8, 1e-5, 3e-5, 1e-3, 0.1]

FAMILIES = {
    # name: (roles, base, near pairs as (i, j, how): i set near j)
    "weibull": (("pos", "shape", "pos"), (1.5, 2.0, 1.2), [(0, 2, "ratio")], [1]),
    "inv_gamma": (("pos", "shape", "pos"), (1.5, 2.0, 1.2), [(0, 2, "ratio")], [1]),
    "exp_mod_normal": (("real", "real", "pos", "pos"), (0.4, 0.1, 1.1, 0.8),
                       [(0, 1, "diff")], [3]),
    "skew_normal": (("real", "real", "pos", "real"), (0.4, 0.1, 1.1, 0.7),
                    [(0, 1, "diff")], [3]),
    "skew_double_exponential": (("real", "real", "pos", "unit"), (0.4, 0.1, 1.1, 0.3),
                                [(0, 1, "diff")], []),
    "pareto_type_2": (("above", "real", "pos", "shape"), (2.5, 0.5, 1.2, 1.7),
                      [(0, 1, "above")], [3]),
    "exponential": (("pos", "pos"), (1.5, 1.2), [], []),
    "double_exponential": (("real", "real", "pos"), (0.4, 0.1, 1.1),
                           [(0, 1, "diff")], []),
    "logistic": (("real", "real", "pos"), (0.4, 0.1, 1.1), [(0, 1, "diff")], []),
    # y is moved inside [alpha, beta] where a point leaves it outside (jobs).
    "uniform": (("real", "real", "real"), (0.4, -0.5, 1.5), [(2, 1, "diff")], []),
    "chi_square": (("pos", "shape"), (1.5, 3.0), [], [1]),
    "inv_chi_square": (("pos", "shape"), (1.5, 3.0), [], [1]),
    "scaled_inv_chi_square": (("pos", "shape", "pos"), (1.5, 3.0, 1.2),
                              [(0, 2, "ratio")], [1]),
    "frechet": (("pos", "shape", "pos"), (1.5, 2.0, 1.2),
                [(0, 2, "ratio")], [1]),
    "gumbel": (("real", "real", "pos"), (0.4, 0.1, 1.1), [(0, 1, "diff")], []),
    "loglogistic": (("pos", "pos", "shape"), (1.5, 1.2, 2.0),
                    [(0, 1, "ratio")], [2]),
    "pareto": (("above", "pos", "shape"), (2.5, 1.2, 1.7),
               [(0, 1, "above")], [2]),
    "rayleigh": (("pos", "pos"), (1.5, 1.2), [(0, 1, "ratio")], []),
    "beta_proportion": (("unit", "unit", "shape"), (0.4, 0.3, 5.0), [], [2]),
}
MAGS = {"pos": POS, "real": REAL, "shape": SHAPE, "unit": UNIT, "above": POS}


def candidates(fam):
    """[(region, point)] of the family."""
    roles, base, pairs, shapes = FAMILIES[fam]
    pts = [("base", tuple(base))]
    # One argument at a time over its magnitudes.
    for k, r in enumerate(roles):
        for v in MAGS[r]:
            x = list(base)
            if r == "above":
                x[k] = base[1] + v
            else:
                x[k] = v
            pts.append(("sweep", tuple(x)))
    # Near pairs at every magnitude of the reference argument, with the
    # shape parameters at moderate and large values.
    for i, j, how in pairs:
        ref = [v for v in MAGS["real" if how == "diff" else "pos"]
               if not (v == 0.0 and math.copysign(1.0, v) < 0)]
        for rv, d, sign in itertools.product(ref, NEAR, (-1, 1)):
            for sv in ([None] + [20.0, 100.0, 200.0] if shapes else [None]):
                x = list(base)
                if how == "ratio":
                    x[j] = rv
                    x[i] = rv * (1 + sign * d)
                elif how == "diff":
                    x[j] = rv
                    x[i] = rv + sign * d * max(1.0, abs(rv))
                else:  # above: y - mu small and positive, mu at rv
                    if sign < 0:
                        continue
                    x[j] = rv if rv <= 1e3 else 1e3
                    x[i] = x[j] + d
                if sv is not None:
                    for k in shapes:
                        x[k] = sv
                pts.append(("near" if sv is None else "near_shape", tuple(x)))
    # Large shapes with large |log y| for the positive-y families.
    if roles[0] == "pos" and shapes and pairs:
        scale_idx = pairs[0][1]
        for yv, sv in itertools.product([1e-12, 1e-8, 1e8, 1e12],
                                        [20.0, 100.0, 200.0]):
            for d in (-3e-5, 3e-5):
                x = list(base)
                x[0] = yv
                x[scale_idx] = yv * (1 + d)
                x[shapes[0]] = sv
                pts.append(("log_y", tuple(x)))
    # The edge of the support: y near 0 (including subnormals).
    if roles[0] == "pos":
        for yv in (1e-308, 1e-300, 1e-30):
            x = list(base)
            x[0] = yv
            pts.append(("edge", tuple(x)))
        # With alpha = 1, weibull's d/dy stays finite at subnormal y = 1e-308.
        if fam == "weibull":
            x = list(base)
            x[0] = 1e-308
            x[1] = 1.0
            pts.append(("edge", tuple(x)))
    elif roles[0] == "real":
        for yv in (-1e-308, 1e-308):
            x = list(base)
            x[0] = yv
            pts.append(("edge", tuple(x)))
        # log_erfc crossover (x near 15), subnormal erfc boundary (25..27.3),
        # and extreme positive/negative tails.
        if fam == "exp_mod_normal":
            # inner = (mu - y + lambda * sigma^2) / (sqrt(2) * sigma); with
            # mu = 0, sigma = 1, lambda = 1, inner = (1 - y) / sqrt(2).
            for target_x in (-10.0, -5.0, 14.9, 15.0, 15.1, 25.0, 26.5, 27.3,
                             100.0, 1e6):
                pts.append(("edge", (1.0 - target_x * math.sqrt(2.0), 0.0, 1.0, 1.0)))
        elif fam == "skew_normal":
            # inner = -alpha * (y - mu) / (sqrt(2) * sigma); with y = -1,
            # mu = 0, sigma = 1, inner = alpha / sqrt(2).
            for target_x in (-10.0, -5.0, 14.9, 15.0, 15.1, 25.0, 26.5, 27.3,
                             100.0, 1e6):
                pts.append(("edge", (-1.0, 0.0, 1.0, target_x * math.sqrt(2.0))))
    elif roles[0] == "above":
        x = list(base)
        x[0] = 1e-308
        x[1] = 0.0
        pts.append(("edge", tuple(x)))
    return pts


def truth_at(fam, x, dps, rel_step):
    """[lp, A_lp, partials..., A_partials...] at x as mpf, at `dps` digits
    with a central-difference step of rel_step times each argument."""
    with mp.workdps(dps):
        X = [mpf(v) for v in x]
        terms = terms_of(fam, X)
        lp = mp.fsum(terms)
        A = mp.fsum(abs(t) for t in terms)
        roles = FAMILIES[fam][0]
        grads, gA = [], []
        for k in range(len(X)):
            def term_k(i, k=k):
                return lambda v: terms_of(fam, X[:k] + [v] + X[k + 1:])[i]
            # The step is far below the argument's own scale: no step
            # crosses the support's edge. For unconstrained real arguments,
            # floor at 1 so subnormal inputs still perturb sums like m - y.
            scale = max(abs(X[k]), mpf(1)) if roles[k] == "real" else (
                abs(X[k]) if X[k] != 0 else mpf(1))
            h = scale * rel_step
            dk = [mp.diff(term_k(i), X[k], h=h) for i in range(len(terms))]
            grads.append(mp.fsum(dk))
            gA.append(mp.fsum(abs(d) for d in dk))
        return [+v for v in [lp, A] + grads + gA]


def truth(job):
    """(fam, region, x, (lp, A_lp, [partials], [A_partial])), with None in
    place of the values where one is not finite in double."""
    fam, region, x = job
    K = len(FAMILIES[fam][0])
    vals = truth_at(fam, x, 120, mpf("1e-35"))
    if not all(mp.isfinite(v) and abs(v) < mpf("1e300") for v in vals):
        return fam, region, x, None
    check = truth_at(fam, x, 160, mpf("1e-50"))
    for i in range(1 + K):
        o = 0 if i == 0 else 1 + i
        a = 1 if i == 0 else 1 + K + i
        scale = max(abs(vals[o]), vals[a])
        if abs(vals[o] - check[o]) > scale * mpf("1e-30"):
            raise SystemExit("density_points: %s at %r: output %d does not converge: "
                             "%s vs %s" % (fam, x, i, vals[o], check[o]))
    f = [float(v) for v in vals]
    return fam, region, x, (f[0], f[1], f[2:2 + K], f[2 + K:])


def jobs():
    out = []
    for fam in FAMILIES:
        seen = set()
        for region, x in candidates(fam):
            if fam == "uniform":
                if not x[1] < x[2]:
                    continue
                if not x[1] <= x[0] <= x[2]:
                    x = (x[1] + (x[2] - x[1]) / 2, x[1], x[2])
            key = tuple((v, math.copysign(1.0, v)) for v in x)
            if key in seen:
                continue
            seen.add(key)
            if fam == "pareto_type_2" and not x[0] > x[1]:
                continue
            if fam == "pareto" and not (x[1] > 0 and x[0] >= x[1]):
                continue
            out.append((fam, region, x))
    return out


def rows(n_jobs):
    work = jobs()
    if n_jobs > 1:
        with multiprocessing.Pool(n_jobs) as pool:
            done = pool.map(truth, work, chunksize=4)
    else:
        done = [truth(j) for j in work]
    return [r for r in done if r[3] is not None]


def c_double(v):
    fv = float(v)
    if fv == 0.0:
        return "-0.0" if math.copysign(1.0, fv) < 0 else "0.0"
    return float.hex(fv)


def render(n_jobs):
    lines = [
        "// Generated by tools/stdlib_emit/density_points.py; do not edit.",
        "// Points of the standard-library densities and their true values",
        "// (mpmath at 120 digits, rounded): log density, its partials, and the",
        "// condition scale A of each (tools/hp/contract.py).",
        "struct DensityPoint {",
        "  const char* family;",
        "  const char* region;",
        "  double x[4];",
        "  double lp, lp_scale;",
        "  double grad[4], grad_scale[4];",
        "};",
        "inline constexpr DensityPoint kDensityPoints[] = {",
    ]
    for fam, region, x, (lp, A, g, gA) in rows(n_jobs):
        pad = lambda v: list(v) + [0.0] * (4 - len(v))
        lines.append("    {\"%s\", \"%s\", {%s}, %s, %s, {%s}, {%s}}," % (
            fam, region, ", ".join(c_double(v) for v in pad(x)), c_double(lp),
            c_double(A), ", ".join(c_double(v) for v in pad(g)),
            ", ".join(c_double(v) for v in pad(gA))))
    lines.append("};")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    text = render(a.jobs)
    if a.check:
        if not OUT.exists() or OUT.read_text() != text:
            print("density_points: %s is stale; run %s" % (OUT.relative_to(REPO), __file__))
            return 1
        return 0
    OUT.write_text(text)
    print("wrote %s (%d points)" % (OUT.relative_to(REPO), text.count("\n    {")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
