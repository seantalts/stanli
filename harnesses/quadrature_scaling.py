#!/usr/bin/env python3
"""How the gradient of a one-dimensional integral scales with its parameter count.

Stan Math differentiates integrate_1d with one adaptive integral per
parameter, and each node of each integral runs a nested reverse pass over
all P parameters, so a gradient costs O(P^2) integrand sweeps. stanli
integrates the value and every partial in one vector-valued pass. This
harness times bench_grad on generated models over a range of P, so that a
change that brings back the quadratic shows up as a steep column.

Each case is one integrand and one pair of limits, run through each of
the three integrators (integrate_1d, the double exponential rule and
Gauss-Kronrod). The cases cover data limits, active limits with a < 0 < b
(the endpoint terms and the split at zero), a half line, the whole line,
and an integrand with atan(), which the direct Jacobian path does not take.

    harnesses/quadrature_scaling.py build-rel/bench_grad
    harnesses/quadrature_scaling.py base/bench_grad build-rel/bench_grad \\
        --ps 1,16,64,256 --rounds 3

With two or more binaries the runs interleave A B B A in each round, and
the report gives the median microseconds per gradient for each binary and
the ratio of the first to each later one (above 1 means the later one is
faster). The models compile once, with this checkout's stanli-compile.
"""
import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import toolchain  # noqa: E402

# An integrand that every partial needs: theta[k] multiplies x^k / k inside
# exp(), so no partial is zero and none converges much sooner than f.
SMOOTH = """
    real s = 0;
    real xk = 1;
    for (k in 1:num_elements(theta)) { xk *= x; s += theta[k] * xk / k; }
    return exp(-s);
"""
# The same shape on an unbounded range: a Gaussian factor keeps it
# integrable, and the polynomial in the exponent stays bounded.
GAUSS = """
    real s = 0;
    for (k in 1:num_elements(theta)) s += theta[k] * inv_logit(x - 0.1 * k);
    return exp(-0.5 * square(x) - 0.1 * s);
"""
# The same with atan(), which the direct Jacobian path does not take, so
# each node runs one forward and one backward sweep of the callback.
ATAN = """
    real s = 0;
    for (k in 1:num_elements(theta)) s += theta[k] * atan(x - 0.1 * k);
    return exp(-0.5 * square(x) - 0.1 * s);
"""

# (name, integrand body, lower limit, upper limit)
CASES = [
    ("data [0,1]", SMOOTH, "0.0", "1.0"),
    ("active a<0<b", GAUSS, "a", "b"),
    ("active [a,inf)", GAUSS, "a", "positive_infinity()"),
    ("(-inf,inf)", GAUSS, "negative_infinity()", "positive_infinity()"),
    ("atan (-inf,inf)", ATAN, "negative_infinity()", "positive_infinity()"),
]

CALLS = {
    "integrate_1d": "integrate_1d(legacy, {lo}, {hi}, to_array_1d(theta), x_r, x_i)",
    "double_exponential": "integrate_1d_double_exponential(f, {lo}, {hi}, theta)",
    "gauss_kronrod": "integrate_1d_gauss_kronrod(f, {lo}, {hi}, theta)",
}


def model_source(body, lo, hi, method):
    call = CALLS[method].format(lo=lo, hi=hi)
    return f"""functions {{
  real f(real x, real xc, vector theta) {{{body}  }}
  real legacy(real x, real xc, array[] real theta, array[] real x_r,
              array[] int x_i) {{{body}  }}
}}
data {{ int P; }}
transformed data {{ array[0] real x_r; array[0] int x_i; }}
parameters {{
  vector<lower=0>[P] theta;
  real<upper=-0.1> a;
  real<lower=0.1> b;
}}
model {{
  theta ~ normal(0, 1);
  a ~ normal(-1, 0.2);
  b ~ normal(1, 0.2);
  target += log({call});
}}
"""


def time_one(binary, mir, data, measure_ms):
    """Microseconds per gradient, or NaN when bench_grad finds no point."""
    out = subprocess.run(
        [str(binary), str(mir), str(data), "--timed", "--warmup-ms", "50",
         "--measure-ms", str(measure_ms), "--points", "1"],
        capture_output=True, text=True)
    lines = [line for line in out.stdout.splitlines() if line.startswith("{")]
    if out.returncode != 0 or not lines:
        print(f"# {binary} {mir.name} {data.name}: {out.stderr.strip()[-300:]}",
              file=sys.stderr, flush=True)
        return float("nan")
    point = json.loads(lines[-1])["points"][0]
    return point["elapsed_ns"] / point["iterations"] / 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("binaries", nargs="+", type=pathlib.Path,
                    help="bench_grad binaries; the first is the baseline")
    ap.add_argument("--ps", default="1,4,16,64,256",
                    help="comma-separated parameter counts")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--measure-ms", type=int, default=200)
    ap.add_argument("--cases", default="",
                    help="comma-separated substrings of case names to keep")
    ap.add_argument("--methods", default=",".join(CALLS))
    args = ap.parse_args()
    ps = [int(p) for p in args.ps.split(",")]
    keep = [c for c in args.cases.split(",") if c]
    cases = [c for c in CASES if not keep or any(k in c[0] for k in keep)]
    methods = args.methods.split(",")
    compile_ = toolchain.stanli_compile()

    with tempfile.TemporaryDirectory(prefix="quad-scaling-") as tmp:
        work = pathlib.Path(tmp)
        for p in ps:
            (work / f"P{p}.json").write_text(json.dumps({"P": p}))
        header = "case | method | P | " + " | ".join(
            f"us[{i}]" for i in range(len(args.binaries)))
        if len(args.binaries) > 1:
            header += " | " + " | ".join(
                f"0/{i}" for i in range(1, len(args.binaries)))
        print(header, flush=True)
        for ci, (name, body, lo, hi) in enumerate(cases):
            for method in methods:
                stan = work / f"c{ci}_{method}.stan"
                mir = work / f"c{ci}_{method}.sexp"
                stan.write_text(model_source(body, lo, hi, method))
                subprocess.run([str(compile_), "--output", str(mir), str(stan)],
                               check=True, capture_output=True)
                for p in ps:
                    data = work / f"P{p}.json"
                    times = [[] for _ in args.binaries]
                    for _ in range(args.rounds):
                        order = list(range(len(args.binaries)))
                        for i in order + order[::-1]:
                            times[i].append(time_one(args.binaries[i], mir, data,
                                                     args.measure_ms))
                    med = [statistics.median(t) for t in times]
                    row = f"{name} | {method} | {p} | " + " | ".join(
                        f"{m:.2f}" for m in med)
                    if len(med) > 1:
                        row += " | " + " | ".join(
                            f"{med[0] / m:.2f}" for m in med[1:])
                    print(row, flush=True)


if __name__ == "__main__":
    main()
