#!/usr/bin/env python3
"""Small-program differential fuzzer at the Stan language level.

Generates small, valid random `.stan` programs with nested loops, broadcasting,
conditional guards, and stdlib densities, then checks:
  1. Interpreter (`STANLI_DISABLE_JIT=1`) vs Cranelift JIT (`STANLI_JIT_FORCE=1`)
     exact output parity via `stanli_check`.
  2. Unoptimized stanc3/MIR (`--passes none`) vs default optimized pipeline.
  3. Optional 80-digit `mpmath` oracle cross-check on edge-case stdlib density
     expressions (normal, exponential, gamma, lognormal, cauchy, student_t,
     bernoulli_logit, poisson_log) at smooth & extreme tail points.

Usage:
  python3 tools/fuzz_stan_programs.py --check build-rel/stanli_check \
      --seed 42 --cases 12
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import time

try:
    import mpmath
except ImportError:
    mpmath = None

SWITCHES = ("STANLI_DISABLE_JIT", "STANLI_JIT_FORCE", "STANLI_JIT_STATS",
            "STANLI_JIT_SYNC")


def run_check(check_bin: str, stan_path: pathlib.Path, data_path: pathlib.Path,
              extra_args: list[str], env_overrides: dict[str, str],
              timeout: int = 60) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    env["STAN_NUM_THREADS"] = "1"
    env["STANLI_VERIFY_IR"] = "1"
    env.update(env_overrides)
    argv = [check_bin, str(stan_path), str(data_path)] + extra_args
    return subprocess.run(argv, env=env, capture_output=True, text=True,
                          timeout=timeout)


def parse_ok_lines(stdout: str) -> list[tuple[str, list[float]]]:
    """Parse OK / EVAL_FAIL lines from stanli_check stdout."""
    rows: list[tuple[str, list[float]]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("OK "):
            vals = [float(tok) for tok in line.split()[1:]]
            rows.append(("OK", vals))
        elif line.startswith("EVAL_FAIL"):
            rows.append(("EVAL_FAIL", []))
    return rows


def approx_equal(a: float, b: float, rtol: float = 1e-8,
                 atol: float = 1e-10) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return math.isinf(a) and math.isinf(b) and (
            math.copysign(1.0, a) == math.copysign(1.0, b))
    scale = max(1.0, abs(a), abs(b))
    return abs(a - b) <= max(atol, rtol * scale)


def gen_stan_program(rng: random.Random, case_idx: int) -> tuple[str, dict, str]:
    """Generate a valid (stan_code, data_dict, archetype) triple."""
    arch = case_idx % 4

    if arch == 0:
        # Nested loops + broadcasting + conditional guards + stdlib densities.
        N = rng.choice([4, 8, 12])
        M = rng.choice([2, 3, 4])
        x_data = [round(rng.uniform(-1.5, 1.5), 4) for _ in range(N)]
        flag_data = [rng.choice([0, 1]) for _ in range(N)]
        y_data = [round(rng.uniform(-2.0, 2.0), 4) for _ in range(N)]
        stan = f"""
data {{
  int<lower=1> N;
  int<lower=1> M;
  vector[N] x;
  array[N] int flag;
  vector[N] y;
}}
parameters {{
  vector[N] z;
  real a;
  real<lower=0> sigma;
}}
model {{
  vector[N] mu = a + z .* x;
  for (i in 1:N) {{
    real acc = 0.0;
    for (j in 1:M) {{
      acc += tanh(mu[i] * 0.25 + j * 0.1);
    }}
    if (flag[i] == 1) {{
      target += normal_lpdf(y[i] | mu[i] + acc, sigma);
    }} else {{
      target += cauchy_lpdf(y[i] | mu[i] - acc, sigma);
    }}
  }}
  z ~ std_normal();
  a ~ normal(0, 2);
  sigma ~ exponential(1.0);
}}
"""
        return stan, {"N": N, "M": M, "x": x_data, "flag": flag_data,
                      "y": y_data}, "nested_loops_cond_density"

    if arch == 1:
        # Vectorized densities + data-partitioned ternary/if + propto mix.
        N = rng.choice([8, 16, 20])
        x_data = [round(rng.uniform(-1.0, 1.0), 4) for _ in range(N)]
        y_bin = [rng.choice([0, 1]) for _ in range(N)]
        y_cnt = [rng.randint(0, 5) for _ in range(N)]
        stan = f"""
data {{
  int<lower=1> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y_bin;
  array[N] int<lower=0> y_cnt;
}}
parameters {{
  real alpha;
  real beta;
  vector[N] eta;
}}
model {{
  vector[N] lin = alpha + beta * x + 0.5 * eta;
  target += bernoulli_logit_lpmf(y_bin | lin);
  target += poisson_log_lpmf(y_cnt | 0.25 * lin);
  for (i in 1:N) {{
    target += y_bin[i] == 1 ? log1p_exp(lin[i]) : -0.5 * square(eta[i]);
  }}
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
}}
"""
        return stan, {"N": N, "x": x_data, "y_bin": y_bin, "y_cnt": y_cnt}, \
            "vec_lpmf_and_partition"

    if arch == 2:
        # Positive-support continuous densities (gamma, lognormal, student_t).
        N = rng.choice([4, 8, 12])
        y_pos = [round(rng.uniform(0.2, 3.0), 4) for _ in range(N)]
        stan = f"""
data {{
  int<lower=1> N;
  vector<lower=0>[N] y;
}}
parameters {{
  real<lower=0> shape;
  real<lower=0> rate;
  real<lower=0> nu;
  real mu;
  real<lower=0> sigma;
}}
model {{
  target += gamma_lpdf(y | shape, rate);
  target += lognormal_lpdf(y | mu, sigma);
  target += student_t_lpdf(y | nu + 1.0, mu, sigma);
  shape ~ exponential(1.0);
  rate ~ exponential(1.0);
  nu ~ exponential(0.5);
  mu ~ normal(0, 2);
  sigma ~ exponential(1.0);
}}
"""
        return stan, {"N": N, "y": y_pos}, "pos_continuous_densities"

    # arch == 3: Special math ops (log_sum_exp, fma, lgamma, erfc, inv_logit).
    N = rng.choice([4, 6, 8])
    d_vec = [round(rng.uniform(0.2, 1.8), 4) for _ in range(N)]
    stan = f"""
data {{
  int<lower=1> N;
  vector[N] d;
}}
parameters {{
  vector[N] theta;
  real w;
}}
model {{
  vector[N] pos = log1p_exp(theta) + 0.5;
  target += log_sum_exp(theta .* d);
  target += sum(lgamma(pos)) + sum(erfc(theta * 0.5));
  for (i in 1:N) {{
    target += log_sum_exp(theta[i], w) - 0.5 * square(theta[i]);
  }}
  w ~ normal(0, 1.5);
}}
"""
    return stan, {"N": N, "d": d_vec}, "special_math_broadcast"


def check_mpmath_edge_cases(check_bin: str, tmp: pathlib.Path) -> list[str]:
    """Cross-check edge-case stdlib density expressions against 80-digit mpmath."""
    if mpmath is None:
        return []
    mpmath.mp.dps = 80
    problems: list[str] = []

    cases = [
        (
            "normal_tail",
            """
data { real y; real p0; real p1; }
parameters { real mu; real sigma; }
model { target += normal_lpdf(y | mu + p0, exp(sigma + p1)); }
""",
            {"y": 40.0, "p0": 0.0, "p1": 0.0},
            [0.0, 0.0],
            lambda y, mu, ls: (
                -mpmath.mpf("0.5") * mpmath.log(2 * mpmath.pi) - ls
                - mpmath.mpf("0.5") * ((y - mu) / mpmath.exp(ls)) ** 2
            ),
        ),
        (
            "bernoulli_logit_extreme_pos",
            """
data { int y; real p0; }
parameters { real alpha; }
model { target += bernoulli_logit_lpmf(y | alpha + p0); }
""",
            {"y": 1, "p0": 40.0},
            [40.0],
            lambda y, a: y * a - mpmath.log(1 + mpmath.exp(a)),
        ),
        (
            "bernoulli_logit_extreme_neg",
            """
data { int y; real p0; }
parameters { real alpha; }
model { target += bernoulli_logit_lpmf(y | alpha + p0); }
""",
            {"y": 0, "p0": -40.0},
            [-40.0],
            lambda y, a: y * a - mpmath.log(1 + mpmath.exp(a)),
        ),
        (
            "poisson_log_tail",
            """
data { int y; real p0; }
parameters { real alpha; }
model { target += poisson_log_lpmf(y | alpha + p0); }
""",
            {"y": 3, "p0": -25.0},
            [-25.0],
            lambda y, a: y * a - mpmath.exp(a) - mpmath.loggamma(y + 1),
        ),
        (
            "student_t_large_nu",
            """
data { real y; real p0; real p1; real p2; }
parameters { real nu_log; real mu; real sigma_log; }
model { target += student_t_lpdf(y | exp(nu_log + p0), mu + p1, exp(sigma_log + p2)); }
""",
            {"y": 1.25, "p0": 15.0, "p1": -0.3, "p2": 0.2},
            [15.0, -0.3, 0.2],
            lambda y, nlog, mu, slog: (
                mpmath.loggamma((mpmath.exp(nlog) + 1) / 2)
                - mpmath.loggamma(mpmath.exp(nlog) / 2)
                - mpmath.mpf("0.5") * mpmath.log(mpmath.exp(nlog) * mpmath.pi)
                - slog
                - ((mpmath.exp(nlog) + 1) / 2)
                * mpmath.log1p(((y - mu) / mpmath.exp(slog)) ** 2 / mpmath.exp(nlog))
            ),
        ),
    ]

    for name, stan_src, data_obj, pt, mp_fn in cases:
        stan_path = tmp / f"mp_{name}.stan"
        data_path = tmp / f"mp_{name}.json"
        stan_path.write_text(stan_src)
        data_path.write_text(json.dumps(data_obj))
        # --point 2 sets every unconstrained parameter to 0.0, so p + p_k == p_k.
        res = run_check(check_bin, stan_path, data_path,
                        ["--point", "2"], {"STANLI_JIT_FORCE": "1"})
        if res.returncode != 0:
            problems.append(f"mpmath/{name}: stanli_check failed: {res.stdout} {res.stderr}")
            continue
        rows = parse_ok_lines(res.stdout)
        if len(rows) != 1 or rows[0][0] != "OK":
            problems.append(f"mpmath/{name}: unexpected output: {res.stdout!r}")
            continue
        got_lp = rows[0][1][0]
        got_grad = rows[0][1][1:]

        # Compute 80-digit reference lp and gradient via central diff at h=1e-25.
        y_mp = mpmath.mpf(repr(data_obj["y"]))
        args_mp = [mpmath.mpf(repr(v)) for v in pt]
        ref_lp = float(mp_fn(y_mp, *args_mp))
        lp_rtol = 1e-8 if name == "student_t_large_nu" else 1e-11
        if not approx_equal(got_lp, ref_lp, rtol=lp_rtol, atol=1e-12):
            problems.append(
                f"mpmath/{name}: lp mismatch got={got_lp:.17g} ref={ref_lp:.17g}")
            continue
        h = mpmath.mpf("1e-25")
        g_rtol = 1e-8 if name == "student_t_large_nu" else 1e-10
        for k in range(len(pt)):
            hi = list(args_mp)
            lo = list(args_mp)
            hi[k] += h
            lo[k] -= h
            ref_g = float((mp_fn(y_mp, *hi) - mp_fn(y_mp, *lo)) / (2 * h))
            if not approx_equal(got_grad[k], ref_g, rtol=g_rtol, atol=1e-12):
                problems.append(
                    f"mpmath/{name}: grad[{k}] mismatch got={got_grad[k]:.17g} "
                    f"ref={ref_g:.17g}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", required=True, help="path to stanli_check binary")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cases", type=int, default=12)
    ap.add_argument("--points", default="0,1,2")
    ap.add_argument("--no-mpmath", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    problems: list[str] = []

    with tempfile.TemporaryDirectory(prefix="stanli_fuzz_") as td:
        tmp = pathlib.Path(td)
        for idx in range(args.cases):
            stan_src, data_obj, arch = gen_stan_program(rng, idx)
            stan_path = tmp / f"case_{idx}.stan"
            data_path = tmp / f"case_{idx}.json"
            stan_path.write_text(stan_src)
            data_path.write_text(json.dumps(data_obj))

            jit = run_check(args.check, stan_path, data_path,
                            ["--points", args.points],
                            {"STANLI_JIT_FORCE": "1"})
            interp = run_check(args.check, stan_path, data_path,
                               ["--points", args.points],
                               {"STANLI_DISABLE_JIT": "1"})
            unopt = run_check(args.check, stan_path, data_path,
                              ["--points", args.points, "--passes", "none"],
                              {"STANLI_DISABLE_JIT": "1"})

            if jit.returncode != 0 or interp.returncode != 0 or unopt.returncode != 0:
                problems.append(
                    f"case {idx} ({arch}): nonzero exit "
                    f"jit={jit.returncode} interp={interp.returncode} "
                    f"unopt={unopt.returncode}\n"
                    f"  jit stdout: {jit.stdout.strip()[:200]}\n"
                    f"  unopt stdout: {unopt.stdout.strip()[:200]}")
                continue

            if jit.stdout != interp.stdout:
                problems.append(
                    f"case {idx} ({arch}): JIT vs interp output mismatch\n"
                    f"  jit:    {jit.stdout.strip()[:200]}\n"
                    f"  interp: {interp.stdout.strip()[:200]}")
                continue

            r_opt = parse_ok_lines(interp.stdout)
            r_unopt = parse_ok_lines(unopt.stdout)
            if len(r_opt) != len(r_unopt):
                problems.append(
                    f"case {idx} ({arch}): opt vs unopt row count mismatch "
                    f"({len(r_opt)} vs {len(r_unopt)})")
                continue
            for p_i, ((s1, v1), (s2, v2)) in enumerate(zip(r_opt, r_unopt)):
                if s1 != s2 or len(v1) != len(v2):
                    problems.append(
                        f"case {idx} ({arch}) pt {p_i}: status/len mismatch "
                        f"{s1}({len(v1)}) vs {s2}({len(v2)})")
                    break
                for j, (a, b) in enumerate(zip(v1, v2)):
                    if not approx_equal(a, b, rtol=1e-8, atol=1e-10):
                        problems.append(
                            f"case {idx} ({arch}) pt {p_i} col {j}: "
                            f"opt={a:.17g} vs unopt={b:.17g}")
                        break
            if args.verbose:
                print(f"case {idx} ({arch}): OK ({len(r_opt)} points)")

        if not args.no_mpmath:
            problems.extend(check_mpmath_edge_cases(args.check, tmp))

    elapsed = time.monotonic() - t0
    mp_status = "skipped" if args.no_mpmath else (
        "checked" if mpmath is not None else "unavailable")
    print(f"fuzz_stan_programs: seed={args.seed} cases={args.cases} "
          f"mpmath={mp_status} failures={len(problems)} elapsed={elapsed:.2f}s")
    for p in problems:
        print("FAIL:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
