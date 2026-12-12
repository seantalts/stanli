#!/usr/bin/env python3
"""Small-program differential fuzzer at the Stan language level.

Generates small, valid random `.stan` programs with nested loops, broadcasting,
conditional guards, and stdlib densities, then checks:
  1. Interpreter (`STANLI_DISABLE_JIT=1`) vs Cranelift JIT (`STANLI_JIT_FORCE=1`
     with `STANLI_JIT_STATS=1` verifying native JIT compilation and execution)
     exact output parity via `stanli_check`.
  2. Unoptimized stanc3/MIR (`--passes none`) vs default optimized pipeline,
     requiring every requested point and expected gradient width.
  3. Optional 80-digit `mpmath` oracle cross-check on edge-case stdlib density
     expressions (normal, bernoulli_logit ±40, poisson_log, student_t) with
     tail-sensitive relative tolerance.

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
import re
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
JIT_SUMMARY_RE = re.compile(
    r"stanli_jit summary: compiled=(\d+) fallback=(\d+) "
    r"jit_runs=(\d+) interp_runs=(\d+)"
)


def run_check(check_bin: str, stan_path: pathlib.Path, data_path: pathlib.Path,
              extra_args: list[str], env_overrides: dict[str, str],
              arm: str, context: str,
              timeout: int = 60) -> tuple[subprocess.CompletedProcess | None, str | None]:
    env = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    env["STAN_NUM_THREADS"] = "1"
    env["STANLI_VERIFY_IR"] = "1"
    env.update(env_overrides)
    argv = [check_bin, str(stan_path), str(data_path)] + extra_args
    try:
        p = subprocess.run(argv, env=env, capture_output=True, text=True,
                           timeout=timeout)
        return p, None
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        return None, (f"{context} [{arm}]: timeout after {timeout}s\n"
                      f"  stdout: {out.strip()[:240]}\n"
                      f"  stderr: {err.strip()[:240]}")
    except OSError as exc:
        return None, f"{context} [{arm}]: launch error: {exc}"


def parse_points_output(stdout: str,
                        expected_points: list[int]) -> tuple[dict[int, tuple[str, list[float], str]], str | None]:
    """Parse POINT <k> + OK/EVAL_FAIL blocks from stanli_check --points."""
    parsed: dict[int, tuple[str, list[float], str]] = {}
    cur_pt: int | None = None
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("POINT "):
            toks = line.split()
            if len(toks) != 2 or not toks[1].lstrip("-").isdigit():
                return parsed, f"malformed POINT line: {line!r}"
            cur_pt = int(toks[1])
            continue
        if line.startswith("OK "):
            pt_key = cur_pt if cur_pt is not None else (
                expected_points[0] if len(expected_points) == 1 else None)
            if pt_key is None:
                return parsed, f"OK line without preceding POINT header: {line!r}"
            if pt_key in parsed:
                return parsed, f"duplicate result for point {pt_key}"
            try:
                vals = [float(tok) for tok in line.split()[1:]]
            except ValueError as exc:
                return parsed, f"non-numeric OK line for point {pt_key}: {exc}"
            parsed[pt_key] = ("OK", vals, "")
        elif line.startswith("EVAL_FAIL"):
            pt_key = cur_pt if cur_pt is not None else (
                expected_points[0] if len(expected_points) == 1 else None)
            if pt_key is None:
                return parsed, f"EVAL_FAIL without preceding POINT header: {line!r}"
            if pt_key in parsed:
                return parsed, f"duplicate result for point {pt_key}"
            parsed[pt_key] = ("EVAL_FAIL", [], line[len("EVAL_FAIL"):].strip())
    missing = [p for p in expected_points if p not in parsed]
    if missing:
        return parsed, f"missing evaluation rows for points {missing} (stdout={stdout.strip()[:200]!r})"
    extra = [p for p in parsed if p not in expected_points]
    if extra:
        return parsed, f"unexpected point rows {extra}"
    return parsed, None


def verify_jit_executed(stderr: str, context: str) -> str | None:
    m = JIT_SUMMARY_RE.search(stderr)
    if not m:
        return (f"{context} [jit]: missing stanli_jit summary in stderr "
                f"(binary may lack JIT support; stderr={stderr.strip()[:200]!r})")
    compiled, fallback, jit_runs, interp_runs = (int(x) for x in m.groups())
    if compiled == 0 or jit_runs == 0 or fallback > 0 or interp_runs > 0:
        return (f"{context} [jit]: non-native JIT execution "
                f"(compiled={compiled} fallback={fallback} "
                f"jit_runs={jit_runs} interp_runs={interp_runs})")
    return None


def approx_equal(a: float, b: float, rtol: float = 1e-8,
                 atol: float = 1e-10) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return math.isinf(a) and math.isinf(b) and (
            math.copysign(1.0, a) == math.copysign(1.0, b))
    scale = max(1.0, abs(a), abs(b))
    return abs(a - b) <= max(atol, rtol * scale)


def rel_equal_tail(got: float, ref: float, rtol: float = 1e-10,
                   zero_atol: float = 1e-300) -> bool:
    """Tail-sensitive relative comparison that never accepts 0 for nonzero tiny signals."""
    if math.isnan(got) or math.isnan(ref):
        return math.isnan(got) and math.isnan(ref)
    if math.isinf(got) or math.isinf(ref):
        return math.isinf(got) and math.isinf(ref) and (
            math.copysign(1.0, got) == math.copysign(1.0, ref))
    if ref == 0.0:
        return abs(got) <= zero_atol
    return abs(got - ref) <= rtol * abs(ref)


def gen_stan_program(rng: random.Random,
                     case_idx: int) -> tuple[str, dict, str, int]:
    """Generate a valid (stan_code, data_dict, archetype, n_params) tuple."""
    arch = case_idx % 4

    if arch == 0:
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
                      "y": y_data}, "nested_loops_cond_density", N + 2

    if arch == 1:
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
            "vec_lpmf_and_partition", N + 2

    if arch == 2:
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
        return stan, {"N": N, "y": y_pos}, "pos_continuous_densities", 5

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
    return stan, {"N": N, "d": d_vec}, "special_math_broadcast", N + 1


def check_mpmath_edge_cases(check_bin: str, tmp: pathlib.Path,
                            seed: int) -> list[str]:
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
            1e-11,
            1e-10,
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
            1e-10,
            1e-10,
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
            1e-10,
            1e-10,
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
            1e-11,
            1e-10,
        ),
        (
            "student_t_large_nu",
            """
data { real y; real p0; real p1; real p2; }
parameters { real nu_log; real mu; real sigma_log; }
model { target += student_t_lpdf(y | exp(nu_log + p0), mu + p1, exp(sigma_log + p2)); }
""",
            {"y": 1.25, "p0": 10.0, "p1": -0.3, "p2": 0.2},
            [10.0, -0.3, 0.2],
            lambda y, nlog, mu, slog: (
                mpmath.loggamma((mpmath.exp(nlog) + 1) / 2)
                - mpmath.loggamma(mpmath.exp(nlog) / 2)
                - mpmath.mpf("0.5") * mpmath.log(mpmath.exp(nlog) * mpmath.pi)
                - slog
                - ((mpmath.exp(nlog) + 1) / 2)
                * mpmath.log1p(((y - mu) / mpmath.exp(slog)) ** 2 / mpmath.exp(nlog))
            ),
            1e-10,
            1e-5,
        ),
    ]

    for name, stan_src, data_obj, pt, mp_fn, lp_rtol, g_rtol in cases:
        ctx = f"seed={seed} mpmath/{name}"
        stan_path = tmp / f"mp_{name}.stan"
        data_path = tmp / f"mp_{name}.json"
        stan_path.write_text(stan_src)
        data_path.write_text(json.dumps(data_obj))
        # --point 2 sets every unconstrained parameter to 0.0, so p + p_k == p_k.
        res, err = run_check(
            check_bin, stan_path, data_path, ["--point", "2"],
            {"STANLI_JIT_FORCE": "1", "STANLI_JIT_STATS": "1"},
            arm="mpmath_jit", context=ctx)
        if err is not None:
            problems.append(err)
            continue
        assert res is not None
        if res.returncode != 0:
            problems.append(
                f"{ctx}: exit {res.returncode}\n"
                f"  stdout: {res.stdout.strip()[:240]}\n"
                f"  stderr: {res.stderr.strip()[:240]}")
            continue
        jit_err = verify_jit_executed(res.stderr, ctx)
        if jit_err is not None:
            problems.append(jit_err)
            continue
        rows, parse_err = parse_points_output(res.stdout, [2])
        if parse_err is not None:
            problems.append(f"{ctx}: {parse_err}")
            continue
        status, vals, fail_msg = rows[2]
        if status != "OK":
            problems.append(f"{ctx}: unexpected {status}: {fail_msg}")
            continue
        if len(vals) != 1 + len(pt):
            problems.append(
                f"{ctx}: expected {1 + len(pt)} columns (lp + {len(pt)} grads), "
                f"got {len(vals)}")
            continue
        got_lp = vals[0]
        got_grad = vals[1:]

        y_mp = mpmath.mpf(repr(data_obj["y"]))
        args_mp = [mpmath.mpf(repr(v)) for v in pt]
        ref_lp = float(mp_fn(y_mp, *args_mp))
        if not rel_equal_tail(got_lp, ref_lp, rtol=lp_rtol):
            problems.append(
                f"{ctx}: lp mismatch got={got_lp:.17g} ref={ref_lp:.17g} "
                f"(rtol={lp_rtol:g})")
            continue
        h = mpmath.mpf("1e-25")
        for k in range(len(pt)):
            hi = list(args_mp)
            lo = list(args_mp)
            hi[k] += h
            lo[k] -= h
            ref_g = float((mp_fn(y_mp, *hi) - mp_fn(y_mp, *lo)) / (2 * h))
            if not rel_equal_tail(got_grad[k], ref_g, rtol=g_rtol):
                problems.append(
                    f"{ctx}: grad[{k}] mismatch got={got_grad[k]:.17g} "
                    f"ref={ref_g:.17g} (rtol={g_rtol:g})")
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

    if args.cases < 1:
        ap.error("--cases must be >= 1")
    try:
        expected_points = [int(tok.strip()) for tok in args.points.split(",")
                           if tok.strip()]
    except ValueError:
        ap.error(f"invalid --points list: {args.points!r}")
    if not expected_points:
        ap.error("--points must name at least one point")

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    problems: list[str] = []

    with tempfile.TemporaryDirectory(prefix="stanli_fuzz_") as td:
        tmp = pathlib.Path(td)
        for idx in range(args.cases):
            stan_src, data_obj, arch, n_params = gen_stan_program(rng, idx)
            ctx = f"seed={args.seed} case={idx} ({arch})"
            stan_path = tmp / f"case_{idx}.stan"
            data_path = tmp / f"case_{idx}.json"
            stan_path.write_text(stan_src)
            data_path.write_text(json.dumps(data_obj))

            jit, err_jit = run_check(
                args.check, stan_path, data_path, ["--points", args.points],
                {"STANLI_JIT_FORCE": "1", "STANLI_JIT_STATS": "1"},
                arm="jit", context=ctx)
            interp, err_interp = run_check(
                args.check, stan_path, data_path, ["--points", args.points],
                {"STANLI_DISABLE_JIT": "1"},
                arm="interp", context=ctx)
            unopt, err_unopt = run_check(
                args.check, stan_path, data_path,
                ["--points", args.points, "--passes", "none"],
                {"STANLI_DISABLE_JIT": "1"},
                arm="unopt", context=ctx)

            arm_errors = [e for e in (err_jit, err_interp, err_unopt) if e]
            if arm_errors:
                for e in arm_errors:
                    print("FAIL:", e, flush=True)
                    problems.append(e)
                continue
            assert jit is not None and interp is not None and unopt is not None

            if jit.returncode != 0 or interp.returncode != 0 or unopt.returncode != 0:
                msg = (
                    f"{ctx}: nonzero exit "
                    f"jit={jit.returncode} interp={interp.returncode} "
                    f"unopt={unopt.returncode}\n"
                    f"  jit stdout:    {jit.stdout.strip()[:200]}\n"
                    f"  jit stderr:    {jit.stderr.strip()[:200]}\n"
                    f"  interp stdout: {interp.stdout.strip()[:200]}\n"
                    f"  interp stderr: {interp.stderr.strip()[:200]}\n"
                    f"  unopt stdout:  {unopt.stdout.strip()[:200]}\n"
                    f"  unopt stderr:  {unopt.stderr.strip()[:200]}"
                )
                print("FAIL:", msg, flush=True)
                problems.append(msg)
                continue

            jit_err = verify_jit_executed(jit.stderr, ctx)
            if jit_err is not None:
                print("FAIL:", jit_err, flush=True)
                problems.append(jit_err)
                continue

            if jit.stdout != interp.stdout:
                msg = (f"{ctx}: JIT vs interp output mismatch\n"
                       f"  jit:    {jit.stdout.strip()[:200]}\n"
                       f"  interp: {interp.stdout.strip()[:200]}")
                print("FAIL:", msg, flush=True)
                problems.append(msg)
                continue

            r_opt, parse_opt_err = parse_points_output(interp.stdout,
                                                       expected_points)
            r_unopt, parse_unopt_err = parse_points_output(unopt.stdout,
                                                           expected_points)
            if parse_opt_err is not None or parse_unopt_err is not None:
                msg = (f"{ctx}: parse error "
                       f"(opt={parse_opt_err}, unopt={parse_unopt_err})")
                print("FAIL:", msg, flush=True)
                problems.append(msg)
                continue

            case_bad = False
            for pt_id in expected_points:
                s1, v1, m1 = r_opt[pt_id]
                s2, v2, m2 = r_unopt[pt_id]
                if s1 != s2:
                    msg = (f"{ctx} pt {pt_id}: status mismatch "
                           f"opt={s1}({m1}) vs unopt={s2}({m2})")
                    print("FAIL:", msg, flush=True)
                    problems.append(msg)
                    case_bad = True
                    break
                if s1 == "EVAL_FAIL":
                    msg = (f"{ctx} pt {pt_id}: unexpected EVAL_FAIL "
                           f"(opt={m1!r}, unopt={m2!r})")
                    print("FAIL:", msg, flush=True)
                    problems.append(msg)
                    case_bad = True
                    break
                want_cols = 1 + n_params
                if len(v1) != want_cols or len(v2) != want_cols:
                    msg = (f"{ctx} pt {pt_id}: expected {want_cols} columns, "
                           f"got opt={len(v1)} unopt={len(v2)}")
                    print("FAIL:", msg, flush=True)
                    problems.append(msg)
                    case_bad = True
                    break
                for j, (a, b) in enumerate(zip(v1, v2)):
                    if not approx_equal(a, b, rtol=1e-8, atol=1e-10):
                        msg = (f"{ctx} pt {pt_id} col {j}: "
                               f"opt={a:.17g} vs unopt={b:.17g}")
                        print("FAIL:", msg, flush=True)
                        problems.append(msg)
                        case_bad = True
                        break
                if case_bad:
                    break
            if args.verbose and not case_bad:
                print(f"case {idx} ({arch}): OK ({len(expected_points)} points, "
                      f"n_params={n_params})")

        if not args.no_mpmath:
            mp_probs = check_mpmath_edge_cases(args.check, tmp, args.seed)
            for p in mp_probs:
                print("FAIL:", p, flush=True)
            problems.extend(mp_probs)

    elapsed = time.monotonic() - t0
    mp_status = "skipped" if args.no_mpmath else (
        "checked" if mpmath is not None else "unavailable")
    print(f"fuzz_stan_programs: seed={args.seed} cases={args.cases} "
          f"mpmath={mp_status} failures={len(problems)} elapsed={elapsed:.2f}s")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
