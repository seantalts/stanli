#!/usr/bin/env python3
"""End-to-end MIR/Interp/JIT/FD/CSV regressions for P3-A, P3-B, and P3-C."""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

_REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "tools"))
import check_status  # noqa: E402


JIT_ENABLED = True


def run_stan(
    stanli_check: pathlib.Path,
    name: str,
    code: str,
    data: str,
    *,
    jit: bool = False,
    pts: str = "0",
    wa_values: bool = False,
    expect_err: str | None = None,
) -> tuple[list[str], str]:
    with tempfile.TemporaryDirectory(prefix=f"p3e2e_{name}_") as td:
        sp = pathlib.Path(td) / f"{name}.stan"
        dp = pathlib.Path(td) / f"{name}.json"
        sp.write_text(code)
        dp.write_text(data)
        env = dict(os.environ, STANLI_VERIFY_IR="1")
        if jit:
            env.pop("STANLI_DISABLE_JIT", None)
            env["STANLI_JIT_FORCE"] = "1"
            env["STANLI_JIT_STATS"] = "1"
        else:
            env["STANLI_DISABLE_JIT"] = "1"
            env.pop("STANLI_JIT_FORCE", None)
        cmd = [str(stanli_check), str(sp), str(dp), "--points", pts]
        if wa_values:
            cmd.append("--wa-values")
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        combined = r.stdout + "\n" + r.stderr
        if expect_err is not None:
            if r.returncode == 0 and "EVAL_FAIL" not in combined:
                raise AssertionError(
                    f"{name}: expected failure containing {expect_err!r}, "
                    f"got rc=0 without EVAL_FAIL:\n{combined}"
                )
            if expect_err not in combined:
                raise AssertionError(
                    f"{name}: expected {expect_err!r} in output:\n{combined}"
                )
            return [], combined
        if r.returncode != 0 or "EVAL_FAIL" in combined:
            raise AssertionError(
                f"{name} (jit={int(jit)}) failed rc={r.returncode}:\n{combined}"
            )
        expected_pts = len([p for p in pts.split(",") if p.strip()])
        oks = [line for line in r.stdout.splitlines() if line.startswith("OK ")]
        if len(oks) != expected_pts:
            raise AssertionError(
                f"{name} (jit={int(jit)}): expected {expected_pts} OK lines, "
                f"got {len(oks)}:\n{combined}"
            )
        if jit:
            jit_exec = check_status.parse_jit_summary(r.stderr)
            if jit_exec is None:
                raise AssertionError(
                    f"{name}: forced JIT run printed no JIT summary:\n{combined}"
                )
            problems = jit_exec.validate(name)
            if problems:
                raise AssertionError("; ".join(problems) + f"\n{combined}")
        return oks, r.stdout


def check_parity(
    stanli_check: pathlib.Path,
    name: str,
    code: str,
    data: str,
    *,
    pts: str = "0,1",
    wa_values: bool = False,
) -> tuple[list[str], str]:
    ok_i, out_i = run_stan(
        stanli_check, name, code, data, jit=False, pts=pts, wa_values=wa_values
    )
    if not JIT_ENABLED:
        print(f"PASS {name} ({len(ok_i)} pts, interp only)")
        return ok_i, out_i
    ok_j, out_j = run_stan(
        stanli_check, name, code, data, jit=True, pts=pts, wa_values=wa_values
    )
    if ok_i != ok_j:
        raise AssertionError(
            f"{name}: interp != JIT\n  interp: {ok_i}\n  jit:    {ok_j}"
        )
    if wa_values:
        wa_i = [
            l for l in out_i.splitlines()
            if l.startswith("WANAMES ") or l.startswith("WAVALS ")
        ]
        wa_j = [
            l for l in out_j.splitlines()
            if l.startswith("WANAMES ") or l.startswith("WAVALS ")
        ]
        if not wa_i or wa_i != wa_j:
            raise AssertionError(
                f"{name}: write_array interp != JIT\n"
                f"  interp: {wa_i}\n  jit:    {wa_j}"
            )
    print(f"PASS {name} ({len(ok_i)} pts, interp==jit)")
    return ok_i, out_i


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stanli-check",
        type=pathlib.Path,
        default=pathlib.Path("build-rel/stanli_check"),
    )
    jit_grp = ap.add_mutually_exclusive_group()
    jit_grp.add_argument("--require-jit", action="store_true")
    jit_grp.add_argument("--no-jit", action="store_true")
    args = ap.parse_args()
    global JIT_ENABLED
    JIT_ENABLED = not args.no_jit
    sc = args.stanli_check.resolve()

    # 1. P3-A: multinomial_logit_lpmf count-before-logit precedence.
    run_stan(
        sc,
        "ml_count_before_logit",
        """
data { int nk; array[nk] int y; }
model {
  vector[nk] beta = rep_vector(0.0, nk);
  beta[1] = not_a_number();
  target += multinomial_logit_lpmf(y | beta);
}
""",
        '{"nk": 2, "y": [0, -1]}',
        expect_err="nonnegative",
    )
    print("PASS ml_count_before_logit")

    # 2. P3-A: multinomial_logit lpmf vs lupmf (propto drops constant, same grad).
    ml_code = """
data { int nk; array[nk] int y; }
parameters { vector[nk] beta; }
model { target += FUNC(y | beta); }
"""
    ok_lpmf, _ = check_parity(
        sc,
        "ml_lpmf",
        ml_code.replace("FUNC", "multinomial_logit_lpmf"),
        '{"nk": 3, "y": [2, 0, 5]}',
    )
    ok_lupmf, _ = check_parity(
        sc,
        "ml_lupmf",
        ml_code.replace("FUNC", "multinomial_logit_lupmf"),
        '{"nk": 3, "y": [2, 0, 5]}',
    )
    for a, b in zip(ok_lpmf, ok_lupmf):
        ta, tb = a.split(), b.split()
        assert ta[2:] == tb[2:], f"propto grad mismatch: {ta} vs {tb}"
        assert ta[1] != tb[1], f"expected propto lp delta: {ta[1]} vs {tb[1]}"
    print("PASS ml_propto_contrast")

    # 3. P3-A: rank-3/4 elementwise, convert, self-aliasing & compound writes, nk=0.
    r34_code = """
data { int<lower=0> nk; }
parameters { real a; real b; }
model {
  array[nk, 2, 2] real a3;
  array[nk, 2, 1, 2] real a4;
  matrix[nk, nk] M;
  row_vector[nk] rv;
  for (i in 1:nk) {
    rv[i] = 0.25 * i * b;
    for (j in 1:2) {
      for (k in 1:2) {
        a3[i, j, k] = i + j + k + a;
        a4[i, j, 1, k] = i * 2.0 + j + k + b;
      }
    }
  }
  M = rep_matrix(a, nk, nk);
  if (nk >= 2) {
    M[1, 1:nk] += rv;
    M[1:nk, 1:nk] = M[1:nk, 1:nk];
    M[1:nk, 1:nk] += M[1:nk, 1:nk];
    M[1:nk, 1:nk] -= 0.5 * M[1:nk, 1:nk];
  }
  real s = 0.0;
  for (i in 1:nk)
    for (j in 1:2)
      for (k in 1:2)
        s += exp(a3[i, j, k]) + sin(a4[i, j, 1, k]);
  target += sum(M) + s + normal_lpdf(a | 0, 1) + normal_lpdf(b | 0, 1);
}
"""
    for nk in (0, 3):
        check_parity(sc, f"r34_nk{nk}", r34_code, f'{{"nk": {nk}}}')

    # 4. P3-B: nonsymmetric rectangular array[nk] matrix[2,3] narrowed to static
    #    array[2] matrix[2,3] + exact CmdStan column-major GQ CSV order.
    rect_code = """
data { int<lower=0> nk; }
parameters { real a; real b; }
model {
  array[nk] matrix[2, 3] ms;
  for (i in 1:nk) {
    ms[i] = [[i * 10.0 + 1.0 + a, i * 10.0 + 2.0 + b, i * 10.0 + 3.0],
             [i * 10.0 + 4.0,     i * 10.0 + 5.0 + a, i * 10.0 + 6.0 + 2*b]];
  }
  real acc = 0.0;
  if (nk == 2) {
    array[2] matrix[2, 3] st = ms;
    acc += st[1, 1, 2] + 3.0 * st[1, 2, 1] + 5.0 * st[2, 1, 3]
           + 7.0 * st[2, 2, 3];
  }
  target += acc + normal_lpdf(a | 0, 1) + normal_lpdf(b | 0, 1);
}
generated quantities {
  array[nk] matrix[2, 3] gq_ms;
  for (i in 1:nk)
    gq_ms[i] = [[i * 10.0 + 1.0, i * 10.0 + 2.0, i * 10.0 + 3.0],
                [i * 10.0 + 4.0, i * 10.0 + 5.0, i * 10.0 + 6.0]];
}
"""
    for nk in (0, 2):
        ok_r, out_r = check_parity(
            sc,
            f"nested_rect_{nk}",
            rect_code,
            f'{{"nk": {nk}}}',
            pts="0,1,2",
            wa_values=(nk == 2),
        )
        if nk == 2:
            wa_line = [
                l for l in out_r.splitlines() if l.startswith("WAVALS ")
            ][0]
            vals = [float(x) for x in wa_line.split()[3:]]
            want = [11, 21, 14, 24, 12, 22, 15, 25, 13, 23, 16, 26]
            assert vals == want, f"GQ CSV order mismatch: {vals} != {want}"
            print("PASS nested_rect_2 GQ CSV order exact")

    # 5. P3-B: nested vector[2] leaf, range slice, cholesky on peeled matrix.
    nested_ops_code = """
data { int<lower=0> nk; }
parameters { real a; real b; }
model {
  array[nk] vector[2] xs;
  array[nk] matrix[2, 2] ms;
  matrix[2, 2] spd = [[4.0 + a * a, 0.2 * b], [0.2 * b, 3.0 + b * b]];
  for (i in 1:nk) {
    xs[i] = [a * i, b + i]';
    ms[i] = i * spd;
  }
  real acc = 0.0;
  if (nk >= 2) {
    array[2] vector[2] sub = xs[1:2];
    acc += dot_product(sub[1], sub[2]);
    matrix[2, 2] L = cholesky_decompose(ms[2]);
    acc += L[1, 1] + L[2, 2];
  }
  target += acc + normal_lpdf(a | 0, 1) + normal_lpdf(b | 0, 1);
}
"""
    for nk in (0, 3):
        check_parity(sc, f"nested_ops_nk{nk}", nested_ops_code, f'{{"nk": {nk}}}')

    # 6. P3-B: runtime bounds error on nested matrix array + rank-5 fail-closed.
    run_stan(
        sc,
        "nested_oob",
        """
data { int<lower=0> nk; }
parameters { real a; }
model {
  array[nk] matrix[2, 3] ms;
  for (i in 1:nk) ms[i] = rep_matrix(a, 2, 3);
  target += ms[nk + 1, 1, 1];
}
""",
        '{"nk": 2}',
        expect_err="out of range",
    )
    print("PASS nested_oob")

    for jit in ((False, True) if JIT_ENABLED else (False,)):
        ok_lines, _ = run_stan(
            sc,
            "nested_rank5",
            """
data { int<lower=0> nk; }
parameters { real a; }
model {
  int m = 1;
  for (t in 1:nk) {
    if (a > -1e9) m = t;
    array[m, 2, 2] matrix[2, 2] arr5;
    arr5[1, 1, 1, 1, 1] = a;
    target += arr5[1, 1, 1, 1, 1];
  }
}
""",
            '{"nk": 2}',
            jit=jit,
        )
        assert len(ok_lines) == 1, f"nested_rank5 jit={jit}: {ok_lines}"
        vals = [float(tok) for tok in ok_lines[0].split()[1:]]
        assert len(vals) == 2 and abs(vals[0] - 0.2) < 1e-12 and abs(vals[1] - 2.0) < 1e-12, (
            f"nested_rank5 jit={jit}: unexpected {ok_lines}"
        )
    print(
        "PASS nested_rank5 (interp==jit)"
        if JIT_ENABLED
        else "PASS nested_rank5 (interp only)"
    )

    run_stan(
        sc,
        "nested_rank13_refused",
        """
data { int<lower=0> nk; }
parameters { real a; }
model {
  int m = 1;
  for (t in 1:nk) {
    if (a > -1e9) m = t;
    array[m, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] matrix[1, 1] bad;
    bad[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] = a;
    target += bad[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
  }
}
""",
        '{"nk": 2}',
        expect_err="rank > 12",
    )
    print("PASS nested_rank13_refused")

    # 7. P3-C: parameter-dependent dynamic reduce_sum (nested dynamic slice + shared arg)
    #    checked against an independent direct-loop reference.
    rs_code = """
functions {
  real psum_vec(array[] vector xs, int start, int end, vector mu, real sigma) {
    real acc = 0.0;
    for (i in 1:(end - start + 1))
      acc += normal_lpdf(xs[i] | mu, sigma);
    return acc;
  }
}
data { int<lower=0> nk; }
parameters { real a; real<lower=0> sigma; }
model {
  int m = (a > -100.0) ? nk : 1;
  array[m] vector[2] xs;
  vector[2] mu = [a, -0.5 * a]';
  for (i in 1:m) xs[i] = [0.5 * i + a, -0.25 * i]';
  target += reduce_sum(psum_vec, xs, 1, mu, sigma);
  target += normal_lpdf(a | 0, 2) + exponential_lpdf(sigma | 1);
}
"""
    rs_ref = """
data { int<lower=0> nk; }
parameters { real a; real<lower=0> sigma; }
model {
  vector[2] mu = [a, -0.5 * a]';
  for (i in 1:nk) {
    vector[2] xi = [0.5 * i + a, -0.25 * i]';
    target += normal_lpdf(xi | mu, sigma);
  }
  target += normal_lpdf(a | 0, 2) + exponential_lpdf(sigma | 1);
}
"""
    for nk in (0, 4):
        ok_rs, _ = check_parity(sc, f"dyn_reduce_sum_nk{nk}", rs_code, f'{{"nk": {nk}}}')
        ok_ref, _ = run_stan(sc, f"ref_reduce_sum_nk{nk}", rs_ref, f'{{"nk": {nk}}}', jit=False, pts="0,1")
        for line_a, line_b in zip(ok_rs, ok_ref):
            fa = [float(x) for x in line_a.split()[1:]]
            fb = [float(x) for x in line_b.split()[1:]]
            assert len(fa) == len(fb) and all(abs(x - y) <= 1e-11 * max(1.0, abs(y)) for x, y in zip(fa, fb)), (
                f"dyn_reduce_sum_nk{nk} != ref: {fa} vs {fb}"
            )
        print(f"PASS dyn_reduce_sum_nk{nk} matches independent oracle")

    # 8. P3-C: parameter-dependent dynamic map_rect (G=0 and G=3) + independent oracle.
    mr_code = """
functions {
  vector shard_fn(vector phi, vector theta, data array[] real xr, data array[] int xi) {
    return [sum(theta) * phi[1] + xr[1] + xi[1]]';
  }
}
data { int<lower=0> G; }
transformed data {
  array[G, 1] real xr;
  array[G, 1] int xi;
  for (g in 1:G) {
    xr[g, 1] = 0.25 * g;
    xi[g, 1] = g;
  }
}
parameters { vector[1] phi; real a; }
model {
  int m = G;
  if (a < -100.0) m = G + 1;
  array[m] vector[2] theta;
  for (g in 1:m) {
    theta[g] = [a + g, -0.5 * a]';
  }
  if (m == G) {
    vector[m] res = map_rect(shard_fn, phi, theta, xr, xi);
    target += sum(square(res));
  }
  target += normal_lpdf(phi | 0, 2) + normal_lpdf(a | 0, 2);
}
"""
    mr_ref = """
data { int<lower=0> G; }
parameters { vector[1] phi; real a; }
model {
  for (g in 1:G) {
    real t = ((a + g) + (-0.5 * a)) * phi[1] + 0.25 * g + g;
    target += square(t);
  }
  target += normal_lpdf(phi | 0, 2) + normal_lpdf(a | 0, 2);
}
"""
    for g in (0, 3):
        ok_mr, _ = check_parity(sc, f"dyn_map_rect_g{g}", mr_code, f'{{"G": {g}}}')
        ok_ref, _ = run_stan(sc, f"ref_map_rect_g{g}", mr_ref, f'{{"G": {g}}}', jit=False, pts="0,1")
        for line_a, line_b in zip(ok_mr, ok_ref):
            fa = [float(x) for x in line_a.split()[1:]]
            fb = [float(x) for x in line_b.split()[1:]]
            assert len(fa) == len(fb) and all(abs(x - y) <= 1e-11 * max(1.0, abs(y)) for x, y in zip(fa, fb)), (
                f"dyn_map_rect_g{g} != ref: {fa} vs {fb}"
            )
        print(f"PASS dyn_map_rect_g{g} matches independent oracle")

    # 9. P3-C R2 P1 #2: static map_rect inputs with runtime-sized variable shard outputs!
    mr_var_code = """
functions {
  vector shard_var(vector phi, vector theta, data array[] real xr, data array[] int xi) {
    int k = 2;
    if (phi[1] > -100.0) k = xi[1];
    vector[k] out = rep_vector(0.0, k);
    for (i in 1:k)
      out[i] = (sum(theta) + i) * phi[1] + xr[1];
    return out;
  }
}
transformed data {
  array[3, 1] real xr = {{0.25}, {0.5}, {0.75}};
  array[3, 1] int xi = {{1}, {2}, {3}};
}
parameters { vector[1] phi; real a; }
model {
  array[3] vector[2] theta;
  for (g in 1:3)
    theta[g] = [a + g, -0.5 * a]';
  vector[6] res = map_rect(shard_var, phi, theta, xr, xi);
  target += sum(square(res)) + normal_lpdf(phi | 0, 2) + normal_lpdf(a | 0, 2);
}
"""
    mr_var_ref = """
parameters { vector[1] phi; real a; }
model {
  for (g in 1:3) {
    real s = (a + g) + (-0.5 * a);
    for (i in 1:g) {
      real v = (s + i) * phi[1] + 0.25 * g;
      target += square(v);
    }
  }
  target += normal_lpdf(phi | 0, 2) + normal_lpdf(a | 0, 2);
}
"""
    ok_mv, _ = check_parity(sc, "dyn_map_rect_var_shard_out", mr_var_code, "{}")
    ok_mvr, _ = run_stan(sc, "ref_map_rect_var_shard_out", mr_var_ref, "{}", jit=False, pts="0,1")
    for line_a, line_b in zip(ok_mv, ok_mvr):
        fa = [float(x) for x in line_a.split()[1:]]
        fb = [float(x) for x in line_b.split()[1:]]
        assert len(fa) == len(fb) and all(abs(x - y) <= 1e-11 * max(1.0, abs(y)) for x, y in zip(fa, fb)), (
            f"dyn_map_rect_var_shard_out != ref: {fa} vs {fb}"
        )
    print("PASS dyn_map_rect_var_shard_out matches independent oracle")

    # 10. Rank-3 dynamic array indexed at t[i] (2D DynView + AdjAccum::DynViewPull).
    r3_view_code = """
data { int max_d; }
parameters { real s1; real s2; real s3; real x; }
model {
  int a = (s1 > 0.5) ? 3 : ((s1 < -0.5) ? 0 : 2);
  int b = (s2 > 0.0) ? 3 : 2;
  int c = (s3 > 0.0) ? 2 : 1;
  array[a, b, c] real t;
  for (i in 1:a) for (j in 1:b) for (k in 1:c)
    t[i, j, k] = x + 0.1 * i;
  real acc = 0.0;
  for (i in 1:a) {
    array[b, c] real sl = t[i];
    for (j in 1:b) for (k in 1:c)
      acc += sl[j, k];
  }
  target += acc + 0.0 * max_d;
}
"""
    check_parity(sc, "dyn_rank3_view_pull", r3_view_code, '{"max_d": 3}')

    # 11. Data-sized rank-5 array falls through to static lowering (no rank > 4 refusal).
    r5_static_code = """
data { int d_int; }
parameters { array[d_int, 2, 1] matrix[2, 1] m5; }
model {
  target += m5[1, 1, 1, 1, 1] + m5[d_int, 2, 1, 2, 1];
}
"""
    check_parity(sc, "static_rank5_matrix_array", r5_static_code, '{"d_int": 2}')

    print("ALL P3-A/B/C E2E TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
