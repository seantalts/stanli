#!/usr/bin/env python3
"""End-to-end Stan-level tests for Tarjan SCC recursive UDF lowering (CallUdf)."""
from __future__ import annotations

import argparse
import math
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
    sc: pathlib.Path,
    name: str,
    code: str,
    data: str,
    *,
    jit: bool,
    pts: str = "0,1",
    expect_err: str | None = None,
    dump_ir: bool = False,
) -> tuple[list[str], str]:
    with tempfile.TemporaryDirectory(prefix=f"p4scc_{name}_") as td:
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
        cmd = [str(sc), str(sp), str(dp), "--points", pts]
        if dump_ir:
            cmd.append("--dump-passes=core")
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        combined = r.stdout + "\n" + r.stderr
        if expect_err is not None:
            if r.returncode == 0 and "EVAL_FAIL" not in combined:
                raise AssertionError(
                    f"{name}: expected error {expect_err!r}, got:\n{combined}"
                )
            if expect_err not in combined:
                raise AssertionError(
                    f"{name}: expected {expect_err!r} in:\n{combined}"
                )
            if jit:
                jit_exec = check_status.parse_jit_summary(r.stderr)
                if jit_exec is None:
                    raise AssertionError(
                        f"{name}: forced JIT expect_err run printed no JIT summary:\n{combined}"
                    )
                problems = jit_exec.validate(name)
                if problems:
                    raise AssertionError("; ".join(problems) + f"\n{combined}")
            return [], combined
        if r.returncode != 0 or "EVAL_FAIL" in combined:
            raise AssertionError(
                f"{name} (jit={int(jit)}) failed rc={r.returncode}:\n{combined}"
            )
        expected = len([p for p in pts.split(",") if p.strip()])
        oks = [l for l in r.stdout.splitlines() if l.startswith("OK ")]
        if len(oks) != expected:
            raise AssertionError(
                f"{name} (jit={int(jit)}): expected {expected} OK lines, got:\n{combined}"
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
        return oks, combined


def eval_point_0(variant: int) -> float:
    """Coordinate 0 of stanli_check evaluation point `variant` (check_protocol.hpp)."""
    if variant == 1:
        return -0.04
    if variant == 2:
        return 0.0
    if variant in (3, 4):
        z = 0x9E3779B97F4A7C15
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
        z ^= z >> 31
        u = (z >> 11) * (2.0**-53)
        return (-1.5 + 3.0 * u) if variant == 3 else (0.1 + 0.8 * u)
    return 0.1


def check_parity(
    sc: pathlib.Path,
    name: str,
    code: str,
    data: str,
    *,
    pts: str = "0,1",
    tol: float = 1e-9,
    want_fn=None,
) -> None:
    ok_i, _ = run_stan(sc, name, code, data, jit=False, pts=pts)
    if JIT_ENABLED:
        ok_j, _ = run_stan(sc, name, code, data, jit=True, pts=pts)
        if ok_i != ok_j:
            raise AssertionError(f"{name}: interp != JIT\n  interp: {ok_i}\n  jit:    {ok_j}")
    if want_fn is not None:
        pt_ids = [int(p.strip()) for p in pts.split(",") if p.strip()]
        for pt_id, li in zip(pt_ids, ok_i):
            vals = [float(x) for x in li.split()[1:]]
            x_val = eval_point_0(pt_id)
            want = want_fn(x_val, vals)
            if not want:
                raise AssertionError(f"{name}: oracle mismatch at pt {pt_id} (x={x_val}): {vals}")
    mode = "interp==jit" if JIT_ENABLED else "interp only"
    print(f"PASS {name} ({len(ok_i)} pts, {mode})")


def geom_sum(n: int, decay: float) -> float:
    s, p = 0.0, 1.0
    for _ in range(n + 1):
        s += p
        p *= decay
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stanli-check", type=pathlib.Path, default=pathlib.Path("build-rel/stanli_check"))
    jit_grp = ap.add_mutually_exclusive_group()
    jit_grp.add_argument("--require-jit", action="store_true")
    jit_grp.add_argument("--no-jit", action="store_true")
    args = ap.parse_args()
    global JIT_ENABLED
    JIT_ENABLED = not args.no_jit
    sc = args.stanli_check.resolve()

    # 1. Direct recursion at depths 100, 1000, 10000 (interp == JIT + exact closed-form grad!).
    direct_code = """
functions {
  real geo_rec(int n, real x) {
    if (n <= 0)
      return x;
    return x + 0.9999 * geo_rec(n - 1, x);
  }
}
data { int<lower=0> depth; }
parameters { real x; }
model {
  target += geo_rec(depth, x);
}
"""
    for d in (100, 1000, 10000):
        want_g = geom_sum(d, 0.9999)
        check_parity(
            sc,
            f"direct_rec_{d}",
            direct_code,
            f'{{"depth": {d}}}',
            want_fn=lambda x, v, wg=want_g: math.isclose(
                v[0], x * wg, rel_tol=1e-9, abs_tol=1e-9
            )
            and math.isclose(v[1], wg, rel_tol=1e-9, abs_tol=1e-9),
        )

    # 2. Mutual recursion f_lp <-> g_lp with target += (lp_prefix non-double-count).
    mutual_code = """
functions {
  real f_lp(int n, real x) {
    target += x;
    if (n <= 0)
      return x;
    return x + g_lp(n - 1, x);
  }
  real g_lp(int n, real x) {
    target += 2.0 * x;
    if (n <= 0)
      return 2.0 * x;
    return 2.0 * x + f_lp(n - 1, x);
  }
}
data { int<lower=0> depth; }
parameters { real x; }
model {
  target += 10.0;
  real s = f_lp(depth, x);
  target += s;
}
"""
    # depth=200: 101 f-calls (w=1), 100 g-calls (w=2) => 301*x from target += and 301*x from return = 602*x, plus 10.
    check_parity(
        sc,
        "mutual_rec_lp_200",
        mutual_code,
        '{"depth": 200}',
        want_fn=lambda x, v: math.isclose(
            v[0], 10.0 + 602.0 * x, rel_tol=1e-10, abs_tol=1e-10
        )
        and math.isclose(v[1], 602.0, rel_tol=1e-10, abs_tol=1e-10),
    )

    # 3. Recursive UDF with dynamic vector[m] argument (kDyn).
    dyn_code = """
functions {
  real sum_rec(int n, vector v) {
    if (n <= 0)
      return 0.0;
    return v[n] + sum_rec(n - 1, v);
  }
}
data { int<lower=1> N; }
parameters { real x; }
model {
  int m = N;
  if (x < -100.0) m = N + 1;
  vector[m] v;
  for (i in 1:m)
    v[i] = x + 0.5 * i;
  target += sum_rec(m, v);
}
"""
    # sum_{i=1}^{120} (x + 0.5*i) = 120*x + 3630.
    check_parity(
        sc,
        "dyn_vec_rec_120",
        dyn_code,
        '{"N": 120}',
        want_fn=lambda x, v: math.isclose(
            v[0], 120.0 * x + 3630.0, rel_tol=1e-10, abs_tol=1e-10
        )
        and math.isclose(v[1], 120.0, rel_tol=1e-10, abs_tol=1e-10),
    )

    # 4. reject() at depth 500 -> clean unwind & expected message.
    rej_code = """
functions {
  real rec_rej(int n, real x) {
    if (n <= 0) {
      reject("hit bottom at depth 500");
      return x;
    }
    return x + rec_rej(n - 1, x);
  }
}
parameters { real x; }
model {
  target += rec_rej(500, x);
}
"""
    run_stan(sc, "reject_depth_500", rej_code, "{}", jit=False, pts="0", expect_err="hit bottom at depth 500")
    if JIT_ENABLED:
        run_stan(sc, "reject_depth_500", rej_code, "{}", jit=True, pts="0", expect_err="hit bottom at depth 500")
    print("PASS reject_depth_500 (" + ("interp + jit" if JIT_ENABLED else "interp only") + ")")

    # 5. Acyclic UDF remains 100% inlined (no CallUdf in Core IR).
    acyc_code = """
functions {
  real sq(real x) { return x * x; }
  real quad(real x) { return sq(x) + 2.0 * sq(x + 1.0); }
}
parameters { real x; }
model {
  target += -quad(x);
}
"""
    with tempfile.TemporaryDirectory(prefix="p4scc_acyc_") as td:
        sp = pathlib.Path(td) / "acyc.stan"
        dp = pathlib.Path(td) / "acyc.json"
        ddir = pathlib.Path(td) / "dump"
        sp.write_text(acyc_code)
        dp.write_text("{}")
        r = subprocess.run(
            [str(sc), str(sp), str(dp), "--points", "0", "--dump-passes=core", f"--dump-dir={ddir}"],
            env=dict(os.environ, STANLI_VERIFY_IR="1", STANLI_DISABLE_JIT="1"),
            capture_output=True, text=True,
        )
        assert r.returncode == 0 and "OK " in r.stdout, r.stdout + r.stderr
        dumped = "\n".join(p.read_text() for p in ddir.rglob("*")) if ddir.exists() else ""
        assert "CallUdf" not in dumped, f"acyclic UDF unexpectedly emitted CallUdf:\n{dumped[:500]}"
    print("PASS acyclic_udf_inlined (zero CallUdf ops)")

    # 6. Recursive _lp UDF reading target() via CallUdfMode::ReadTarget + AD pullback!
    #    caller adds x, 6 calls add x each => target() == 7*x, caller adds 7*x => lp=14*x, dx=14.0!
    target_code = """
functions {
  real target_rec_lp(int n, real x) {
    target += x;
    if (n <= 0)
      return target();
    return target_rec_lp(n - 1, x);
  }
}
parameters { real x; }
model {
  target += x;
  real s = target_rec_lp(5, x);
  target += s;
}
"""
    check_parity(
        sc,
        "target_rec_lp_5",
        target_code,
        "{}",
        want_fn=lambda x, v: math.isclose(
            v[0], 14.0 * x, rel_tol=1e-10, abs_tol=1e-10
        )
        and math.isclose(v[1], 14.0, rel_tol=1e-10, abs_tol=1e-10),
    )

    # 7. Multi-eval recovery: valid (pt 0, x=0.1) -> reject (pt 1, x=-0.04) -> valid (pt 4, x>0).
    recover_code = """
functions {
  real cond_rec(int n, real x) {
    if (n <= 0) {
      if (x < 0.0)
        reject("negative x at bottom");
      return x;
    }
    return x + cond_rec(n - 1, x);
  }
}
parameters { real x; }
model {
  target += cond_rec(50, x);
}
"""
    with tempfile.TemporaryDirectory(prefix="p4scc_recover_") as td:
        sp = pathlib.Path(td) / "recover.stan"
        dp = pathlib.Path(td) / "recover.json"
        sp.write_text(recover_code)
        dp.write_text("{}")
        outputs = []
        for jit in ((False, True) if JIT_ENABLED else (False,)):
            env = dict(os.environ, STANLI_VERIFY_IR="1")
            if jit:
                env.pop("STANLI_DISABLE_JIT", None)
                env["STANLI_JIT_FORCE"] = "1"
                env["STANLI_JIT_STATS"] = "1"
            else:
                env["STANLI_DISABLE_JIT"] = "1"
                env.pop("STANLI_JIT_FORCE", None)
            r = subprocess.run(
                [str(sc), str(sp), str(dp), "--points", "0,1,4"],
                env=env,
                capture_output=True,
                text=True,
            )
            assert r.returncode == 0, (
                f"recover (jit={int(jit)}): non-zero exit {r.returncode}:\n"
                f"{r.stdout}\n{r.stderr}"
            )
            lines = [
                ln for ln in r.stdout.splitlines()
                if ln.startswith("OK ") or ln.startswith("EVAL_FAIL")
            ]
            assert len(lines) == 3, (
                f"recover (jit={int(jit)}): expected 3 point results, got:\n"
                f"{r.stdout}\n{r.stderr}"
            )
            assert lines[0].startswith("OK "), lines
            assert lines[1].startswith("EVAL_FAIL") and "negative x at bottom" in lines[1], lines
            assert lines[2].startswith("OK "), lines
            for pt_id, ln in ((0, lines[0]), (4, lines[2])):
                vals = [float(t) for t in ln.split()[1:]]
                x_val = eval_point_0(pt_id)
                assert math.isclose(vals[0], 51.0 * x_val, rel_tol=1e-10, abs_tol=1e-10), (pt_id, x_val, vals)
                assert math.isclose(vals[1], 51.0, rel_tol=1e-10, abs_tol=1e-10), (pt_id, x_val, vals)
            if jit:
                jit_exec = check_status.parse_jit_summary(r.stderr)
                if jit_exec is None:
                    raise AssertionError(
                        f"recover: forced JIT run printed no JIT summary:\n{r.stdout}\n{r.stderr}"
                    )
                problems = jit_exec.validate("recover")
                if problems:
                    raise AssertionError("; ".join(problems) + f"\n{r.stdout}\n{r.stderr}")
            outputs.append(lines)
        if JIT_ENABLED:
            assert outputs[0] == outputs[1], f"recover interp != jit: {outputs}"
    print("PASS valid_reject_valid_recovery (" + ("interp==jit" if JIT_ENABLED else "interp only") + ")")

    print("ALL P4-SCC STAN E2E TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
