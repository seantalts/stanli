#!/usr/bin/env python3
"""The installed library runs generated code, not only the interpreter.

A wheel whose build lost the Cranelift JIT still passes every numerical
test, because the interpreter computes the same values. This test fails for
such a wheel. It evaluates a gradient in a child process with
STANLI_JIT_FORCE=1 and STANLI_JIT_STATS=1 and reads the summary that the
library prints to stderr at exit:

    python3 tests/test_wheel_jit.py
"""
import os
import re
import subprocess
import sys

CHILD = """
import stanli
src = '''
data { int<lower=0> N; vector[N] y; }
parameters { real mu; real<lower=0> sigma; }
model { mu ~ normal(0, 5); sigma ~ exponential(1); y ~ normal(mu, sigma); }
'''
m = stanli.Model(stan_code=src, data={"N": 3, "y": [0.5, 1.5, -0.25]})
lp, grad = m.log_prob_grad([0.1, -0.2])[:2]
print(repr(float(lp)))
"""

SWITCHES = ("STANLI_DISABLE_JIT", "STANLI_JIT_FORCE", "STANLI_JIT_STATS",
            "STANLI_JIT_SYNC")


def run(extra):
    env = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    env.update(extra)
    p = subprocess.run([sys.executable, "-c", CHILD], env=env,
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    return p


def main():
    jit = run({"STANLI_JIT_FORCE": "1", "STANLI_JIT_STATS": "1"})
    summary = re.search(r"stanli_jit summary: compiled=(\d+) fallback=(\d+) "
                        r"jit_runs=(\d+)", jit.stderr)
    assert summary, f"no stanli_jit summary on stderr:\n{jit.stderr}"
    compiled, _fallback, jit_runs = map(int, summary.groups())
    assert compiled > 0 and jit_runs > 0, (
        "this library did not run generated code (was it built with "
        f"STANLI_ENABLE_JIT=OFF?): {summary.group(0)}\n{jit.stderr}")
    interp = run({"STANLI_DISABLE_JIT": "1"})
    assert jit.stdout == interp.stdout, (jit.stdout, interp.stdout)
    print(f"ok: {summary.group(0)}")


if __name__ == "__main__":
    main()
