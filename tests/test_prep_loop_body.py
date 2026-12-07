"""Preparation time of an unrolled loop must not depend on how its body is
spelled.

Each pair is one loop over N observations written two ways that lower to
about the same graph. A `break`, `continue` or `return` that unwinds lowering
once per iteration, or a local whose parameter-dependent value the data
interpreter is asked for and cannot give once per iteration, costs seven to
twenty times the plain form. So does a branch that the parameter decides in
generated quantities when each row's island takes in the whole vector that
the loop fills. The bound sits well above timer noise on a busy
CI runner and well below that.
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gen_fixtures import O1_PASSES  # noqa: E402

N = 8000
REPEATS = 5
MAX_RATIO = 4.0

DATA = "data { int N; vector[N] y; array[N] int k; }\n"
PARAMETERS = "parameters { real mu; }\n"

INLINE = DATA + PARAMETERS + """model {
  for (n in 1:N) {
    if (k[n] == 1) target += normal_lpdf(y[n] | mu, 1);
    else target += normal_lpdf(y[n] | mu, 2);
  }
}
"""

TWO_RETURNS = """functions {
  real f(real y, real mu, int k) {
    if (k == 1) {
      return normal_lpdf(y | mu, 1);
    }
    return normal_lpdf(y | mu, 2);
  }
}
""" + DATA + PARAMETERS + """model {
  for (n in 1:N) target += f(y[n], mu, k[n]);
}
"""

CONTINUE = DATA + PARAMETERS + """model {
  for (n in 1:N) {
    if (k[n] == 1) continue;
    target += normal_lpdf(y[n] | mu, 2);
  }
}
"""

LOCAL = DATA + PARAMETERS + """model {
  for (n in 1:N) {
    real eta = mu * k[n];
    target += normal_lpdf(y[n] | eta, 2);
  }
}
"""

GQ_HEAD = DATA + PARAMETERS + """model { y ~ normal(mu, 1); }
generated quantities {
  vector[N] log_lik;
"""

GQ_INLINE = GQ_HEAD + """  for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu * k[n], 1);
}
"""

GQ_LOCAL = GQ_HEAD + """  for (n in 1:N) {
    real eta = mu * k[n];
    log_lik[n] = normal_lpdf(y[n] | eta, 1);
  }
}
"""

GQ_IF = GQ_HEAD + """  for (n in 1:N) {
    if (mu > 0) log_lik[n] = normal_lpdf(y[n] | mu * k[n], 1);
    else log_lik[n] = normal_lpdf(y[n] | mu * k[n], 2);
  }
}
"""

GQ_TWO_RETURNS = """functions {
  real f(real y, real mu, int k) {
    if (mu > 0) {
      return normal_lpdf(y | mu * k, 1);
    }
    return normal_lpdf(y | mu * k, 2);
  }
}
""" + GQ_HEAD + """  for (n in 1:N) log_lik[n] = f(y[n], mu, k[n]);
}
"""

PAIRS = {
    "two-return user function": (INLINE, TWO_RETURNS),
    "data-decided continue": (INLINE, CONTINUE),
    "local declared from a parameter": (INLINE, LOCAL),
    "generated quantities local declared from a parameter": (GQ_INLINE, GQ_LOCAL),
    "generated quantities parameter-decided if": (GQ_INLINE, GQ_IF),
    "generated quantities two-return function, parameter-decided":
        (GQ_INLINE, GQ_TWO_RETURNS),
}


def prep_seconds(bench, check, directory, source):
    stan = directory / "model.stan"
    stan.write_text(source)
    mir = subprocess.run(
        [check, "--emit-mir", str(stan), "--passes", O1_PASSES],
        check=True, capture_output=True, text=True).stdout
    (directory / "model.mir").write_text(mir)
    best = float("inf")
    for _ in range(REPEATS):
        out = subprocess.run([bench, str(directory / "model.mir"),
                              str(directory / "data.json"), "--prep"],
                             check=True, capture_output=True, text=True).stdout
        best = min(best, float(out.split()[0]))
    return best


def main(bench, check):
    failures = []
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        (directory / "data.json").write_text(json.dumps({
            "N": N,
            "y": [math.sin(i) for i in range(N)],
            "k": [1 + i % 2 for i in range(N)],
        }))
        for name, (plain, variant) in PAIRS.items():
            base = prep_seconds(bench, check, directory, plain)
            other = prep_seconds(bench, check, directory, variant)
            ratio = other / base
            print(f"{name}: plain {base:.4f}s, variant {other:.4f}s, ratio {ratio:.1f}")
            if ratio > MAX_RATIO:
                failures.append(f"{name}: {ratio:.1f}x the plain loop")
    if failures:
        sys.exit("loop body slows preparation:\n  " + "\n  ".join(failures))
    print("PASS: these loop bodies prepare as fast as the plain loop")


if __name__ == "__main__":
    main(*sys.argv[1:])
