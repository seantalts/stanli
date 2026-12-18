#!/usr/bin/env python3
"""execution_manifest --program prints the child programs that kernel sites
carry: reduce_sum partial sums, solver callbacks with their direct
derivative flags, and the density inside OP_RUNTIME_INT_DENSITY.

tools/bench_select.py picks the corpus models to benchmark by comparing this
text between two builds, so a change that only reaches a child program must
change the text, and a search for an opcode must find it inside one.

usage: test_execution_manifest_program.py STANLI_CHECK EXECUTION_MANIFEST THREADS

THREADS is ON when the build defines STAN_THREADS (CMake's STANLI_THREADS):
only then does the lowering keep a reduce_sum as an OP_REDUCE_SUM site with
child programs.
"""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from bench_select import (program_change, program_opcodes,  # noqa: E402
                          split_programs, used_opcodes)

STANLI_CHECK = str(Path(sys.argv[1]).resolve())
MANIFEST = str(Path(sys.argv[2]).resolve())
THREADS = sys.argv[3].upper() in ("ON", "1", "TRUE", "YES")

# The right-hand side's matrix product is a kernel call (OP_GEMM) that only
# the callback program makes.
ODE = """
functions {
  vector rhs(real t, vector y, matrix A) { return A * y; }
}
data { int T; array[T] real ts; array[T] vector[2] obs; }
parameters { matrix<upper=0>[2, 2] A; real<lower=0> sigma; }
model {
  array[T] vector[2] mu = ode_rk45(rhs, [1.0, 0.0]', 0.0, ts, A);
  to_vector(A) ~ normal(-1, 0.5);
  sigma ~ lognormal(-1, 0.5);
  for (t in 1:T) obs[t] ~ normal(mu[t], sigma);
}
"""
ODE_DATA = {"T": 3, "ts": [0.5, 1.0, 2.0],
            "obs": [[0.6, 0.3], [0.4, 0.4], [0.2, 0.4]]}

# A partial sum whose matrix-vector product (OP_MATVEC) only the child
# program calls.
REDUCE_SUM = """
functions {
  real partial_lpdf(array[] real s, int start, int end, matrix X, vector b) {
    return normal_lpdf(s | X[start:end] * b, 1);
  }
}
data { int N; array[N] real y; matrix[N, 3] X; }
parameters { vector[3] b; }
model { target += reduce_sum(partial_lpdf, y, 1, X, b); b ~ normal(0, 1); }
"""
N_REDUCE = 8192  # enough work for the reduction to keep its own site

# An integer that write_array draws, read by densities that the stdlib
# inliner leaves as kernel calls (hypergeometric) and that it inlines
# (poisson), which leaves a site that no op calls.
RUNTIME_INT = """
parameters { real<lower=0, upper=1> p; real<lower=0> lambda; }
model { lambda ~ gamma(2, 1); }
generated quantities {
  int j = binomial_rng(10, p);
  real l1 = hypergeometric_lpmf(j | 10, 12, 15);
  real l2 = poisson_lpmf(j | lambda);
}
"""


def mir(work, name, source):
    stan = work / f"{name}.stan"
    stan.write_text(source)
    result = subprocess.run([STANLI_CHECK, "--emit-mir", str(stan)],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    out = work / f"{name}.mir"
    out.write_text(result.stdout)
    return out


def program(model, data):
    result = subprocess.run([MANIFEST, str(model), str(data), "--program"],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    return result.stdout


def changed(text, other):
    """What bench_select says changed between two dumps of one MIR."""
    def prepared(t):
        ops, wa_ops = split_programs(t)
        return dict(mir="same", ops=ops, wa_ops=wa_ops)
    return program_change(prepared(text), prepared(other))


def parent_only(text):
    """The text without the child sections that this change added."""
    out, skip = [], False
    for line in text.splitlines():
        if re.match(r"(callback|reduce_sum) \d+", line):
            skip = True
        elif re.match(r"end (callback|reduce_sum) \d+", line):
            skip = False
        elif not skip:
            out.append(line)
    return "\n".join(out)


def sections(text, kind):
    """{header line: body} for each child section of one kind."""
    out, header, body = {}, None, []
    for line in text.splitlines():
        if header is None and line.startswith(kind + " "):
            header, body = line, []
        elif header is not None and line.startswith("end " + kind + " "):
            out[header] = "\n".join(body)
            header = None
        elif header is not None:
            body.append(line)
    return out


def check_reduce_sum(work):
    data = work / "reduce_sum.json"
    data.write_text(json.dumps(dict(N=N_REDUCE, y=[.3] * N_REDUCE,
                                    X=[[.1, .2, .3]] * N_REDUCE)))
    text = program(mir(work, "reduce_sum", REDUCE_SUM), data)
    if not THREADS:
        # Without STAN_THREADS the reduction is lowered in place.
        assert "(OP_REDUCE_SUM)" not in text
        assert "MATVEC" in used_opcodes(text, ["OP_MATVEC"])
        print("PASS reduce_sum lowered in place (a build without threads)")
        return
    log_prob, write_array = split_programs(text)
    assert write_array.startswith("program write_array")
    assert "(OP_REDUCE_SUM)" in log_prob
    children = sections(log_prob, "reduce_sum")
    assert children, "no reduce_sum child program"
    for header, body in children.items():
        assert re.fullmatch(r"reduce_sum \d+ child \d+( bind\([^)]*\))+",
                            header), header
        assert body.startswith("kind="), body[:80]
        assert "\nfunction 0 " in body
    # Only the partial sum multiplies, and bench_select's opcode search
    # finds it there.
    assert used_opcodes(parent_only(text), ["OP_MATVEC"]) == []
    program_ = dict(ops=log_prob, wa_ops=write_array)
    assert program_opcodes(program_, ["OP_MATVEC", "OP_REDUCE_SUM"]) == [
        "MATVEC", "REDUCE_SUM"]
    # A change inside the partial sum alone: the parent programs print the
    # same, and bench_select sees a different program.
    other = program(mir(work, "reduce_sum2", REDUCE_SUM.replace(
        "X[start:end] * b, 1)", "X[start:end] * b, 2)")), data)
    assert parent_only(other) == parent_only(text)
    assert changed(text, other), "bench_select missed a partial-sum change"
    print("PASS reduce_sum child programs, with their windows")


def check_ode(work):
    data = work / "ode.json"
    data.write_text(json.dumps(ODE_DATA))
    text = program(mir(work, "ode", ODE), data)
    callbacks = sections(text, "callback")
    assert callbacks, "no callback program"
    for header, body in callbacks.items():
        assert re.fullmatch(
            r'callback \d+ name="rhs" compiled=1 why=".*" direct_rk=[01] '
            r'direct_rk_enabled=[01] direct_rk_why=".*"', header), header
        assert body.startswith("kind="), body[:80]
        assert "\nfunction 0 " in body
    # A change inside the right-hand side alone: the parent programs print
    # the same, and before the callbacks were printed so did the whole text.
    other = program(mir(work, "ode2", ODE.replace("return A * y;",
                                                  "return A * y + 0.5;")),
                    data)
    assert parent_only(other) == parent_only(text)
    assert changed(text, other), "bench_select missed a callback change"
    # Only the callback multiplies, and the opcode search finds it there.
    assert used_opcodes(parent_only(text), ["OP_GEMM"]) == []
    assert used_opcodes(text, ["OP_GEMM", "OP_ODE"]) == ["GEMM", "ODE"]
    print("PASS ODE callback programs and direct_rk flags")


def check_quadrature(work):
    source = (ROOT / "tests/fixtures/quadrature_region.stan").read_text()
    data = work / "empty.json"
    data.write_text("{}")
    text = program(mir(work, "quadrature", source), data)
    callbacks = sections(text, "callback")
    assert callbacks
    for header, body in callbacks.items():
        assert re.search(r' direct_adj=[01] direct_adj_enabled=[01] '
                         r'direct_adj_why=".*"$', header), header
        assert body.startswith("kind=")
    print("PASS quadrature callback programs and direct_adj flags")


def check_runtime_int_density(work):
    data = work / "empty.json"
    data.write_text("{}")
    text = program(mir(work, "runtime_int", RUNTIME_INT), data)
    sites = {}
    for match in re.finditer(r"^runtime_int_density (\d+) inner=(OP_\w+) ",
                             text, re.M):
        sites[int(match.group(1))] = match.group(2)
    assert "OP_ALL_INTEGER_DENSITY" in sites.values(), sites
    # A live call names the kernel it wraps beside its own opcode; a site
    # that inlining left uncalled names it only on its site line, so that
    # bench_select counts only kernels that run.
    calls = re.findall(r" aux=(\d+) \(OP_RUNTIME_INT_DENSITY\)( \(OP_\w+\))?",
                       text)
    assert calls
    for aux, inner in calls:
        assert inner == f" ({sites[int(aux)]})", (aux, inner, sites)
    for line in text.splitlines():
        if line.startswith("runtime_int_density "):
            assert "(OP_" not in line, line
    assert used_opcodes(text, ["OP_ALL_INTEGER_DENSITY"]) == [
        "ALL_INTEGER_DENSITY"]
    print("PASS OP_RUNTIME_INT_DENSITY names the density it runs")


def main():
    with tempfile.TemporaryDirectory(prefix="manifest_program_") as directory:
        work = Path(directory)
        check_reduce_sum(work)
        check_ode(work)
        check_quadrature(work)
        check_runtime_int_density(work)


if __name__ == "__main__":
    main()
