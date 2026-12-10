#!/usr/bin/env python3
"""Check that the JIT and the interpreter give the same bits on the corpus.

A runner switches from the interpreter to compiled code at a point that can
depend on timing, so the two must agree exactly. For each corpus model this
runs stanli_check at five points with write_array values twice, once with
STANLI_JIT_FORCE=1 (every program compiles before its first run) and once
with STANLI_DISABLE_JIT=1, and compares the output text: lp, the gradient
and the write_array values, each printed with 17 significant digits, and the
error messages. NaN prints without its sign, which is the one documented
difference (rust/stanli_jit/README.md). A third run with STANLI_JIT_STATS=1
checks that the forced run compiled at least one program, so the test never
compares the interpreter with itself.

On Linux the runs of one model share one CPU: on a CPU with performance and
efficiency cores, a process that starts on the other kind of core can take
other BLAS and Eigen blocking and round differently, whichever path runs
(test_blas_determinism shows the same).

    tools/check_jit_bits.py --check STANLI_CHECK [--pdb deps/posteriordb]
                            [--models a,b] [--shard I/N] [--jobs N]
                            [--no-fixtures]

The corpus is corpus_inventory's: posteriordb when --pdb holds a checkout,
and the local collections under tests/ always. The MIR fixtures under
tests/fixtures join it as fixtures/NAME (the programs that test_lower and
the verify_refs fixtures corpus compile), each with its own data file, the
data of the _o0 fixture it was inlined from, or empty data. A fixture that
does not compile under either path, the same way, is skipped and counted.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import pathlib
import re
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from corpus_inventory import corpus_cases, materialize_data  # noqa: E402

FIXTURES = REPO / "tests" / "fixtures"
EMPTY_DATA = REPO / "tests" / "functions" / "empty.json"


class FixtureCase:
    """A MIR fixture: stanli_check reads the .mir, not the Stan source."""

    def __init__(self, mir):
        self.name = "fixtures/" + mir.stem
        self.mir = mir
        stan = mir.with_suffix(".stan")
        self.source = stan if stan.exists() else mir
        self.data = fixture_data(mir)


def fixture_data(mir):
    stem, names = mir.stem, [mir.stem]
    for suffix in ("_inline_o0", "_inline", "_o1", "_o0"):
        if stem.endswith(suffix):
            names += [stem[:-len(suffix)] + "_o0", stem[:-len(suffix)]]
    for name in names:
        if (FIXTURES / f"{name}.json").exists():
            return FIXTURES / f"{name}.json"
    return EMPTY_DATA


def fixture_cases():
    return {c.name: c for c in map(FixtureCase, sorted(FIXTURES.glob("*.mir")))}

POINTS = "0,1,2,3,4"
SWITCHES = ("STANLI_DISABLE_JIT", "STANLI_JIT_FORCE", "STANLI_JIT_STATS",
            "STANLI_JIT_SYNC")
COMPILED = re.compile(r"stanli_jit summary: compiled=(\d+)")
TIMEOUT = 900


def pin_to(cpu):
    if cpu is None:
        return None
    return lambda: os.sched_setaffinity(0, {cpu})


def run(check, case, data, env, points, cpu):
    base = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    base["STAN_NUM_THREADS"] = "1"
    argv = [check, str(case.source), str(data), "--points", points,
            "--wa-values"]
    if isinstance(case, FixtureCase):
        argv += ["--mir", str(case.mir)]
    try:
        p = subprocess.run(argv, env={**base, **env}, capture_output=True,
                           text=True, timeout=TIMEOUT, preexec_fn=pin_to(cpu))
    except subprocess.TimeoutExpired:
        return None
    return p


SKIPPED = "skipped"


def check_model(check, case, tmp, cpu):
    data = case.data if isinstance(case, FixtureCase) else \
        materialize_data(case, tmp)
    jit = run(check, case, data, {"STANLI_JIT_FORCE": "1"}, POINTS, cpu)
    interp = run(check, case, data, {"STANLI_DISABLE_JIT": "1"}, POINTS, cpu)
    if jit is None or interp is None:
        return f"{case.name}: timeout"
    if jit.returncode != interp.returncode or jit.stdout != interp.stdout:
        a, b = jit.stdout.splitlines(), interp.stdout.splitlines()
        first = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]),
                     min(len(a), len(b)))
        show = lambda lines: lines[first][:160] if first < len(lines) else "-"
        return (f"{case.name}: the JIT and the interpreter differ "
                f"(exit {jit.returncode} vs {interp.returncode}), line "
                f"{first + 1}:\n  jit:    {show(a)}\n  interp: {show(b)}")
    if isinstance(case, FixtureCase) and "COMPILE_FAIL" in interp.stdout:
        return SKIPPED
    stats = run(check, case, data,
                {"STANLI_JIT_FORCE": "1", "STANLI_JIT_STATS": "1"}, "0", cpu)
    m = COMPILED.search(stats.stderr) if stats else None
    if not m or int(m.group(1)) == 0:
        return f"{case.name}: nothing compiled, so nothing was compared"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", required=True)
    ap.add_argument("--pdb", default=str(REPO / "deps" / "posteriordb"))
    ap.add_argument("--models", default="")
    ap.add_argument("--shard", default="1/1")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--no-fixtures", action="store_true",
                    help="leave out the MIR fixtures of tests/fixtures")
    a = ap.parse_args()
    cases = corpus_cases(a.pdb, "all")
    if not a.no_fixtures:
        cases.update(fixture_cases())
    if a.models:
        wanted = a.models.split(",")
        missing = [m for m in wanted if m not in cases]
        if missing:
            sys.exit(f"unknown models: {missing}")
        cases = {m: cases[m] for m in wanted}
    i, n = (int(x) for x in a.shard.split("/"))
    names = sorted(cases)[i - 1::n]
    cpus = (sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_setaffinity") else [None])
    with tempfile.TemporaryDirectory() as tmp, \
            concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        results = list(pool.map(
            lambda k: check_model(a.check, cases[names[k]], tmp,
                                  cpus[k % len(cpus)]),
            range(len(names))))
    skipped = sum(r == SKIPPED for r in results)
    problems = [r for r in results if r and r != SKIPPED]
    compared = len(names) - skipped
    for p in problems:
        print(p)
    print(f"check_jit_bits: {compared - len(problems)} of {compared} "
          f"models give the same bits ({skipped} fixtures do not compile "
          "and are skipped)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
