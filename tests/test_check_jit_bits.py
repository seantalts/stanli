#!/usr/bin/env python3
"""tools/check_jit_bits.py pins its runs without a preexec_fn.

check_jit_bits starts stanli_check from several worker threads at once. A
preexec_fn would make subprocess fork and run Python code in the child
while the other threads hold locks, which can deadlock the child before it
execs. The runs are pinned to a CPU with `taskset -c` instead, and run
unpinned when there is no taskset.
"""
import ast
import pathlib
import subprocess
import sys
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_jit_bits  # noqa: E402


class Case:
    name = "m"
    source = pathlib.Path("m.stan")


def run_with(cpu, taskset):
    """The argv and keyword arguments that run() hands subprocess.run."""
    done = subprocess.CompletedProcess([], 0, "", "")
    which = mock.patch.object(check_jit_bits.shutil, "which",
                              return_value=taskset)
    with which, mock.patch.object(check_jit_bits.check_status.subprocess, "run",
                                  return_value=done) as run:
        got, status = check_jit_bits.run(
            "stanli_check", Case(), "d.json",
            {"STANLI_JIT_FORCE": "1"}, "default", cpu)
    assert got is done
    assert status.compile is None
    (argv,), kwargs = run.call_args
    return argv, kwargs


class Pinning(unittest.TestCase):
    BASE = ["stanli_check", "m.stan", "d.json", "--points",
            check_jit_bits.POINTS, "--wa-values"]

    def _assert_argv(self, got, prefix=()):
        self.assertEqual(got[:-2], list(prefix) + self.BASE)
        self.assertEqual(got[-2], "--status-json")

    def test_a_cpu_runs_under_taskset(self):
        argv, kwargs = run_with(3, "/usr/bin/taskset")
        self._assert_argv(argv, ["/usr/bin/taskset", "-c", "3"])
        self.assertNotIn("preexec_fn", kwargs)

    def test_no_cpu_runs_unpinned(self):
        argv, kwargs = run_with(None, "/usr/bin/taskset")
        self._assert_argv(argv)
        self.assertNotIn("preexec_fn", kwargs)

    def test_no_taskset_runs_unpinned(self):
        argv, kwargs = run_with(0, None)
        self._assert_argv(argv)
        self.assertNotIn("preexec_fn", kwargs)

    def test_the_environment_still_reaches_the_run(self):
        _, kwargs = run_with(1, "/usr/bin/taskset")
        self.assertEqual(kwargs["env"]["STANLI_JIT_FORCE"], "1")
        self.assertEqual(kwargs["env"]["STAN_NUM_THREADS"], "1")

    def test_no_call_passes_preexec_fn(self):
        tree = ast.parse(pathlib.Path(check_jit_bits.__file__).read_text())
        names = [k.arg for node in ast.walk(tree)
                 if isinstance(node, ast.Call) for k in node.keywords]
        self.assertNotIn("preexec_fn", names)


if __name__ == "__main__":
    unittest.main()
