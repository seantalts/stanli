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
import tempfile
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
            {"STANLI_JIT_FORCE": "1"}, cpu)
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

    def test_worker_cpu_spreads_shards_across_affinity_mask(self):
        cpus = [2, 5, 8, 11]
        # --shard I/4 --jobs 1 should land on 4 distinct CPUs, not all on cpus[0].
        got_single = [check_jit_bits.worker_cpu(cpus, s, 1, 0) for s in range(4)]
        self.assertEqual(got_single, [2, 5, 8, 11])
        # --shard I/2 --jobs 2 should give shard 0 -> [2, 5] and shard 1 -> [8, 11].
        got_multi = [
            [check_jit_bits.worker_cpu(cpus, s, 2, w) for w in range(2)]
            for s in range(2)
        ]
        self.assertEqual(got_multi, [[2, 5], [8, 11]])
        self.assertIsNone(check_jit_bits.worker_cpu([None], 3, 1, 0))


class FixtureEligibility(unittest.TestCase):
    def _write_fixture(self, root, name, stan, data=None):
        mir = root / f"{name}.mir"
        mir.write_text("{}")
        if stan is not None:
            (root / f"{name}.stan").write_text(stan)
        if data is not None:
            (root / f"{name}.json").write_text(data)
        return mir

    def test_classifies_json_data_free_comments_include_and_inline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_fixture(root, "with_json", "data { int N; } model {}", '{"N": 1}')
            self._write_fixture(root, "data_free", "parameters { real y; } model { y ~ std_normal(); }")
            self._write_fixture(root, "empty_data", "data { // none\n /* still empty */ } model {}")
            self._write_fixture(root, "has_include", '#include "data.stan"\ndata { int N; } model {}')
            self._write_fixture(root, "inline_only", "data { int N; } parameters { real y; } model {}")
            self._write_fixture(root, "empty_json_with_data", "data { int N; } model {}", "{}")
            with mock.patch.object(check_jit_bits, "FIXTURES", root):
                cases, skipped = check_jit_bits.fixture_cases()
            self.assertEqual(skipped, 2)
            self.assertEqual(sorted(cases), [
                "fixtures/data_free",
                "fixtures/empty_data",
                "fixtures/has_include",
                "fixtures/with_json",
            ])
            self.assertEqual(cases["fixtures/with_json"].data, root / "with_json.json")
            self.assertEqual(cases["fixtures/data_free"].data, check_jit_bits.EMPTY_DATA)
            self.assertEqual(cases["fixtures/empty_data"].data, check_jit_bits.EMPTY_DATA)
            self.assertEqual(cases["fixtures/has_include"].data, check_jit_bits.EMPTY_DATA)


class EmptySelection(unittest.TestCase):
    def test_empty_selection_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = pathlib.Path(tmp) / "expected.json"
            exp.write_text('{"rejected": {}, "drift": {}}')
            one = {"only_one": Case()}
            with mock.patch.object(check_jit_bits, "fixture_cases", return_value=({}, 0)), \
                 mock.patch.object(check_jit_bits, "corpus_cases", return_value=one), \
                 mock.patch.object(check_jit_bits, "EXPECTED", exp), \
                 mock.patch.object(sys, "argv", ["check_jit_bits.py", "--check", "stanli_check", "--no-fixtures", "--shard", "1/2"]):
                with self.assertRaises(SystemExit) as ctx:
                    check_jit_bits.main()
            self.assertIn("empty model selection", str(ctx.exception))


class ComparePair(unittest.TestCase):
    def test_requires_positive_jit_runs_and_nonempty_status(self):
        import check_status
        expected = {"rejected": {}, "drift": {}}
        ok_status = check_status.CheckStatus(
            compile={"record": "compile", "ok": True},
            points={i: {"record": "point", "point": i, "ok": True, "lp_grad": ["-1", "0"]}
                    for i in range(5)},
        )
        partial_status = check_status.CheckStatus(
            compile={"record": "compile", "ok": True},
            points={0: {"record": "point", "point": 0, "ok": True, "lp_grad": ["-1", "0"]}},
        )
        empty_status = check_status.CheckStatus(compile=None, points={})
        jit_zero = subprocess.CompletedProcess(
            [], 0, "", "stanli_jit summary: compiled=1 fallback=0 jit_runs=0 interp_runs=0\n"
        )
        jit_ok = subprocess.CompletedProcess(
            [], 0, "", "stanli_jit summary: compiled=1 fallback=0 jit_runs=5 interp_runs=0\n"
        )
        interp = subprocess.CompletedProcess([], 0, "", "")

        probs_zero = check_jit_bits.compare_pair(
            Case(), expected, jit_zero, ok_status, interp, ok_status
        )
        self.assertTrue(any("jit_runs=0" in p for p in probs_zero), probs_zero)

        probs_empty = check_jit_bits.compare_pair(
            Case(), expected, jit_ok, empty_status, interp, empty_status
        )
        self.assertTrue(any("empty, incomplete, or torn" in p for p in probs_empty), probs_empty)

        probs_partial = check_jit_bits.compare_pair(
            Case(), expected, jit_ok, partial_status, interp, partial_status
        )
        self.assertTrue(any("incomplete" in p for p in probs_partial), probs_partial)

        self.assertEqual(
            check_jit_bits.compare_pair(Case(), expected, jit_ok, ok_status, interp, ok_status),
            [],
        )

    def test_expected_rejection_still_fails_on_signal_or_torn_status(self):
        import check_status
        expected = {"rejected": {"m": "unsupported op"}, "drift": {}}
        fail_status = check_status.CheckStatus(
            compile={"record": "compile", "ok": False, "message": "unsupported op"},
            points={},
        )
        torn_fail_status = check_status.CheckStatus(
            compile={"record": "compile", "ok": False, "message": "unsupported op"},
            points={},
            torn=True,
        )
        sig_proc = subprocess.CompletedProcess([], -11, "", "")
        exit1_proc = subprocess.CompletedProcess([], 1, "", "")

        probs_sig = check_jit_bits.compare_pair(
            Case(), expected, sig_proc, fail_status, sig_proc, fail_status
        )
        self.assertTrue(any("signal 11" in p for p in probs_sig), probs_sig)

        probs_torn = check_jit_bits.compare_pair(
            Case(), expected, exit1_proc, torn_fail_status, exit1_proc, torn_fail_status
        )
        self.assertTrue(any("torn status" in p for p in probs_torn), probs_torn)

        self.assertEqual(
            check_jit_bits.compare_pair(
                Case(), expected, exit1_proc, fail_status, exit1_proc, fail_status
            ),
            [],
        )


    def test_shared_jit_execution_and_nonfinite_helpers(self):
        import check_status
        import cmdstan_ref
        import tempfile

        ok = check_status.parse_jit_summary(
            "stanli_jit summary: compiled=2 fallback=0 jit_runs=5 interp_runs=0")
        self.assertIsNotNone(ok)
        self.assertEqual(ok.validate("m"), [])

        zero = check_status.parse_jit_summary(
            "stanli_jit summary: compiled=1 fallback=0 jit_runs=0 interp_runs=0")
        self.assertTrue(zero.validate("m"))

        fb = check_status.parse_jit_summary(
            "stanli_jit: stanlir island fallback=unsupported_op\n"
            "stanli_jit summary: compiled=1 fallback=1 jit_runs=1 interp_runs=1")
        self.assertEqual(len(fb.validate("m")), 2)

        self.assertIsNone(check_status.parse_jit_summary("no summary here"))
        self.assertEqual(check_status.classify_nonfinite_pair(float("nan"), float("nan")), "both_nan")
        self.assertEqual(check_status.classify_nonfinite_pair(float("inf"), float("inf")), "both_pos_inf")
        self.assertEqual(check_status.classify_nonfinite_pair(float("nan"), 1.0), "mismatch")
        self.assertEqual(check_status.classify_nonfinite_pair(float("inf"), float("-inf")), "mismatch")
        self.assertIsNone(check_status.classify_nonfinite_pair(1.0, 2.0))

        with tempfile.TemporaryDirectory() as td:
            drv = pathlib.Path(td) / "drv.cpp"
            drv.write_text("int main() { return 0; }\n")
            id1 = cmdstan_ref.driver_identity(drv, ["clang++", "-O1"])
            id2 = cmdstan_ref.driver_identity(drv, ["clang++", "-O2"])
            self.assertNotEqual(id1.digest("driver"), id2.digest("driver"))


if __name__ == "__main__":
    unittest.main()
