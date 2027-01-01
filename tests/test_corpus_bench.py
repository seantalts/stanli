#!/usr/bin/env python3
"""Focused tests for the corpus benchmark TSV serializer."""

import csv
import contextlib
import copy
import gzip
import json
import os
import tempfile
import io
import pathlib
import shutil
import subprocess
import sys
import unittest
from unittest import mock
from types import SimpleNamespace

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from harnesses.corpus_bench import (COLS, PROTOCOL, row_line,
    upgrade_header, Runner, PhaseFailure, parse_timing, check_pair,
    summarize_pairs, paired_order, open_run, measure_model,
    build_model, run_config)
from numerical_gates import GATES, Gate, gate


class EnvironmentTests(unittest.TestCase):
    def test_compiler_experiment_overrides_are_rejected_before_measurement(self):
        from harnesses.corpus_bench import main
        for key in ("STANLI_BOUNDED_SPECIALIZATION", "STANLI_STRUCTURED_LOOPS",
                    "STANLI_ISLAND_ALWAYS"):
            with self.subTest(key=key), mock.patch.dict(os.environ, {key: "0"}, clear=True):
                error = io.StringIO()
                with contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as raised:
                    main(["unused-cmdstan", "unused-pdb", "unused.tsv"])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(key, error.getvalue())


class CmdstanPinTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.checkout = pathlib.Path(self.temp.name)
        git = ["git", "-C", str(self.checkout), "-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)
        for nested in ("stan", "stan/lib/stan_math"):
            (self.checkout / nested).mkdir(parents=True, exist_ok=True)
            nested_git = ["git", "-C", str(self.checkout / nested), "-c", "user.name=t",
                          "-c", "user.email=t@example.com"]
            subprocess.run([*nested_git, "init", "-q"], check=True)
            subprocess.run([*nested_git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)

    def run_main(self, *extra):
        from harnesses.corpus_bench import main
        error = self.stderr = io.StringIO()
        with mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if not k.startswith("STANLI_")}, clear=True), \
                mock.patch("harnesses.corpus_bench.corpus_cases", side_effect=RuntimeError("past the guard")), \
                contextlib.redirect_stderr(error):
            stanc = self.checkout / "stanc"
            stanc.write_bytes(b"")
            main([str(self.checkout), "unused-pdb", "unused.tsv", "--stanc", str(stanc), *extra])
        return error.getvalue()

    def test_main_refuses_to_start_on_an_unpinned_checkout(self):
        with self.assertRaises(SystemExit) as raised:
            self.run_main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("deps/pins.env", self.stderr.getvalue())
        self.assertIn("--allow-unpinned-cmdstan", self.stderr.getvalue())

    def test_main_with_the_flag_gets_past_the_guard(self):
        with self.assertRaisesRegex(RuntimeError, "past the guard"):
            self.run_main("--allow-unpinned-cmdstan")

    def test_the_flag_is_recorded_in_the_run_config_only_when_given(self):
        base = dict(rounds=2, warmup_ms=1, points=4, resume=False, output="x")
        self.assertNotIn("allow_unpinned_cmdstan",
                         run_config(SimpleNamespace(**base, allow_unpinned_cmdstan=False)))
        self.assertIs(run_config(SimpleNamespace(**base, allow_unpinned_cmdstan=True))
                      ["allow_unpinned_cmdstan"], True)


class RowLineTests(unittest.TestCase):
    def parse(self, row):
        text = "\t".join(COLS) + "\n" + row_line(row)
        return next(csv.DictReader(io.StringIO(text), delimiter="\t"))

    def test_empty_final_note_is_quoted_without_changing_its_value(self):
        line = row_line({"model": "m", "note": ""})
        self.assertTrue(line.endswith('\t""\n'))
        self.assertFalse(line.endswith("\t\n"))
        self.assertEqual(self.parse({"model": "m", "note": ""})["note"], "")

    def test_nonempty_note_is_unchanged(self):
        row = {"model": "m", "note": "stanli_sample_timeout"}
        self.assertTrue(row_line(row).endswith("\tstanli_sample_timeout\n"))
        self.assertEqual(self.parse(row)["note"], "stanli_sample_timeout")

    def test_missing_preparation_duration_stays_missing(self):
        old_cols = [c for c in COLS if c != "stanli_prep_s"]
        text = ("\t".join(old_cols) + "\n"
                + "\t".join("m" if c == "model" else "" for c in old_cols)
                + "\n")
        old_row = next(csv.DictReader(io.StringIO(text), delimiter="\t"))
        self.assertEqual(self.parse(old_row)["stanli_prep_s"], "")


class UpgradeHeaderTests(unittest.TestCase):
    def test_noop_when_header_already_current(self):
        self.assertIsNone(upgrade_header(COLS, {}))

    def test_rewrites_old_header_to_current_cols(self):
        old_cols = [c for c in COLS if c != "stanli_prep_s"]
        rows = {"m": {**{c: "" for c in old_cols}, "model": "m"}}
        text = upgrade_header(old_cols, rows)
        header = text.splitlines()[0]
        self.assertEqual(header, "\t".join(COLS))


def driver_output(ns=250000, points=3, dropped=(), iterations=1000, values=None, **top):
    """What the --timed drivers print: one record per evaluation point."""
    per_point = ns if isinstance(ns, (list, tuple)) else [ns] * points
    entries = []
    for k in range(points):
        if k in dropped:
            entries.append(dict(point=k, finite=False))
            continue
        entries.append(dict(point=k, finite=True, iterations=iterations, batch=8,
                            elapsed_ns=int(per_point[k] * iterations),
                            values=values(k) if values else [-3.0 - k, 2.0 + k]))
    return dict(dict(protocol="stanli-gradient-v3", warmup_iterations=5000,
                     warmup_elapsed_ns=20000000, points=entries), **top)


class TimingTests(unittest.TestCase):
    def test_print_output_before_json_is_allowed(self):
        result = driver_output()
        self.assertEqual(parse_timing("Stan print\n" + json.dumps(result), 20, 40, 3), result)

    def test_rejects_short_windows_and_malformed_results(self):
        def point(index, **change):
            def edit(result):
                result["points"][index].update(change)
            return edit
        def drop(index, key):
            def edit(result):
                del result["points"][index][key]
            return edit
        def replace(**change):
            return lambda result: result.update(change)
        edits = {
            "short warmup": replace(warmup_elapsed_ns=1000),
            "no warmup iterations": replace(warmup_iterations=0),
            "zero iterations": point(1, iterations=0),
            "short measurement": point(2, elapsed_ns=1),
            "zero batch": point(0, batch=0),
            "nan value": point(0, values=[float("nan")]),
            "empty values": point(0, values=[]),
            "missing values": drop(0, "values"),
            "old protocol": replace(protocol="stanli-gradient-v2"),
            "unknown protocol": replace(protocol="old"),
            "too few points": lambda result: result["points"].pop(),
            "wrong index": point(1, point=5),
            "finite is not a bool": point(0, finite=1),
            "values on a dropped point": lambda result: result["points"][1].update(
                finite=False, values=[1.0]),
            "no finite point": lambda result: [point(k, finite=False)(result) for k in range(3)],
        }
        for label, edit in edits.items():
            result = driver_output()
            edit(result)
            with self.subTest(label), self.assertRaises(PhaseFailure):
                parse_timing(json.dumps(result), 20, 40, 3)
        with self.assertRaises(PhaseFailure):
            parse_timing("not JSON", 20, 40, 3)

    def test_non_finite_points_are_accepted_without_measurements(self):
        result = driver_output(dropped=(1,))
        self.assertEqual(parse_timing(json.dumps(result), 20, 40, 3), result)

    def pair(self, stanli=None, cmdstan=None):
        return dict(stanli=stanli or driver_output(), cmdstan=cmdstan or driver_output())

    def test_pair_checks_full_gradient_at_every_point(self):
        with self.assertRaisesRegex(PhaseFailure, "point 2.*mismatch"):
            check_pair(self.pair(cmdstan=driver_output(
                values=lambda k: [-3.0 - k, 4.0 + k if k == 2 else 2.0 + k])))
        with self.assertRaisesRegex(PhaseFailure, "point 0.*widths"):
            check_pair(self.pair(cmdstan=driver_output(values=lambda k: [-3.0 - k])))
        checked = check_pair(self.pair())
        self.assertEqual(checked, dict(kept_points=[0, 1, 2], dropped_points=[], width=2,
                                       scaled_errors=[0, 0, 0], max_scaled_error=0,
                                       lp_comparison="direct", gradients_checked=True,
                                       grad_errors=[0.0, 0.0, 0.0]))
        off = check_pair(self.pair(cmdstan=driver_output(
            values=lambda k: [-3.0 - k, 2.0 + k + (1e-10 if k == 1 else 0)])))
        self.assertEqual((off["scaled_errors"][0], off["scaled_errors"][2]), (0, 0))
        self.assertAlmostEqual(off["scaled_errors"][1], 1e-10 / 3, delta=1e-13)
        self.assertEqual(off["max_scaled_error"], off["scaled_errors"][1])

    def test_lp_only_pair_ignores_the_gradient_but_not_lp(self):
        lp_only = Gate(limit=1e-9, lp_only=True, reason="test")
        noisy_gradient = driver_output(values=lambda k: [-3.0 - k, 9.0])
        lp_checked = check_pair(self.pair(cmdstan=noisy_gradient), lp_only)
        self.assertEqual(lp_checked["kept_points"], [0, 1, 2])
        self.assertFalse(lp_checked["gradients_checked"])
        self.assertEqual(lp_checked["grad_errors"], [None, None, None])
        # Constant propto offset across >= 2 points with distinct reference LPs passes.
        shifted = driver_output(values=lambda k: [-2.0 - k, 2.0 + k])
        shifted_checked = check_pair(self.pair(cmdstan=shifted), lp_only)
        self.assertEqual(shifted_checked["kept_points"], [0, 1, 2])
        self.assertEqual(shifted_checked["lp_comparison"], "pairwise_differences")
        self.assertFalse(shifted_checked["gradients_checked"])
        self.assertEqual(shifted_checked["grad_errors"], [None, None, None])
        # Non-constant lp mismatch still fails.
        with self.assertRaisesRegex(PhaseFailure, r"^point 1: density mismatch: scaled error 0\.25 > 1e-09$"):
            check_pair(self.pair(cmdstan=driver_output(
                values=lambda k: [-3.0 - k + (1.0 if k == 1 else 0.0), 2.0 + k])), lp_only)
        # Single finite point cannot verify a constant offset.
        with self.assertRaisesRegex(PhaseFailure, r"^point 0: density mismatch: scaled error 0\.333 > 1e-09$"):
            check_pair(self.pair(stanli=driver_output(dropped=(1, 2)),
                                 cmdstan=driver_output(dropped=(1, 2), values=lambda k: [-2.0 - k, 2.0 + k])),
                       lp_only)
        # Identical reference LPs across points cannot verify a constant offset.
        with self.assertRaisesRegex(PhaseFailure, r"^point 0: density mismatch: scaled error 0\.333 > 1e-09$"):
            check_pair(self.pair(stanli=driver_output(values=lambda k: [-3.0, 2.0]),
                                 cmdstan=driver_output(values=lambda k: [-2.0, 2.0])),
                       lp_only)

    def test_propto_offset_rejects_overflow_and_inflated_offset_changes(self):
        lp_only = Gate(limit=1e-9, lp_only=True, reason="test")
        # Huge opposing finite LPs (1e308 vs -1e308) with a mismatched gradient must fail, never NaN-bypass.
        with self.assertRaisesRegex(PhaseFailure, r"mismatch"):
            check_pair(self.pair(
                stanli=driver_output(values=lambda k: [1e308, 1.0]),
                cmdstan=driver_output(values=lambda k: [-1e308, 2.0])))
        # Distinct finite reference LPs with matching gradients whose within-engine
        # difference overflows to +inf must be rejected by the fallback finiteness guard
        # (points 1 and 2 have matching finite differences 0 == 0, so rejection relies
        # strictly on the overflow guard on pairs involving point 0).
        stanli_ovf = [-1e308, 1e308, 1e308]
        cmdstan_ovf = [0.0, 1.0, 1.0]
        with self.assertRaisesRegex(PhaseFailure, r"mismatch"):
            check_pair(self.pair(
                stanli=driver_output(values=lambda k: [stanli_ovf[k], 2.0 + k]),
                cmdstan=driver_output(values=lambda k: [cmdstan_ovf[k], 2.0 + k])))
        # Non-constant LP error masked by a large first-point anchor must be caught
        # by all-pairs within-engine LP difference checking.
        stanli_anchor = [-1e16, 0.0, 0.0]
        cmdstan_anchor = [-1e16, 0.0, 1.0]
        with self.assertRaisesRegex(PhaseFailure, r"mismatch"):
            check_pair(self.pair(
                stanli=driver_output(values=lambda k: [stanli_anchor[k], 2.0 + k]),
                cmdstan=driver_output(values=lambda k: [cmdstan_anchor[k], 2.0 + k])))
        # Huge constant offset cannot inflate the denominator to hide different LP changes (100 vs 1).
        with self.assertRaisesRegex(PhaseFailure, r"density mismatch"):
            check_pair(self.pair(
                stanli=driver_output(values=lambda k: [1e12 + 100.0 * k, 0.0]),
                cmdstan=driver_output(values=lambda k: [float(k), 0.0])), lp_only)
        # Huge constant offset cannot erase LP change differences via float rounding (2 vs 1).
        with self.assertRaisesRegex(PhaseFailure, r"density mismatch"):
            check_pair(self.pair(
                stanli=driver_output(values=lambda k: [1e16 + 2.0 * k, 0.0]),
                cmdstan=driver_output(values=lambda k: [float(k), 0.0])), lp_only)

    def test_a_model_limit_replaces_1e_9_for_lp_and_gradient(self):
        loose = Gate(limit=1e-8, lp_only=False, reason="test")
        def off_by(delta):
            return self.pair(cmdstan=driver_output(values=lambda k: [-3.0 - k, 2.0 + k + delta]))
        with self.assertRaisesRegex(PhaseFailure, "density/gradient mismatch: scaled error .* > 1e-09$"):
            check_pair(off_by(1e-8))
        checked = check_pair(off_by(1e-8), loose)
        self.assertAlmostEqual(checked["max_scaled_error"], 1e-8 / 2, delta=1e-15)
        with self.assertRaisesRegex(PhaseFailure, r"^point 0: density/gradient mismatch: scaled error .* > 1e-08$"):
            check_pair(off_by(1e-7), loose)

    def test_published_gates(self):
        self.assertEqual((gate("some_model").limit, gate("some_model").lp_only), (1e-9, False))
        self.assertEqual((gate("stanguide_ode_adjoint").limit,
                          gate("stanguide_ode_adjoint").lp_only), (1e-9, False))
        self.assertNotIn("stanguide_ode_adjoint", GATES)
        for model, limit, lp_only in (("kronecker_gp", 1e-9, True),
                                      ("examplemodels_gp_fit_multi_output", 3e-7, True),
                                      ("nn_rbm1bJ100", 1e-8, False)):
            with self.subTest(model):
                self.assertEqual((gate(model).limit, gate(model).lp_only), (limit, lp_only))
                self.assertIs(gate(model), GATES[model])
                self.assertTrue(gate(model).reason)

    def test_points_non_finite_in_both_engines_are_dropped(self):
        checked = check_pair(self.pair(driver_output(dropped=(0, 2)), driver_output(dropped=(0, 2))))
        self.assertEqual((checked["kept_points"], checked["dropped_points"]), ([1], [0, 2]))

    def test_point_non_finite_in_one_engine_fails_the_model(self):
        with self.assertRaisesRegex(PhaseFailure, "point 1.*stanli"):
            check_pair(self.pair(stanli=driver_output(dropped=(2,)), cmdstan=driver_output(dropped=(1, 2))))
        with self.assertRaisesRegex(PhaseFailure, "point 1.*cmdstan"):
            check_pair(self.pair(cmdstan=driver_output(dropped=(1,))))

    def test_no_kept_point_fails(self):
        every = driver_output(dropped=(0, 1, 2))
        with self.assertRaisesRegex(PhaseFailure, "no point"):
            check_pair(self.pair(every, every))

    def test_balanced_order_and_paired_statistics(self):
        self.assertEqual([paired_order(i)[0] for i in range(6)],
                         ["stanli", "cmdstan"] * 3)
        pairs = [dict(stanli=driver_output(ns=s, iterations=10**8),
                      cmdstan=driver_output(ns=c, iterations=10**8))
                 for s, c in ((1, 2), (2, 2), (10, 30), (4, 4))]
        result = summarize_pairs(pairs)
        self.assertEqual(result["stanli_ns_grad"], 3)
        self.assertEqual(result["stanli_ns_grad_mad"], 1.5)
        self.assertEqual(result["paired_speedup"], 1.5)

    def test_process_time_is_the_mean_over_kept_points(self):
        pairs = [dict(stanli=driver_output(ns=[100, 200, 300, 9999], points=4, dropped=(3,)),
                      cmdstan=driver_output(ns=[400, 400, 400, 1], points=4, dropped=(3,)))]
        result = summarize_pairs(pairs)
        self.assertEqual(result["stanli_ns_grad"], 200)
        self.assertEqual(result["cmdstan_ns_grad"], 400)
        self.assertEqual(result["paired_speedup"], 2)


class RunnerTests(unittest.TestCase):
    def test_short_runs_use_blocking_wait_without_timeout_polling(self):
        with tempfile.TemporaryDirectory() as temp:
            process = mock.Mock(returncode=0)
            process.wait.return_value = 0
            with mock.patch("harnesses.corpus_bench.subprocess.Popen", return_value=process):
                result = Runner(pathlib.Path(temp)).run("short", ["program"], 5)
            process.wait.assert_called_once_with()
            self.assertEqual(result["status"], "ok")

    def test_nonzero_exit_never_counts_as_success_and_logs_survive(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = Runner(pathlib.Path(temp))
            with self.assertRaises(PhaseFailure):
                runner.require("failing", [sys.executable, "-c",
                               "print('looks successful'); raise SystemExit(7)"], 5)
            event = json.loads(runner.events.read_text())
            self.assertEqual(event["returncode"], 7)
            self.assertEqual(event["status"], "failed")
            self.assertIn("looks successful", runner.text(event))

    def test_timeout_is_censored_and_keeps_logs(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = Runner(pathlib.Path(temp))
            result = runner.run("slow", [sys.executable, "-u", "-c",
                                "import time; print('started'); time.sleep(10)"], 0.2)
            self.assertEqual(result["status"], "timeout")
            self.assertEqual(result["timeout_s"], 0.2)
            self.assertIn("started", runner.text(result))


class ManifestTests(unittest.TestCase):
    def test_resume_requires_identical_config_and_input_identities(self):
        with tempfile.TemporaryDirectory() as temp:
            output = pathlib.Path(temp) / "bench.tsv"
            identity = dict(protocol="v2", warmup_ms=200, binary="a", data="b")
            _, original = open_run(output, identity, False)
            self.assertEqual(open_run(output, identity, True)[1], original)
            for change in (dict(warmup_ms=100), dict(binary="new"), dict(data="new"),
                           dict(protocol="stanli-corpus-v4"), dict(gradient_budget=20000)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    open_run(output, dict(identity, **change), True)

    def test_cannot_append_to_historical_tsv(self):
        with tempfile.TemporaryDirectory() as temp:
            output = pathlib.Path(temp) / "bench.tsv"
            output.write_text("historical data\n")
            with self.assertRaises(ValueError):
                open_run(output, {}, False)
            with self.assertRaises(ValueError):
                open_run(output, {}, True)
            self.assertEqual(output.read_text(), "historical data\n")


class SetupEstimateFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.source, self.data = self.root / "input.stan", self.root / "input.json"
        self.source.write_text("parameters { real x; } model { x ~ normal(0,1); }")
        self.data.write_text("{}")
        self.args = SimpleNamespace(stanli_compile=self.root / "stanli-compile",
            stanc=self.root / "stanc", stancflags="--O1", build_timeout=900,
            gradient_timeout=60, rounds=2, warmup_ms=20, measure_ms=40, points=3,
            cmdstan=self.root / "cmdstan", bench=self.root / "bench")
        self.events, self.failures = [], {}
        self.preparation = iter(["0.25 s", "0.75 s"])
        self.mismatch = None
        self.dropped = {}
        self.runner = mock.Mock()
        self.runner.run.side_effect = self.run_command
        self.runner.require.side_effect = self.require
        self.runner.text.side_effect = self.text

    def run_command(self, phase, argv, timeout, cwd=None):
        elapsed = {"stanli-mir": 2.0, "stanc-cpp": 3.0, "cmdstan-build": 5.0,
                   "gradient-driver-build": 999.0}.get(phase.split("/")[-1], 1.0)
        event = dict(id=len(self.events), phase=phase, argv=list(map(str, argv)),
                     status=self.failures.get(phase, "ok"), elapsed_s=elapsed)
        self.events.append(event)
        return event

    def require(self, phase, argv, timeout, cwd=None):
        event = self.run_command(phase, argv, timeout, cwd)
        if event["status"] != "ok":
            raise PhaseFailure(f"{phase}: {event['status']} (event {event['id']})")
        return event

    def text(self, event):
        if "/prepare/" in event["phase"]:
            return next(self.preparation)
        _, _, round_index, engine = event["phase"].split("/")
        dropped = self.dropped.get((int(round_index), engine), self.dropped.get(engine, ()))
        bad = self.mismatch if engine == "cmdstan" else None
        return json.dumps(driver_output(
            ns=500000 if engine == "cmdstan" else 250000, dropped=dropped,
            values=lambda k: [-3.0 - k, 20.0 if k == bad else 2.0 + k]))

    def measure(self, reference=None):
        with mock.patch("harnesses.corpus_bench.compile_cmd", return_value=["c++"]), \
             mock.patch("harnesses.corpus_bench.sha", return_value="test-hash"):
            return measure_model("m", self.source, self.data, self.root,
                                 {"run_id": "test-run"}, self.runner, self.args, reference=reference)


class SetupEstimateTests(SetupEstimateFixture):
    def test_proxy_includes_each_setup_component_but_not_driver_build(self):
        record = self.measure()
        row = record["row"]
        self.assertEqual(PROTOCOL, "stanli-corpus-v6")
        self.assertEqual(record["status"], "ok")
        self.assertEqual(row["gradient_count"], 5000)
        self.assertEqual(row["stanli_compile_s"], 2)
        self.assertEqual(row["stanli_prep_s"], .5)
        self.assertEqual(row["cmdstan_stanc_s"], 3)
        self.assertEqual(row["cmdstan_build_s"], 5)
        self.assertEqual(row["stanli_estimated_s"], 2 + .5 + 5000 * 250000 / 1e9)
        self.assertEqual(row["cmdstan_estimated_s"], 3 + 5 + 5000 * 500000 / 1e9)
        self.assertEqual(record["preparation_s"], [.25, .75])
        self.assertEqual(set(record["setup"]), {"stanli_compile", "cmdstan_stanc", "cmdstan_build"})
        self.assertNotIn("sampling", record)
        self.assertTrue(all("sample" not in event["argv"] for event in self.events))
        build = record["setup"]["cmdstan_build"]["argv"]
        self.assertEqual(build[0], "make")
        self.assertIn("STANCFLAGS=--O1", build)
        self.assertEqual(json.loads((self.root / "m.result.json").read_text()), record)

    def test_ordinary_build_failure_preserves_accepted_gradients_and_stanli_proxy(self):
        self.failures["m/cmdstan-build"] = "failed"
        record = self.measure()
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["row"]["paired_rounds"], 2)
        self.assertEqual(record["row"]["paired_speedup"], 2)
        self.assertIn("stanli_estimated_s", record["row"])
        self.assertNotIn("cmdstan_build_s", record["row"])
        self.assertNotIn("cmdstan_estimated_s", record["row"])
        self.assertEqual(record["setup"]["cmdstan_build"]["status"], "failed")
        # Every paired round passed, so the rounds can still be compared.
        from tools.loaded_models import record_ratio
        self.assertEqual(record_ratio(record), 1.0)

    def test_timed_out_build_is_censored_without_an_estimate(self):
        self.failures["m/cmdstan-build"] = "timeout"
        record = self.measure()
        self.assertEqual(record["status"], "censored")
        self.assertNotIn("cmdstan_estimated_s", record["row"])
        self.assertIn("timeout", record["row"]["note"])

    def test_partial_preparation_does_not_create_a_survivor_median(self):
        self.preparation = iter(["0.25 s", "nan s"])
        record = self.measure()
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["preparation_s"], [.25])
        self.assertNotIn("stanli_prep_s", record["row"])
        self.assertNotIn("stanli_estimated_s", record["row"])
        self.assertIn("cmdstan_estimated_s", record["row"])
        self.assertEqual(record["row"]["paired_rounds"], 2)

    def test_numerical_failure_has_no_gradient_proxy_but_keeps_setup_measurements(self):
        self.mismatch = 2
        record = self.measure()
        self.assertEqual(record["status"], "failed")
        self.assertRegex(record["row"]["note"], "point 2")
        self.assertNotIn("paired_speedup", record["row"])
        self.assertNotIn("stanli_estimated_s", record["row"])
        self.assertNotIn("cmdstan_estimated_s", record["row"])
        self.assertEqual(record["row"]["cmdstan_build_s"], 5)

    def test_the_models_own_gate_decides(self):
        self.mismatch = 2
        with mock.patch.dict(GATES, m=Gate(limit=1e-9, lp_only=True, reason="test")):
            record = self.measure()
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["gradients"][0]["scaled_errors"], [0, 0, 0])

    def test_gradient_commands_carry_the_window_and_point_settings(self):
        self.measure()
        timed = [e["argv"] for e in self.events if "--timed" in e["argv"]]
        self.assertEqual(len(timed), 4)
        for argv in timed:
            self.assertEqual(argv[argv.index("--timed"):argv.index("--timed") + 7],
                             ["--timed", "--warmup-ms", "20", "--measure-ms", "40",
                              "--points", "3"])

    def test_reference_points_replace_the_point_count_in_both_engines(self):
        frozen = self.root / "m.points.json"
        reference = dict(source="reference_run", gradient_count=1234,
                         reference=self.root / "m.reference.json", points=frozen)
        record = self.measure(reference=reference)
        timed = [e["argv"] for e in self.events if "--timed" in e["argv"]]
        self.assertEqual(len(timed), 4)
        for argv in timed:
            start = argv.index("--timed")
            self.assertEqual(argv[start:start + 7],
                             ["--timed", "--warmup-ms", "20", "--measure-ms", "40",
                              "--points-file", str(frozen)])
            self.assertNotIn("--points", argv)
        row = record["row"]
        self.assertEqual((row["point_source"], row["gradient_count"]), ("reference_run", 1234))
        self.assertEqual(row["stanli_estimated_s"], 2 + .5 + 1234 * 250000 / 1e9)
        self.assertEqual(row["cmdstan_estimated_s"], 3 + 5 + 1234 * 500000 / 1e9)
        self.assertEqual(record["inputs"], dict(stan="test-hash", data="test-hash",
                                                point_source="reference_run", gradient_count=1234,
                                                reference_sha256="test-hash", points_sha256="test-hash"))

    def test_fixed_points_are_recorded_as_such(self):
        record = self.measure()
        self.assertEqual(record["row"]["point_source"], "fixed")
        self.assertEqual(record["inputs"], dict(stan="test-hash", data="test-hash",
                                                point_source="fixed", gradient_count=5000))
        self.assertIn("point_source", COLS)
        self.assertIn("gradient_count", COLS)

    def test_records_keep_timings_and_scaled_errors_but_not_values(self):
        record = self.measure()
        self.assertEqual(record["status"], "ok")
        self.assertNotIn('"values"', json.dumps(record))
        for gradient in record["gradients"]:
            self.assertEqual(gradient["width"], 2)
            self.assertEqual(gradient["scaled_errors"], [0, 0, 0])
            for engine in ("stanli", "cmdstan"):
                self.assertEqual([sorted(p) for p in gradient[engine]["points"]],
                                 [["batch", "elapsed_ns", "finite", "iterations", "point"]] * 3)
        self.assertEqual(record["row"]["params"], 1)

    def test_points_non_finite_in_both_engines_are_dropped_and_recorded(self):
        self.dropped = {"stanli": (1,), "cmdstan": (1,)}
        record = self.measure()
        self.assertEqual(record["status"], "ok")
        self.assertEqual((record["row"]["points_kept"], record["row"]["points_dropped"]), (2, 1))
        self.assertTrue(all(g["dropped_points"] == [1] and g["kept_points"] == [0, 2]
                            for g in record["gradients"]))
        self.assertEqual(record["row"]["params"], 1)
        self.assertEqual(record["row"]["stanli_ns_grad"], 250000)
        self.assertTrue(all(len(g["scaled_errors"]) == 2 for g in record["gradients"]))

    def test_a_point_non_finite_in_one_engine_fails_the_model(self):
        self.dropped = {"cmdstan": (1,)}
        record = self.measure()
        self.assertEqual(record["status"], "failed")
        self.assertRegex(record["row"]["note"], "point 1")
        self.assertNotIn("paired_speedup", record["row"])
        self.assertEqual(record["row"]["cmdstan_build_s"], 5)

    def test_every_round_must_keep_the_same_points(self):
        self.dropped = {(1, "stanli"): (2,), (1, "cmdstan"): (2,)}
        record = self.measure()
        self.assertEqual(record["status"], "failed")
        self.assertRegex(record["row"]["note"], "points differ")
        self.assertNotIn("stanli_ns_grad", record["row"])

    def test_source_compile_failure_keeps_event_without_setup_estimate(self):
        self.failures["m/stanli-mir"] = "failed"
        record = self.measure()
        self.assertEqual(len(self.events), 1)
        self.assertEqual(record["setup"]["stanli_compile"]["status"], "failed")
        self.assertNotIn("stanli_compile_s", record["row"])
        self.assertNotIn("stanli_estimated_s", record["row"])

    def test_partial_gradient_rounds_cannot_supply_an_estimate(self):
        self.failures["m/gradient/1/cmdstan"] = "timeout"
        record = self.measure()
        self.assertEqual(record["status"], "censored")
        self.assertEqual(len(record["gradients"]), 1)
        self.assertNotIn("stanli_ns_grad", record["row"])
        self.assertNotIn("stanli_estimated_s", record["row"])
        self.assertNotIn("cmdstan_estimated_s", record["row"])
        self.assertEqual(record["row"]["cmdstan_build_s"], 5)

    def test_sampling_options_are_no_longer_operational(self):
        from harnesses.corpus_bench import main
        for option in ("--sampling", "--sample-timeout", "--cmdstan-runtime-multiple",
                       "--seeds", "--iter-warmup", "--iter-sampling", "--run"):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as raised:
                main(["unused-cmdstan", "unused-pdb", "unused.tsv", option])
            self.assertEqual(raised.exception.code, 2)


class ReferenceInputTests(unittest.TestCase):
    SOURCE = "parameters { real x; }\nmodel { x ~ normal(0, 1); }\n"

    def setUp(self):
        import benchmark_points as bp
        self.bp = bp
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.stan, self.data = self.root / "m.stan", self.root / "m.json"
        self.stan.write_text(self.SOURCE)
        self.data.write_text("{}")
        self.other = self.root / "o.stan"
        self.other.write_text("parameters { real y; }\nmodel { y ~ normal(0, 1); }\n")
        phases = lambda a, b: dict(warmup=a, sampling=b)
        build = dict(stanli_build_id="build", stanli_abi_version=2)
        self.doc = dict(schema=bp.SCHEMA, settings=dict(points=3, warmup=2, draws=2),
                        models={
                            "m": dict(build, source="reference_run", stan_sha256=bp.sha256(self.stan),
                                      data_sha256=bp.sha256(self.data), n_params=1,
                                      points=[[0.5], [1.5], [-0.5]], iterations=[0, 1, 3],
                                      gradients=dict(warmup=10, sampling=20, total=30),
                                      divergences=phases(0, 0), max_treedepth=phases(0, 0)),
                            "o": dict(build, source="fixed", stan_sha256=bp.sha256(self.other),
                                      data_sha256=bp.sha256(self.data), reason="reference run timed out")})

    def select(self, doc=None, points=3, **inputs):
        from harnesses.corpus_bench import reference_inputs
        inputs = inputs or {"m": (self.stan, self.data)}
        return reference_inputs(inputs, doc or self.doc, points, self.root / "frozen")

    def test_a_reference_model_gets_frozen_points_and_its_gradient_count(self):
        found = self.select(m=(self.stan, self.data), o=(self.other, self.data))
        self.assertEqual(sorted(found), ["m", "o"])
        m = found["m"]
        self.assertEqual((m["source"], m["gradient_count"]), ("reference_run", 30))
        self.assertEqual(json.loads(m["points"].read_text()), [[0.5], [1.5], [-0.5]])
        self.assertEqual(m["points"].parent, self.root / "frozen")
        self.assertEqual(json.loads(m["reference"].read_text())["iterations"], [0, 1, 3])

    def test_a_fallback_model_keeps_the_fixed_points_and_the_default_count(self):
        o = self.select(o=(self.other, self.data))["o"]
        self.assertEqual((o["source"], o["gradient_count"], o["points"]), ("fixed", 5000, None))
        self.assertEqual(json.loads(o["reference"].read_text())["reason"], "reference run timed out")

    def test_a_changed_source_or_data_file_is_an_error(self):
        self.stan.write_text(self.SOURCE + "\n")
        with self.assertRaisesRegex(ValueError, "stan source changed"):
            self.select()
        self.stan.write_text(self.SOURCE)
        self.data.write_text('{"x": 1}')
        with self.assertRaisesRegex(ValueError, "data changed"):
            self.select()

    def test_a_model_missing_from_the_file_is_an_error(self):
        self.doc["models"].clear()
        with self.assertRaisesRegex(ValueError, "no entry"):
            self.select()

    def test_the_point_count_must_match_the_run(self):
        with self.assertRaisesRegex(ValueError, "3 points per model but --points is 10"):
            self.select(points=10)


class CompilerSelectionTests(unittest.TestCase):
    def test_shipped_pipeline_and_reference_flags_are_independent(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            source = root / "m.stan"
            source.write_text("parameters { real x; } model { x ~ normal(0, 1); }")
            args = SimpleNamespace(stanli_compile=root / "stanli-compile", stanc=root / "stanc",
                stancflags="--O1 --vectorize-loops", build_timeout=900,
                cmdstan=root / "cmdstan", bench=root / "bench")
            runner = mock.Mock()
            runner.run.return_value = dict(status="ok", elapsed_s=1)
            with mock.patch("harnesses.corpus_bench.compile_cmd", return_value=["c++"]):
                commands, _ = build_model("m", source, root / "data.json",
                                           root / "build", runner, args)
            calls = runner.run.call_args_list
            self.assertEqual(calls[0].args[1][:3],
                             [args.stanli_compile, "--model-only", "--output"])
            self.assertEqual(calls[1].args[1][0], args.stanc)
            self.assertEqual(calls[1].args[1][-2:], ["--O1", "--vectorize-loops"])
            self.assertEqual(commands["stanli"][0], args.bench)


class ModelSelectionTests(unittest.TestCase):
    NAMES = ("arma11", "arma11_x", "dogs", "dogs_log")

    def test_filter_is_a_substring_and_models_are_exact_names(self):
        from harnesses.corpus_bench import selected_models
        self.assertEqual(selected_models(self.NAMES, "dogs", ""), ["dogs", "dogs_log"])
        self.assertEqual(selected_models(self.NAMES, "", "dogs,arma11"), ["arma11", "dogs"])
        self.assertEqual(selected_models(self.NAMES, "", ""), list(self.NAMES))

    def test_an_unknown_model_name_is_an_error(self):
        from harnesses.corpus_bench import selected_models
        with self.assertRaisesRegex(ValueError, "dgos"):
            selected_models(self.NAMES, "", "dogs,dgos")

    def test_model_list_is_part_of_the_run_identity_only_when_given(self):
        base = dict(rounds=2, points=4, resume=False, output="x")
        self.assertNotIn("models", run_config(SimpleNamespace(**base, models="")))
        self.assertEqual(run_config(SimpleNamespace(**base, models="a,b"))["models"], "a,b")


class BenchmarkCatalogTests(unittest.TestCase):
    def test_complete_rows_rank_by_unrounded_ratio_and_incomplete_rows_stay_separate(self):
        from tools.corpus_table import _catalog_tables
        rows = [
            {"model": "middle", "paired_speedup": 1.2343},
            {"model": "failed", "note": "gradient build failed"},
            {"model": "highest", "paired_speedup": 2.0},
            {"model": "slightly_higher", "paired_speedup": 1.2344},
        ]
        details = {row["model"]: {"status": "failed" if row["model"] == "failed" else "ok"}
                   for row in rows}
        complete, incomplete = _catalog_tables(rows, details, 10).split("**Incomplete results**")
        self.assertLess(complete.index("`highest`"), complete.index("`slightly_higher`"))
        self.assertLess(complete.index("`slightly_higher`"), complete.index("`middle`"))
        self.assertNotIn("`failed`", complete)
        self.assertIn("`failed`", incomplete)

    def setUp(self):
        from tools.corpus_table import render_catalog
        from benchmark_artifact_fixture import artifact_fixture
        self.render_catalog = render_catalog
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = pathlib.Path(self.temp.name)
        self.paths = (root / "summary.tsv", root / "records.json.gz", root / "manifest.json")
        self.manifest, self.records, self.rows = artifact_fixture()

    def render(self):
        from benchmark_artifact_fixture import write_artifacts
        write_artifacts(*self.paths, self.rows, self.records, self.manifest)
        return self.render_catalog(*self.paths)

    def update_row(self, **values):
        self.rows[0].update(values)
        self.records[0]["row"].update(values)

    def test_proxy_uses_all_setup_terms_and_five_thousand_gradients(self):
        rendered = self.render()
        self.assertIn("1.42x", rendered)
        self.assertNotIn("| 2x |", rendered)
        self.assertIn("| Gradients |", rendered)
        self.assertIn("| 1.42x | 5k | 0.122 | 2.2 |", rendered)
        self.assertIn("Full sampling is not run", rendered)
        self.assertIn("5,000", rendered)
        complete, incomplete = rendered.split("**Incomplete results**")
        self.assertIn("`good`", complete)
        self.assertNotIn("`failed`", complete)
        self.assertNotIn("±", complete)
        self.assertNotIn("Notes", complete)
        self.assertIn("`failed` | — | — | — | — | — | failed; gradient build failed", incomplete)

    def sections(self):
        from benchmark_artifact_fixture import write_artifacts
        from tools.corpus_table import render_catalog_sections
        write_artifacts(*self.paths, self.rows, self.records, self.manifest)
        return render_catalog_sections(*self.paths)

    def test_sections_split_the_table_from_run_notes_and_failures(self):
        sections = self.sections()
        self.assertIn("| `good` | 1.42x |", sections["table"])
        self.assertNotIn("failed", sections["table"])
        self.assertNotIn("Run `", sections["table"])
        self.assertEqual(sections["notes"], "Run `current` (2026-09-21).")
        self.assertEqual(sections["runs"], "Every CmdStan stanc and build time was measured in this run.")
        self.assertEqual(sections["failures"],
                         "### Not measured\n\n- `failed`: failed; gradient build failed")

    def test_numerical_failures_are_listed_with_their_scaled_error(self):
        self.update_row()
        self.rows[1].update(note="point 0: density/gradient mismatch: scaled error 0.0723")
        self.records[1]["row"].update(note="point 0: density/gradient mismatch: scaled error 0.0723")
        failures = self.sections()["failures"]
        self.assertTrue(failures.startswith("### Fails the numerical check"))
        self.assertIn("The limit is 1e-9 scaled error unless the model has its own limit "
                      "([details](#numerical-gate)).", failures)
        self.assertIn("- `failed`: point 0: density/gradient mismatch: scaled error 0.0723", failures)
        self.assertNotIn("Not measured", failures)

    def test_no_failures_say_so(self):
        self.rows.pop()
        self.records.pop()
        self.manifest["identity"]["inputs"].pop("failed")
        self.assertEqual(self.sections()["failures"],
                         "### Fails the numerical check\n\nNo model fails.")

    def test_missing_failed_row_is_not_complete_inventory(self):
        self.rows.pop()
        self.records.pop()
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.render()

    def test_duplicate_tsv_rows_are_rejected(self):
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, "Duplicate model"):
            self.render()

    def test_duplicate_raw_records_are_rejected(self):
        self.records.append(self.records[0])
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.render()

    def test_run_id_mismatch_is_rejected(self):
        self.update_row(run_id="other")
        with self.assertRaisesRegex(ValueError, "run identity"):
            self.render()

    def test_source_hash_drift_is_rejected(self):
        self.records[0]["inputs"]["stan"] = "different"
        with self.assertRaisesRegex(ValueError, "input hashes"):
            self.render()

    def test_tsv_must_agree_with_raw_row(self):
        self.rows[0]["paired_speedup"] = 99
        with self.assertRaisesRegex(ValueError, "TSV/raw"):
            self.render()

    def test_raw_pairs_must_support_summary(self):
        self.update_row(paired_speedup=99)
        with self.assertRaisesRegex(ValueError, "artifacts disagree"):
            self.render()

    def test_incomplete_pairs_are_rejected(self):
        self.records[0]["gradients"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete paired"):
            self.render()

    def test_raw_paired_rounds_must_be_an_integer(self):
        # The TSV holds text, so only the raw record shows that "6" is not the count 6.
        for value in ("6", 6.0, True):
            self.records[0]["row"]["paired_rounds"] = value
            self.rows[0]["paired_rounds"] = str(value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "paired_rounds"):
                self.render()

    def test_failed_ordinary_build_preserves_gradients_and_stanli_estimate(self):
        self.records[0]["status"] = "failed"
        self.records[0]["setup"]["cmdstan_build"]["status"] = "failed"
        self.update_row(cmdstan_build_s="", cmdstan_estimated_s="", note="ordinary build failed")
        rendered = self.render()
        self.assertIn("1.42x", rendered)
        self.assertIn("| 0.122 | — | — | failed; ordinary build failed", rendered)

    def test_partial_preparation_preserves_gradient_and_reference_estimate(self):
        self.records[0]["status"] = "censored"
        self.records[0]["preparation_s"].pop()
        self.update_row(stanli_prep_s="", stanli_estimated_s="", note="prepare timed out")
        self.assertIn("| — | 2.2 | — | censored; prepare timed out", self.render())

    def test_failed_setup_cannot_supply_a_duration(self):
        self.records[0]["setup"]["cmdstan_build"]["status"] = "failed"
        with self.assertRaisesRegex(ValueError, "artifacts disagree"):
            self.render()

    def test_successful_setup_requires_exit_status_zero(self):
        self.records[0]["setup"]["cmdstan_build"]["returncode"] = 1
        with self.assertRaisesRegex(ValueError, "exit status zero"):
            self.render()

    def test_setup_phase_cannot_be_substituted_with_gradient_driver_build(self):
        self.records[0]["setup"]["cmdstan_build"]["phase"] = "good/gradient-driver-build"
        with self.assertRaisesRegex(ValueError, "Invalid setup event"):
            self.render()

    def test_proxy_is_recomputed_not_trusted(self):
        self.update_row(stanli_estimated_s=.12 + 2000 * 350 / 1e9)
        with self.assertRaisesRegex(ValueError, "artifacts disagree"):
            self.render()

    def test_wrong_budget_or_old_sampling_protocol_is_rejected(self):
        for field, value in (("gradient_budget", 2000), ("sampling", True), ("filter", "good"),
                             ("models", "good")):
            config = copy.deepcopy(self.manifest["identity"]["config"])
            self.manifest["identity"]["config"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "unfiltered v5"):
                self.render()
            self.manifest["identity"]["config"] = config
        self.manifest["identity"]["protocol"] = "stanli-corpus-v3"
        with self.assertRaises(ValueError):
            self.render()

    def test_nonfinite_measurement_is_rejected(self):
        self.update_row(stanli_ns_grad=float("nan"))
        with self.assertRaisesRegex(ValueError, "Invalid stanli_ns_grad"):
            self.render()

    def test_numerical_mismatch_is_not_timing_evidence(self):
        pair = self.records[0]["gradients"][0]
        pair["scaled_errors"][1] = 2e-9
        pair["max_scaled_error"] = 2e-9
        with self.assertRaisesRegex(ValueError, "numerical gate"):
            self.render()

    def test_a_model_with_its_own_limit_is_checked_against_it(self):
        pair = self.records[0]["gradients"][0]
        with mock.patch.dict(GATES, good=Gate(limit=1e-8, lp_only=False, reason="test")):
            pair["scaled_errors"][1] = pair["max_scaled_error"] = 5e-9
            self.assertIn("`good`", self.render())
            pair["scaled_errors"][1] = pair["max_scaled_error"] = 2e-8
            with self.assertRaisesRegex(ValueError, "numerical gate"):
                self.render()

    def test_gates_list_every_model_with_its_own_limit(self):
        from tools.corpus_table import render_gates
        with mock.patch.dict(GATES, clear=True):
            GATES.update(a=Gate(limit=3e-7, lp_only=True, reason="ill-conditioned"),
                         b=Gate(limit=1e-8, lp_only=False, reason="sums that cancel"))
            self.assertEqual(render_gates(),
                             "| Model | Checked | Limit | Why |\n| --- | --- | ---: | --- |\n"
                             "| `a` | log density | 3e-7 | ill-conditioned |\n"
                             "| `b` | log density and gradient | 1e-8 | sums that cancel |")

    def test_recorded_errors_must_be_consistent(self):
        pair = self.records[0]["gradients"][1]
        for label, edit in (("max differs", lambda: pair.update(max_scaled_error=0)),
                            ("too few", lambda: pair["scaled_errors"].pop()),
                            ("negative", lambda: pair["scaled_errors"].__setitem__(0, -1.0)),
                            ("nan", lambda: pair["scaled_errors"].__setitem__(0, float("nan"))),
                            ("text", lambda: pair["scaled_errors"].__setitem__(0, "0")),
                            ("missing", lambda: pair.pop("scaled_errors"))):
            saved = copy.deepcopy(pair)
            edit()
            with self.subTest(label), self.assertRaisesRegex(ValueError, "numerical gate"):
                self.render()
            pair.clear()
            pair.update(saved)

    def test_published_records_carry_no_values(self):
        self.records[0]["gradients"][0]["stanli"]["points"][0]["values"] = [-1.0, 2.0]
        with self.assertRaisesRegex(ValueError, "Invalid raw gradient trial"):
            self.render()

    def test_width_must_match_the_parameter_count(self):
        self.records[0]["gradients"][2]["width"] = 5
        with self.assertRaisesRegex(ValueError, "widths differ"):
            self.render()
        self.records[0]["gradients"][2]["width"] = 2
        self.update_row(params=7)
        with self.assertRaisesRegex(ValueError, "parameter count"):
            self.render()

    def test_published_means_are_recomputed_from_every_point(self):
        point = self.records[0]["gradients"][2]["stanli"]["points"][1]
        point["elapsed_ns"] *= 2
        with self.assertRaisesRegex(ValueError, "artifacts disagree"):
            self.render()

    def test_point_lists_must_match_the_configured_count(self):
        self.records[0]["gradients"][0]["stanli"]["points"].pop()
        with self.assertRaisesRegex(ValueError, "Invalid raw gradient trial"):
            self.render()

    def test_short_point_window_is_rejected(self):
        self.records[0]["gradients"][0]["cmdstan"]["points"][0]["elapsed_ns"] = 1000
        with self.assertRaisesRegex(ValueError, "Invalid raw gradient trial"):
            self.render()

    def test_kept_and_dropped_points_must_match_the_raw_trials(self):
        self.records[0]["gradients"][0]["kept_points"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "numerical gate"):
            self.render()

    def test_points_non_finite_in_both_engines_are_dropped_and_noted(self):
        from benchmark_artifact_fixture import artifact_fixture
        from tools.corpus_table import _catalog_notes
        self.manifest, self.records, self.rows = artifact_fixture(dropped=(1,))
        self.assertIn("1.42x", self.render())
        record = dict(self.records[0], status="failed")
        self.assertEqual(_catalog_notes(self.rows[0], record),
                         "failed; 1 of 3 points non-finite in both engines; dropped")
        self.assertEqual(_catalog_notes(self.rows[0], self.records[0]),
                         "1 of 3 points non-finite in both engines; dropped")
        self.assertEqual(_catalog_notes(self.rows[1], self.records[1]), "failed; gradient build failed")

    def test_kept_point_counts_in_the_summary_must_match_the_raw_trials(self):
        from benchmark_artifact_fixture import artifact_fixture
        self.manifest, self.records, self.rows = artifact_fixture(dropped=(1,))
        self.update_row(points_kept=3, points_dropped=0)
        with self.assertRaisesRegex(ValueError, "artifacts disagree"):
            self.render()

    def test_a_point_finite_in_one_engine_only_is_rejected(self):
        from benchmark_artifact_fixture import artifact_fixture
        self.manifest, self.records, self.rows = artifact_fixture(dropped=(1,))
        self.records[0]["gradients"][0]["cmdstan"]["points"][1] = dict(
            point=1, finite=True, iterations=1000000, elapsed_ns=100000000, batch=1)
        with self.assertRaisesRegex(ValueError, "numerical gate"):
            self.render()

    def v6(self, counts=None, **sources):
        from benchmark_artifact_fixture import artifact_fixture
        self.manifest, self.records, self.rows = artifact_fixture(
            point_sources=dict(dict(good="fixed", failed="fixed"), **sources), counts=counts)

    def test_v5_runs_carry_no_point_source_and_render_without_a_marker(self):
        rendered = self.render()
        self.assertNotIn("†", rendered)
        self.assertIn("+ 5,000 × its warm gradient time", rendered)

    def test_v6_marks_fallback_models_and_explains_the_marker(self):
        self.v6(good="reference_run", failed="fixed")
        rendered = self.render()
        self.assertIn("`failed` †", rendered)
        self.assertNotIn("`good` †", rendered)
        self.assertRegex(rendered, "† The reference run did not finish.*5,000 gradients")
        self.assertIn("1,000 warmup + 1,000 draw run", rendered)

    def test_v6_with_only_reference_runs_has_no_marker(self):
        self.v6(good="reference_run", failed="reference_run")
        self.assertNotIn("†", self.render())

    def test_v6_total_uses_the_models_own_gradient_count(self):
        self.v6(counts=dict(good=2000), good="reference_run")
        rendered = self.render()
        stanli = .1 + .02 + 2000 * 350 / 1e9
        cmdstan = .2 + 2 + 2000 * 700 / 1e9
        self.assertIn(f"| {stanli:.3g} | {cmdstan:.3g} |", rendered)
        self.v6(counts=dict(good=300000), good="reference_run")
        rendered = self.render()
        stanli = .1 + .02 + 300000 * 350 / 1e9
        cmdstan = .2 + 2 + 300000 * 700 / 1e9
        self.assertIn(f"| {stanli:.3g} | {cmdstan:.3g} |", rendered)

    def test_v6_estimates_that_ignore_the_count_are_rejected(self):
        self.v6(counts=dict(good=2000), good="reference_run")
        self.update_row(stanli_estimated_s=.1 + .02 + 5000 * 350 / 1e9)
        with self.assertRaisesRegex(ValueError, "artifacts disagree"):
            self.render()

    def test_v6_requires_a_recorded_source_for_every_input(self):
        self.v6()
        del self.manifest["identity"]["inputs"]["good"]["point_source"]
        with self.assertRaisesRegex(ValueError, "point source"):
            self.render()

    def test_v6_rejects_an_unknown_source(self):
        self.v6()
        self.manifest["identity"]["inputs"]["good"]["point_source"] = "prior"
        with self.assertRaisesRegex(ValueError, "point source"):
            self.render()

    def test_the_summary_source_must_match_the_manifest(self):
        self.v6(good="reference_run")
        self.update_row(point_source="fixed")
        with self.assertRaisesRegex(ValueError, "point source"):
            self.render()

    def test_the_summary_count_must_match_the_manifest(self):
        self.v6(good="reference_run")
        self.update_row(gradient_count=2001)
        with self.assertRaisesRegex(ValueError, "point source"):
            self.render()

    def test_the_record_must_repeat_the_manifest_values(self):
        for key, value in (("point_source", "fixed"), ("gradient_count", 1999),
                           ("reference_sha256", "cd" * 32)):
            with self.subTest(key=key):
                self.v6(good="reference_run")
                self.records[0]["inputs"][key] = value
                with self.assertRaisesRegex(ValueError, "point source"):
                    self.render()

    def test_reference_models_need_a_points_hash_that_the_record_repeats(self):
        self.v6(good="reference_run")
        self.records[0]["inputs"]["points_sha256"] = "cd" * 32
        with self.assertRaisesRegex(ValueError, "point source"):
            self.render()
        self.v6(good="reference_run")
        del self.manifest["identity"]["inputs"]["good"]["points_sha256"]
        del self.records[0]["inputs"]["points_sha256"]
        with self.assertRaisesRegex(ValueError, "point source"):
            self.render()

    def test_fixed_models_cannot_carry_a_points_hash(self):
        self.v6()
        self.manifest["identity"]["inputs"]["good"]["points_sha256"] = "ab" * 32
        self.records[0]["inputs"]["points_sha256"] = "ab" * 32
        with self.assertRaisesRegex(ValueError, "point source"):
            self.render()

    def test_fixed_models_use_the_default_count(self):
        self.v6(counts=dict(good=2000))
        self.manifest["identity"]["inputs"]["good"]["gradient_count"] = 2000
        self.records[0]["inputs"]["gradient_count"] = 2000
        self.update_row(gradient_count=2000)
        with self.assertRaisesRegex(ValueError, "point source"):
            self.render()

    def test_v6_runs_have_no_legacy_budget(self):
        self.v6()
        self.manifest["identity"]["config"]["gradient_budget"] = 20000
        with self.assertRaisesRegex(ValueError, "setup/gradient run"):
            self.render()

    def test_v5_runs_cannot_claim_a_point_source(self):
        self.manifest["identity"]["inputs"]["good"]["point_source"] = "fixed"
        with self.assertRaisesRegex(ValueError, "point source"):
            self.render()

    def test_v5_requires_a_point_count(self):
        del self.manifest["identity"]["config"]["points"]
        with self.assertRaisesRegex(ValueError, "Invalid gradient configuration: points"):
            self.render()

    def test_single_point_v4_runs_are_no_longer_accepted(self):
        self.manifest["identity"]["protocol"] = "stanli-corpus-v4"
        del self.manifest["identity"]["config"]["points"]
        with self.assertRaisesRegex(ValueError, "unfiltered v5"):
            self.render()

    def test_missing_artifacts_have_no_historical_fallback(self):
        with self.assertRaises(FileNotFoundError):
            self.render_catalog(*self.paths)
        self.assertTrue(all("corpus-performance" in str(path)
                            for path in self.render_catalog.__defaults__[:3]))


def _measured(trial):
    return [point for point in trial["points"] if point["finite"]]


def _scale_engine(record, engine, factor):
    import statistics
    for pair in record["gradients"]:
        for point in _measured(pair[engine]):
            point["elapsed_ns"] = int(point["elapsed_ns"] * factor)
    times = {name: [statistics.fmean(m["elapsed_ns"] / m["iterations"] for m in _measured(p[name]))
                    for p in record["gradients"]]
             for name in ("stanli", "cmdstan")}
    series = {"stanli_ns_grad": times["stanli"], "cmdstan_ns_grad": times["cmdstan"],
              "paired_speedup": [c / s for s, c in zip(times["stanli"], times["cmdstan"])]}
    row = record["row"]
    for field, values in series.items():
        row[field] = statistics.median(values)
        row[field + "_mad"] = statistics.median(abs(v - row[field]) for v in values)
    row["cmdstan_estimated_s"] = (row["cmdstan_stanc_s"] + row["cmdstan_build_s"]
                                  + 20000 * row["cmdstan_ns_grad"] / 1e9)
    row["stanli_estimated_s"] = (row["stanli_compile_s"] + row["stanli_prep_s"]
                                 + 20000 * row["stanli_ns_grad"] / 1e9)


class VectorizedFixture(unittest.TestCase):
    def setUp(self):
        from benchmark_artifact_fixture import artifact_fixture
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.default = artifact_fixture()
        self.default[0]["identity"]["toolchains"] = {"cmdstan": {"head": "cmdstan-head"}}
        self.vector = self.root / "vectorized"
        self.sources = {}
        self.add_source("old", ("good", "failed"), cmdstan_factor=2)
        self.provenance = dict(source_sha="a" * 40, binary_sha256="b" * 64,
            patch_sha256="c" * 64, optimization="O1 plus vectorize_loops",
            build_commands=["opam exec -- dune build"])
        self.combined = {"stanli_run_id": "current",
                         "cmdstan_runs": {"good": "old", "failed": "old"}}

    def add_source(self, run_id, models, cmdstan_factor=1, stanli_factor=3):
        from benchmark_artifact_fixture import artifact_fixture
        manifest, records, _ = artifact_fixture()
        manifest["run_id"] = run_id
        identity = manifest["identity"]
        identity["toolchains"] = {"cmdstan": {"head": "cmdstan-head"}}
        identity["config"]["stancflags"] = "--O1"
        identity["executables"]["bench"] = "older-bench-hash"
        records = [r for r in records if r["model"] in models]
        identity["inputs"] = {m: identity["inputs"][m] for m in models}
        if len(models) == 1:
            identity["config"]["filter"] = models[0]
        for record in records:
            record["row"]["run_id"] = run_id
            if record["status"] == "ok":
                _scale_engine(record, "cmdstan", cmdstan_factor)
                _scale_engine(record, "stanli", stanli_factor)
        self.sources[run_id] = (manifest, records)

    def write(self):
        from benchmark_artifact_fixture import write_artifacts
        default_dir = self.root / "default"
        default_dir.mkdir(exist_ok=True)
        manifest, records, rows = self.default
        write_artifacts(default_dir / "benchmark-summary.tsv", default_dir / "model-results.json.gz",
                        default_dir / "benchmark-manifest.json", rows, records, manifest)
        for run_id, (manifest, records) in self.sources.items():
            run = self.vector / "cmdstan-runs" / run_id
            run.mkdir(parents=True, exist_ok=True)
            write_artifacts(run / "benchmark-summary.tsv", run / "model-results.json.gz",
                            run / "benchmark-manifest.json",
                            [copy.deepcopy(r["row"]) for r in records], records, manifest)
        self.vector.mkdir(exist_ok=True)
        (self.vector / "compiler-provenance.json").write_text(json.dumps(self.provenance))
        (self.vector / "combined.json").write_text(json.dumps(self.combined))
        return default_dir

    def render(self):
        from tools.corpus_table import render_gradient_catalog
        default_dir = self.write()
        return render_gradient_catalog(self.vector, default_dir)


class VectorizedCatalogTests(VectorizedFixture):
    def test_stanli_side_comes_from_default_run_and_cmdstan_side_from_reused_run(self):
        rendered = self.render()
        self.assertIn("| `good` | 4x |", rendered)
        self.assertIn("| 0.122 | 2.21 | 18.1x |", rendered)
        self.assertIn("`failed` | — | — | — | — | — | failed; gradient build failed", rendered)
        self.assertIn("reused from run `old`", rendered)
        self.assertIn("2026-09-21", rendered)
        self.assertNotIn("paired", rendered.split("\n\n", 1)[0])

    def test_summary_reports_medians_changes_and_largest_movers(self):
        from benchmark_artifact_fixture import write_artifacts
        from tools.corpus_table import render_vectorized_sections
        default_dir = self.write()
        sections = render_vectorized_sections(self.vector, default_dir)
        self.assertIn("median model's gradient is 4.00x faster in Stanli than in CmdStan, "
                      "against 1.42x for default CmdStan", sections["summary"])
        self.assertIn("changes by more than 10% on 1 of 1 models: it shrinks on 0 and grows on 1",
                      sections["summary"])
        self.assertIn("| `good` | 1.42x | 4x |", sections["summary"])
        self.assertNotIn("failed", sections["summary"])
        self.assertIn("default run. The CmdStan timings with loop vectorization are reused from run `old`",
                      sections["runs"])

    def test_models_missing_from_the_reused_run_take_a_supplement_run(self):
        self.add_source("supp", ("good",), cmdstan_factor=3)
        self.combined["cmdstan_runs"]["good"] = "supp"
        rendered = self.render()
        self.assertIn("| `good` | 6x |", rendered)
        self.assertIn("run `supp`", rendered)

    def test_stanli_run_must_be_the_default_run(self):
        self.combined["stanli_run_id"] = "other"
        with self.assertRaisesRegex(ValueError, "Stanli run"):
            self.render()

    def test_subset_of_default_models_renders_and_unknown_or_empty_is_rejected(self):
        from tools.corpus_table import render_vectorized_sections
        del self.combined["cmdstan_runs"]["failed"]
        rendered = self.render()
        self.assertIn("1 of 2 models in the default run", rendered)
        self.assertIn("| `good` | 4x |", rendered)
        self.assertNotIn("`failed`", rendered)
        sections = render_vectorized_sections(self.vector, self.root / "default")
        self.assertIn("1 of 2 models covered by the earlier vectorized CmdStan runs", sections["runs"])
        self.combined["cmdstan_runs"]["unknown"] = "old"
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.render()
        self.combined["cmdstan_runs"] = {}
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.render()

    def test_cmdstan_inputs_must_match_default_inputs(self):
        self.sources["old"][0]["identity"]["inputs"]["good"]["data"] = "changed"
        self.sources["old"][1][0]["inputs"]["data"] = "changed"
        with self.assertRaisesRegex(ValueError, "input"):
            self.render()

    def test_reference_points_in_the_default_run_need_matching_cmdstan_points(self):
        from benchmark_artifact_fixture import artifact_fixture
        self.default = artifact_fixture(point_sources=dict(good="reference_run", failed="fixed"))
        self.default[0]["identity"]["toolchains"] = {"cmdstan": {"head": "cmdstan-head"}}
        with self.assertRaisesRegex(ValueError, "differs"):
            self.render()

    def test_cmdstan_toolchain_must_match_default_run(self):
        self.sources["old"][0]["identity"]["toolchains"]["cmdstan"]["head"] = "newer"
        with self.assertRaisesRegex(ValueError, "toolchain"):
            self.render()

    def test_stanli_checkouts_may_differ_from_reused_run(self):
        self.default[0]["identity"]["toolchains"]["stanli_math"] = {"tracked_diff_sha256": "new"}
        self.sources["old"][0]["identity"]["toolchains"]["stanli_math"] = {"tracked_diff_sha256": "old"}
        self.default[0]["identity"]["toolchains"]["libraries"] = {"libtbb.dylib": "new"}
        self.sources["old"][0]["identity"]["toolchains"]["libraries"] = {"libtbb.dylib": "old"}
        self.assertIn("| `good` | 4x |", self.render())
        self.sources["old"][0]["identity"]["toolchains"]["clang_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "toolchain"):
            self.render()

    def test_gradient_protocol_must_match_default_run(self):
        self.sources["old"][0]["identity"]["config"]["measure_ms"] = 300
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            self.render()
        self.sources["old"][0]["identity"]["config"]["measure_ms"] = 40
        self.sources["old"][0]["identity"]["threads"] = {"STAN_NUM_THREADS": "2"}
        with self.assertRaisesRegex(ValueError, "thread"):
            self.render()

    def test_compiler_provenance_must_match(self):
        for field, value in (("binary_sha256", "d" * 64), ("patch_sha256", ""),
                             ("source_sha", ""), ("build_commands", []),
                             ("optimization", "O1 only")):
            provenance = copy.deepcopy(self.provenance)
            self.provenance[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "compiler provenance"):
                self.render()
            self.provenance = provenance

    def test_current_optimized_flags_are_required(self):
        self.sources["old"][0]["identity"]["config"]["stancflags"] = ""
        with self.assertRaisesRegex(ValueError, "requires O1"):
            self.render()


class PublishVectorizedTests(VectorizedFixture):
    def test_filtered_supplement_run_publishes_with_its_filter_recorded(self):
        from tools.publish_corpus_bench import publish
        from benchmark_artifact_fixture import write_artifacts
        manifest, records = self.sources["old"]
        manifest["identity"]["config"]["filter"] = "good"
        manifest["identity"]["inputs"] = {"good": manifest["identity"]["inputs"]["good"]}
        records = records[:1]
        summary = self.root / "supp.tsv"
        run = pathlib.Path(str(summary) + ".run")
        run.mkdir()
        write_artifacts(summary, self.root / "unused.json.gz", run / "manifest.json",
                        [copy.deepcopy(records[0]["row"])], records, manifest)
        (run / "good.result.json").write_text(json.dumps(records[0]))
        (run / "events.jsonl").write_text("")
        with contextlib.redirect_stdout(io.StringIO()):
            publish(summary, self.root / "published")
        published = json.loads((self.root / "published/benchmark-manifest.json").read_text())
        self.assertEqual(published["identity"]["config"]["filter"], "good")
        self.assertIn("`good`", (self.root / "published/README.md").read_text())

    def test_publish_maps_each_model_to_the_last_run_that_has_it(self):
        from tools.publish_corpus_bench import publish_vectorized
        self.add_source("supp", ("good",), cmdstan_factor=3)
        default_dir = self.write()
        (self.vector / "combined.json").unlink()
        runs = [self.vector / "cmdstan-runs" / name for name in ("old", "supp")]
        publish_vectorized(self.vector, default_dir, runs)
        combined = json.loads((self.vector / "combined.json").read_text())
        self.assertEqual(combined, {"stanli_run_id": "current",
                                    "cmdstan_runs": {"failed": "old", "good": "supp"}})
        readme = (self.vector / "README.md").read_text()
        self.assertIn("| `good` | 6x |", readme)
        sums = (self.vector / "SHA256SUMS").read_text()
        self.assertIn("combined.json", sums)
        self.assertIn("README.md", sums)


def write_run(summary, manifest, records, loads):
    """A run directory whose measured commands record the given 1-minute load per model.

    A load of None records no load average, as on a platform without one.
    """
    from benchmark_artifact_fixture import write_artifacts
    run = pathlib.Path(str(summary) + ".run")
    run.mkdir(parents=True)
    write_artifacts(summary, run / "unused.json.gz", run / "manifest.json",
                    [copy.deepcopy(record["row"]) for record in records], records, manifest)
    (run / "unused.json.gz").unlink()
    for record in records:
        (run / f"{record['model']}.result.json").write_text(json.dumps(record))
    events = []
    for model, load in loads.items():
        # Builds run in parallel and are always loaded; only measured commands count.
        phases = [f"{model}/cmdstan-build", f"{model}/stanli-mir", f"{model}/gradient/0/stanli",
                  f"{model}/gradient/0/cmdstan", f"{model}/prepare/0"]
        for phase in phases:
            events.append(dict(id=len(events), phase=phase, status="ok",
                               load_average=None if load is None else
                               [20.0 if "build" in phase else
                                load if phase.endswith("cmdstan") else 4.0, 4.0, 4.0]))
    (run / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    return summary


def set_rounds(record, stanli, cmdstan):
    """Give each paired round these times and recompute the summary row from them."""
    from benchmark_artifact_fixture import raw_trial
    for pair, s, c in zip(record["gradients"], stanli, cmdstan):
        pair["stanli"], pair["cmdstan"] = raw_trial(s), raw_trial(c)
    record["row"].update(summarize_pairs(record["gradients"]))
    return record


# The fixture's medians (350 and 700 ns) with every round alike, or with one slow Stanli round.
QUIET = ([350] * 6, [700] * 6)
NOISY = ([350, 350, 350, 350, 350, 500], [700] * 6)


class RerunFixture(unittest.TestCase):
    def setUp(self):
        from benchmark_artifact_fixture import artifact_fixture
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.manifest, self.records, _ = artifact_fixture()
        set_rounds(self.records[0], *QUIET)

    def primary(self, loads, rounds=None):
        records = copy.deepcopy(self.records)
        for record in records:
            if record["model"] in (rounds or {}):
                set_rounds(record, *rounds[record["model"]])
        return write_run(self.root / "primary.tsv", self.manifest, records, loads)

    def rerun(self, name, models, loads, rounds=None, **identity):
        manifest = copy.deepcopy(self.manifest)
        manifest["run_id"] = name
        manifest["started_utc"] = "2026-09-22T00:00:00Z"
        manifest["identity"]["config"]["models"] = ",".join(models)
        manifest["identity"]["inputs"] = {m: manifest["identity"]["inputs"][m] for m in models}
        manifest["identity"].update(identity)
        records = [copy.deepcopy(r) for r in self.records if r["model"] in models]
        for record in records:
            record["row"]["run_id"] = name
            if record["model"] in (rounds or {}):
                set_rounds(record, *rounds[record["model"]])
        return write_run(self.root / f"{name}.tsv", manifest, records,
                         {m: loads.get(m, 4.0) for m in models})

    def publish(self, primary, reruns, max_load=6.0, **options):
        from tools.publish_corpus_bench import publish
        with contextlib.redirect_stdout(io.StringIO()):
            publish(primary, self.root / "published", reruns=reruns, max_load=max_load, **options)
        return self.root / "published"

    def render(self, published):
        from tools.corpus_table import render_catalog
        return render_catalog(*[published / name for name in (
            "benchmark-summary.tsv", "model-results.json.gz", "benchmark-manifest.json")])


class LoadedModelTests(RerunFixture):
    def test_lists_models_whose_measured_commands_ran_above_the_threshold(self):
        from tools.loaded_models import main
        primary = self.primary({"good": 9.0, "failed": 5.0})
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            main([str(primary), "--max-load", "6"])
        self.assertEqual(output.getvalue(), "good\n")
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            main([str(primary), "--max-load", "4.5"])
        self.assertEqual(output.getvalue(), "failed,good\n")

    def test_lists_models_whose_rounds_disagree_even_on_a_quiet_machine(self):
        from tools.loaded_models import main
        primary = self.primary({"good": 4.0, "failed": 4.0}, rounds={"good": NOISY})
        output, report = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(report):
            main([str(primary)])
        self.assertEqual(output.getvalue(), "good\n")
        self.assertIn("good: rounds differ by 43%", report.getvalue())
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            main([str(primary), "--max-spread", "0.5"])
        self.assertEqual(output.getvalue(), "\n")

    def test_round_spread_takes_the_noisier_engine_and_skips_unmeasured_records(self):
        from tools.loaded_models import record_ratio, round_ratios
        # Rate_4_model's published Stanli rounds in the 0.37.0 corpus run.
        rate4 = set_rounds(copy.deepcopy(self.records[0]), [178, 190, 190, 176, 183, 137], [700] * 6)
        self.assertAlmostEqual(record_ratio(rate4), 190 / 137)
        self.assertGreater(record_ratio(rate4), 1.25)
        cmdstan = set_rounds(copy.deepcopy(self.records[0]), [350] * 6, [700] * 5 + [1050])
        self.assertEqual(round_ratios(cmdstan["gradients"]), dict(stanli=1.0, cmdstan=1.5))
        self.assertEqual(record_ratio(cmdstan), 1.5)
        self.assertEqual(record_ratio(set_rounds(copy.deepcopy(self.records[0]), *QUIET)), 1.0)
        self.assertIsNone(record_ratio(self.records[1]))
        one_round = copy.deepcopy(self.records[0])
        one_round["gradients"] = one_round["gradients"][:1]
        self.assertIsNone(record_ratio(one_round))

    def test_a_null_load_is_no_evidence_but_a_malformed_load_is_an_error(self):
        from tools.loaded_models import measurement_loads
        events = [json.dumps(dict(id=0, phase="good/gradient/0/stanli", load_average=None)),
                  json.dumps(dict(id=1, phase="good/gradient/0/cmdstan", load_average=[7.0, 1.0, 1.0]))]
        self.assertEqual(measurement_loads(events[0], {"good"}), {})
        self.assertEqual(measurement_loads("\n".join(events), {"good"}), {"good": 7.0})
        for load in ([], ["7"], "7", 7.0, [float("nan")], [float("inf")], [float("-inf")], [-0.5]):
            bad = json.dumps(dict(id=0, phase="good/gradient/0/stanli", load_average=load))
            with self.subTest(load=load), self.assertRaisesRegex(ValueError, "load"):
                measurement_loads(bad, {"good"})

    def test_without_load_averages_the_spread_rule_selects_and_publishes(self):
        from tools.loaded_models import main
        primary = self.primary({"good": None, "failed": None}, rounds={"good": NOISY})
        output, report = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(report):
            main([str(primary)])
        self.assertEqual(output.getvalue(), "good\n")
        self.assertIn("No load average was recorded", report.getvalue())
        published = self.publish(primary, [self.rerun("rerun1", ["good"], {"good": None})])
        substitutions = json.loads((published / "substitutions.json").read_text())
        self.assertEqual((substitutions["models"], substitutions["still_loaded"]), ({"good": "rerun1"}, []))
        self.assertIn("rerun1", self.render(published))
        shutil.rmtree(published)
        with self.assertRaisesRegex(ValueError, "above the load threshold"):
            self.publish(primary, [self.rerun("rerun2", ["failed"], {"failed": None})])

    def test_spread_counts_whenever_every_round_was_summarized(self):
        from tools.loaded_models import record_ratio
        noisy = set_rounds(copy.deepcopy(self.records[0]), *NOISY)
        failed_later = dict(copy.deepcopy(noisy), status="failed")
        failed_later["row"]["note"] = "cmdstan build failed"
        self.assertAlmostEqual(record_ratio(failed_later), 0.5 / 0.35)
        unsummarized = copy.deepcopy(failed_later)
        del unsummarized["row"]["paired_rounds"]
        self.assertIsNone(record_ratio(unsummarized))
        partial = copy.deepcopy(failed_later)
        partial["gradients"] = partial["gradients"][:3]
        self.assertIsNone(record_ratio(partial))
        for value in ("6", 6.0, True):
            invalid = copy.deepcopy(failed_later)
            invalid["row"]["paired_rounds"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "paired_rounds"):
                record_ratio(invalid)
        from tools.loaded_models import main
        self.records[0]["status"] = "failed"
        primary = self.primary({"good": 4.0, "failed": 4.0}, rounds={"good": NOISY})
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            main([str(primary)])
        self.assertEqual(output.getvalue(), "good\n")

    def test_round_spread_rejects_zero_and_non_finite_timings(self):
        from tools.loaded_models import record_ratio
        for field, value in (("elapsed_ns", 0), ("elapsed_ns", float("nan")), ("iterations", 0),
                             ("elapsed_ns", float("inf")), ("elapsed_ns", -1)):
            record = set_rounds(copy.deepcopy(self.records[0]), *NOISY)
            record["gradients"][2]["cmdstan"]["points"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "timing"):
                record_ratio(record)

    def test_a_spread_of_exactly_the_threshold_is_not_flagged(self):
        from harnesses.corpus_bench import spread_warning
        from tools.loaded_models import main, record_ratio
        boundary = ([400] * 5 + [500], [700] * 6)
        self.assertEqual(record_ratio(set_rounds(copy.deepcopy(self.records[0]), *boundary)), 1.25)
        self.assertIsNone(spread_warning("good", set_rounds(copy.deepcopy(self.records[0]), *boundary)))
        primary = self.primary({"good": 4.0, "failed": 4.0}, rounds={"good": boundary})
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            main([str(primary)])
        self.assertEqual(output.getvalue(), "\n")
        with self.assertRaisesRegex(ValueError, "round spread threshold 0.25"):
            self.publish(primary, [self.rerun("rerun1", ["good"], {})])

    def test_a_ratio_equal_to_one_plus_the_threshold_is_not_flagged(self):
        # 110 / 100 - 1 is slightly more than 0.1 in floating point, but 110 / 100 equals 1 + 0.1.
        from harnesses.corpus_bench import spread_warning
        from tools.loaded_models import disagree, main, record_ratio
        boundary = ([100] * 5 + [110], [700] * 6)
        self.assertGreater(110 / 100 - 1, 0.1)
        self.assertEqual(record_ratio(set_rounds(copy.deepcopy(self.records[0]), *boundary)), 1.1)
        self.assertFalse(disagree(1.1, 0.1))
        self.assertTrue(disagree(1.1000000000000003, 0.1))
        self.assertIsNone(spread_warning("good", set_rounds(copy.deepcopy(self.records[0]), *boundary),
                                         max_spread=0.1))
        primary = self.primary({"good": 4.0, "failed": 4.0}, rounds={"good": boundary})
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            main([str(primary), "--max-spread", "0.1"])
        self.assertEqual(output.getvalue(), "\n")

    def test_both_clis_reject_a_threshold_that_is_not_a_positive_finite_number(self):
        from tools.loaded_models import main as select
        from tools.publish_corpus_bench import main as publish
        primary = self.primary({"good": 9.0, "failed": 5.0})
        rerun = self.rerun("rerun1", ["good"], {})
        for option in ("--max-spread", "--max-load"):
            for value in ("nan", "inf", "-inf", "-0.25", "0", "abc"):
                for name, argv in (
                        ("select", [str(primary), f"{option}={value}"]),
                        ("publish", [str(primary), str(self.root / "out"), "--rerun", str(rerun),
                                     f"{option}={value}"])):
                    stderr = io.StringIO()
                    with self.subTest(cli=name, option=option, value=value), \
                            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr), \
                            self.assertRaises(SystemExit) as raised:
                        (select if name == "select" else publish)(argv)
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn("finite number above zero", stderr.getvalue())
        self.assertFalse((self.root / "out").exists())


class PublishRerunTests(RerunFixture):
    def test_rerun_replaces_exactly_the_loaded_models(self):
        primary = self.primary({"good": 9.0, "failed": 5.0})
        published = self.publish(primary, [self.rerun("rerun1", ["good"], {})])
        substitutions = json.loads((published / "substitutions.json").read_text())
        self.assertEqual(substitutions["max_load"], 6.0)
        self.assertEqual(substitutions["models"], {"good": "rerun1"})
        self.assertEqual(substitutions["still_loaded"], [])
        with (published / "benchmark-summary.tsv").open() as stream:
            rows = {row["model"]: row for row in csv.DictReader(stream, delimiter="\t")}
        self.assertEqual(rows["good"]["run_id"], "rerun1")
        self.assertEqual(rows["failed"]["run_id"], "current")
        self.assertTrue((published / "reruns/rerun1/benchmark-manifest.json").exists())
        self.assertTrue((published / "reruns/rerun1/events.jsonl.gz").exists())
        readme = (published / "README.md").read_text()
        self.assertIn("`good`", readme.split("| Model")[0])
        self.assertIn("rerun1", readme)
        self.assertIn("substitutions.json", (published / "SHA256SUMS").read_text())

    def test_rerun_with_a_different_identity_is_rejected(self):
        primary = self.primary({"good": 9.0, "failed": 5.0})
        executables = dict(self.manifest["identity"]["executables"], bench="other-bench")
        for name, change in (("bench", dict(executables=executables)),
                             ("host", dict(machine=dict(self.manifest["identity"]["machine"], host="other")))):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "identity"):
                self.publish(primary, [self.rerun("rerun-" + name, ["good"], {}, **change)])
        config = dict(self.manifest["identity"]["config"], rounds=4)
        with self.assertRaisesRegex(ValueError, "identity"):
            self.publish(primary, [self.rerun("rerun-rounds", ["good"], {}, config=config)])
        self.assertFalse((self.root / "published").exists())

    def test_rerun_of_a_model_below_the_threshold_is_rejected(self):
        primary = self.primary({"good": 9.0, "failed": 5.0})
        with self.assertRaisesRegex(ValueError, "above the load threshold"):
            self.publish(primary, [self.rerun("rerun1", ["good", "failed"], {})])

    def test_rerun_must_cover_every_loaded_model(self):
        primary = self.primary({"good": 9.0, "failed": 7.0})
        with self.assertRaisesRegex(ValueError, "above the load threshold"):
            self.publish(primary, [self.rerun("rerun1", ["good"], {})])

    def test_model_loaded_again_is_noted_or_taken_from_a_second_rerun(self):
        primary = self.primary({"good": 9.0, "failed": 5.0})
        first = self.rerun("rerun1", ["good"], {"good": 8.0})
        published = self.publish(primary, [first])
        substitutions = json.loads((published / "substitutions.json").read_text())
        self.assertEqual(substitutions["still_loaded"], ["good"])
        self.assertIn("flagged again for `good`", (published / "README.md").read_text())
        shutil.rmtree(published)
        second = self.rerun("rerun2", ["good"], {})
        published = self.publish(primary, [first, second])
        substitutions = json.loads((published / "substitutions.json").read_text())
        self.assertEqual(substitutions["models"], {"good": "rerun2"})
        self.assertEqual(substitutions["still_loaded"], [])

    def test_second_rerun_may_not_replace_a_quiet_rerun(self):
        primary = self.primary({"good": 9.0, "failed": 5.0})
        with self.assertRaisesRegex(ValueError, "above the load threshold"):
            self.publish(primary, [self.rerun("rerun1", ["good"], {}),
                                   self.rerun("rerun2", ["good"], {})])

    def test_renderer_rechecks_the_published_substitutions(self):
        from tools.corpus_table import render_catalog
        primary = self.primary({"good": 9.0, "failed": 5.0})
        published = self.publish(primary, [self.rerun("rerun1", ["good"], {})])
        paths = [published / name for name in ("benchmark-summary.tsv", "model-results.json.gz",
                                               "benchmark-manifest.json")]
        self.assertIn("rerun1", render_catalog(*paths))
        substitutions = json.loads((published / "substitutions.json").read_text())
        substitutions["max_load"] = 10.0
        (published / "substitutions.json").write_text(json.dumps(substitutions))
        with self.assertRaisesRegex(ValueError, "above the load threshold"):
            render_catalog(*paths)

    def test_max_load_needs_a_rerun(self):
        from tools.publish_corpus_bench import main
        primary = self.primary({"good": 9.0, "failed": 5.0})
        for option in (["--max-load", "6"], ["--max-spread", "0.25"]):
            argv = ["publish_corpus_bench.py", str(primary), str(self.root / "out"), *option]
            with self.subTest(option=option[0]), mock.patch.object(sys, "argv", argv), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()


class PublishSpreadTests(RerunFixture):
    def test_rerun_replaces_a_model_whose_rounds_disagree(self):
        primary = self.primary({"good": 4.0, "failed": 4.0}, rounds={"good": NOISY})
        published = self.publish(primary, [self.rerun("rerun1", ["good"], {})])
        substitutions = json.loads((published / "substitutions.json").read_text())
        self.assertEqual((substitutions["max_spread"], substitutions["models"], substitutions["still_loaded"]),
                         (0.25, {"good": "rerun1"}, []))
        with gzip.open(published / "replaced-results.json.gz") as stream:
            replaced = json.load(stream)
        self.assertEqual([(r["model"], r["row"]["stanli_ns_grad"]) for r in replaced], [("good", 350)])
        self.assertEqual(replaced[0]["gradients"][5]["stanli"]["points"][0]["elapsed_ns"], 500 * 1000000)
        self.assertIn("replaced-results.json.gz", (published / "SHA256SUMS").read_text())
        readme = self.render(published)
        self.assertIn("more than 1.25 times as long as the fastest", readme)
        self.assertIn("rerun1", readme)

    def test_rerun_must_cover_every_model_whose_rounds_disagree(self):
        primary = self.primary({"good": 4.0, "failed": 4.0}, rounds={"good": NOISY})
        with self.assertRaisesRegex(ValueError, "round spread threshold 0.25"):
            self.publish(primary, [self.rerun("rerun1", ["failed"], {})])

    def test_a_rerun_whose_rounds_disagree_again_is_noted(self):
        primary = self.primary({"good": 4.0, "failed": 4.0}, rounds={"good": NOISY})
        published = self.publish(primary, [self.rerun("rerun1", ["good"], {}, rounds={"good": NOISY})])
        self.assertEqual(json.loads((published / "substitutions.json").read_text())["still_loaded"], ["good"])

    def test_without_a_spread_threshold_only_the_load_counts(self):
        primary = self.primary({"good": 4.0, "failed": 4.0}, rounds={"good": NOISY})
        with self.assertRaisesRegex(ValueError, "above the load threshold 6 in the primary"):
            self.publish(primary, [self.rerun("rerun1", ["good"], {})], max_spread=None)
        for run in ("primary", "rerun1"):
            shutil.rmtree(self.root / f"{run}.tsv.run")
        primary = self.primary({"good": 9.0, "failed": 4.0}, rounds={"good": NOISY})
        published = self.publish(primary, [self.rerun("rerun1", ["good"], {})], max_spread=None)
        self.assertNotIn("max_spread", json.loads((published / "substitutions.json").read_text()))
        self.assertFalse((published / "replaced-results.json.gz").exists())
        self.assertIn("measured while the 1-minute load average was above 6", self.render(published))

    def test_renderer_rechecks_the_spread_rule_from_the_replaced_records(self):
        primary = self.primary({"good": 4.0, "failed": 4.0}, rounds={"good": NOISY})
        published = self.publish(primary, [self.rerun("rerun1", ["good"], {})])
        substitutions = json.loads((published / "substitutions.json").read_text())
        substitutions["max_spread"] = 0.5
        (published / "substitutions.json").write_text(json.dumps(substitutions))
        with self.assertRaisesRegex(ValueError, "round spread threshold 0.5"):
            self.render(published)
        substitutions["max_spread"] = 0.25
        (published / "substitutions.json").write_text(json.dumps(substitutions))
        (published / "replaced-results.json.gz").write_bytes(gzip.compress(b"[]"))
        with self.assertRaisesRegex(ValueError, "replaced models"):
            self.render(published)

    def test_renderer_validates_replaced_records_before_trusting_their_spread(self):
        primary = self.primary({"good": 4.0, "failed": 4.0}, rounds={"good": NOISY})
        published = self.publish(primary, [self.rerun("rerun1", ["good"], {})])
        path = published / "replaced-results.json.gz"
        original = _read_gzip_json(path)

        def point(record):
            return record["gradients"][0]["stanli"]["points"][0]

        changes = {
            "an unrelated run ID": ("run identity", lambda r: r["row"].update(run_id="other")),
            "the wrong source hash": ("input hashes", lambda r: r["inputs"].update(stan="other-stan")),
            "a zero timing": ("raw gradient trial", lambda r: point(r).update(elapsed_ns=0)),
            "a NaN timing": ("raw gradient trial", lambda r: point(r).update(elapsed_ns=float("nan"))),
            "a timing below the window": ("raw gradient trial", lambda r: point(r).update(
                elapsed_ns=1000, iterations=1)),
            "a summary that differs from its rounds": ("disagree", lambda r: r["row"].update(
                stanli_ns_grad=1)),
        }
        for name, (message, change) in changes.items():
            records = copy.deepcopy(original)
            change(records[0])
            path.write_bytes(gzip.compress(json.dumps(records).encode()))
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                self.render(published)
        path.write_bytes(gzip.compress(json.dumps(original).encode()))
        self.assertIn("rerun1", self.render(published))

    def test_renderer_validates_rerun_records_before_trusting_their_spread(self):
        primary = self.primary({"good": 4.0, "failed": 4.0}, rounds={"good": NOISY})
        published = self.publish(primary, [self.rerun("rerun1", ["good"], {})])
        rerun_path = published / "reruns/rerun1/model-results.json.gz"
        original = _read_gzip_json(rerun_path)
        changes = {
            "an unrelated run ID": ("run identity", lambda r: r["row"].update(run_id="other")),
            "the wrong data hash": ("input hashes", lambda r: r["inputs"].update(data="other-data")),
            "a zero timing": ("raw gradient trial",
                              lambda r: r["gradients"][1]["cmdstan"]["points"][0].update(elapsed_ns=0)),
        }
        for name, (message, change) in changes.items():
            records = copy.deepcopy(original)
            change(records[0])
            rerun_path.write_bytes(gzip.compress(json.dumps(records).encode()))
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                self.render(published)
        rerun_path.write_bytes(gzip.compress(json.dumps(original).encode()))
        # The published record of a replaced model must be the rerun's own.
        published_path = published / "model-results.json.gz"
        records = _read_gzip_json(published_path)
        next(r for r in records if r["model"] == "good")["build_cache"] = dict(hit=False)
        published_path.write_bytes(gzip.compress(json.dumps(records).encode()))
        with self.assertRaisesRegex(ValueError, "differs from its rerun"):
            self.render(published)


def _read_gzip_json(path):
    return json.loads(gzip.decompress(pathlib.Path(path).read_bytes()))


class SpreadFlagTests(RerunFixture):
    def test_corpus_bench_flags_disagreeing_rounds_and_lists_every_model_to_rerun(self):
        from harnesses.corpus_bench import rerun_advice, spread_warning
        noisy = set_rounds(copy.deepcopy(self.records[0]), *NOISY)
        self.assertIn("1.43 times as long as the fastest (more than 1.25)", spread_warning("good", noisy))
        self.assertIsNone(spread_warning("good", self.records[0]))
        self.assertIsNone(spread_warning("failed", self.records[1]))
        events = "".join(json.dumps(dict(id=i, phase=phase, load_average=[load, 1.0, 1.0])) + "\n"
                         for i, (phase, load) in enumerate((("good/gradient/0/stanli", 2.0),
                                                            ("failed/stanli-mir", 7.0))))
        advice = rerun_advice("run.tsv", events, {"good": noisy, "failed": self.records[1]})
        self.assertIn("2 models need a rerun (1 measured above load 6, 1 with a round spread above 25%)"
                      ": failed,good", advice)
        self.assertIn('tools/loaded_models.py run.tsv', advice)
        self.assertIsNone(rerun_advice("run.tsv", events.replace("7.0", "2.0"),
                                       {"good": self.records[0], "failed": self.records[1]}))
        no_load = json.dumps(dict(id=0, phase="good/gradient/0/stanli", load_average=None)) + "\n"
        self.assertIn("0 measured above load 6, 1 with a round spread",
                      rerun_advice("run.tsv", no_load, {"good": noisy, "failed": self.records[1]}))


if __name__ == "__main__":
    unittest.main()
