#!/usr/bin/env python3
"""Deterministic unit tests for tools/fuzz_stan_mutations.py."""
import ctypes
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import fuzz_stan_mutations as fsm
import stan_source


class TestFuzzStanMutations(unittest.TestCase):
    def _seed_by_name(self, name: str) -> fsm.SeedModel:
        for s in fsm.BUILTIN_SEEDS:
            if s.name == name:
                return s
        raise KeyError(name)

    def test_builtin_seeds_have_balanced_blocks_and_model(self):
        self.assertGreaterEqual(len(fsm.BUILTIN_SEEDS), 6)
        for seed in fsm.BUILTIN_SEEDS:
            blk = stan_source.blocks(seed.code)
            self.assertIn("model", blk, msg=seed.name)
            self.assertTrue(fsm.find_scalar_params(blk), msg=seed.name)

    def test_each_mutator_produces_valid_block_structure(self):
        expected_targets = {
            "while_break": "seed_normal_loop",
            "while_continue": "seed_normal_loop",
            "while_break_discrete_post": "seed_normal_loop",
            "data_int_branch": "seed_normal_loop",
            "runtime_slice": "seed_slice_reductions",
            "bounded_container": "seed_matrix_mvn",
            "bounded_slice_linalg": "seed_matrix_mvn",
            "for_to_while": "seed_normal_loop",
            "while_to_for": "seed_while_acc",
            "effectful_lp_helper": "seed_normal_loop",
            "effectful_lp_in_loop": "seed_normal_loop",
            "runtime_if_reject": "seed_normal_loop",
            "discrete_runtime": "seed_discrete_counts",
        }
        mut_map = dict(fsm.MUTATORS)
        self.assertEqual(set(mut_map), set(expected_targets))
        for mname, sname in expected_targets.items():
            seed = self._seed_by_name(sname)
            blk = stan_source.blocks(seed.code)
            before = fsm.render_blocks(blk)
            ok = mut_map[mname](blk, seed.data, random.Random(123), 7)
            self.assertTrue(ok, msg=f"mutator {mname} did not apply to {sname}")
            after = fsm.render_blocks(blk)
            self.assertNotEqual(before, after, msg=mname)
            # Re-parsing the rendered Stan source must keep balanced braces.
            reparsed = stan_source.blocks(after)
            self.assertIn("model", reparsed, msg=mname)

    def test_for_to_while_and_while_to_for_markers(self):
        s_for = self._seed_by_name("seed_normal_loop")
        blk_f = stan_source.blocks(s_for.code)
        self.assertTrue(
            fsm.mut_for_to_while_swap(blk_f, s_for.data, random.Random(1), 1)
        )
        self.assertIn("while (", blk_f["model"])
        self.assertIn("+= 1;", blk_f["model"])

        s_while = self._seed_by_name("seed_while_acc")
        blk_w = stan_source.blocks(s_while.code)
        self.assertTrue(
            fsm.mut_while_to_for_swap(blk_w, s_while.data, random.Random(1), 2)
        )
        self.assertIn("for (fz_fi_2 in", blk_w["model"])

    def test_effectful_lp_helper_adds_functions_block(self):
        seed = self._seed_by_name("seed_normal_loop")
        blk = stan_source.blocks(seed.code)
        self.assertNotIn("functions", blk)
        self.assertTrue(
            fsm.mut_inject_effectful_lp_helper(blk, seed.data, random.Random(42), 3)
        )
        self.assertIn("functions", blk)
        self.assertIn("_lp", blk["functions"])
        self.assertIn("target +=", blk["functions"])

    def test_runtime_slice_rewrites_static_slice(self):
        seed = self._seed_by_name("seed_slice_reductions")
        blk = stan_source.blocks(seed.code)
        # Force the rewrite branch by picking a seed where random() < 0.65.
        applied = False
        for s in range(20):
            b2 = dict(blk)
            self.assertTrue(
                fsm.mut_static_slice_to_runtime_slice(
                    b2, seed.data, random.Random(s), 5
                )
            )
            if "fz_lo_5:fz_hi_5" in b2["model"]:
                applied = True
                break
        self.assertTrue(applied)

    def test_apply_mutations_is_deterministic(self):
        seed = self._seed_by_name("seed_normal_loop")
        c1, ops1 = fsm.apply_mutations(seed, random.Random(99), 3, 10)
        c2, ops2 = fsm.apply_mutations(seed, random.Random(99), 3, 10)
        self.assertEqual(c1, c2)
        self.assertEqual(ops1, ops2)
        self.assertGreaterEqual(len(ops1), 1)
        self.assertLessEqual(len(ops1), 3)

    def test_fd_check_pair_distinguishes_kink_from_bug(self):
        # Smooth agreement passes without skipping.
        self.assertEqual(fsm.fd_check_pair(1.234567, 1.234568, 1.2345675), (True, False))
        # Step-halving disagreement marks a kink/jump and skips cleanly.
        self.assertEqual(fsm.fd_check_pair(2.0, 50.0, 100.0), (True, True))
        # Step-halving agreement contradicting AD reports a real failure.
        self.assertEqual(fsm.fd_check_pair(2.0, 3.5, 3.500001), (False, False))
        # Huge |lp| where IEEE double roundoff exceeds signal skips cleanly.
        self.assertEqual(
            fsm.fd_check_pair(-4081.5, 0.0, 0.0, lp_abs=4.5e17, eps=1e-6),
            (True, True),
        )

    def test_emit_only_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "tools" / "fuzz_stan_mutations.py"),
                    "--emit-only",
                    "--seed",
                    "7",
                    "--target-valid",
                    "6",
                    "--out-dir",
                    tmp,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("emit_only generated=6", proc.stdout)
            stans = list(Path(tmp).glob("*.stan"))
            jsons = list(Path(tmp).glob("*.json"))
            self.assertEqual(len(stans), 6)
            self.assertEqual(len(jsons), 6)

    def test_runtime_stripmine_seed_and_bounded_rep_ctor(self):
        sm = self._seed_by_name("seed_runtime_stripmine_density")
        self.assertGreaterEqual(sm.data["N"], 128)
        self.assertIn("for (n in lo:hi)", sm.code)
        saw_rep = False
        for s in range(40):
            blk = stan_source.blocks(sm.code)
            self.assertTrue(
                fsm.mut_bounded_container_inject(blk, sm.data, random.Random(s), 9)
            )
            if any(
                tok in blk["model"]
                for tok in ("rep_vector(", "rep_row_vector(", "rep_matrix(", "ones_vector(")
            ):
                saw_rep = True
                break
        self.assertTrue(saw_rep)

    def test_load_fixture_seeds(self):
        seeds = fsm.load_fixture_seeds(REPO / "tests" / "fixtures", max_seeds=10)
        self.assertGreater(len(seeds), 0)
        for s in seeds:
            self.assertTrue(s.name.startswith("fx_"))
            self.assertIsInstance(s.data, dict)

    def test_emit_mir_distinguishes_crash_timeout_and_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "m.stan"
            sp.write_text("model {}", encoding="utf-8")
            with mock.patch.object(
                fsm.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], -signal.SIGSEGV, stdout="", stderr="segfault"
                ),
            ):
                status, msg = fsm.emit_mir(Path("stanli_check"), sp, 5.0)
                self.assertEqual(status, "crash")
                self.assertIn("signal", msg)
            with mock.patch.object(
                fsm.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(["stanli_check"], 5.0),
            ):
                status, msg = fsm.emit_mir(Path("stanli_check"), sp, 5.0)
                self.assertEqual(status, "crash")
                self.assertIn("timeout", msg)
            with mock.patch.object(
                fsm.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 1, stdout="", stderr="Syntax error"
                ),
            ):
                status, _ = fsm.emit_mir(Path("stanli_check"), sp, 5.0)
                self.assertEqual(status, "rejected")
            with mock.patch.object(
                fsm.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, stdout="STANLI6:abc", stderr=""
                ),
            ):
                status, payload = fsm.emit_mir(Path("stanli_check"), sp, 5.0)
                self.assertEqual(status, "ok")
                self.assertEqual(payload, "STANLI6:abc")

    def test_deterministic_manifest_order_with_out_of_order_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_check = root / "stanli_check"
            fake_fuzz = root / "test_stanlir_fuzzer"
            fake_check.write_text("", encoding="utf-8")
            fake_fuzz.write_text("", encoding="utf-8")
            manifest_seen: list[str] = []

            def fake_emit(check, stan_path, timeout_s):
                # Deliberately finish earlier indices slower than later ones.
                idx = int(stan_path.stem.split("_")[-1])
                if idx < 4:
                    time.sleep(0.03 * (4 - idx))
                return "ok", f"STANLI6:{stan_path.stem}"

            def fake_run(cmd, env=None, capture_output=True, text=True, timeout=None):
                mpath = Path(cmd[cmd.index("--corpus-manifest") + 1])
                for line in mpath.read_text(encoding="utf-8").splitlines():
                    manifest_seen.append(line.split("\t")[0])
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch.object(fsm, "emit_mir", side_effect=fake_emit), \
                 mock.patch.object(fsm.subprocess, "run", side_effect=fake_run):
                rc = fsm.main([
                    "--stanli-check", str(fake_check),
                    "--fuzzer", str(fake_fuzz),
                    "--no-fd",
                    "--seed", "11",
                    "--target-valid", "6",
                    "--jobs", "4",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(
                manifest_seen,
                [f"mut_11_{i:04d}" for i in range(6)],
            )

    def test_abnormal_fuzzer_exit_preserves_manifest_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_check = root / "stanli_check"
            fake_fuzz = root / "test_stanlir_fuzzer"
            out_dir = root / "out"
            fake_check.write_text("", encoding="utf-8")
            fake_fuzz.write_text("", encoding="utf-8")

            def fake_emit(check, stan_path, timeout_s):
                return "ok", "STANLI6:abc"

            def fake_run(cmd, env=None, capture_output=True, text=True, timeout=None):
                return subprocess.CompletedProcess(
                    cmd, -signal.SIGSEGV, stdout="partial out", stderr="boom"
                )

            with mock.patch.object(fsm, "emit_mir", side_effect=fake_emit), \
                 mock.patch.object(fsm.subprocess, "run", side_effect=fake_run):
                rc = fsm.main([
                    "--stanli-check", str(fake_check),
                    "--fuzzer", str(fake_fuzz),
                    "--no-fd",
                    "--seed", "5",
                    "--target-valid", "2",
                    "--jobs", "1",
                    "--out-dir", str(out_dir),
                ])
            self.assertEqual(rc, 1)
            crash_dir = out_dir / "repros" / "_fuzzer_crash"
            self.assertTrue((crash_dir / "work" / "manifest.tsv").is_file())
            output = (crash_dir / "fuzzer_output.txt").read_text(encoding="utf-8")
            self.assertIn("partial out", output)
            self.assertIn("boom", output)

    def test_compiler_crash_fails_and_saves_repro(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_check = root / "stanli_check"
            fake_fuzz = root / "test_stanlir_fuzzer"
            out_dir = root / "out"
            fake_check.write_text("", encoding="utf-8")
            fake_fuzz.write_text("", encoding="utf-8")
            calls = {"n": 0}

            def fake_emit(check, stan_path, timeout_s):
                calls["n"] += 1
                if calls["n"] == 1:
                    return "crash", "signal 11"
                return "ok", "STANLI6:abc"

            def fake_run(cmd, env=None, capture_output=True, text=True, timeout=None):
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch.object(fsm, "emit_mir", side_effect=fake_emit), \
                 mock.patch.object(fsm.subprocess, "run", side_effect=fake_run):
                rc = fsm.main([
                    "--stanli-check", str(fake_check),
                    "--fuzzer", str(fake_fuzz),
                    "--no-fd",
                    "--seed", "3",
                    "--target-valid", "1",
                    "--jobs", "1",
                    "--out-dir", str(out_dir),
                ])
            self.assertEqual(rc, 1)
            self.assertTrue((out_dir / "repros" / "mut_3_0000" / "meta.json").is_file())

    def test_fd_reports_internal_error_on_base_and_perturbed_evals(self):
        class FakeLib:
            def __init__(self, base_rc, pert_rc):
                self._base_rc = base_rc
                self._pert_rc = pert_rc
                self._calls = 0

            def stanli_model_new_with_opts(self, *args):
                return 1

            def stanli_model_free(self, m):
                pass

            def stanli_n_unconstrained(self, m):
                return 1

            def stanli_grad(self, m, q, jac, lp_ptr, grad_ptr, err_buf, err_len):
                self._calls += 1
                rc = self._base_rc if self._calls == 1 else self._pert_rc
                if rc == fsm.STANLI_EVAL_INTERNAL_ERROR:
                    msg = b"invariant violated"
                    ctypes.memmove(err_buf, msg, len(msg))
                else:
                    lp_ptr._obj.value = 0.0
                    if grad_ptr:
                        grad_ptr[0] = 0.0
                return rc

        slib_base = object.__new__(fsm.StanliLib)
        slib_base.lib = FakeLib(fsm.STANLI_EVAL_INTERNAL_ERROR, 0)
        ok, reason, _ = slib_base.check_model_fd("m", "STANLI6:", "{}", 1, n_points=1)
        self.assertFalse(ok)
        self.assertIn("STANLI_EVAL_INTERNAL_ERROR", reason)
        self.assertIn("invariant violated", reason)

        slib_pert = object.__new__(fsm.StanliLib)
        slib_pert.lib = FakeLib(0, fsm.STANLI_EVAL_INTERNAL_ERROR)
        ok2, reason2, _ = slib_pert.check_model_fd("m", "STANLI6:", "{}", 1, n_points=1)
        self.assertFalse(ok2)
        self.assertIn("STANLI_EVAL_INTERNAL_ERROR", reason2)
        self.assertIn("invariant violated", reason2)

    def test_compiler_crashes_after_target_valid_are_still_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_check = root / "stanli_check"
            fake_fuzz = root / "test_stanlir_fuzzer"
            out_dir = root / "out"
            fake_check.write_text("", encoding="utf-8")
            fake_fuzz.write_text("", encoding="utf-8")

            def fake_emit(check, stan_path, timeout_s):
                idx = int(stan_path.stem.split("_")[-1])
                if idx == 0:
                    return "ok", "STANLI6:first"
                return "crash", "signal 11"

            def fake_run(cmd, env=None, capture_output=True, text=True, timeout=None):
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch.object(fsm, "emit_mir", side_effect=fake_emit), \
                 mock.patch.object(fsm.subprocess, "run", side_effect=fake_run):
                rc = fsm.main([
                    "--stanli-check", str(fake_check),
                    "--fuzzer", str(fake_fuzz),
                    "--no-fd",
                    "--seed", "9",
                    "--target-valid", "1",
                    "--max-attempts", "4",
                    "--jobs", "4",
                    "--out-dir", str(out_dir),
                ])
            self.assertEqual(rc, 1)
            self.assertTrue((out_dir / "repros" / "mut_9_0001" / "meta.json").is_file())

    def test_missing_explicit_lib_fails_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_check = root / "stanli_check"
            fake_fuzz = root / "test_stanlir_fuzzer"
            fake_check.write_text("", encoding="utf-8")
            fake_fuzz.write_text("", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                fsm.main([
                    "--stanli-check", str(fake_check),
                    "--fuzzer", str(fake_fuzz),
                    "--lib", str(root / "nonexistent-libstanli.so"),
                    "--target-valid", "1",
                ])
            self.assertIn("missing --lib", str(ctx.exception))

    def test_fd_subprocess_crash_attributes_culprit_and_saves_repro(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            out_dir = root / "out"
            work_dir.mkdir()
            mp = work_dir / "m1.mir"
            jp = work_dir / "m1.json"
            mp.write_text("STANLI6:", encoding="utf-8")
            jp.write_text("{}", encoding="utf-8")
            valid = [("m1", mp, jp, "STANLI6:", "model {}", {}, ["while_break"])]
            by_name = {"m1": ("model {}", {}, ["while_break"])}
            fake_out = '{"event": "start", "name": "m1"}\n'
            with mock.patch.object(
                fsm.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], -signal.SIGSEGV, stdout=fake_out, stderr="segfault"
                ),
            ):
                models, comps, fails, saved = fsm._run_fd_checks_subprocess(
                    lib_path=root / "libstanli.so",
                    valid_entries=valid,
                    work_dir=work_dir,
                    out_dir=out_dir,
                    by_name=by_name,
                    seed=1,
                    n_points=1,
                    per_model_timeout=5.0,
                    remaining_s=10.0,
                    env={},
                )
            self.assertEqual((models, comps), (0, 0))
            self.assertTrue(saved)
            self.assertTrue(any("FAIL_FD_ABNORMAL" in f and "m1" in f for f in fails))
            self.assertTrue((out_dir / "repros" / "m1" / "meta.json").is_file())
            self.assertTrue((out_dir / "repros" / "m1" / "fd_output.txt").is_file())


if __name__ == "__main__":
    unittest.main()
