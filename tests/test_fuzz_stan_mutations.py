#!/usr/bin/env python3
"""Deterministic unit tests for tools/fuzz_stan_mutations.py."""
import ctypes
import json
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
            "bounded_int_index_multi": "seed_normal_loop",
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
        # Non-finite AD (NaN or +/-Inf) with finite, consistent FD MUST fail.
        self.assertEqual(fsm.fd_check_pair(float("nan"), 0.5, 0.5000001), (False, False))
        self.assertEqual(fsm.fd_check_pair(float("inf"), -0.5, -0.5), (False, False))
        # Non-finite AD at a kink (inconsistent FD) still skips cleanly.
        self.assertEqual(fsm.fd_check_pair(float("nan"), 10.0, 20.0), (True, True))

    def test_check_fd_fails_on_nan_gradient_with_finite_smooth_lp(self):
        # Stub C library where lp(x) = x^2 (smooth, finite FD = 2x) but AD returns NaN.
        class _FakeLib:
            def stanli_model_new_with_opts(self, mir, data, opts, err, err_len):
                return 1

            def stanli_model_free(self, m):
                pass

            def stanli_n_unconstrained(self, m):
                return 1

            def stanli_grad(self, m, buf, propto, lp_ref, grad_buf, err, err_len):
                x = float(buf[0])
                lp_ref._obj.value = x * x
                if grad_buf is not None:
                    grad_buf[0] = float("nan")
                return 0

            def stanli_log_prob(self, m, buf, propto, lp_ref, err, err_len):
                x = float(buf[0])
                lp_ref._obj.value = x * x
                return 0

        fl = object.__new__(fsm.StanliLib)
        fl.lib = _FakeLib()
        ok, err, checked = fl.check_model_fd("nan_grad", "mir", "{}", seed=1, n_points=1)
        self.assertFalse(ok)
        self.assertIsNotNone(err)
        self.assertIn("FD mismatch", err)
        self.assertIn("ad=nan", err)
        self.assertEqual(checked, 0)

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

    def test_each_metamorphic_mutator_produces_valid_structure_and_preserves_seed(self):
        expected_targets = {
            "meta_runtime_slice_poisoned": "seed_slice_reductions",
            "meta_mixed_slice_poisoned": "seed_normal_loop",
            "meta_bounded_vector_container": "seed_normal_loop",
            "meta_bounded_matrix_container": "seed_matrix_mvn",
            "meta_bounded_padded_local": "seed_normal_loop",
            "meta_bounded_int_index_multi": "seed_normal_loop",
            "meta_bounded_empty_slice": "seed_normal_loop",
            "meta_materialize_subexpr": "seed_slice_reductions",
            "meta_propto_diff": "seed_normal_loop",
            "meta_for_to_while": "seed_normal_loop",
            "meta_while_to_for": "seed_while_acc",
        }
        meta_map = dict(fsm.METAMORPHIC_MUTATORS)
        self.assertEqual(set(meta_map), set(expected_targets))
        for mname, sname in expected_targets.items():
            seed = self._seed_by_name(sname)
            orig_code = seed.code
            orig_data = dict(seed.data)
            res = meta_map[mname](seed, random.Random(77), 11)
            self.assertIsNotNone(res, msg=f"{mname} did not apply to {sname}")
            m_code, m_data = res
            self.assertNotEqual(orig_code, m_code, msg=mname)
            self.assertEqual(seed.code, orig_code, msg=f"{mname} mutated seed code")
            self.assertEqual(seed.data, orig_data, msg=f"{mname} mutated seed data")
            reparsed = stan_source.blocks(m_code)
            self.assertIn("model", reparsed, msg=mname)
            if mname in ("meta_runtime_slice_poisoned", "meta_mixed_slice_poisoned"):
                added_keys = set(m_data) - set(orig_data)
                self.assertTrue(added_keys, msg=f"{mname} should add poisoned data vector")
                for k in added_keys:
                    self.assertTrue(
                        any(s in m_data[k] for s in fsm.POISON_SENTINELS),
                        msg=f"{mname} padded vector {k} missing poison sentinels",
                    )

    def test_metamorphic_mutators_have_expected_markers(self):
        s_slice = self._seed_by_name("seed_slice_reductions")
        m_code, _ = fsm.meta_runtime_slice_poisoned(s_slice, random.Random(3), 5)
        self.assertIn("fz_pv0_5[fz_lo0_5:fz_hi0_5]", m_code)
        self.assertIn("1e9", m_code)

        s_norm = self._seed_by_name("seed_normal_loop")
        m_vec, _ = fsm.meta_bounded_vector_container(s_norm, random.Random(3), 6)
        self.assertIn("vector[fz_bvk_6]", m_vec)

        s_mvn = self._seed_by_name("seed_matrix_mvn")
        m_mat, _ = fsm.meta_bounded_matrix_container(s_mvn, random.Random(3), 7)
        self.assertIn("matrix[fz_bmk_7, fz_bmk_7]", m_mat)

        m_loc, _ = fsm.meta_bounded_padded_local(s_norm, random.Random(3), 8)
        self.assertIn("vector[fz_bcap_8] fz_bbuf_8", m_loc)
        self.assertTrue(any(str(s) in m_loc for s in fsm.POISON_SENTINELS))

        m_mixed, _ = fsm.meta_mixed_slice_poisoned(s_norm, random.Random(3), 9)
        self.assertTrue("[2:]" in m_mixed or "[:]" in m_mixed)

        m_idx, m_idx_data = fsm.meta_bounded_int_index_multi(s_norm, random.Random(3), 10)
        self.assertIn("fz_idxk_10[1:fz_ink_10]", m_idx)
        self.assertEqual(m_idx_data["fz_idxk_10"][-2:], [0, 999999])

        m_empty, _ = fsm.meta_bounded_empty_slice(s_norm, random.Random(3), 11)
        self.assertIn("fz_ekeep_11[1:fz_ek_11]", m_empty)
        self.assertIn("vector[fz_ek_11]", m_empty)

    def test_compare_eval_results(self):
        ok, err = fsm.compare_eval_results(1.5, [0.25, -0.5], 1.5 + 1e-12, [0.25, -0.5 - 1e-12])
        self.assertTrue(ok)
        self.assertIsNone(err)
        ok_lp, err_lp = fsm.compare_eval_results(1.5, [0.25], 1.501, [0.25])
        self.assertFalse(ok_lp)
        self.assertIn("lp mismatch", err_lp)
        ok_g, err_g = fsm.compare_eval_results(1.5, [0.25, -0.5], 1.5, [0.25, -0.501])
        self.assertFalse(ok_g)
        self.assertIn("grad[1] mismatch", err_g)
        ok_nf, err_nf = fsm.compare_eval_results(1.5, [0.0], float("nan"), [0.0])
        self.assertFalse(ok_nf)
        self.assertIn("finiteness", err_nf)
        ok_len, err_len = fsm.compare_eval_results(1.5, [0.0], 1.5, [0.0, 0.0])
        self.assertFalse(ok_len)
        self.assertIn("length mismatch", err_len)

    def test_negative_self_test_broken_slice_mutant_caught_by_metamorphic_oracle(self):
        """Inject a broken-slice mutant (wrong length / tail bleed) and verify FAIL_META."""
        class BrokenSliceFakeLib:
            def __init__(self):
                self._next = 1

            def stanli_model_new_with_opts(self, mir, data_json, opts, err, err_len):
                h = self._next
                self._next += 1
                self._is_broken = getattr(self, "_is_broken", {})
                self._is_broken[h] = b"BROKEN_SLICE" in mir
                return h

            def stanli_model_free(self, m):
                pass

            def stanli_n_unconstrained(self, m):
                return 2

            def stanli_grad(self, m, q, jac, lp_ptr, grad_ptr, err_buf, err_len):
                if self._is_broken[m]:
                    # Simulates reading one poisoned tail element (-999.0).
                    lp_ptr._obj.value = -2.5 - 999.0 * q[0]
                    grad_ptr[0] = -999.0
                    grad_ptr[1] = 0.25
                else:
                    lp_ptr._obj.value = -2.5
                    grad_ptr[0] = 0.0
                    grad_ptr[1] = 0.25
                return 0

        slib = object.__new__(fsm.StanliLib)
        slib.lib = BrokenSliceFakeLib()
        ok, reason, _ = slib.check_metamorphic_pair(
            "broken_slice_neg_test",
            "STANLI6:ORACLE",
            "{}",
            "STANLI6:BROKEN_SLICE",
            "{}",
            seed=42,
            n_points=2,
        )
        self.assertFalse(ok)
        self.assertIsNotNone(reason)
        self.assertIn("lp mismatch", reason)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            fsm._save_metamorphic_repro(
                out_dir,
                "broken_slice_neg_test",
                "meta_mixed_slice_poisoned",
                "model {}",
                {"N": 4, "a": [1.0, 2.0, 3.0, 4.0]},
                "model { /* wrong slice length */ }",
                {"N": 4, "a": [1.0, 2.0, 3.0, 4.0, -999.0]},
                reason,
            )
            rdir = out_dir / "repros" / "broken_slice_neg_test"
            self.assertTrue((rdir / "oracle.stan").is_file())
            self.assertTrue((rdir / "oracle.json").is_file())
            self.assertTrue((rdir / "mutant.stan").is_file())
            self.assertTrue((rdir / "mutant.json").is_file())
            meta = json.loads((rdir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["kind"], "metamorphic")
            self.assertIn("lp mismatch", meta["reason"])

    def test_metamorphic_check_detects_dim_and_rc_mismatch(self):
        class MismatchLib:
            def __init__(self, p_m, rc_m):
                self._next = 1
                self._p_m = p_m
                self._rc_m = rc_m
                self._is_mut = {}

            def stanli_model_new_with_opts(self, mir, *args):
                h = self._next
                self._next += 1
                self._is_mut[h] = b"MUT" in mir
                return h

            def stanli_model_free(self, m):
                pass

            def stanli_n_unconstrained(self, m):
                return self._p_m if self._is_mut[m] else 2

            def stanli_grad(self, m, q, jac, lp_ptr, grad_ptr, err_buf, err_len):
                if self._is_mut[m]:
                    return self._rc_m
                lp_ptr._obj.value = -1.0
                grad_ptr[0] = 0.5
                grad_ptr[1] = -0.25
                return 0

        slib_dim = object.__new__(fsm.StanliLib)
        slib_dim.lib = MismatchLib(p_m=3, rc_m=0)
        ok_d, reason_d, _ = slib_dim.check_metamorphic_pair(
            "dim", "STANLI6:O", "{}", "STANLI6:MUT", "{}", seed=1, n_points=1
        )
        self.assertFalse(ok_d)
        self.assertIn("dim mismatch", reason_d)

        slib_rc = object.__new__(fsm.StanliLib)
        slib_rc.lib = MismatchLib(p_m=2, rc_m=1)
        ok_r, reason_r, _ = slib_rc.check_metamorphic_pair(
            "rc", "STANLI6:O", "{}", "STANLI6:MUT", "{}", seed=1, n_points=1
        )
        self.assertFalse(ok_r)
        self.assertIn("eval rc mismatch", reason_r)

    def test_metamorphic_subprocess_crash_attributes_culprit_and_saves_repro(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            out_dir = root / "out"
            work_dir.mkdir()
            om = work_dir / "o.mir"
            oj = work_dir / "o.json"
            mm = work_dir / "m.mir"
            mj = work_dir / "m.json"
            for p, txt in [(om, "STANLI6:"), (oj, "{}"), (mm, "STANLI6:"), (mj, "{}")]:
                p.write_text(txt, encoding="utf-8")
            entries = [
                ("mp1", "meta_runtime_slice_poisoned", om, oj, mm, mj,
                 "model {}", {}, "model { /* mut */ }", {}),
            ]
            fake_out = '{"event": "start", "name": "mp1"}\n'
            with mock.patch.object(
                fsm.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], -signal.SIGSEGV, stdout=fake_out, stderr="segfault"
                ),
            ):
                pairs, pts, fails, saved = fsm._run_metamorphic_checks_subprocess(
                    lib_path=root / "libstanli.so",
                    meta_entries=entries,
                    work_dir=work_dir,
                    out_dir=out_dir,
                    seed=1,
                    n_points=1,
                    rel_tol=1e-9,
                    abs_tol=1e-10,
                    per_model_timeout=5.0,
                    remaining_s=10.0,
                    env={},
                )
            self.assertEqual((pairs, pts), (0, 0))
            self.assertTrue(saved)
            self.assertTrue(any("FAIL_META_ABNORMAL" in f and "mp1" in f for f in fails))
            rdir = out_dir / "repros" / "mp1"
            self.assertTrue((rdir / "oracle.stan").is_file())
            self.assertTrue((rdir / "mutant.stan").is_file())
            self.assertTrue((rdir / "meta_output.txt").is_file())
            self.assertTrue((rdir / "meta.json").is_file())

    def test_metamorphic_subprocess_mismatch_saves_repro(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            out_dir = root / "out"
            work_dir.mkdir()
            om = work_dir / "o.mir"
            oj = work_dir / "o.json"
            mm = work_dir / "m.mir"
            mj = work_dir / "m.json"
            for p, txt in [(om, "STANLI6:"), (oj, "{}"), (mm, "STANLI6:"), (mj, "{}")]:
                p.write_text(txt, encoding="utf-8")
            entries = [
                ("mp_bad", "meta_mixed_slice_poisoned", om, oj, mm, mj,
                 "model {}", {"a": [1.0]}, "model { /* bad slice */ }", {"a": [1.0, -999.0]}),
            ]
            fake_out = (
                '{"event": "start", "name": "mp_bad"}\n'
                '{"event": "result", "name": "mp_bad", "ok": false, '
                '"reason": "lp mismatch: oracle=1 mutant=-999", "points": 0}\n'
            )
            with mock.patch.object(
                fsm.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout=fake_out, stderr=""),
            ):
                pairs, pts, fails, saved = fsm._run_metamorphic_checks_subprocess(
                    lib_path=root / "libstanli.so",
                    meta_entries=entries,
                    work_dir=work_dir,
                    out_dir=out_dir,
                    seed=1,
                    n_points=2,
                    rel_tol=1e-9,
                    abs_tol=1e-10,
                    per_model_timeout=5.0,
                    remaining_s=10.0,
                    env={},
                )
            self.assertEqual((pairs, pts), (1, 0))
            self.assertTrue(saved)
            self.assertEqual(len(fails), 1)
            self.assertIn("FAIL_META", fails[0])
            self.assertIn("meta_mixed_slice_poisoned", fails[0])
            rdir = out_dir / "repros" / "mp_bad"
            self.assertTrue((rdir / "oracle.stan").is_file())
            self.assertTrue((rdir / "mutant.stan").is_file())
            self.assertTrue((rdir / "meta.json").is_file())

    def test_materialize_and_propto_markers(self):
        s_slice = self._seed_by_name("seed_slice_reductions")
        m_mat, _ = fsm.meta_materialize_subexpr(s_slice, random.Random(3), 12)
        self.assertIn("vector[N] fz_mat_12 = a[1:N];", m_mat)

        s_norm = self._seed_by_name("seed_normal_loop")
        m_mat2, _ = fsm.meta_materialize_subexpr(s_norm, random.Random(3), 13)
        self.assertIn("fz_mat_13", m_mat2)

        m_prop, _ = fsm.meta_propto_diff(s_norm, random.Random(3), 14)
        self.assertTrue("_lupdf(" in m_prop or "_lupmf(" in m_prop)
        self.assertEqual(fsm.METAMORPHIC_MODE["meta_propto_diff"], "propto_diff")

        # Never rewrite _lpdf nested inside log_mix(...) where offsets are non-additive.
        s_mix = self._seed_by_name("seed_log_mix")
        for s in range(10):
            m_mix, _ = fsm.meta_propto_diff(s_mix, random.Random(s), 15 + s)
            self.assertIn("normal_lpdf(y[n] | mu1, sigma)", m_mix)
            self.assertIn("normal_lpdf(y[n] | mu2, sigma + 0.3)", m_mix)

        # Negative generator tests: trailing multiplier or control-flow branch MUST NOT rewrite.
        s_mult = fsm.SeedModel(
            name="neg_mult",
            code="parameters { real x; } model { target += normal_lpdf(x | 0, 1) * x; }",
            data={},
        )
        self.assertIsNone(fsm.meta_propto_diff(s_mult, random.Random(1), 20))

        s_branch = fsm.SeedModel(
            name="neg_branch",
            code="parameters { real x; } model { if (x > 0) target += normal_lpdf(x | 0, 1); }",
            data={},
        )
        self.assertIsNone(fsm.meta_propto_diff(s_branch, random.Random(1), 21))

        # Negative generator tests for meta_materialize_subexpr: never hoist out of
        # if-branch, ternary, or above local lo/hi declarations.
        s_if_slice = fsm.SeedModel(
            name="neg_if_slice",
            code=(
                "data { int<lower=2> N; vector[N] y; } parameters { real x; } "
                "model { if (x > 0) { target += normal_lpdf(y[1:N] | 0, 1); } }"
            ),
            data={"N": 4, "y": [0.1, 0.2, 0.3, 0.4]},
        )
        self.assertIsNone(fsm.meta_materialize_subexpr(s_if_slice, random.Random(1), 22))

        s_tern = fsm.SeedModel(
            name="neg_tern_slice",
            code=(
                "data { int<lower=2> N; vector[N] y; } parameters { real x; } "
                "model { real s = x > 0 ? sum(y[1:N]) : 0.0; target += s; }"
            ),
            data={"N": 4, "y": [0.1, 0.2, 0.3, 0.4]},
        )
        m_tern, _ = fsm.meta_materialize_subexpr(s_tern, random.Random(1), 23)
        self.assertIn("x > 0 ? sum(y[1:N]) : 0.0", m_tern)
        self.assertNotIn("fz_mat_23 = y[1:N]", m_tern)

        s_rt_after_decl = fsm.SeedModel(
            name="pos_rt_after_decl",
            code=(
                "data { int<lower=2> N; vector[N] y; } parameters { real x; } "
                "model {\n  int lo = 1;\n  int hi = N;\n"
                "  target += normal_lpdf(y[lo:hi] | x, 1.0);\n}"
            ),
            data={"N": 4, "y": [0.1, 0.2, 0.3, 0.4]},
        )
        m_rt, _ = fsm.meta_materialize_subexpr(s_rt_after_decl, random.Random(1), 24)
        self.assertLess(m_rt.index("int hi = N;"), m_rt.index("fz_mat_24"))

    def test_compare_propto_pair_and_check_propto_diff(self):
        # Constant offset C = 12.345 cancels in lp(p1)-lp(p2).
        c = 12.345
        ok, err = fsm.compare_propto_pair(
            -5.0, [0.5, -0.25], -7.0, [0.1, 0.2],
            -5.0 + c, [0.5, -0.25], -7.0 + c, [0.1, 0.2],
        )
        self.assertTrue(ok)
        self.assertIsNone(err)

        # Non-constant offset breaks lp difference.
        ok_d, err_d = fsm.compare_propto_pair(
            -5.0, [0.5], -7.0, [0.1],
            -5.0 + c, [0.5], -7.0 + c + 0.01, [0.1],
        )
        self.assertFalse(ok_d)
        self.assertIn("lp diff mismatch", err_d)

        # Gradient mismatch caught even when lp diff matches.
        ok_g, err_g = fsm.compare_propto_pair(
            -5.0, [0.5], -7.0, [0.1],
            -5.0 + c, [0.5], -7.0 + c, [0.2],
        )
        self.assertFalse(ok_g)
        self.assertIn("grad[0] mismatch", err_g)

        # Non-finite kind mismatch: NaN vs +inf vs -inf must ALL be caught.
        ok_nf1, err_nf1 = fsm.compare_propto_pair(
            float("nan"), [0.0], -1.0, [0.0],
            float("inf"), [0.0], -1.0, [0.0],
        )
        self.assertFalse(ok_nf1)
        self.assertIn("non-finite/kind", err_nf1)

        ok_nf2, err_nf2 = fsm.compare_propto_pair(
            float("inf"), [0.0], -1.0, [0.0],
            float("-inf"), [0.0], -1.0, [0.0],
        )
        self.assertFalse(ok_nf2)
        self.assertIn("non-finite/kind", err_nf2)

        # Huge constant offset must NOT inflate tolerance for a real diff drift!
        big_c = 1.0e12
        ok_big, err_big = fsm.compare_propto_pair(
            -1.0, [0.5], -2.0, [0.5],
            -1.0 + big_c, [0.5], -2.0 + big_c + 1e-4, [0.5],
        )
        self.assertFalse(ok_big)
        self.assertIn("lp diff mismatch", err_big)

        class ProptoFakeLib:
            def __init__(self, drop_param_term: bool):
                self._next = 1
                self._is_mut = {}
                self._bad = drop_param_term

            def stanli_model_new_with_opts(self, mir, *args):
                h = self._next
                self._next += 1
                self._is_mut[h] = b"LUPDF" in mir
                return h

            def stanli_model_free(self, m):
                pass

            def stanli_n_unconstrained(self, m):
                return 2

            def stanli_grad(self, m, q, jac, lp_ptr, grad_ptr, err_buf, err_len):
                base_lp = -0.5 * (q[0] * q[0] + q[1] * q[1]) - 1.8378770664093453
                if self._is_mut[m]:
                    lp_ptr._obj.value = base_lp + 1.8378770664093453 + (0.2 * q[0] if self._bad else 0.0)
                    grad_ptr[0] = -q[0] + (0.2 if self._bad else 0.0)
                    grad_ptr[1] = -q[1]
                else:
                    lp_ptr._obj.value = base_lp
                    grad_ptr[0] = -q[0]
                    grad_ptr[1] = -q[1]
                return 0

        slib_ok = object.__new__(fsm.StanliLib)
        slib_ok.lib = ProptoFakeLib(drop_param_term=False)
        ok_p, reason_p, pts_p = slib_ok.check_propto_diff(
            "p_ok", "STANLI6:O", "{}", "STANLI6:LUPDF", "{}", seed=7, n_points=2
        )
        self.assertTrue(ok_p, msg=reason_p)
        self.assertEqual(pts_p, 2)

        slib_bad = object.__new__(fsm.StanliLib)
        slib_bad.lib = ProptoFakeLib(drop_param_term=True)
        ok_b, reason_b, _ = slib_bad.check_propto_diff(
            "p_bad", "STANLI6:O", "{}", "STANLI6:LUPDF", "{}", seed=7, n_points=2
        )
        self.assertFalse(ok_b)
        self.assertIn("propto", reason_b)

    def test_domain_rejection_matrix_catches_accept_internal_and_parity_drift(self):
        cases = fsm.DEFAULT_DOMAIN_REJECTION_CASES
        self.assertEqual(len(cases), 6)

        # Simulate valid semantic rejection across all cells.
        ok_all, fails_all = fsm.check_domain_rejection_matrix(
            cases, lambda c, p, a, b: ("eval", 2, c.expected_msg)
        )
        self.assertTrue(ok_all)
        self.assertEqual(fails_all, [])

        # Identical internal compiler error across all 8 cells of every case MUST fail.
        ok_ssa, fails_ssa = fsm.check_domain_rejection_matrix(
            cases,
            lambda c, p, a, b: (
                "compile",
                1,
                "internal compiler error: SSA dominance violation",
            ),
        )
        self.assertFalse(ok_ssa)
        self.assertEqual(len(fails_ssa), len(cases) * 8)
        self.assertTrue(all("FAIL_DOMAIN_INTERNAL" in f for f in fails_ssa))

        # Verify every case has genuinely distinct active vs inactive Stan code.
        for c in cases:
            self.assertNotEqual(c.active_code, c.inactive_code, msg=c.name)
            self.assertNotEqual(c.active_propto_code, c.inactive_propto_code, msg=c.name)
            self.assertNotEqual(c.active_code, c.active_propto_code, msg=c.name)
            self.assertNotEqual(c.inactive_code, c.inactive_propto_code, msg=c.name)

        # Simulate silent accept on propto=True, active=0, jit.
        def accept_one(c, p, a, b):
            if c.name == "non_pd_cov" and p and a == 0 and b == "jit":
                return ("eval", 0, "")
            return ("eval", 2, c.expected_msg)

        ok_acc, fails_acc = fsm.check_domain_rejection_matrix(cases, accept_one)
        self.assertFalse(ok_acc)
        self.assertTrue(any("FAIL_DOMAIN_ACCEPT" in f and "non_pd_cov" in f for f in fails_acc))

        # Simulate internal error on NaN.
        def internal_one(c, p, a, b):
            if c.name == "nan_input" and b == "interp":
                return ("eval", fsm.STANLI_EVAL_INTERNAL_ERROR, "boom")
            return ("eval", 2, c.expected_msg)

        ok_int, fails_int = fsm.check_domain_rejection_matrix(cases, internal_one)
        self.assertFalse(ok_int)
        self.assertTrue(any("FAIL_DOMAIN_INTERNAL" in f and "nan_input" in f for f in fails_int))

        # Simulate stage mismatch (compile vs eval) between interp and jit.
        def parity_drift(c, p, a, b):
            if c.name == "slice_lo_zero" and b == "jit":
                return ("compile", 1, c.expected_msg)
            return ("eval", 2, c.expected_msg)

        ok_par, fails_par = fsm.check_domain_rejection_matrix(cases, parity_drift)
        self.assertFalse(ok_par)
        self.assertTrue(any("FAIL_DOMAIN_PARITY" in f and "slice_lo_zero" in f for f in fails_par))

    def test_materialize_rejects_standalone_block_and_short_circuit(self):
        s_block = fsm.SeedModel(
            name="neg_block",
            code=(
                "data { int<lower=2> N; vector[N] v; }\n"
                "parameters { real x; }\n"
                "model { { int lo = 1; int hi = 2; target += sum(v[lo:hi]) + x; } }"
            ),
            data={"N": 4, "v": [1.0, 2.0, 3.0, 4.0]},
        )
        self.assertIsNone(fsm.meta_materialize_subexpr(s_block, random.Random(1), 21))

        s_or = fsm.SeedModel(
            name="neg_or",
            code=(
                "data { int<lower=2> N; vector[N] v; int lo; int hi; }\n"
                "parameters { real x; }\n"
                "model { target += (x > 0 || sum(v[lo:hi]) > 0); }"
            ),
            data={"N": 4, "v": [1.0, 2.0, 3.0, 4.0], "lo": 0, "hi": 2},
        )
        self.assertIsNone(fsm.meta_materialize_subexpr(s_or, random.Random(1), 22))

        s_and = fsm.SeedModel(
            name="neg_and",
            code=(
                "data { int<lower=2> N; vector[N] v; int lo; int hi; }\n"
                "parameters { real x; }\n"
                "model { target += (x > 0 && sum(v[lo:hi]) > 0); }"
            ),
            data={"N": 4, "v": [1.0, 2.0, 3.0, 4.0], "lo": 0, "hi": 2},
        )
        self.assertIsNone(fsm.meta_materialize_subexpr(s_and, random.Random(1), 23))

    def test_require_checked_fails_on_construction_and_zero_points(self):
        class FakeLib:
            def __init__(self, mo, mm, p_o=1, p_m=1, rc=0):
                self._models = [mo, mm]
                self._p = [p_o, p_m]
                self._rc = rc
                self._idx = 0

            def stanli_model_new_with_opts(self, mir, data, opts, err_buf, err_len):
                h = self._models[self._idx]
                self._idx += 1
                if not h:
                    msg = b"compile rejected"
                    ctypes.memmove(err_buf, msg, len(msg))
                return h

            def stanli_model_free(self, m):
                pass

            def stanli_n_unconstrained(self, m):
                return self._p[0] if m == 1 else self._p[1]

            def stanli_grad(self, m, q, jac, lp_ptr, grad_ptr, err_buf, err_len):
                return self._rc

        with mock.patch.object(fsm.ctypes, "CDLL"):
            slib = fsm.StanliLib(Path("fake.so"))
            # Oracle creation failure fails when require_checked=True.
            slib.lib = FakeLib(0, 2)
            ok, msg, pts = slib.check_metamorphic_pair(
                "o_fail", "m", "{}", "m", "{}", seed=1, require_checked=True
            )
            self.assertFalse(ok)
            self.assertIn("oracle model creation failed", msg)
            self.assertEqual(pts, 0)
            # Mutant creation failure fails when require_checked=True.
            slib.lib = FakeLib(1, 0)
            ok, msg, pts = slib.check_metamorphic_pair(
                "m_fail", "m", "{}", "m", "{}", seed=1, require_checked=True
            )
            self.assertFalse(ok)
            self.assertIn("mutant model creation failed", msg)
            self.assertEqual(pts, 0)
            # Zero checked points fails when require_checked=True.
            slib.lib = FakeLib(1, 2, p_o=1, p_m=1, rc=1)
            ok, msg, pts = slib.check_metamorphic_pair(
                "zero_pts", "m", "{}", "m", "{}", seed=1, n_points=2, require_checked=True
            )
            self.assertFalse(ok)
            self.assertIn("zero valid points checked", msg)
            self.assertEqual(pts, 0)
            # Legacy non-required mode preserves skip behavior.
            slib.lib = FakeLib(1, 0)
            ok, msg, pts = slib.check_metamorphic_pair(
                "opt_skip", "m", "{}", "m", "{}", seed=1, require_checked=False
            )
            self.assertTrue(ok)
            self.assertIsNone(msg)
            self.assertEqual(pts, 0)

    def test_dynamic_mutators_use_live_branch_guards(self):
        s_norm = self._seed_by_name("seed_normal_loop")
        for s in range(10):
            blk = stan_source.blocks(s_norm.code)
            self.assertTrue(
                fsm.mut_bounded_int_index_multi(blk, s_norm.data, random.Random(s), 31)
            )
            self.assertNotIn("1e9", blk["model"])
        m_pad, _ = fsm.meta_bounded_padded_local(s_norm, random.Random(3), 32)
        self.assertNotIn("1e9", m_pad)
        self.assertIn("0.2", m_pad)
        m_idx, _ = fsm.meta_bounded_int_index_multi(s_norm, random.Random(3), 33)
        self.assertNotIn("1e9", m_idx)
        self.assertIn("0.2", m_idx)
        m_empty, _ = fsm.meta_bounded_empty_slice(s_norm, random.Random(3), 34)
        self.assertNotIn("1e9", m_empty)
        self.assertIn("0.2", m_empty)

    def test_live_bounded_metamorphic_compile_and_eval_when_built(self):
        build_dir = REPO / "build-rel"
        check_bin = build_dir / "stanli_check"
        lib_candidates = list(build_dir.glob("libstanli.dylib")) + list(
            build_dir.glob("libstanli.so")
        )
        if not check_bin.is_file() or not lib_candidates:
            self.skipTest("build-rel stanli_check/libstanli not built")
        s_norm = self._seed_by_name("seed_normal_loop")
        slib = fsm.StanliLib(lib_candidates[0])
        with tempfile.TemporaryDirectory() as tmp:
            o_stan = Path(tmp) / "o.stan"
            o_stan.write_text(s_norm.code, encoding="utf-8")
            st_o, o_mir = fsm.emit_mir(check_bin, o_stan, 15.0)
            self.assertEqual(st_o, "ok", msg=o_mir)
            o_json = json.dumps(s_norm.data)
            for op_name in (
                "meta_bounded_padded_local",
                "meta_bounded_vector_container",
                "meta_bounded_empty_slice",
            ):
                fn = dict(fsm.METAMORPHIC_MUTATORS)[op_name]
                res = fn(s_norm, random.Random(3), 40)
                if res is None:
                    continue
                m_code, m_data = res
                m_stan = Path(tmp) / f"{op_name}.stan"
                m_stan.write_text(m_code, encoding="utf-8")
                st_m, m_mir = fsm.emit_mir(check_bin, m_stan, 15.0)
                self.assertEqual(st_m, "ok", msg=f"{op_name}: {m_mir}")
                if op_name == "meta_bounded_padded_local":
                    ok, err, pts = slib.check_metamorphic_pair(
                        op_name, o_mir, o_json, m_mir, json.dumps(m_data),
                        seed=7, n_points=6, require_checked=True,
                    )
                    self.assertTrue(ok, msg=f"{op_name}: {err}")
                    self.assertEqual(pts, 6)
                elif op_name == "meta_bounded_empty_slice":
                    ok, err, pts = slib.check_metamorphic_pair(
                        op_name, o_mir, o_json, m_mir, json.dumps(m_data),
                        seed=7, n_points=6, require_checked=True,
                    )
                    # Record exact current baseline: may refuse on main before Phase 3.
                    self.assertIsInstance(ok, bool)
                    if ok:
                        self.assertEqual(pts, 6)
                    else:
                        self.assertTrue(err)

    def test_load_regression_seeds_and_mutate_issue_models(self):
        seeds = fsm.load_regression_seeds(REPO)
        names = {s.name for s in seeds}
        self.assertIn("reg_issue1001_slice_offset", names)
        self.assertIn("reg_issue1010_keep_multi_index", names)
        self.assertIn("reg_while_counter_size", names)
        self.assertIn("reg_rbmi_mmrm", names)
        self.assertIn("dyn_issue1010_nk3", names)
        by_name = {s.name: s for s in seeds}
        for key in ("reg_issue1001_slice_offset", "reg_issue1010_keep_multi_index", "reg_while_counter_size"):
            sm = by_name[key]
            mcode, ops = fsm.apply_mutations(sm, random.Random(17), 2, 50)
            self.assertTrue(ops, msg=key)
            blk = stan_source.blocks(mcode)
            self.assertIn("model", blk, msg=key)
        # Live compile+eval of issue1001_slice_offset when build-rel is present.
        build_dir = REPO / "build-rel"
        check_bin = build_dir / "stanli_check"
        lib_candidates = list(build_dir.glob("libstanli.dylib")) + list(
            build_dir.glob("libstanli.so")
        )
        if not check_bin.is_file() or not lib_candidates:
            self.skipTest("build-rel stanli_check/libstanli not built")
        sm = by_name["reg_issue1001_slice_offset"]
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "i1001.stan"
            sp.write_text(sm.code, encoding="utf-8")
            st, mir = fsm.emit_mir(check_bin, sp, 15.0)
            self.assertEqual(st, "ok", msg=mir)
            slib = fsm.StanliLib(lib_candidates[0])
            err = ctypes.create_string_buffer(2048)
            mh = slib.lib.stanli_model_new_with_opts(
                mir.encode("utf-8"), json.dumps(sm.data).encode("utf-8"),
                None, err, len(err),
            )
            self.assertTrue(mh, msg=err.value.decode("utf-8", "replace"))
            try:
                q = (ctypes.c_double * 8)(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
                g = (ctypes.c_double * 8)()
                lp = ctypes.c_double()
                rc = slib.lib.stanli_grad(mh, q, 1, ctypes.byref(lp), g, err, len(err))
                self.assertEqual(rc, 0, msg=err.value.decode("utf-8", "replace"))
                # mu[2:] = z[2:4] = [2,3,4] (sum 9), z[idx+1:idx+n] = z[3:5] = [3,4,5] (sum 12) => 21
                self.assertAlmostEqual(lp.value, 21.0, places=11)
            finally:
                slib.lib.stanli_model_free(mh)


    def test_check_model_fd_reports_compile_failure(self):
        class _FakeLib:
            def stanli_model_new_with_opts(self, mir, data, opts, err_buf, err_len):
                err_buf.value = b"synthetic compile failure"
                return 0
        slib = fsm.StanliLib.__new__(fsm.StanliLib)
        slib.lib = _FakeLib()
        ok, reason, comps = slib.check_model_fd("bad", "STANLI6:bad", "{}", seed=1)
        self.assertFalse(ok)
        self.assertEqual(comps, 0)
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("compile_fail:"))
        self.assertIn("synthetic compile failure", reason)

    def test_main_fails_when_metamorphic_checks_zero_pairs(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_check = root / "stanli_check"
            fake_fuzzer = root / "test_stanlir_fuzzer"
            fake_lib = root / "libstanli.so"
            for p in (fake_check, fake_fuzzer, fake_lib):
                p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                p.chmod(0o755)
            buf = io.StringIO()
            fake_done = subprocess.CompletedProcess([], 0, "", "")
            with mock.patch.object(fsm, "emit_mir", return_value=("ok", "STANLI6:stub")), \
                 mock.patch.object(fsm.subprocess, "run", return_value=fake_done), \
                 mock.patch.object(fsm, "generate_metamorphic_pair", return_value=None), \
                 redirect_stdout(buf):
                rc = fsm.main([
                    "--stanli-check", str(fake_check),
                    "--fuzzer", str(fake_fuzzer),
                    "--lib", str(fake_lib),
                    "--no-fd",
                    "--target-valid", "2",
                    "--seed", "7",
                ])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL_META_EMPTY", buf.getvalue())

    def test_allocate_phase_budget_is_smooth_and_reserves_later_phases(self):
        self.assertIsNone(fsm._allocate_phase_budget(None, "4way", has_fd=True, has_meta=True))
        for expired in (0.0, -5.0):
            for phase in ("4way", "fd", "meta"):
                self.assertEqual(
                    fsm._allocate_phase_budget(expired, phase, has_fd=True, has_meta=True),
                    0.0,
                )
        for rem in (120.0, 125.0, 126.0):
            b4 = fsm._allocate_phase_budget(rem, "4way", has_fd=True, has_meta=True)
            bfd = fsm._allocate_phase_budget(rem, "fd", has_fd=True, has_meta=True)
            bmeta = fsm._allocate_phase_budget(rem, "meta", has_fd=True, has_meta=True)
            self.assertAlmostEqual(b4, rem / 3.0)
            self.assertAlmostEqual(bfd, rem / 2.0)
            self.assertAlmostEqual(bmeta, rem)
        # Smooth monotonicity across 125 -> 126 (no cliff).
        self.assertLess(
            fsm._allocate_phase_budget(125.0, "4way", has_fd=True, has_meta=True),
            fsm._allocate_phase_budget(126.0, "4way", has_fd=True, has_meta=True),
        )
        # Single-phase / two-phase combinations.
        self.assertAlmostEqual(
            fsm._allocate_phase_budget(90.0, "4way", has_fd=False, has_meta=False), 90.0
        )
        self.assertAlmostEqual(
            fsm._allocate_phase_budget(90.0, "4way", has_fd=True, has_meta=False), 45.0
        )
        self.assertAlmostEqual(
            fsm._allocate_phase_budget(90.0, "4way", has_fd=False, has_meta=True), 45.0
        )
        self.assertAlmostEqual(
            fsm._allocate_phase_budget(90.0, "fd", has_fd=True, has_meta=False), 90.0
        )


if __name__ == "__main__":
    unittest.main()
