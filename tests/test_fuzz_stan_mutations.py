#!/usr/bin/env python3
"""Deterministic unit tests for tools/fuzz_stan_mutations.py."""
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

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

    def test_load_fixture_seeds(self):
        seeds = fsm.load_fixture_seeds(REPO / "tests" / "fixtures", max_seeds=10)
        self.assertGreater(len(seeds), 0)
        for s in seeds:
            self.assertTrue(s.name.startswith("fx_"))
            self.assertIsInstance(s.data, dict)


if __name__ == "__main__":
    unittest.main()
