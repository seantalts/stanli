#!/usr/bin/env python3
"""Single-source consistency tests for tools/numerical_gates.py and its consumers."""
import importlib.util
import pathlib
import subprocess
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = str(REPO / "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import corpus  # noqa: E402
import numerical_gates as ng  # noqa: E402
import testing_table  # noqa: E402
import verify_refs  # noqa: E402


def _load_hp_report():
    """Load tools/hp/report.py without leaving tools/hp on global sys.path."""
    saved_path = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location(
            "hp_report_under_test", REPO / "tools" / "hp" / "report.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = saved_path


class NumericalGatesRegistryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hp_report = _load_hp_report()

    def test_consumers_share_single_source_objects(self):
        self.assertIs(verify_refs.ILL_CONDITIONED, ng.ILL_CONDITIONED)
        self.assertEqual(verify_refs.ILL_CONDITIONED_GATE, ng.ILL_CONDITIONED_GATE)
        self.assertIs(verify_refs.ILL_CONDITIONED_LP_GATE, ng.ILL_CONDITIONED_LP_GATE)
        self.assertIs(verify_refs.MISMATCH_OUTPUTS, ng.MISMATCH_OUTPUTS)
        self.assertIs(verify_refs.Mismatch, ng.Mismatch)
        self.assertIs(corpus.NOTES, ng.NOTES)
        self.assertIs(self.hp_report.DIAGNOSIS, ng.HP_DIAGNOSIS)
        self.assertIs(self.hp_report.EXCLUDED, ng.HP_EXCLUDED)

    def test_every_exception_entry_is_nonempty_and_consistent(self):
        self.assertTrue(ng.EXCEPTIONS)
        for model, exc in ng.EXCEPTIONS.items():
            with self.subTest(model=model):
                has_any = any((
                    exc.bench_gate is not None,
                    exc.ill_conditioned is not None,
                    exc.ill_conditioned_lp_gate is not None,
                    exc.mismatch is not None,
                    exc.corpus_note is not None,
                    exc.hp_diagnosis is not None,
                    bool(exc.hp_excluded),
                ))
                self.assertTrue(has_any, f"{model} has an empty ModelException")
                if exc.bench_gate is not None:
                    self.assertGreater(exc.bench_gate.limit, 0.0)
                    self.assertTrue(exc.bench_gate.reason)
                if exc.mismatch is not None:
                    self.assertTrue(exc.mismatch.indices)
                    self.assertTrue(exc.mismatch.reason)
                    self.assertGreaterEqual(exc.mismatch.floor, 0.0)

    def test_ill_conditioned_lp_gate_requires_ill_conditioned(self):
        self.assertLessEqual(set(ng.ILL_CONDITIONED_LP_GATE), set(ng.ILL_CONDITIONED))
        with self.assertRaises(ValueError):
            ng.ModelException(ill_conditioned_lp_gate=5e-8)

    def test_derived_views_match_exceptions(self):
        self.assertEqual(
            ng.GATES,
            {m: e.bench_gate for m, e in ng.EXCEPTIONS.items() if e.bench_gate is not None},
        )
        self.assertEqual(
            ng.ILL_CONDITIONED,
            {m: e.ill_conditioned for m, e in ng.EXCEPTIONS.items() if e.ill_conditioned is not None},
        )
        self.assertEqual(
            ng.ILL_CONDITIONED_LP_GATE,
            {m: e.ill_conditioned_lp_gate for m, e in ng.EXCEPTIONS.items() if e.ill_conditioned_lp_gate is not None},
        )
        self.assertEqual(
            ng.MISMATCH_OUTPUTS,
            {m: e.mismatch for m, e in ng.EXCEPTIONS.items() if e.mismatch is not None},
        )
        self.assertEqual(
            ng.NOTES,
            {m: e.corpus_note for m, e in ng.EXCEPTIONS.items() if e.corpus_note is not None},
        )
        self.assertEqual(
            ng.HP_DIAGNOSIS,
            {m: e.hp_diagnosis for m, e in ng.EXCEPTIONS.items() if e.hp_diagnosis is not None},
        )
        self.assertEqual(
            ng.HP_EXCLUDED,
            {(m, pt, k): r for m, e in ng.EXCEPTIONS.items() for pt, k, r in e.hp_excluded},
        )

    def test_thresholds_strictly_preserved(self):
        self.assertEqual((ng.DEFAULT.limit, ng.DEFAULT.lp_only), (1e-9, False))
        self.assertEqual(ng.ILL_CONDITIONED_GATE, 1.5e-6)
        self.assertEqual(ng.ILL_CONDITIONED_LP_GATE, {"examplemodels_gp_fit_multi_output": 5e-8})
        self.assertEqual(
            {m: (g.limit, g.lp_only) for m, g in ng.GATES.items()},
            {
                "kronecker_gp": (1e-9, True),
                "stanguide_ode_adjoint": (1e-9, True),
                "examplemodels_gp_fit_multi_output": (3e-7, True),
                "cm_ddm": (1.6e-4, True),
                "examplemodels_dlm_fx_equicorr": (1e-8, True),
                "examplemodels_dlm_fx_factor": (2e-5, True),
                "nn_rbm1bJ100": (1e-8, False),
                "epinow2_estimate_secondary": (2e-7, False),
                "brms_gp": (1.5e-6, False),
                "brms_gp_by_gr": (1.5e-6, False),
                "brms_gp_expquad": (1.5e-6, False),
            },
        )
        self.assertEqual(
            {m: (mm.indices, mm.floor, mm.limits)
             for m, mm in ng.MISMATCH_OUTPUTS.items()},
            {
                "kronecker_gp": ((1, 2), 4.0 * 8.2e-3, {}),
                "stanguide_ode_adjoint": ((1, 2, 5), 0.0, {}),
                "cm_ddm": ((0, 1, 2, 3, 4, 5, 6, 7, 8), 0.0,
                           {0: 2.5e-7, 1: 1e-5, 2: 1e-5, 3: 1e-5, 5: 1e-5,
                            7: 1e-5, 8: 1e-5}),
            },
        )

    def test_testing_table_and_hp_report_match_registry(self):
        self.assertEqual(
            ng.floored_models(),
            frozenset(ng.ILL_CONDITIONED) | frozenset(ng.MISMATCH_OUTPUTS),
        )
        self.assertEqual(
            testing_table.stats()["testing_floored_models"],
            str(len(ng.floored_models())),
        )
        # hp/report classifies ILL_CONDITIONED models using numerical_gates.
        sample = {
            "brms_gp_expquad": {
                "model": "brms_gp_expquad",
                "n": 1,
                "points": {
                    "0": {
                        "arms": {
                            "cmdstan": {"lp": 1e-15, "grad": 1e-7},
                            "default": {"lp": 1e-15, "grad": 1e-7},
                        },
                        "method": "fd",
                    }
                },
            }
        }
        row = self.hp_report.summarize(sample)["brms_gp_expquad"]
        self.assertEqual(row["validity"], "ill_conditioned")

    def test_hp_report_excludes_kronecker_gp_point_2_grad_only(self):
        sample = {
            "kronecker_gp": {
                "model": "kronecker_gp",
                "n": 2,
                "points": {
                    "0": {
                        "arms": {
                            "cmdstan": {"lp": 1e-15, "grad": 1e-14},
                            "default": {"lp": 1e-15, "grad": 2e-14},
                        },
                        "method": "fd",
                    },
                    "2": {
                        "arms": {
                            "cmdstan": {"lp": 3e-15, "grad": 0.9},
                            "default": {"lp": 4e-15, "grad": 0.8},
                        },
                        "method": "fd",
                    },
                },
            }
        }
        row = self.hp_report.summarize(sample)["kronecker_gp"]
        # Point 2 grad is excluded, so max grad stays at point 0.
        self.assertEqual(row["cmdstan", "grad"], 1e-14)
        self.assertEqual(row["default", "grad"], 2e-14)
        # Point 2 lp is still scored.
        self.assertEqual(row["cmdstan", "lp"], 3e-15)
        self.assertEqual(row["default", "lp"], 4e-15)
        self.assertEqual(row["validity"], "valid")

    def test_hp_report_package_import_does_not_mutate_sys_path(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; before = list(sys.path); "
                "import tools.hp.report as r; "
                "assert sys.path == before, (before, sys.path); "
                "assert 'kronecker_gp' in r.DIAGNOSIS",
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
