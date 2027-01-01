"""Check generated GLM stdlib check helpers and distribution overloads.

Needs only the Python standard library, so it runs in the static checks.
"""
import contextlib
import importlib.util
import io
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_generator():
    path = ROOT / "tools/stdlib_emit/gen_glm_stdlib.py"
    spec = importlib.util.spec_from_file_location("gen_glm_stdlib", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load_generator()


class GlmStdlibGenTest(unittest.TestCase):
    def test_generated_files_are_up_to_date(self):
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/stdlib_emit/gen_glm_stdlib.py"),
                "--check",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_overload_counts_and_single_use_theta(self):
        nb2 = gen.render_nb2()
        binom = gen.render_binom()
        self.assertEqual(len(gen.NB2_OVERLOADS), 16)
        self.assertEqual(len(gen.BINOM_OVERLOADS), 8)
        self.assertEqual(nb2.count(f"real {gen.NB2_FN}("), 16)
        self.assertEqual(binom.count(f"real {gen.BINOM_FN}("), 8)
        self.assertEqual(nb2.count("vector[K] theta = "), 10)
        self.assertEqual(binom.count("theta = "), 7)
        self.assertEqual(nb2.count("neg_binomial_2_log_lupmf(y | "), 16)
        self.assertEqual(binom.count("binomial_logit_lupmf(n | N, "), 8)

    def test_shared_checks_are_not_duplicated(self):
        common = gen.render_common_checks()
        nb2 = gen.render_nb2()
        binom = gen.render_binom()
        for helper in (
            "glm_check_size",
            "glm_check_nonneg_int",
            "glm_check_finite_row",
        ):
            self.assertIn(f"void {helper}(", common)
            self.assertNotIn(f"void {helper}(", nb2)
            self.assertNotIn(f"void {helper}(", binom)
        for legacy in (
            "nbg_check_size",
            "nbg_check_nonneg_int",
            "nbg_check_finite_row",
            "blg_check_size",
            "blg_check_nonneg_int",
            "blg_check_finite_row",
        ):
            self.assertNotIn(legacy, common)
            self.assertNotIn(legacy, nb2)
            self.assertNotIn(legacy, binom)

    def test_check_detects_drift_and_write_restores(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            self.assertEqual(gen.main(["--write", "--root", str(tmp)]), 0)
            self.assertEqual(gen.main(["--check", "--root", str(tmp)]), 0)

            for rel in (gen.COMMON_CHECKS_PATH, gen.NB2_PATH, gen.BINOM_PATH):
                path = tmp / rel
                orig = path.read_text(encoding="utf-8")
                path.write_text(orig + "// drift\n", encoding="utf-8")
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc = gen.main(["--check", "--root", str(tmp)])
                self.assertEqual(rc, 1)
                self.assertIn(rel, err.getvalue())
                self.assertIn("out of date", err.getvalue())
                self.assertEqual(gen.main(["--write", "--root", str(tmp)]), 0)
                self.assertEqual(path.read_text(encoding="utf-8"), orig)

            missing = tmp / gen.COMMON_CHECKS_PATH
            missing.unlink()
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = gen.main(["--check", "--root", str(tmp)])
            self.assertEqual(rc, 1)
            self.assertIn("missing", err.getvalue())


if __name__ == "__main__":
    unittest.main()
