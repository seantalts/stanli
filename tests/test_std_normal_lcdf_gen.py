"""Check generated std_normal_lcdf C++ header and Stan stdlib file.

Needs only the Python standard library, so it runs in the static checks.
"""
import contextlib
import importlib.util
import io
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_generator():
    path = ROOT / "tools/stdlib_emit/gen_std_normal_lcdf.py"
    spec = importlib.util.spec_from_file_location("gen_std_normal_lcdf", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load_generator()


class StdNormalLcdfGenTest(unittest.TestCase):
    def test_generated_files_are_up_to_date(self):
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/stdlib_emit/gen_std_normal_lcdf.py"),
                "--check",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_constants_match_ieee754_double(self):
        self.assertEqual(float(gen.LOG_HALF), math.log(0.5))
        self.assertEqual(float(gen.INV_SQRT_PI), 1.0 / math.sqrt(math.pi))
        self.assertEqual(
            float(gen.TWO_INV_SQRT_PI), 2.0 / math.sqrt(math.pi)
        )
        self.assertEqual(float(gen.LOG_DBL_MAX), math.log(sys.float_info.max))

    def test_check_detects_drift_and_write_restores(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            self.assertEqual(gen.main(["--write", "--root", str(tmp)]), 0)
            self.assertEqual(gen.main(["--check", "--root", str(tmp)]), 0)

            for rel in (gen.CPP_PATH, gen.STAN_PATH):
                path = tmp / rel
                orig = path.read_text(encoding="utf-8")
                path.write_text(
                    orig.replace(gen.AS_P, "0.3275912", 1),
                    encoding="utf-8",
                )
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc = gen.main(["--check", "--root", str(tmp)])
                self.assertEqual(rc, 1)
                self.assertIn(rel, err.getvalue())
                self.assertIn("out of date", err.getvalue())
                self.assertEqual(gen.main(["--write", "--root", str(tmp)]), 0)
                self.assertEqual(path.read_text(encoding="utf-8"), orig)

            missing = tmp / gen.CPP_PATH
            missing.unlink()
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = gen.main(["--check", "--root", str(tmp)])
            self.assertEqual(rc, 1)
            self.assertIn("missing", err.getvalue())

    def test_both_targets_contain_all_coefficients_and_thresholds(self):
        cpp = gen.render_cpp()
        stan = gen.render_stan()
        shared = list(gen.CODY_P) + list(gen.CODY_Q) + list(gen.AS_COEFFS)
        shared += [gen.AS_P, gen.FAR_TAIL_THRESHOLD, gen.COMMON_LO]
        shared += [gen.COMMON_HI, gen.UPPER_TAIL_THRESHOLD]
        shared += [gen.CORRECTION_GUARD]
        shared += list(gen.ASYMPTOTIC_COEFFS)
        for bound, coeffs in gen.CUBIC_CORRECTIONS:
            if bound is not None:
                shared.append(bound)
            shared.extend(coeffs)
        for bound, center, coeffs in gen.TAYLOR_PIECES:
            shared.extend((bound, center))
            shared.extend(coeffs)
        for token in shared:
            with self.subTest(token=token):
                # Subsequent negative terms emit "- <mag>" with a space.
                mag = token.lstrip("-")
                self.assertIn(mag, cpp)
                self.assertIn(mag, stan)


if __name__ == "__main__":
    unittest.main()
