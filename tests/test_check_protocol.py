#!/usr/bin/env python3
"""The evaluation points agree bit for bit in C++, Python and JavaScript.

stanli_check and ref_driver compute the points with eval_point in
tools/check_protocol.hpp. tools/check_status.py (and tools/hp/contract.py
through it) and tools/check_protocol.cjs, which tools/wasm_check.cjs uses,
compute them again. A copy that drifts by one ULP would evaluate the model
somewhere else and compare against references that were recorded at a
different point.

Usage: tests/test_check_protocol.py [POINTS_BINARY]. POINTS_BINARY is
tests/check_protocol_points.cpp built by CMake. Without it the test
compiles that file with $CXX (or c++) and -ffp-contract=off, as stanli is
built. The C++ and JavaScript legs each skip, with a reason, when there is
no compiler or no node, unless STANLI_REQUIRE_CXX or STANLI_REQUIRE_NODE is
set, as the CI static checks set them.
"""
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "hp"))
import check_status  # noqa: E402
import contract  # noqa: E402

# Every index below 512, which covers all residues of the small moduli in
# points 0 and 1, and large indices that reach the high bits of the hash.
INDICES = [*range(512), 1000, 4095, 65537, 2**31 - 1, 2**31, 2**32 + 7,
           2**40 + 3, 2**53 - 1]
VARIANTS = range(5)
PAIRS = [(v, i) for v in VARIANTS for i in INDICES]

JS = r"""
const { evalPoint } = require(process.argv[1]);
const pairs = JSON.parse(require("fs").readFileSync(0, "utf8"));
const view = new DataView(new ArrayBuffer(8));
const out = [];
for (const [v, i] of pairs) {
  view.setFloat64(0, evalPoint(i, v));
  out.push(`${v} ${i} ${view.getBigUint64(0).toString(16).padStart(16, "0")}`);
}
console.log(out.join("\n"));
"""

if __name__ == "__main__" and len(sys.argv) > 1 \
        and not sys.argv[1].startswith("-"):
    POINTS_BINARY = pathlib.Path(sys.argv.pop(1)).resolve()
else:
    POINTS_BINARY = None


def missing(what, variable):
    """Skip a leg whose tool is missing, or fail when CI requires it."""
    if os.environ.get(variable):
        raise AssertionError(f"{what}, and {variable} is set")
    raise unittest.SkipTest(what)


def bits(x):
    return "%016x" % struct.unpack("<Q", struct.pack("<d", x))[0]


def python_lines(point):
    return [f"{v} {i} {bits(point(i, v))}" for v, i in PAIRS]


def compile_points(work):
    cxx = os.environ.get("CXX") or shutil.which("c++")
    if not cxx:
        return None
    exe = pathlib.Path(work) / "check_protocol_points"
    subprocess.run([cxx, "-std=c++17", "-O2", "-ffp-contract=off",
                    str(ROOT / "tests" / "check_protocol_points.cpp"),
                    "-o", str(exe)], check=True)
    return exe


class EvalPointParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.want = python_lines(check_status.eval_point)

    def assert_same(self, got, language):
        self.assertEqual(len(got), len(self.want), language)
        for g, w in zip(got, self.want):
            self.assertEqual(g, w, f"{language} differs from Python")

    def test_python_copies_agree(self):
        self.assertIs(contract.point_value, check_status.eval_point)
        self.assert_same(python_lines(contract.point_value), "hp/contract")

    def test_known_values(self):
        # Printed by stanli_check with %.17g (see tests/test_hp_oracle.py).
        self.assertEqual(check_status.eval_point(0, 3), 1.1499324246409279)
        self.assertEqual(check_status.eval_point(1000, 4),
                         0.28787510605601696)
        self.assertEqual(check_status.eval_point(4, 0),
                         0.1 + 0.05 * 4 - 0.15 * 1)

    def test_cpp_agrees(self):
        with tempfile.TemporaryDirectory() as work:
            exe = POINTS_BINARY or compile_points(work)
            if exe is None:
                missing("no C++ compiler: set CXX or pass the binary",
                        "STANLI_REQUIRE_CXX")
            stdin = "".join(f"{v} {i}\n" for v, i in PAIRS)
            out = subprocess.run([str(exe)], input=stdin, capture_output=True,
                                 text=True, check=True).stdout
        self.assert_same(out.splitlines(), "C++")

    def test_javascript_agrees(self):
        node = shutil.which("node")
        if node is None:
            missing("node is not installed: JavaScript leg not run",
                    "STANLI_REQUIRE_NODE")
        out = subprocess.run(
            [node, "-e", JS, str(ROOT / "tools" / "check_protocol.cjs")],
            input=str(PAIRS).replace("(", "[").replace(")", "]"),
            capture_output=True, text=True, check=True).stdout
        self.assert_same(out.splitlines(), "JavaScript")


class BuildOnce(unittest.TestCase):
    """build_once in tools/check_protocol.hpp, which stanli_check --points
    uses to build each executor once. No model makes that build throw, so
    the throwing path is exercised here directly."""

    def test_a_failed_build_rethrows_the_same_exception(self):
        with tempfile.TemporaryDirectory() as work:
            exe = POINTS_BINARY or compile_points(work)
            if exe is None:
                missing("no C++ compiler: set CXX or pass the binary",
                        "STANLI_REQUIRE_CXX")
            out = subprocess.run([str(exe), "--build-once"],
                                 capture_output=True, text=True,
                                 check=True).stdout
        self.assertEqual(out.splitlines(), [
            # The same class and message at every call, and one build.
            "domain_error bad build | second line calls=1",
            "domain_error bad build | second line calls=1",
            "domain_error bad build | second line calls=1",
            "value 7 same=1 calls=1",
            "value 7 same=1 calls=1",
            "value 7 same=1 calls=1",
        ])


if __name__ == "__main__":
    unittest.main()
