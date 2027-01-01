#!/usr/bin/env python3
"""The evaluation points agree bit for bit in C++, Python and JavaScript.

stanli_check and ref_driver compute the points with eval_point in
tools/check_protocol.hpp. tools/check_status.py (and tools/hp/contract.py
through it) and tools/check_protocol.cjs, which tools/wasm_check.cjs uses,
compute them again. A copy that drifts by one ULP would evaluate the model
somewhere else and compare against references that were recorded at a
different point.

WasmCheckDriver runs tools/wasm_check.cjs against a stub of stanli.js,
so it needs node but no WASM build: it checks that the driver speaks
stanli_check's protocol, --points framing included, which is what lets
tools/verify_refs.py replay a model with one compile instead of four.

Usage: tests/test_check_protocol.py [POINTS_BINARY]. POINTS_BINARY is
tests/check_protocol_points.cpp built by CMake. Without it the test
compiles that file with $CXX (or c++) and -ffp-contract=off, as stanli is
built. The C++ and JavaScript legs each skip, with a reason, when there is
no compiler or no node, unless STANLI_REQUIRE_CXX or STANLI_REQUIRE_NODE is
set, as the CI static checks set them.
"""
import json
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

WASM_CHECK = ROOT / "tools" / "wasm_check.cjs"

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


# A stand-in for build-wasm/stanli.js: the C ABI calls that wasm_check.cjs
# makes, over a bump allocator. The model has three parameters; lp is their
# sum and the gradient is 2q. Evaluation throws a two-line message where
# q[0] < 0 (point 1). The write_array row is [q[0], rng], where rng counts
# up from the last stanli_wa_seed. At exit it writes what it saw to
# $STUB_LOG, including the size of every _malloc and the number of column
# name queries.
STUB_MODULE = r"""
"use strict";
const fs = require("fs");
module.exports = function createStanli() {
  const heap = new Float64Array(1 << 16);
  const strings = new Map();
  const live = new Set();
  let top = 8, rng = 0, model = null;
  const log = { mir: null, seeds: 0, model_freed: false, models: 0,
                malloc_sizes: [], column_name_calls: 0 };
  const malloc = (n) => {
    log.malloc_sizes.push(n);
    const p = top;
    top += Math.ceil(Math.max(n, 8) / 8) * 8;
    live.add(p);
    return p;
  };
  const str = (s) => { const p = malloc(s.length + 1); strings.set(p, s); return p; };
  const emptyPtr = str("");
  live.delete(emptyPtr);
  process.on("exit", () => {
    log.live_allocations = live.size;
    fs.writeFileSync(process.env.STUB_LOG, JSON.stringify(log));
  });
  const M = {
    ENV: {},
    HEAPF64: heap,
    _malloc: malloc,
    _free: (p) => { if (!live.delete(p)) throw new Error("double free " + p); },
    stringToNewUTF8: str,
    UTF8ToString: (p) => strings.get(p) || "",
    _stanli_model_new_with_opts: (mirPtr, dataPtr, flags, errPtr) => {
      log.mir = strings.get(mirPtr);
      if (log.mir.includes("BADMODEL")) {
        strings.set(errPtr, "bad model\nsecond line\n");
        return 0;
      }
      ++log.models;
      return (model = 4096);
    },
    _stanli_model_free: (m) => {
      if (m !== model || log.model_freed) throw new Error("bad model free");
      log.model_freed = true;
    },
    _stanli_wa_n_columns: () => 2n,
    _stanli_wa_column_name: (m, i) => {
      ++log.column_name_calls;
      const p = str(["a", "b"][Number(i)]);
      live.delete(p);
      return p;
    },
    _stanli_n_unconstrained: () => 3n,
    _stanli_grad: (m, q, jac, lp, grad, err) => {
      if (heap[q / 8] < 0) {
        strings.set(err, "boom\nsecond line\n");
        heap[lp / 8] = -Infinity;
        return 2;
      }
      let sum = 0;
      for (let i = 0; i < 3; ++i) {
        sum += heap[q / 8 + i];
        heap[grad / 8 + i] = 2 * heap[q / 8 + i];
      }
      heap[lp / 8] = sum;
      return 0;
    },
    _stanli_wa_seed: (m, seed) => { ++log.seeds; rng = seed; },
    _stanli_wa_row: (m, q, out) => {
      heap[out / 8] = heap[q / 8];
      heap[out / 8 + 1] = rng++;
      return 0;
    },
  };
  return Promise.resolve(M);
};
"""

# A stand-in for the native stanli_check --emit-mir: records its argv.
STUB_CHECK = """#!/bin/sh
printf '%s\\n' "$@" > "$STUB_ARGV"
echo "MIR from stanli_check"
"""


class VerifyRefsGuard(unittest.TestCase):
    def test_verify_refs_rejects_internal_error_even_when_class_matches(self):
        import verify_refs
        pt = {"error": "runtime_error", "message": "domain failure"}
        ran = (
            subprocess.CompletedProcess([], 0, "", ""),
            check_status.CheckStatus(
                compile={"record": "compile", "ok": True},
                points={0: {"record": "point", "point": 0, "ok": False,
                            "error": "runtime_error",
                            "message": "internal error: invariant violated"}},
            ),
        )
        verdict, *_ = verify_refs.check_point(
            "m", pathlib.Path("m.stan"), pathlib.Path("m.json"),
            pathlib.Path("stanli_check"), point=0, pt=pt,
            timeout=30.0, no_wa=True, ran=ran)
        self.assertEqual(verdict, "REJECT_CLASS_MISMATCH")


class WasmCheckDriver(unittest.TestCase):
    """tools/wasm_check.cjs against a stub stanli.js."""

    def setUp(self):
        self.node = shutil.which("node")
        if self.node is None:
            missing("node is not installed: wasm_check.cjs not run",
                    "STANLI_REQUIRE_NODE")
        self.work = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        (self.work / "stanli.js").write_text(STUB_MODULE)
        check = self.work / "stanli_check"
        check.write_text(STUB_CHECK)
        check.chmod(0o755)
        self.model = self.work / "m.stan"
        self.model.write_text("// not read by the stub\n")
        self.data = self.work / "d.json"
        self.data.write_text("{}")
        # Tests that do not test the native compiler read MIR from a file,
        # since Windows cannot start the shell script that stands in for
        # stanli_check.
        self.mir = self.work / "m.mir"
        self.mir.write_text("MIR from the file")
        self.env = {**os.environ,
                    "STANLI_WASM_MODULE": str(self.work / "stanli.js"),
                    "STANLI_CHECK": str(check),
                    "STUB_LOG": str(self.work / "log.json"),
                    "STUB_ARGV": str(self.work / "argv.txt")}

    def run_driver(self, *args):
        """(process, status, stub log, stanli_check argv or None)."""
        for name in ("log.json", "argv.txt", "status.json"):
            (self.work / name).unlink(missing_ok=True)
        status_path = self.work / "status.json"
        proc = subprocess.run(
            [self.node, str(WASM_CHECK), str(self.model), str(self.data),
             *map(str, args), "--status-json", str(status_path)],
            env=self.env, capture_output=True, text=True, timeout=60)
        log = self.work / "log.json"
        argv = self.work / "argv.txt"
        return (proc,
                check_status.read(status_path) if status_path.exists()
                else None,
                json.loads(log.read_text()) if log.exists() else None,
                argv.read_text().splitlines() if argv.exists() else None)

    def assert_released(self, log):
        self.assertEqual(log["live_allocations"], 0)
        self.assertEqual(log["model_freed"], log["models"] == 1)

    def test_points_read_as_separate_point_runs(self):
        proc, status, log, _ = self.run_driver("--mir", self.mir,
                                               "--points", "0,1,2",
                                               "--wa-values")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # With --status-json, stdout carries only model print() output.
        self.assertEqual(proc.stdout, "")
        self.assertTrue(status.compile["ok"])
        self.assertEqual(set(status.points), {0, 1, 2})
        self.assertEqual(log["models"], 1)
        self.assert_released(log)
        # Point 1 threw: raw message preserved in JSONL.
        self.assertFalse(status.points[1]["ok"])
        self.assertEqual(status.points[1]["message"], "boom\nsecond line\n")
        # The other points reseed write_array, so they draw what a run of
        # their own draws.
        self.assertEqual(log["seeds"], 2)
        q0 = [check_status.eval_point(i, 0) for i in range(3)]
        self.assertEqual(
            [float(x) for x in status.point_lp_grad(0)],
            [sum(q0), *[2.0 * x for x in q0]])
        for k in (0, 1, 2):
            single, single_status, _, _ = self.run_driver(
                "--mir", self.mir, "--point", k, "--wa-values")
            self.assertEqual(single.stdout, "", f"point {k}")
            self.assertEqual(single.returncode, 1 if k == 1 else 0)
            self.assertEqual(single_status.points[k], status.points[k])
        self.assertEqual(status.point_wa(0), (["a", "b"], ["0.1", "1234"]))
        self.assertEqual(status.point_wa(2), (["a", "b"], ["0", "1234"]))

    def test_write_array_runs_only_under_wa_values(self):
        # write_array dominates a --no-wa replay's time in WASM.
        proc, status, log, _ = self.run_driver("--mir", self.mir,
                                               "--points", "0,2")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertEqual(log["seeds"], 0)
        self.assertNotIn("write_array", status.points[0])
        self.assertNotIn("wa", status.points[0])

    def test_gradient_only_runs_skip_write_array_buffers(self):
        # The stub has two write_array columns, so the row buffer is 16
        # bytes; nothing else the driver allocates has that size.
        wa_bytes = 8 * 2
        proc, _, log, _ = self.run_driver("--mir", self.mir,
                                          "--points", "0,2")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn(wa_bytes, log["malloc_sizes"])
        self.assertEqual(log["column_name_calls"], 0)
        self.assert_released(log)
        proc, _, log, _ = self.run_driver("--mir", self.mir,
                                          "--points", "0,2", "--wa-values")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(log["malloc_sizes"].count(wa_bytes), 1)
        self.assertEqual(log["column_name_calls"], 2)
        self.assert_released(log)

    def test_mir_is_read_and_nothing_compiles(self):
        proc, status, log, argv = self.run_driver("--mir", self.mir)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIsNone(argv)
        self.assertEqual(log["mir"], "MIR from the file")

    def test_a_missing_mir_file_fails_to_compile(self):
        proc, status, log, argv = self.run_driver(
            "--mir", self.work / "missing.mir")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stdout, "")
        self.assertIsNone(argv)
        self.assertEqual(status.compile["stage"], "stanc")
        self.assertIn("cannot read MIR", status.compile["message"])

    @unittest.skipIf(os.name == "nt", "the stub stanli_check is a sh script")
    def test_passes_go_to_the_native_compiler(self):
        proc, _, log, argv = self.run_driver("--passes", "none")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(argv, ["--emit-mir", str(self.model),
                                "--passes", "none"])
        self.assertEqual(log["mir"], "MIR from stanli_check\n")

    def test_bad_arguments_exit_2_before_any_work(self):
        for args in (["--bogus"], ["--points", "0,,1"], ["--points", "-1"],
                     ["--point", "x"], ["--mir"],
                     # Too large for a C++ int, or for a double to hold
                     # exactly: each would evaluate some other point.
                     ["--point", "2147483648"],
                     ["--point", "9007199254740993"],
                     ["--point", "1" * 310],
                     ["--points", "0,2147483648"],
                     ["--points", "9007199254740993"],
                     ["--points", "1," + "9" * 310],
                     ["--mir", "a.mir", "--passes", "none"]):
            proc, status, log, argv = self.run_driver(*args)
            self.assertEqual(proc.returncode, 2, args)
            self.assertEqual(proc.stdout, "", args)
            self.assertIsNone(status, args)
            self.assertIsNone(log, args)
            self.assertIsNone(argv, args)

    def test_the_largest_int_point_is_accepted(self):
        proc, status, _, _ = self.run_driver("--mir", self.mir,
                                             "--point", "2147483647")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(set(status.points), {2147483647})
        proc, status, _, _ = self.run_driver("--mir", self.mir,
                                             "--points", "0,2147483647")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(set(status.points), {0, 2147483647})

    def test_compile_failure_is_one_line(self):
        mir = self.work / "bad.mir"
        mir.write_text("BADMODEL")
        proc, status, log, _ = self.run_driver("--mir", mir, "--points", "0")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stdout, "")
        self.assertFalse(status.compile["ok"])
        self.assertEqual(status.compile["message"], "bad model\nsecond line\n")
        self.assert_released(log)
        # Human stdout mode (without --status-json) keeps one-line output.
        human = subprocess.run(
            [self.node, str(WASM_CHECK), str(self.model), str(self.data),
             "--mir", str(mir), "--point", "0"],
            env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(human.stdout, "COMPILE_FAIL bad model\n")

    def test_columns(self):
        proc, _, log, _ = self.run_driver("--mir", self.mir, "--columns")
        self.assertEqual((proc.returncode, proc.stdout), (0, "a,b\n"))
        self.assert_released(log)



if __name__ == "__main__":
    unittest.main()
