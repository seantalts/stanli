#!/usr/bin/env python3
"""Focused unit tests for tools/stdlib_emit/gen_stdlib.py.

Tests private helper parsing, guard specialization, effect preservation,
unwritten adjoint cells, and IEEE-preserving zero-seed DCE without needing
a C++ build.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools" / "stdlib_emit"))

import gen_stdlib as g  # noqa: E402


class ParsePrivateHelpersTest(unittest.TestCase):
    def _table(self):
        return {
            "foo_lpdf": {
                "opcode": "OP_FOO_LPDF",
                "inline_only": False,
                "args": ["y", "mu"],
                "n_int": 0,
                "no_propto": False,
                "checks": [1],
                "bounds": {},
            }
        }

    def test_private_real_helper_preserved(self):
        src = (
            "functions {\n"
            "  real helper(real x) { return x * x; }\n"
            "  void foo_check1(real y, int idx) { if (is_nan(y)) reject(\"nan\"); }\n"
            "  real foo_t1(real y, real mu) { return helper(y - mu); }\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "foo.stan"
            p.write_text(src)
            fam = g.parse_source(p, self._table())
        self.assertEqual(fam["terms"], [("foo_t1", ["y", "mu"])])
        self.assertEqual(fam["checks"], [("foo_check1", ["y"])])
        self.assertIn("real helper(real x)", fam["functions"])

    def test_void_non_check_rejected(self):
        src = (
            "functions {\n"
            "  void helper(real x) { }\n"
            "  void foo_check1(real y, int idx) { }\n"
            "  real foo_t1(real y, real mu) { return y - mu; }\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "foo.stan"
            p.write_text(src)
            with self.assertRaises(SystemExit):
                g.parse_source(p, self._table())


class BlockScheduleGuardDceTest(unittest.TestCase):
    def _make_guarded_schedule(self, extra_grad):
        # Construct a synthetic straight-line body + grad where guard v10 gates
        # >= 10 dead statements when v10 == 0.0.
        body = [
            "const double v10 = (x[0] >= 15.0) ? 1.0 : 0.0;",
            "const double v11 = (v10 != 0.0) ? x[0] : 15.0;",
            "const double v12 = ir::unary_value_of<(ir::UnaryOp)24>(0u, v11);",
            "const double v13 = ir::unary_value_of<(ir::UnaryOp)9>(0u, v12);",
            "const double v14 = ir::binary_value_of<(ir::BinaryOp)2>(0.5, v13);",
            "const double v15 = ir::binary_value_of<(ir::BinaryOp)0>(1.0, v14);",
            "const double v16 = ir::binary_value_of<(ir::BinaryOp)2>(v15, v12);",
            "const double v17 = ir::unary_value_of<(ir::UnaryOp)2>(0u, v16);",
            "const double v18 = ir::unary_value_of<(ir::UnaryOp)9>(0u, v11);",
            "const double v19 = ir::binary_value_of<(ir::BinaryOp)1>(v17, v18);",
            "const double v20 = ir::unary_value_of<(ir::UnaryOp)2>(0u, x[0]);",
            "const double v21 = (v10 != 0.0) ? v19 : v20;",
        ]
        grad = [
            "a19 += (v10 != 0.0) ? 1.0 : 0.0;",
            "a20 += (v10 == 0.0) ? 1.0 : 0.0;",
            "a17 += a19;",
            "const double v30 = ir::unary_value_of<(ir::UnaryOp)0>(0u, a19);",
            "a18 += v30;",
            "ir::unary_pullback_of<(ir::UnaryOp)2>(0u, x[0], v20, a20, g[0]);",
        ] + extra_grad
        return body, grad

    def test_guard_specialization_and_unwritten_cell(self):
        # a99 is never written -> treated as 0; plain `g[0] += a99;` is dropped
        # in the fast path while the guard block emits `if (!any_guard)`.
        body, grad = self._make_guarded_schedule([
            "g[0] += a99;",
        ])
        L = []
        g.emit_block_schedule(L, "v0", body, grad, {17, 18, 19, 20, 99}, "v21", 1)
        code = "\n".join(L)
        self.assertIn("int any_guard = 0;", code)
        self.assertIn("if (!any_guard) {", code)
        fast = code.split("if (!any_guard) {")[1].split("return;")[0]
        self.assertNotIn("a99", fast)
        self.assertNotIn("v19", fast)

    def test_zero_seed_dce_preserves_ieee_mul_div(self):
        # Zero-seeded multiplication/division by an arbitrary (possibly inf/0)
        # value MUST NOT be folded to 0.0 in the fast path, because 0 * inf =
        # NaN and 0 / 0 = NaN must match the unspecialized full schedule.
        body, grad = self._make_guarded_schedule([
            "const double v40 = ir::binary_value_of<(ir::BinaryOp)2>(a19, x[0]);",
            "const double v41 = ir::binary_value_of<(ir::BinaryOp)3>(a19, x[0]);",
            "g[0] += v40;",
            "g[0] += v41;",
        ])
        L = []
        g.emit_block_schedule(L, "v0", body, grad, {17, 18, 19, 20}, "v21", 1)
        code = "\n".join(L)
        self.assertIn("if (!any_guard) {", code)
        fast = code.split("if (!any_guard) {")[1].split("return;")[0]
        self.assertIn("binary_value_of<(ir::BinaryOp)2>", fast)
        self.assertIn("binary_value_of<(ir::BinaryOp)3>", fast)

    def test_effectful_checked_log1p_and_log1m_preserved(self):
        # Checked log1p (aux=1) and log1m (UnaryOp 29) can throw domain errors
        # and must not be dropped by DCE even if their result is unused.
        body, grad = self._make_guarded_schedule([])
        body = body[:-1] + [
            "const double v25 = ir::unary_value_of<(ir::UnaryOp)3>(1u, x[0]);",
            "const double v26 = ir::unary_value_of<(ir::UnaryOp)29>(0u, x[0]);",
            body[-1],
        ]
        L = []
        g.emit_block_schedule(L, "v0", body, grad, {17, 18, 19, 20}, "v21", 1)
        code = "\n".join(L)
        self.assertIn("if (!any_guard) {", code)
        fast = code.split("if (!any_guard) {")[1].split("return;")[0]
        self.assertIn("block_log1p(", fast)
        self.assertIn("block_log1m(", fast)


if __name__ == "__main__":
    unittest.main()
