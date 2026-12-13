#!/usr/bin/env python3
"""Focused unit tests for tools/stdlib_emit/gen_stdlib.py.

Tests the parsing of `execution_manifest --stdlib-table`, dumb 1-to-1 C++
emission (emit_variant and emit_any_lane), and verifies legacy Python
optimization heuristics stay removed, without needing a C++ build.
"""
from __future__ import annotations

import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools" / "stdlib_emit"))

import gen_stdlib as g  # noqa: E402


class ParseTableTest(unittest.TestCase):
    TABLE = (
        "family neg_binomial_2_lpmf opcode=OP_NEG_BINOMIAL_2_LPMF n_int=1 "
        "no_propto=0 multiplicative=0 order=First propto=6 args=y,mu,phi\n"
        "check neg_binomial_2_lpmf args=1 named=0\n"
        "check neg_binomial_2_lpmf args=2 named=1\n"
        "check neg_binomial_2_lpmf args=4 named=2\n"
        "gate neg_binomial_2_lpmf args=4 reads=1\n"
        "gate neg_binomial_2_lpmf args=6 reads=1\n"
        "gate neg_binomial_2_lpmf args=2 reads=1\n"
        "statement neg_binomial_2_lpmf gates=1\n"
        "statement neg_binomial_2_lpmf gates=6\n"
        "family normal_cdf opcode=OP_NORMAL_CDF n_int=0 no_propto=1 "
        "multiplicative=1 order=AfterEmpty propto=0 args=y,mu,sigma\n"
        "support normal_cdf args=1\n"
        "gate normal_cdf args=7 reads=0\n"
        "statement normal_cdf gates=1\n"
        "opcode OP_NORMAL_CDF=7\n"
    )

    def test_gates_and_statements(self):
        t = g.parse_table(self.TABLE)
        nb = t["neg_binomial_2_lpmf"]
        self.assertEqual(nb["base"], "neg_binomial_2")
        self.assertEqual(nb["args"], ["y", "mu", "phi"])
        self.assertEqual(nb["checks"], [(1, 0), (2, 1), (4, 2)])
        self.assertIsNone(nb["support"])
        # A gate's terms read its arguments and the ints that they name.
        self.assertEqual(nb["gate_args"], [4, 6, 2])
        self.assertEqual(nb["masks"], [5, 7, 3])
        # The statement that holds two gates runs whole or not at all.
        self.assertEqual(nb["combined"], [6])

    def test_cdf(self):
        cdf = g.parse_table(self.TABLE)["normal_cdf"]
        self.assertEqual(cdf["base"], "normal_cdf")
        self.assertTrue(cdf["no_propto"] and cdf["multiplicative"])
        self.assertEqual(cdf["order"], "AfterEmpty")
        self.assertEqual(cdf["support"], 1)
        self.assertEqual(g.opcode_name(7), "OP_NORMAL_CDF")

    def test_unknown_line_rejected(self):
        with self.assertRaises(SystemExit):
            g.parse_table("check nobody args=1 named=0\n")


class DumbCppEmitterTest(unittest.TestCase):
    def test_legacy_python_heuristics_removed(self):
        for forbidden in (
            "deps",
            "hoisted",
            "recip_hoisted",
            "to_lanes",
            "lanes_ok",
            "recip_check",
            "specialize_guards_stmts",
            "emit_block_schedule",
        ):
            self.assertFalse(hasattr(g, forbidden), f"legacy heuristic {forbidden} still present")

    def test_emit_any_lane_straight_and_branched(self):
        L = []
        g.emit_any_lane(
            L,
            "foo_fails_block",
            ["    const double v2 = (x[0] < 0.0) ? 1.0 : 0.0;"],
            "(v2 != 0.0)",
        )
        code = "\n".join(L)
        self.assertIn("STANLI_LANES", code)
        self.assertIn("for (int i = 0; i < nb; ++i)", code)
        self.assertIn("any |= ((v2 != 0.0)) ? 1 : 0;", code)

        L2 = []
        g.emit_any_lane(
            L2,
            "bar_fails_block",
            ["    if (x[0] < 0.0) {", "      return true;", "    }"],
            "(x[0] < 0.0)",
        )
        code2 = "\n".join(L2)
        self.assertNotIn("STANLI_LANES", code2)
        self.assertIn("for (int i = 0; i < nb; ++i)", code2)

    def test_emit_variant_direct_1to1(self):
        el = {
            "name": "foo_element_1",
            "prog": {"pool": [0.0, 1.0]},
            "consts": {},
            "argat": {1: 0, 2: 1},
            "fwd": [
                {"kind": "Binary", "sub": 1, "law": 0, "flags": 0, "aux": 0, "opc": None,
                 "outs": [3], "out_elems": [0], "ins": [1, 2], "regions": []},
                {"kind": "Unary", "sub": 3, "law": 0, "flags": 2, "aux": 1, "opc": None,
                 "outs": [4], "out_elems": [0], "ins": [3], "regions": []},
                {"kind": "TargetAdd", "sub": 0, "law": 0, "flags": 0, "aux": 0, "opc": None,
                 "outs": [], "out_elems": [], "ins": [4], "regions": []},
            ],
            "bwd": [
                {"kind": "AdjAccum", "sub": 7, "law": 0, "flags": 0, "aux": 0, "opc": None,
                 "outs": [], "out_elems": [], "ins": [4], "regions": []},
                {"kind": "AdjRead", "sub": 0, "law": 0, "flags": 0, "aux": 0, "opc": None,
                 "outs": [5], "out_elems": [0], "ins": [4], "regions": []},
                {"kind": "AdjAccum", "sub": 9, "law": 0, "flags": 0, "aux": (1 << 16) | 3,
                 "opc": None, "outs": [], "out_elems": [], "ins": [3, 3, 4, 5], "regions": []},
                {"kind": "AdjRead", "sub": 0, "law": 0, "flags": 0, "aux": 0, "opc": None,
                 "outs": [6], "out_elems": [0], "ins": [3], "regions": []},
                {"kind": "AdjAccum", "sub": 10, "law": 0, "flags": 0, "aux": (3 << 16) | 1,
                 "opc": None, "outs": [], "out_elems": [], "ins": [1, 2, 1, 2, 3, 6], "regions": []},
            ],
        }
        L = []
        g.emit_variant({"args": ["y", "mu"], "n_int": 0}, el, 0, L)
        code = "\n".join(L)
        self.assertIn("static inline double v0(", code)
        self.assertIn("static void v0_block(", code)
        self.assertIn("ir::unary_value_of<(ir::UnaryOp)3>(1u, v3);", code)
        self.assertIn("ir::unary_pullback_of<(ir::UnaryOp)3>(1u, v3, v4, a4, a3);", code)
        self.assertIn("ir::binary_pullback_of<(ir::BinaryOp)1>(0, x[0], x[1], v3, a3, g[0], g[1]);", code)
        self.assertIn("block_log1p(v3, v4, nb);", code)
        self.assertIn("STANLI_LANES", code)
        self.assertNotIn("any_guard", code)
        self.assertNotIn("recip_ovf", code)

        # Pure-arithmetic variant (no block_* op) keeps the single STANLI_LANES loop.
        el_arith = {
            "name": "bar_element_1",
            "prog": {"pool": [0.0, 1.0]},
            "consts": {},
            "argat": {1: 0, 2: 1},
            "fwd": [
                {"kind": "Binary", "sub": 1, "law": 0, "flags": 0, "aux": 0, "opc": None,
                 "outs": [3], "out_elems": [0], "ins": [1, 2], "regions": []},
                {"kind": "TargetAdd", "sub": 0, "law": 0, "flags": 0, "aux": 0, "opc": None,
                 "outs": [], "out_elems": [], "ins": [3], "regions": []},
            ],
            "bwd": [],
        }
        L2 = []
        g.emit_variant({"args": ["y", "mu"], "n_int": 0}, el_arith, 0, L2)
        code2 = "\n".join(L2)
        self.assertIn("STANLI_LANES", code2)
        self.assertIn("lpb[i] = v0<kGrad>(x, pre, g, act);", code2)

    def test_block_callout_schema_zero_drift(self):
        import pathlib
        import re
        import sys
        repo = pathlib.Path(__file__).resolve().parents[1]
        for d in (repo / "tools" / "ir_schema", repo / "tools" / "stdlib_emit"):
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
        import core_cpp_printer as ccp
        import ops as ir_ops

        ir_ops.validate_schema()

        # Verify every BLOCK_* enum entry in stanli_jit.h matches ops.BLOCK_CALLOUTS.
        jit_h = (repo / "runtime" / "include" / "stanli" / "stanli_jit.h").read_text(
            encoding="utf-8"
        )
        m = re.search(r"typedef enum\s+stanli_jit_fn_id\s*\{(.*?)\}\s*stanli_jit_fn_id;", jit_h, re.S)
        self.assertIsNotNone(m)
        enum_names = re.findall(r"STANLI_JIT_FN_([A-Z0-9_]+)", m.group(1))
        enum_names = [n for n in enum_names if n != "COUNT"]
        self.assertEqual(len(enum_names), len(ir_ops.JIT_FNS))
        header_blocks = [(i, n) for i, n in enumerate(enum_names) if n.startswith("BLOCK_")]
        schema_blocks = [(bc.jit_fn_id, bc.name) for bc in ir_ops.BLOCK_CALLOUTS]
        self.assertEqual(header_blocks, schema_blocks)

        # Verify core_cpp_printer and gen_stdlib derive directly from ops.BLOCK_CALLOUTS.
        for bc in ir_ops.BLOCK_CALLOUTS:
            if not bc.emit_core_cpp:
                continue
            if bc.op_kind == "Unary":
                sub = ir_ops.UNARY_ID_BY_NAME[bc.sub]
                self.assertIn(sub, ccp.BLOCK_UNARY_SUBS)
                op_unchecked = {"kind": "Unary", "sub": sub, "ins": [1], "aux": 0, "flags": 0}
                self.assertEqual(g.block_op(op_unchecked, set()), (bc.c_fn, (1,)))
                if bc.checked_cond == "aux_log1p_checked":
                    op_checked = {"kind": "Unary", "sub": sub, "ins": [1], "aux": 1, "flags": 2}
                    self.assertEqual(g.block_op(op_checked, set()), (bc.checked_c_fn, (1,)))
                elif bc.checked_cond == "may_throw":
                    op_checked = {"kind": "Unary", "sub": sub, "ins": [1], "aux": 0, "flags": 2}
                    self.assertEqual(g.block_op(op_checked, set()), (bc.checked_c_fn, (1,)))
            else:
                sub = ir_ops.BINARY_ID_BY_NAME[bc.sub]
                self.assertIn(sub, ccp.BLOCK_BINARY_SUBS)
                op_bin = {"kind": "Binary", "sub": sub, "ins": [1, 2], "aux": 0, "flags": 0}
                self.assertEqual(g.block_op(op_bin, set()), (bc.c_fn, (1, 2)))


if __name__ == "__main__":
    unittest.main()
