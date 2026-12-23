#!/usr/bin/env python3
"""Unit tests for tools/stan_source.py and its tool consumers."""
from __future__ import annotations

import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import gen_realistic_brms_corpus as realistic  # noqa: E402
import kernel_census  # noqa: E402
import stan_source  # noqa: E402


def decls(text: str) -> dict[str, stan_source.Decl]:
    return {d.name: d for d in stan_source.parse_data_block(text)}


class CommentAndBlockTest(unittest.TestCase):
    def test_strips_line_and_block_comments_preserving_strings(self):
        src = (
            'functions {\n'
            '  void f() {\n'
            '    // line comment with /* and "quote"\n'
            '    print("not // a comment /* still string */ \\" // ok");\n'
            '    /* block comment\n'
            '       data { int bogus; } */\n'
            '  }\n'
            '}\n'
            'data { int<lower=0> N; }\n'
        )
        stripped = stan_source.strip_comments(src)
        self.assertNotIn("line comment", stripped)
        self.assertNotIn("bogus", stripped)
        self.assertIn('"not // a comment /* still string */ \\" // ok"', stripped)
        blks = stan_source.blocks(src)
        self.assertEqual(sorted(blks), ["data", "functions"])
        self.assertIn("int<lower=0> N;", blks["data"])

    def test_nested_braces_and_strings_in_blocks(self):
        src = (
            'functions {\n'
            '  real g(real x) {\n'
            '    if (x > 0) { print("} not closing"); return x; }\n'
            '    return 0;\n'
            '  }\n'
            '}\n'
            'transformed data {\n'
            '  int K = 2;\n'
            '  { int local_v = K; }\n'
            '}\n'
            'data { int N; }\n'
            'generated quantities { real y = 0; }\n'
        )
        blks = stan_source.blocks(src)
        self.assertEqual(
            sorted(blks),
            ["data", "functions", "generated quantities", "transformed data"],
        )
        self.assertEqual(blks["data"].strip(), "int N;")
        body = stan_source.function_body(blks["functions"], "g")
        self.assertIn("return x;", body)
        self.assertIn("return 0;", body)

    def test_function_body_skips_forward_declaration(self):
        functions = (
            "real foo(real x);\n"
            "real foo(real x) { return x + 1; }\n"
        )
        self.assertEqual(stan_source.function_body(functions, "foo").strip(), "return x + 1;")
        self.assertEqual(stan_source.function_body(functions, "missing"), "")

    def test_function_body_skips_string_literals(self):
        functions = (
            'void log_it() {\n'
            '  print("partial(\\"");\n'
            '  print("partial(\\\\");\n'
            '  print("partial(");\n'
            '}\n'
            'real partial(array[] real y, int start, int end) { print("}"); return 0; }\n'
        )
        self.assertEqual(
            stan_source.function_body(functions, "partial").strip(),
            'print("}"); return 0;',
        )

    def test_unbalanced_bracket_raises(self):
        with self.assertRaisesRegex(ValueError, "unbalanced bracket"):
            stan_source.blocks("data { int N;")

    def test_unclosed_constraint_raises(self):
        with self.assertRaisesRegex(ValueError, "unclosed constraint"):
            stan_source.parse_decl("real<lower=0 x")


class DeclarationTest(unittest.TestCase):
    def test_bounds_ternary_and_nested_brackets(self):
        d = decls("""
        data {
          int<lower=0, upper=N> k;
          real<lower=fmin(0, 1), upper=[1, 2][1]> x;
          real<offset=a, multiplier=b> z;
          vector[F == 3 ? 4 : 3] w;
          int<lower=K == 1 ? 0 : 1, upper=K >= 3 ? 10 : 5> t;
          array[Ngp_1[1]] int<lower=1> Igp;
          matrix[N, knots_1[1]] Zs;
          array[N, 2] vector<lower=0>[K] v;
        }
        """)
        self.assertEqual((d["k"].lower, d["k"].upper), ("0", "N"))
        self.assertEqual((d["x"].lower, d["x"].upper), ("fmin(0, 1)", "[1, 2][1]"))
        self.assertEqual((d["z"].offset, d["z"].multiplier), ("a", "b"))
        self.assertEqual(d["w"].axes, ["F == 3 ? 4 : 3"])
        self.assertEqual(d["t"].lower, "K == 1 ? 0 : 1")
        self.assertEqual(d["t"].upper, "K >= 3 ? 10 : 5")
        self.assertEqual(d["Igp"].basetype, "int")
        self.assertEqual(d["Igp"].array_dims, ["Ngp_1[1]"])
        self.assertEqual(d["Igp"].lower, "1")
        self.assertEqual(d["Zs"].axes, ["N", "knots_1[1]"])
        self.assertEqual(d["v"].array_dims, ["N", "2"])
        self.assertEqual(d["v"].type_dims, ["K"])
        self.assertEqual(d["v"].axes, ["N", "2", "K"])

    def test_legacy_complex_and_cholesky_types(self):
        d = decls("""
        data {
          int y[N];
          real<lower=0> x[N, J];
          vector[K] z[N];
          complex c;
          complex_vector[N] cv;
          cov_matrix[K] S;
          cholesky_factor_cov[K] L1;
          cholesky_factor_cov[M, K] L2;
          sum_to_zero_vector[K] sz;
        }
        """)
        self.assertEqual(d["y"].axes, ["N"])
        self.assertEqual(d["x"].axes, ["N", "J"])
        self.assertEqual(d["z"].axes, ["N", "K"])
        self.assertEqual(d["c"].axes, ["2"])
        self.assertEqual(d["cv"].axes, ["N", "2"])
        self.assertEqual(d["S"].axes, ["K", "K"])
        self.assertEqual(d["L1"].axes, ["K", "K"])
        self.assertEqual(d["L2"].axes, ["M", "K"])
        self.assertEqual(d["sz"].axes, ["K"])

    def test_tuples_marked_unsupported_with_clean_name(self):
        d = decls("""
        data {
          tuple(int, real) t1;
          tuple(array[N] int, real) t2;
          tuple(int, real) t3[M];
          array[N] tuple(int, real) t4;
        }
        """)
        for name in ("t1", "t2", "t3", "t4"):
            self.assertTrue(d[name].unsupported)
        self.assertEqual(d["t3"].array_dims, ["M"])
        self.assertEqual(d["t4"].array_dims, ["N"])

    def test_unknown_constraint_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown constraint"):
            stan_source.parse_decl("real<bogus=1> x")

    def test_dims_elsewhere(self):
        dims = stan_source.parse_dims_elsewhere("""
        data { int N; }
        parameters {
          array[M_1] vector[N_1] z;
          real a[P];
        }
        transformed parameters {
          matrix<lower=0>[Q, R + 1] m;
        }
        """)
        for expected in ("M_1", "N_1", "P", "Q", "R + 1"):
            self.assertIn(expected, dims)
        self.assertNotIn("N", dims)

    def test_consumers_parse_brms_nested_bracket_fixtures(self):
        for name in ("brms_gp_by_approx.stan", "brms_gp_by_gr.stan", "brms_spline_s.stan"):
            text = (REPO / "tests/brms" / name).read_text()
            parsed = realistic.data_decls(text)
            self.assertFalse(any(d.get("unparsed") for d in parsed), name)
            terms, form = kernel_census.brms_terms(text)
            self.assertTrue(terms, name)
            self.assertIsInstance(form["dense"], bool)


if __name__ == "__main__":
    unittest.main()
