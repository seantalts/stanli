#!/usr/bin/env python3
"""Unit tests for tools/stan_source.py comment and block scanning."""
from __future__ import annotations

import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import stan_source  # noqa: E402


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

    def test_unbalanced_bracket_raises(self):
        with self.assertRaisesRegex(ValueError, "unbalanced bracket"):
            stan_source.blocks("data { int N;")


if __name__ == "__main__":
    unittest.main()
