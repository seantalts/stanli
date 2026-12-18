#!/usr/bin/env python3
"""Tests for the ledger rules of tools/check_interp.py."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import check_interp as ci  # noqa: E402


class Ledger(unittest.TestCase):
    def test_agreement_needs_no_entry(self):
        self.assertIsNone(ci.ledger_verdict("agree_1e-10", None))

    def test_failing_the_same_way_needs_an_entry(self):
        for state in ("both_compile_fail_identical", "both_threw_everywhere"):
            self.assertIn("REGRESSED", ci.ledger_verdict(state, None))

    def test_a_new_difference_fails(self):
        self.assertIn("REGRESSED", ci.ledger_verdict("disagree", None))

    def test_an_entry_that_now_agrees_fails(self):
        entry = {"state": "solver_disagree", "cause": "solver tolerance"}
        self.assertIn("remove it from the ledger",
                      ci.ledger_verdict("agree_1e-10", entry))

    def test_a_changed_state_fails(self):
        entry = {"state": "gradient_only", "cause": "x"}
        self.assertIn("now disagree", ci.ledger_verdict("disagree", entry))
        self.assertIsNone(ci.ledger_verdict("gradient_only", entry))

    def test_untriaged_entries_fail(self):
        entry = {"state": "disagree", "cause": "UNTRIAGED: lp"}
        self.assertIn("no named cause", ci.ledger_verdict("disagree", entry))

    def test_bad_groups_fail(self):
        ledger = [{"state": "disagree", "cause": "x", "models": ["lit/gone"]},
                  {"state": "agree_1e-10", "cause": "x", "models": ["lit/a"]},
                  {"state": "lit_timeout", "cause": "x", "models": ["lit/b"]},
                  {"state": "disagree", "cause": "y",
                   "models": ["lit/c", "lit/c"]}]
        problems = ci.ledger_problems(ledger, ["lit/a", "lit/b", "lit/c"])
        self.assertEqual(len(problems), 4)

    def test_update_keeps_causes_and_skipped_models(self):
        ledger = [{"state": "skipped", "cause": "slow", "models": ["lit/s"]},
                  {"state": "disagree", "cause": "known", "models": ["lit/d"]}]
        recs = [{"corpus": "lit", "model": "d", "state": "disagree"},
                {"corpus": "lit", "model": "e", "state": "agree_1e-10"}]
        self.assertEqual(ci.update_ledger(ledger, recs), [
            {"state": "disagree", "cause": "known", "models": ["lit/d"]},
            {"state": "skipped", "cause": "slow", "models": ["lit/s"]}])

    def test_a_timeout_is_its_own_state(self):
        rec = {"stan": "x.stan", "compiled": {"state": "compile_fail"},
               "interp": {"state": "timeout"}, "cmp": {}}
        self.assertEqual(ci.classify(rec), "interp_timeout")


def side(lines, err=""):
    """A summary of one stanli_check run whose stdout is `lines`."""
    return ci.summarize((0, "\n".join(lines) + "\n", err, 0.1))


# Points 3 and 4 are the ones whose gradients compare (GRAD_POINTS).
COMPILED = ["POINT 3", "OK -1.5 0.25 -2", "POINT 4", "OK -3 1 0.5"]
INTERP = ["POINT 3", "GRAD_ERR 1e-9 1e-9", "OK -1.5 0.25 -2",
          "POINT 4", "GRAD_ERR 1e-9 1e-9", "OK -3 1 0.5"]


class Summaries(unittest.TestCase):
    def test_reads_the_interp_time_record(self):
        err = ("INTERP_TIME prepare_ms 4.500\n"
               "INTERP_TIME point 3 lp_ms 0.125 grad_ms 2.000\n"
               "INTERP_TIME point 4 lp_ms 0.250 grad_ms 3.500\n")
        res = side(INTERP, err)
        self.assertEqual(res["prepare_ms"], 4.5)
        self.assertEqual(res["lp_ms"], [0.125, 0.25])
        self.assertEqual(res["grad_ms"], [2.0, 3.5])
        self.assertNotIn("wa_ms", res)

    def test_points_have_no_write_array_fields(self):
        res = side(INTERP)
        self.assertEqual(res["state"], "points")
        self.assertEqual(res["points"]["3"], {
            "status": "ok", "lp": "-1.5", "grad": ["0.25", "-2"],
            "grad_err": ["1e-9", "1e-9"]})
        self.assertEqual(res["prints"], {"pre": [], "3": [], "4": []})

    def test_matching_sides_agree_without_write_array(self):
        v = ci.compare(side(COMPILED), side(INTERP))
        self.assertEqual((v["lp"], v["grad"], v["output"]),
                         ("agree_1e-10", "agree", "same"))
        self.assertFalse({"wa", "wa_worst"} & v.keys())
        self.assertTrue(ci.agrees(v))
        rec = {"stan": "x.stan", "compiled": side(COMPILED),
               "interp": side(INTERP), "cmp": v}
        self.assertEqual(ci.classify(rec), "agree_1e-10")

    def test_a_different_lp_disagrees(self):
        interp = [x.replace("OK -3 ", "OK -3.1 ") for x in INTERP]
        v = ci.compare(side(COMPILED), side(interp))
        self.assertEqual(v["lp"], "disagree")
        self.assertFalse(ci.agrees(v))
        rec = {"stan": "x.stan", "compiled": side(COMPILED),
               "interp": side(interp), "cmp": v}
        self.assertEqual(ci.classify(rec), "disagree")


if __name__ == "__main__":
    unittest.main()
