#!/usr/bin/env python3
"""Tests for tools/check_stanc3_good.py's verdicts and ledger gate.

Synthetic driver output stands in for stanli_check and CmdStan, so nothing
here needs a build, CmdStan or the stanc3 checkout.
"""
from __future__ import annotations

import contextlib
import gzip
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import check_stanc3_good as g  # noqa: E402
import check_status  # noqa: E402
import gen_stanc3_good_data as gd  # noqa: E402


def stanli(points, pre=None, code=0):
    """Build (run_tuple, CheckStatus) from {k: (status line, wa lines)}."""
    comp = {"record": "compile", "ok": True,
            "write_array": {"section": "graph", "columns": 2, "truncated": None}}
    if pre and pre.startswith("COMPILE_FAIL "):
        comp = {"record": "compile", "ok": False, "stage": "model",
                "error": "compile_error", "message": pre[len("COMPILE_FAIL "):]}
    pt_map = {}
    for k, (status, wa) in sorted(points.items()):
        if status.startswith("OK "):
            rec = {"record": "point", "point": k, "ok": True,
                   "lp_grad": status[3:].split()}
            names, vals = None, None
            for line in wa:
                if line.startswith("WANAMES FAIL"):
                    rec["write_array"] = {"ok": False, "error": "runtime_error",
                                          "message": line[len("WANAMES FAIL"):].strip()}
                elif line.startswith("WANAMES "):
                    names = line[8:].split(",") if line[8:] else []
                elif line == "WANAMES":
                    names = []
                elif line.startswith("WAVALS ") and not line.startswith("WAVALS FAIL"):
                    vals = line[7:].split()
                elif line == "WAVALS":
                    vals = []
            if names is not None and vals is not None:
                rec["wa"] = {"names": names, "values": vals}
                rec["write_array"] = {"ok": True, "columns": len(names),
                                      "values": len(vals), "nonfinite": 0}
        else:
            msg = status[len("EVAL_FAIL"):].strip() if status.startswith("EVAL_FAIL") else status
            rec = {"record": "point", "point": k, "ok": False,
                   "error": "domain_error", "message": msg}
        pt_map[k] = rec
    return (code, "", ""), check_status.CheckStatus(comp, pt_map)


WA = ["WANAMES a,b", "WAVALS 1 2"]


def failed(error):
    """The status stanli_check writes for a compile failure of this kind."""
    return check_status.CheckStatus({"record": "compile", "ok": False,
                                     "stage": "model", "error": error,
                                     "message": "m"})


def compiled(write_arrays, section="graph"):
    """A compiled model's status, with per-point write_array records."""
    pts = {}
    for k, wa in write_arrays.items():
        rec = {"record": "point", "point": k, "ok": True,
               "lp_grad": ["-1", "0.5"]}
        if wa is not None:
            rec["write_array"] = wa
        pts[k] = rec
    return check_status.CheckStatus(
        {"record": "compile", "ok": True,
         "write_array": {"section": section, "columns": 2, "truncated": None}},
        pts)


def ref_ok(lp_grad=("-1", "0.5"), wa=(["a", "b"], ["1", "2"])):
    return {"outcome": "ok", "points": {
        str(k): {"lp_grad": list(lp_grad),
                 "wa": {"names": wa[0], "values": wa[1]}} for k in g.POINTS}}


def all_points(status, wa=WA):
    return {k: (status, wa) for k in g.POINTS}


def replay_stub(overrides, ref, ledger_entry, run_or_pair):
    """The problem replay_one reports for model m.stan, or None."""
    if isinstance(run_or_pair, tuple) and len(run_or_pair) == 2 and isinstance(
            run_or_pair[1], check_status.CheckStatus):
        run, status = run_or_pair
    else:
        run, status = run_or_pair, check_status.CheckStatus()
    ref = dict(ref, source_sha256="s",
               data_sha256=g.sha256(g.data_bytes({})))
    ctx = {"overrides": overrides, "data": {}, "timeout": 1, "seconds": {},
           "ledger": {"m.stan": ledger_entry} if ledger_entry else {},
           "refs": {"models": {"m.stan": ref}}, "check": "stanli_check"}
    with mock.patch.object(g, "model_input",
                           lambda *a: (pathlib.Path("m.stan"), {})), \
            mock.patch.object(g, "source_digest", lambda p: "s"), \
            mock.patch.object(g, "run_process", lambda *a: run), \
            mock.patch.object(check_status, "read", lambda p: status):
        return g.replay_one("m.stan", ctx)[4]


class ImportTest(unittest.TestCase):
    def test_replay_does_not_import_cmdstan_ref(self):
        # A fresh interpreter: another test module in the same run may
        # have imported cmdstan_ref itself.
        probe = ("import sys; sys.path.insert(0, sys.argv[1]); "
                 "import check_stanc3_good; "
                 "sys.exit('cmdstan_ref' in sys.modules)")
        r = subprocess.run([sys.executable, "-c", probe, str(REPO / "tools")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


class ClassifyTest(unittest.TestCase):
    def classify(self, ref, pair, unstable=(), status=None,
                 cmdstan_nan_grad=None, write_array_truth=None):
        if pair is None:
            return g.classify(ref, None, unstable, status, cmdstan_nan_grad,
                              write_array_truth)
        if isinstance(pair, tuple) and len(pair) == 2 and isinstance(
                pair[1], check_status.CheckStatus):
            run, default_status = pair
            return g.classify(ref, run, unstable, status or default_status,
                              cmdstan_nan_grad, write_array_truth)
        return g.classify(ref, pair, unstable, status, cmdstan_nan_grad,
                          write_array_truth)

    def test_verified(self):
        self.assertEqual(self.classify(ref_ok(), stanli(all_points("OK -1 0.5")))[0],
                         "verified")

    def test_gradient_mismatch_is_named_per_point(self):
        points = all_points("OK -1 0.5")
        points[3] = ("OK -1 0.6", WA)
        status, bad, details = self.classify(ref_ok(), stanli(points))
        self.assertEqual((status, bad), ("points", {"3": "mismatch"}))
        self.assertIn("lp_grad[1]", details[0])

    def test_infinities_of_opposite_sign_mismatch(self):
        points = all_points("OK -1 0.5")
        points[0] = ("OK inf 0.5", WA)
        ref = ref_ok()
        ref["points"]["0"]["lp_grad"] = ["-inf", "0.5"]
        self.assertEqual(self.classify(ref, stanli(points))[1], {"0": "mismatch"})

    def test_same_nan_agrees(self):
        ref = ref_ok(lp_grad=("-1", "nan"))
        self.assertEqual(self.classify(ref, stanli(all_points("OK -1 nan")))[0],
                         "verified")

    def test_write_array_value_and_names(self):
        points = all_points("OK -1 0.5")
        points[1] = ("OK -1 0.5", ["WANAMES a,b", "WAVALS 1 2.5"])
        points[2] = ("OK -1 0.5", ["WANAMES b,a", "WAVALS 1 2"])
        status, bad, details = self.classify(ref_ok(), stanli(points))
        self.assertEqual(bad, {"1": "mismatch", "2": "mismatch"})
        self.assertTrue(any("write_array[b]" in d for d in details))

    def test_both_threw_needs_the_message_core(self):
        ref = ref_ok()
        ref["points"]["2"] = {"threw": "Exception: normal_lpdf: Scale "
                              "parameter is -0.1, but must be positive! "
                              "(in 'm.stan', line 4, column 2 to column 20)"}
        points = all_points("OK -1 0.5")
        points[2] = ("EVAL_FAIL normal_lpdf: Scale parameter is "
                     "-0.10000000000000001, but must be positive!", [])
        self.assertEqual(self.classify(ref, stanli(points))[0], "verified")
        points[2] = ("EVAL_FAIL something else entirely", [])
        self.assertEqual(self.classify(ref, stanli(points))[1],
                         {"2": "message_mismatch"})

    def test_boost_template_argument_is_platform_dependent(self):
        cmdstan = ("Exception: Error in function boost::math::gamma_p<long "
                   "double>(long double, long double): Argument a to the "
                   "incomplete gamma function must be greater than zero "
                   "(got a=0). (in 'm.stan', line 4, column 2 to column 20)")
        stanli_text = cmdstan.split("Exception: ")[1].split(" (in")[0]
        for argument in ("double", "long double", "__float128"):
            text = stanli_text.replace("<long double>(long double, long "
                                       "double)", f"<{argument}>({argument}, "
                                       f"{argument})")
            self.assertTrue(g.messages_agree(cmdstan, text), argument)
        self.assertFalse(g.messages_agree(
            cmdstan, stanli_text.replace("gamma_p", "gamma_q")))
        self.assertFalse(g.messages_agree(
            "Exception: foo<double> is bad", "foo<long double> is bad"))

    def test_empty_cmdstan_message_agrees_only_with_an_empty_one(self):
        self.assertTrue(g.messages_agree("", ""))
        self.assertTrue(g.messages_agree(None, None))
        self.assertFalse(g.messages_agree("", "normal_lpdf: bad"))
        self.assertFalse(g.messages_agree(None, "normal_lpdf: bad"))
        self.assertFalse(g.messages_agree(
            "Exception: (in 'm.stan', line 4, column 2)", "bad"))

    def test_nan_row_does_not_agree_with_a_throw(self):
        ref = ref_ok(lp_grad=("nan", "nan"))
        points = all_points("OK nan nan")
        points[2] = ("EVAL_FAIL stanli threw here", [])
        self.assertEqual(self.classify(ref, stanli(points))[1],
                         {"2": "message_mismatch"})

    def test_all_nan_rows_agree(self):
        ref = ref_ok(lp_grad=("nan", "nan"))
        self.assertEqual(self.classify(ref, stanli(all_points("OK nan nan")))[0],
                         "rejected_both")
        self.assertEqual(self.classify(ref, stanli(all_points("OK -1 0.5")))[1],
                         {str(k): "one_side_threw" for k in g.POINTS})

    def test_one_side_threw_either_way(self):
        ref = ref_ok()
        ref["points"]["1"] = {"threw": "boom"}
        points = all_points("OK -1 0.5")
        points[0] = ("EVAL_FAIL nope", [])
        self.assertEqual(self.classify(ref, stanli(points))[1],
                         {"0": "one_side_threw", "1": "one_side_threw"})

    def test_all_points_refused_by_both(self):
        ref = {"outcome": "ok",
               "points": {str(k): {"threw": "f: x is 1, but must be 2"}
                          for k in g.POINTS}}
        run = stanli(all_points("EVAL_FAIL f: x is 1.0, but must be 2", []))
        self.assertEqual(self.classify(ref, run)[0], "rejected_both")

    def test_compile_failures(self):
        ref = ref_ok()
        run = stanli({}, pre="COMPILE_FAIL unsupported function foo", code=1)
        self.assertEqual(self.classify(ref, run, (), failed("compile_error"))[0],
                         "unsupported")
        self.assertEqual(self.classify(ref, run, (), failed("mir_error"))[0],
                         "unsupported")
        msg = "f: y is 3, but must be <= 2"
        run = stanli({}, pre=f"COMPILE_FAIL {msg}", code=1)
        fail_dom = check_status.CheckStatus({"record": "compile", "ok": False,
                                             "stage": "model",
                                             "error": "domain_error",
                                             "message": msg})
        self.assertEqual(self.classify(ref, run, (), fail_dom)[0],
                         "one_side_threw")
        rejected = {"outcome": "data_fail",
                    "message": "Exception: f: y is 3, but must be <= 2 (in 'x')"}
        self.assertEqual(self.classify(rejected, run, (), fail_dom)[0],
                         "data_rejected")
        self.assertEqual(self.classify(rejected, stanli(all_points("OK -1 0.5")))[0],
                         "one_side_threw")

    def test_the_error_kind_decides_not_the_wording(self):
        run = stanli({}, pre="COMPILE_FAIL x not supported here", code=1)
        self.assertEqual(self.classify(ref_ok(), run, (),
                                       failed("invalid_argument"))[0],
                         "one_side_threw")
        rejected = {"outcome": "data_fail", "message": "something else"}
        self.assertEqual(self.classify(rejected, run, (),
                                       failed("out_of_range"))[0],
                         "data_message_mismatch")
        self.assertEqual(self.classify(rejected, run, (),
                                       failed("compile_error"))[0],
                         "unsupported")

    def test_a_compile_failure_without_its_record_is_a_crash(self):
        run = (1, "", "")
        self.assertEqual(self.classify(ref_ok(), run)[0], "crashed")

    def test_write_array_outcome_comes_from_the_status(self):
        threw = all_points("OK -1 0.5", ["WANAMES FAIL f is unsupported",
                                         "WAVALS FAIL"])
        unsupported = compiled({k: {"ok": False, "error": "compile_error",
                                    "message": "f"} for k in g.POINTS})
        self.assertEqual(self.classify(ref_ok(), stanli(threw), (),
                                       unsupported)[1],
                         {str(k): "wa_unsupported" for k in g.POINTS})
        rejected = compiled({k: {"ok": False, "error": "domain_error",
                                 "message": "f"} for k in g.POINTS})
        self.assertEqual(self.classify(ref_ok(), stanli(threw), (), rejected)[1],
                         {str(k): "one_side_threw" for k in g.POINTS})
        empty = ref_ok(wa=([], []))
        no_row = stanli(all_points("OK -1 0.5", []))
        empty_pts = {k: None for k in g.POINTS}
        self.assertEqual(self.classify(empty, no_row, (),
                                       compiled(empty_pts, section="none"))[0],
                         "verified")
        self.assertEqual(self.classify(empty, no_row, (), compiled(empty_pts))[0],
                         "points")

    def test_write_array_truth(self):
        ref = ref_ok()
        points = all_points("OK -1 0.5")
        points[4] = ("OK -1 0.5", ["WANAMES a,b", "WAVALS 0.25 2"])
        # CmdStan has 1 at point 4; Stanli has 0.25.
        wa_col = ref["points"]["4"]["wa"]["names"][0]
        # Agreement with truth passes.
        ok = self.classify(ref, stanli(points),
                           write_array_truth={"4": {wa_col: "0.25"}})
        self.assertEqual(ok[0], "verified", ok)
        # Disagreement with truth fails.
        bad = self.classify(ref, stanli(points),
                            write_array_truth={"4": {wa_col: "0.5"}})
        self.assertEqual((bad[0], bad[1]), ("points", {"4": "mismatch"}))
        self.assertIn("truth=0.5", bad[2][0])
        # Missing column fails.
        miss = self.classify(ref, stanli(points),
                             write_array_truth={"4": {"nonexistent": "0.25"}})
        self.assertEqual((miss[0], miss[1]), ("points", {"4": "mismatch"}))
        self.assertTrue(
            any("missing truth override column" in d for d in miss[2]),
            miss[2])
        # Schema validation rejects malformed write_array_truth.
        for bad_wat in ({}, {"9": {wa_col: "0.25"}}, {"4": {}},
                        {"4": {wa_col: "nan"}}, {"4": {wa_col: 0.25}}):
            probs = g.inventory_problems(
                ["m.stan"], {"models": {"m.stan": ref}}, {},
                {"m.stan": {"write_array_truth": bad_wat}})
            self.assertTrue(
                any("write_array_truth" in p for p in probs),
                (bad_wat, probs))

    def test_timeouts_and_crashes(self):
        self.assertEqual(self.classify(ref_ok(), None)[0], "timeout")
        self.assertEqual(self.classify({"outcome": "timeout"}, None)[0],
                         "cmdstan_timeout")
        self.assertEqual(self.classify(ref_ok(), (-11, "", ""))[0], "crashed")

    def test_crash_or_torn_overrides_compile_failure(self):
        # A process that wrote a compile_error record and then died with -11
        # or left a torn status stream MUST classify as crashed, never
        # unsupported / data_rejected / stanc_rejected.
        comp_fail = failed("compile_error")
        self.assertEqual(
            self.classify(ref_ok(), (-11, "", ""), (), comp_fail)[0],
            "crashed")
        self.assertEqual(
            self.classify({"outcome": "stanc_fail", "message": "x"},
                          (-11, "", ""), (), comp_fail)[0],
            "crashed")
        torn_fail = check_status.CheckStatus(
            {"record": "compile", "ok": False, "stage": "model",
             "error": "domain_error", "message": "bad"}, {}, torn=True)
        self.assertEqual(
            self.classify({"outcome": "data_fail", "message": "bad"},
                          (1, "", ""), (), torn_fail)[0],
            "crashed")

    def test_ok_missing_or_all_nan_does_not_match_named_throw(self):
        ref = ref_ok()
        ref["points"]["1"] = {"threw": "Exception: normal_lpdf: Scale is -1"}
        # ok=True with all-NaN lp_grad must NOT satisfy a named CmdStan throw.
        pts_nan = all_points("OK -1 0.5")
        pts_nan[1] = ("OK nan nan", [])
        status, bad, details = self.classify(ref, stanli(pts_nan))
        self.assertEqual((status, bad), ("points", {"1": "one_side_threw"}))
        self.assertTrue(any("all-NaN" in d for d in details), details)
        # ok=True with missing/empty lp_grad must NOT satisfy a throw or NaN ref.
        run, st = stanli(all_points("OK -1 0.5"))
        st.points[1] = {"record": "point", "point": 1, "ok": True}
        status2, bad2, _ = self.classify(ref, (run, st))
        self.assertEqual((status2, bad2), ("points", {"1": "one_side_threw"}))
        ref_nan = ref_ok(lp_grad=("nan", "nan"))
        run3, st3 = stanli(all_points("OK nan nan"))
        st3.points[1] = {"record": "point", "point": 1, "ok": True}
        status3, bad3, _ = self.classify(ref_nan, (run3, st3))
        self.assertEqual((status3, bad3), ("points", {"1": "one_side_threw"}))

    def test_allowed_mismatches_lp_grad_1_onwards_rejects_corrupted_lp(self):
        # "lp_grad[1:]" permits gradient mismatches (k >= 1) and rejects lp_grad[0].
        entry = {
            "points": {"2": "mismatch"},
            "allowed_mismatches": ["lp_grad[1:]"],
            "cause": "nan grad",
        }
        self.assertIsNone(g.ledger_verdict(
            "points", {"2": "mismatch"}, entry,
            ["point 2: lp_grad[1] stanli=0 CmdStan=nan rel=inf",
             "point 2: lp_grad[42] stanli=0 CmdStan=nan rel=inf"]))
        bad_lp = g.ledger_verdict(
            "points", {"2": "mismatch"}, entry,
            ["point 2: lp_grad[0] stanli=1e90 CmdStan=0 rel=inf"])
        self.assertIsNotNone(bad_lp)
        self.assertIn("REGRESSED", bad_lp)
        # validate_ledger rejects broad "lp_grad[" prefix.
        probs = g.validate_ledger(
            {"m.stan": {"points": {"2": "mismatch"},
                        "allowed_mismatches": ["lp_grad["],
                        "cause": "broad"}},
            {"m.stan"}, g.DIVERGES[1:], g.POINT_VERDICTS[2:])
        self.assertTrue(any("lp_grad[1:]" in p for p in probs), probs)
        # Real ledger entries for laplace_functionals and laplace_poisson_log
        # reject injected lp_grad[0] = 1e90.
        ledger = json.loads((REPO / "tests/stanc3_good/ledger.json").read_text())
        for model, pt in (("code-gen/laplace_functionals.stan", "4"),
                          ("code-gen/laplace_poisson_log.stan", "3")):
            e = ledger[model]
            res = g.ledger_verdict(
                "points", dict(e["points"]), e,
                [f"point {pt}: lp_grad[0] stanli=1e90 CmdStan=-47 rel=inf"])
            self.assertIsNotNone(res, model)
            self.assertIn("REGRESSED", res, model)

    def test_verify_decomp_invariant_rejects_rank_collapsed_eigenbasis(self):
        # Zero 6x6 complex matrix: 6 copies of e_1 have unit norm and A*V == 0,
        # but rank 1 < reference rank 6 -> MUST FAIL for both eigen & eigenvectors.
        n = 6

        def make_wa(mat_prefix, V_cols, include_d=False):
            names, vals = [], []
            for c in range(n):
                for r in range(n):
                    names += [f"p_cmatrix.{r+1}.{c+1}.real",
                              f"p_cmatrix.{r+1}.{c+1}.imag"]
                    vals += ["0", "0"]
            for c in range(n):
                for r in range(n):
                    v = V_cols[c][r]
                    names += [f"{mat_prefix}.{r+1}.{c+1}.real",
                              f"{mat_prefix}.{r+1}.{c+1}.imag"]
                    vals += [repr(v.real), repr(v.imag)]
            if include_d:
                for i in range(n):
                    names += [f"tp_eigendec:2.{i+1}.real",
                              f"tp_eigendec:2.{i+1}.imag"]
                    vals += ["0", "0"]
            return {"names": names, "values": vals}

        eye_cols = [[1.0 + 0j if r == c else 0j for r in range(n)]
                    for c in range(n)]
        e1_cols = [[1.0 + 0j if r == 0 else 0j for r in range(n)]
                   for _ in range(n)]
        # Valid identity basis passes both eigen and eigenvectors.
        _, errs_ok_e = g.verify_decomp_invariant(
            "eigen", make_wa("tp_eigendec:1", eye_cols, True),
            make_wa("tp_eigendec:1", eye_cols, True))
        self.assertEqual(errs_ok_e, [])
        _, errs_ok_v = g.verify_decomp_invariant(
            "eigenvectors", make_wa("transformed_param_matrix", eye_cols),
            make_wa("transformed_param_matrix", eye_cols))
        self.assertEqual(errs_ok_v, [])
        # Collapsed 6 copies of e_1 MUST FAIL both.
        _, errs_bad_e = g.verify_decomp_invariant(
            "eigen", make_wa("tp_eigendec:1", eye_cols, True),
            make_wa("tp_eigendec:1", e1_cols, True))
        self.assertTrue(any("rank" in e for e in errs_bad_e), errs_bad_e)
        _, errs_bad_v = g.verify_decomp_invariant(
            "eigenvectors", make_wa("transformed_param_matrix", eye_cols),
            make_wa("transformed_param_matrix", e1_cols))
        self.assertTrue(any("rank" in e for e in errs_bad_v), errs_bad_v)


class LedgerTest(unittest.TestCase):
    def classify(self, ref, pair, unstable=(), status=None,
                 cmdstan_nan_grad=None):
        return ClassifyTest().classify(ref, pair, unstable, status,
                                       cmdstan_nan_grad)

    def test_platform_dependent_point_tolerates_only_scoped_nan_zero(self):
        ref = ref_ok(lp_grad=("-1", "0.5", "0.25"))
        points = all_points("OK -1 0 0.25")
        # NaN <-> 0.0 at scoped index 1 agrees.
        points[4] = ("OK -1 nan 0.25", WA)
        ref_nan = ref_ok(lp_grad=("-1", "0", "0.25"))
        self.assertEqual(
            self.classify(ref_nan, stanli(points), {"4": [1]})[0], "verified")
        # Wrong point index fails.
        self.assertEqual(
            self.classify(ref_nan, stanli(points), {"3": [1]})[:2],
            ("points", {"4": "mismatch"}))
        # Unlisted gradient index fails even if NaN <-> 0.0.
        self.assertEqual(
            self.classify(ref_nan, stanli(points), {"4": [2]})[:2],
            ("points", {"4": "mismatch"}))
        # Corrupted lp on a platform_dependent point MUST FAIL.
        points_bad_lp = all_points("OK -1 0 0.25")
        points_bad_lp[4] = ("OK -99 0 0.25", WA)
        self.assertEqual(
            self.classify(ref_nan, stanli(points_bad_lp), {"4": [1]})[:2],
            ("points", {"4": "mismatch"}))
        # Corrupted nonzero value at scoped index MUST FAIL.
        points_bad_g = all_points("OK -1 0 0.25")
        points_bad_g[4] = ("OK -1 0.123 0.25", WA)
        self.assertEqual(
            self.classify(ref_nan, stanli(points_bad_g), {"4": [1]})[:2],
            ("points", {"4": "mismatch"}))
        # Corrupted write_array on a platform_dependent point MUST FAIL.
        points_bad_wa = all_points("OK -1 0 0.25")
        points_bad_wa[4] = ("OK -1 0 0.25", ["WANAMES a,b", "WAVALS 99 2"])
        self.assertEqual(
            self.classify(ref_nan, stanli(points_bad_wa), {"4": [1]})[:2],
            ("points", {"4": "mismatch"}))
        # One-side throw still fails.
        points[4] = ("EVAL_FAIL boom", WA)
        self.assertEqual(
            self.classify(ref_nan, stanli(points), {"4": [1]})[:2],
            ("points", {"4": "one_side_threw"}))

    def test_platform_dependent_comes_from_overrides(self):
        ref = ref_ok(lp_grad=("-1", "0"))
        points = all_points("OK -1 0")
        points[4] = ("OK -1 nan", WA)
        for marked, want in (({"platform_dependent": {"4": [1]}, "note": "libm"},
                              None),
                             ({"note": "libm"}, "REGRESSED")):
            problem = replay_stub({"m.stan": marked}, ref, None,
                                  stanli(points))
            if want is None:
                self.assertIsNone(problem)
            else:
                self.assertIn(want, problem)

    def test_ledger_allowed_mismatches_blocks_unrelated_corruption(self):
        entry = {
            "points": {"1": "mismatch"},
            "allowed_mismatches": ["write_array[tp_c_rowvector."],
            "cause": "singular",
        }
        self.assertIsNone(g.ledger_verdict(
            "points", {"1": "mismatch"}, entry,
            ["point 1: write_array[tp_c_rowvector.1.real] stanli=nan CmdStan=inf rel=inf"]))
        bad = g.ledger_verdict(
            "points", {"1": "mismatch"}, entry,
            ["point 1: lp_grad[0] stanli=99 CmdStan=0 rel=inf"])
        self.assertIsNotNone(bad)
        self.assertIn("REGRESSED", bad)
        bad_wa = g.ledger_verdict(
            "points", {"1": "mismatch"}, entry,
            ["point 1: write_array[other] stanli=99 CmdStan=1 rel=98"])
        self.assertIsNotNone(bad_wa)
        self.assertIn("REGRESSED", bad_wa)
        names_entry = {
            "points": {"0": "mismatch"},
            "allowed_mismatches": ["write_array names differ:"],
            "cause": "mangling",
        }
        self.assertIsNone(g.ledger_verdict(
            "points", {"0": "mismatch"}, names_entry,
            ["point 0: write_array names differ: CmdStan _stan_not stanli not"]))
        self.assertIsNotNone(g.ledger_verdict(
            "points", {"0": "mismatch"}, names_entry,
            ["point 0: write_array names differ: ...",
             "point 0: lp_grad[0] stanli=9 CmdStan=1 rel=8"]))

    def test_cmdstan_nan_grad_accepts_only_zero_at_marked_indices(self):
        ref = ref_ok(lp_grad=("-1", "nan", "0.5"))
        points = all_points("OK -1 nan 0.5")
        points[4] = ("OK -1 0 0.5", WA)
        self.assertEqual(
            self.classify(ref, stanli(points), cmdstan_nan_grad={"4": [1]})[0],
            "verified")
        # Arbitrary finite values (e.g. 1e300 or 1e-12) MUST FAIL.
        points[4] = ("OK -1 1e300 0.5", WA)
        self.assertEqual(
            self.classify(ref, stanli(points), cmdstan_nan_grad={"4": [1]})[:2],
            ("points", {"4": "mismatch"}))
        points[4] = ("OK -1 1e-12 0.5", WA)
        self.assertEqual(
            self.classify(ref, stanli(points), cmdstan_nan_grad={"4": [1]})[:2],
            ("points", {"4": "mismatch"}))
        # Unmarked index, unmarked point, wrong lp, or inf MUST FAIL.
        points[4] = ("OK -1 0 0.5", WA)
        self.assertEqual(
            self.classify(ref, stanli(points), cmdstan_nan_grad={"4": [2]})[:2],
            ("points", {"4": "mismatch"}))
        self.assertEqual(self.classify(ref, stanli(points))[:2],
                         ("points", {"4": "mismatch"}))
        points[4] = ("OK -2 0 0.5", WA)
        self.assertEqual(
            self.classify(ref, stanli(points), cmdstan_nan_grad={"4": [1]})[:2],
            ("points", {"4": "mismatch"}))
        points[4] = ("OK -1 inf 0.5", WA)
        self.assertEqual(
            self.classify(ref, stanli(points), cmdstan_nan_grad={"4": [1]})[:2],
            ("points", {"4": "mismatch"}))

    def test_agreement_needs_no_entry(self):
        for status in ("verified", "rejected_both", "data_rejected"):
            self.assertIsNone(g.ledger_verdict(status, {}, None), status)

    def test_uncheckable_needs_no_entry(self):
        for status in ("cmdstan_timeout", "cmdstan_crashed",
                       "data_unavailable", "stanc_rejected"):
            self.assertIsNone(g.ledger_verdict(status, {}, None), status)

    def test_cmdstan_crash_in_reference_needs_no_entry(self):
        crashed = {"outcome": "crashed", "message": "stack overflow"}
        self.assertIsNone(replay_stub({}, crashed, None, None))

    def test_rejected_both_reference_passes_without_entry(self):
        threw = {"outcome": "ok", "points": {
            str(k): {"threw": "f: x is 1, but must be 2"} for k in g.POINTS}}
        run = stanli(all_points("EVAL_FAIL f: x is 1.0, but must be 2", []))
        self.assertIsNone(replay_stub({}, threw, None, run))

    def test_entry_for_a_model_that_now_agrees_is_stale(self):
        for status in ("rejected_both", "data_rejected", "cmdstan_crashed",
                       "stanc_rejected"):
            problem = g.ledger_verdict(status, {}, {"status": "unsupported",
                                                    "cause": "foo"})
            self.assertIn("improved", problem, status)

    def test_summary_groups_statuses(self):
        results = {
            "a": ("verified", {}, [], None),
            "b": ("rejected_both", {}, [], None),
            "c": ("data_rejected", {}, [], None),
            "d": ("cmdstan_crashed", {}, [], None),
            "e": ("unsupported", {}, ["x"], None),
            "f": ("points", {"1": "mismatch"}, ["x"], "REGRESSED"),
            "g": ("verified", {}, [], "improved; update the ledger entry"),
        }
        out = io.StringIO()
        with mock.patch.object(g, "replay_one",
                               lambda p, ctx: (p,) + results[p]), \
                contextlib.redirect_stdout(out):
            g.replay(sorted(results), {"results": {}}, 1)
        self.assertIn("7 models: 1 agree on values, 2 agree on errors, "
                      "1 not checkable, 1 ledgered divergences, 2 failures",
                      out.getvalue())

    def test_verified_needs_no_entry(self):
        self.assertIsNone(g.ledger_verdict("verified", {}, None))

    def test_regression_without_entry_fails(self):
        problem = g.ledger_verdict("unsupported", {}, None)
        self.assertIn("REGRESSED", problem)

    def test_stale_entry_fails(self):
        problem = g.ledger_verdict("verified", {}, {"status": "unsupported",
                                                     "cause": "foo"})
        self.assertIn("improved", problem)

    def test_point_set_must_match(self):
        entry = {"points": {"1": "mismatch"}, "cause": "singular"}
        self.assertIsNone(g.ledger_verdict("points", {"1": "mismatch"}, entry))
        self.assertIsNotNone(g.ledger_verdict(
            "points", {"1": "mismatch", "2": "mismatch"}, entry))
        self.assertIn("improved", g.ledger_verdict("verified", {}, entry))

    def test_decomp_invariants_and_validate_ledger(self):
        def pack(entries):
            names = [k for k, _ in entries]
            vals = [repr(float(v)) for _, v in entries]
            return {"names": names, "values": vals}

        def put_mat(prefix, M, is_complex):
            out = []
            for i, row in enumerate(M, 1):
                for j, z in enumerate(row, 1):
                    if is_complex:
                        out.append((f"{prefix}.{i}.{j}.real", z.real))
                        out.append((f"{prefix}.{i}.{j}.imag", z.imag))
                    else:
                        out.append((f"{prefix}.{i}.{j}", z.real))
            return out

        def put_vec(prefix, v, is_complex):
            out = []
            for i, z in enumerate(v, 1):
                if is_complex:
                    out.append((f"{prefix}.{i}.real", z.real))
                    out.append((f"{prefix}.{i}.imag", z.imag))
                else:
                    out.append((f"{prefix}.{i}", z.real))
            return out

        # 1. schur: diagonal A = diag(2, 5); phase-rotated U is valid, corrupt T fails.
        A = [[2 + 0j, 0j], [0j, 5 + 0j]]
        I2 = [[1 + 0j, 0j], [0j, 1 + 0j]]
        P2 = [[1j, 0j], [0j, -1 + 0j]]
        ref = pack(put_mat("p_cmatrix", A, True)
                   + put_mat("transformed_param_cmatrix_tuple:1", I2, True)
                   + put_mat("transformed_param_cmatrix_tuple:2", A, True)
                   + put_mat("transformed_param_cmatrix", I2, True))
        good = pack(put_mat("p_cmatrix", A, True)
                    + put_mat("transformed_param_cmatrix_tuple:1", P2, True)
                    + put_mat("transformed_param_cmatrix_tuple:2", A, True)
                    + put_mat("transformed_param_cmatrix", P2, True))
        skip, errs = g.verify_decomp_invariant("schur", ref, good)
        self.assertEqual(errs, [])
        self.assertNotIn("p_cmatrix.1.1.real", skip)
        bad_T = [[2 + 0j, 0j], [0.5 + 0j, 5 + 0j]]
        bad = pack(put_mat("p_cmatrix", A, True)
                   + put_mat("transformed_param_cmatrix_tuple:1", P2, True)
                   + put_mat("transformed_param_cmatrix_tuple:2", bad_T, True)
                   + put_mat("transformed_param_cmatrix", P2, True))
        _, errs = g.verify_decomp_invariant("schur", ref, bad)
        self.assertTrue(any("upper triangular" in e for e in errs), errs)

        # 2. eigen: swapped & negated eigenpairs pass; perturbed eigenvalue fails.
        V_swap = [[0j, -1 + 0j], [1j, 0j]]
        ref_e = pack(put_mat("p_cmatrix", A, True)
                     + put_mat("tp_eigendec:1", I2, True)
                     + put_vec("tp_eigendec:2", [2 + 0j, 5 + 0j], True))
        good_e = pack(put_mat("p_cmatrix", A, True)
                      + put_mat("tp_eigendec:1", V_swap, True)
                      + put_vec("tp_eigendec:2", [5 + 0j, 2 + 0j], True))
        self.assertEqual(g.verify_decomp_invariant("eigen", ref_e, good_e)[1], [])
        bad_e = pack(put_mat("p_cmatrix", A, True)
                     + put_mat("tp_eigendec:1", V_swap, True)
                     + put_vec("tp_eigendec:2", [5 + 0j, 3 + 0j], True))
        self.assertTrue(g.verify_decomp_invariant("eigen", ref_e, bad_e)[1])

        # 3. eigenvectors: rotated/phase-scaled columns pass; non-eigenvector fails.
        ref_ev = pack(put_mat("p_cmatrix", A, True)
                      + put_mat("transformed_param_matrix", I2, True))
        good_ev = pack(put_mat("p_cmatrix", A, True)
                       + put_mat("transformed_param_matrix", V_swap, True))
        self.assertEqual(
            g.verify_decomp_invariant("eigenvectors", ref_ev, good_ev)[1], [])
        bad_ev = pack(put_mat("p_cmatrix", A, True)
                      + put_mat("transformed_param_matrix",
                                [[0.6 + 0j, 0j], [0.8 + 0j, 1 + 0j]], True))
        self.assertTrue(
            g.verify_decomp_invariant("eigenvectors", ref_ev, bad_ev)[1])
        # Repeating column 0 across all columns must fail Rayleigh spectrum check.
        rep_ev = pack(put_mat("p_cmatrix", A, True)
                      + put_mat("transformed_param_matrix",
                                [[1 + 0j, 1 + 0j], [0j, 0j]], True))
        self.assertTrue(any(
            "Rayleigh spectrum" in e
            for e in g.verify_decomp_invariant("eigenvectors", ref_ev,
                                               rep_ev)[1]))

        # 4. svd: sign-flipped real & phase-flipped complex singular vectors pass;
        # corrupted reconstruction fails.
        Ar = [[3.0, 0.0], [0.0, 1.0]]
        Ac = [[3 + 0j, 0j], [0j, 1 + 0j]]
        Sr = [[ -1.0, 0.0], [0.0, -1.0]]
        Sc = [[1j, 0j], [0j, -1j]]
        ref_svd = pack(put_mat("p_matrix", Ar, False)
                       + put_mat("p_cmatrix", Ac, True)
                       + put_mat("transformed_param_svd_tuple:1", I2, False)
                       + put_vec("transformed_param_svd_tuple:2", [3.0, 1.0], False)
                       + put_mat("transformed_param_svd_tuple:3", I2, False)
                       + put_mat("transformed_param_csvd_tuple:1", I2, True)
                       + put_vec("transformed_param_csvd_tuple:2", [3.0, 1.0], False)
                       + put_mat("transformed_param_csvd_tuple:3", I2, True))
        good_svd = pack(put_mat("p_matrix", Ar, False)
                        + put_mat("p_cmatrix", Ac, True)
                        + put_mat("transformed_param_svd_tuple:1", Sr, False)
                        + put_vec("transformed_param_svd_tuple:2", [3.0, 1.0], False)
                        + put_mat("transformed_param_svd_tuple:3", Sr, False)
                        + put_mat("transformed_param_csvd_tuple:1", Sc, True)
                        + put_vec("transformed_param_csvd_tuple:2", [3.0, 1.0], False)
                        + put_mat("transformed_param_csvd_tuple:3", Sc, True))
        self.assertEqual(
            g.verify_decomp_invariant("svd", ref_svd, good_svd)[1], [])
        bad_svd = pack(put_mat("p_matrix", Ar, False)
                       + put_mat("p_cmatrix", Ac, True)
                       + put_mat("transformed_param_svd_tuple:1", Sr, False)
                       + put_vec("transformed_param_svd_tuple:2", [3.0, 1.0], False)
                       + put_mat("transformed_param_svd_tuple:3", I2, False)
                       + put_mat("transformed_param_csvd_tuple:1", Sc, True)
                       + put_vec("transformed_param_csvd_tuple:2", [3.0, 1.0], False)
                       + put_mat("transformed_param_csvd_tuple:3", Sc, True))
        self.assertTrue(
            g.verify_decomp_invariant("svd", ref_svd, bad_svd)[1])

        # 5 & 6. svd_U / svd_V: sign/phase flips pass; non-diagonal rotation fails.
        rot = [[0.6, -0.8], [0.8, 0.6]]
        ref_f = pack(put_mat("p_matrix", Ar, False)
                     + put_mat("p_cmatrix", Ac, True)
                     + put_mat("transformed_param_matrix", I2, False)
                     + put_mat("transformed_param_cmatrix", I2, True))
        good_f = pack(put_mat("p_matrix", Ar, False)
                      + put_mat("p_cmatrix", Ac, True)
                      + put_mat("transformed_param_matrix", Sr, False)
                      + put_mat("transformed_param_cmatrix", Sc, True))
        bad_f = pack(put_mat("p_matrix", Ar, False)
                     + put_mat("p_cmatrix", Ac, True)
                     + put_mat("transformed_param_matrix", rot, False)
                     + put_mat("transformed_param_cmatrix", Sc, True))
        for kind in ("svd_U", "svd_V"):
            self.assertEqual(
                g.verify_decomp_invariant(kind, ref_f, good_f)[1], [])
            self.assertTrue(
                g.verify_decomp_invariant(kind, ref_f, bad_f)[1])
            # Swapping columns with distinct singular values must fail order check.
            swap = [[0.0, 1.0], [1.0, 0.0]]
            swap_f = pack(put_mat("p_matrix", Ar, False)
                          + put_mat("p_cmatrix", Ac, True)
                          + put_mat("transformed_param_matrix", swap, False)
                          + put_mat("transformed_param_cmatrix", Sc, True))
            self.assertTrue(any(
                "order" in e or "non-increasing" in e
                for e in g.verify_decomp_invariant(kind, ref_f, swap_f)[1]))

        # Point-level grad exceptions must never swallow decomp_invariant failures.
        svd_entry = {
            "cause": "deg grad",
            "decomp_invariant": "svd",
            "points": {"1": "mismatch"},
            "allowed_mismatches": ["lp_grad["],
        }
        self.assertIsNone(g.ledger_verdict(
            "points", {"1": "mismatch"}, svd_entry,
            ["point 1: lp_grad[5] stanli=0 CmdStan=nan rel=nan"]))
        self.assertIn("REGRESSED", g.ledger_verdict(
            "points", {"1": "mismatch"}, svd_entry,
            ["point 1: decomp svd_real.U not unitary (err=1.41)"]))

        # allowed_max_rel enforces finite numeric upper bound on mismatches.
        cap_entry = {
            "cause": "bounded polish delta",
            "points": {"4": "mismatch"},
            "allowed_mismatches": ["lp_grad[3] "],
            "allowed_max_rel": 1e-7,
        }
        self.assertIsNone(g.ledger_verdict(
            "points", {"4": "mismatch"}, cap_entry,
            ["point 4: lp_grad[3] stanli=1.0 CmdStan=1.0 rel=4.02e-09"]))
        self.assertIn("REGRESSED", g.ledger_verdict(
            "points", {"4": "mismatch"}, cap_entry,
            ["point 4: lp_grad[3] stanli=1.0 CmdStan=1.0 rel=5.0e-07"]))
        self.assertIn("REGRESSED", g.ledger_verdict(
            "points", {"4": "mismatch"}, cap_entry,
            ["point 4: lp_grad[3] stanli=0 CmdStan=nan rel=inf"]))
        self.assertIn("REGRESSED", g.ledger_verdict(
            "points", {"4": "mismatch"}, cap_entry,
            ["point 4: lp_grad[3] differs"]))
        # Unrounded compare_values output must catch just-above-cap values
        # that .3g formatting would have rounded down to 1e-07.
        just_over = g.compare_values(
            ["1.0"], [repr(1.0 + 1.0004e-7)], "lp_grad")
        self.assertEqual(len(just_over), 1)
        self.assertIn("REGRESSED", g.ledger_verdict(
            "points", {"4": "mismatch"},
            {"cause": "cap", "points": {"4": "mismatch"},
             "allowed_mismatches": ["lp_grad[0] "],
             "allowed_max_rel": 1e-7},
            [f"point 4: {just_over[0]}"]))

        # Shared validate_ledger() contract.
        known = {"m.stan"}
        self.assertEqual(
            g.validate_ledger(
                {"m.stan": {"cause": "ok", "decomp_invariant": "schur"}},
                known, g.DIVERGES[1:], g.POINT_VERDICTS[2:],
                valid_points={"0", "1"}, check_cause=True), [])
        self.assertEqual(
            g.validate_ledger(
                {"m.stan": {"cause": "ok", "decomp_invariant": "svd",
                            "points": {"1": "mismatch"}}},
                known, g.DIVERGES[1:], g.POINT_VERDICTS[2:],
                valid_points={"0", "1"}, check_cause=True), [])
        self.assertTrue(g.validate_ledger(
            {"m.stan": {"cause": "bad", "decomp_invariant": "bogus"}},
            known, g.DIVERGES[1:], g.POINT_VERDICTS[2:]))
        self.assertTrue(g.validate_ledger(
            {"m.stan": {"cause": "bad", "status": "timeout",
                        "decomp_invariant": "schur"}},
            known, g.DIVERGES[1:], g.POINT_VERDICTS[2:]))

    def test_untriaged_cause_fails(self):
        entry = {"status": "timeout", "cause": "UNTRIAGED: stanli hangs"}
        self.assertIn("named cause", g.ledger_verdict("timeout", {}, entry))

    def test_update_keeps_causes_that_still_apply(self):
        old = {"a.stan": {"status": "unsupported", "cause": "kept"},
               "b.stan": {"status": "unsupported", "cause": "dropped"}}
        results = {"a.stan": ("unsupported", {}, ["new message"]),
                   "b.stan": ("verified", {}, []),
                   "c.stan": ("points", {"0": "mismatch"}, ["lp_grad[0]"])}
        new = g.update_ledger(old, results)
        self.assertEqual(new["a.stan"]["cause"], "kept")
        self.assertNotIn("b.stan", new)
        self.assertTrue(new["c.stan"]["cause"].startswith("UNTRIAGED"))

    def test_update_writes_only_divergences(self):
        old = {"a.stan": {"status": "cmdstan_crashed", "cause": "x"},
               "b.stan": {"status": "rejected_both", "cause": "y"}}
        results = {"a.stan": ("cmdstan_crashed", {}, ["boom"]),
                   "b.stan": ("rejected_both", {}, ["msg"]),
                   "c.stan": ("data_rejected", {}, ["msg"]),
                   "d.stan": ("stanc_rejected", {}, ["msg"]),
                   "e.stan": ("unsupported", {}, ["no"])}
        self.assertEqual(g.update_ledger(old, results),
                         {"e.stan": {"status": "unsupported", "cause": "no"}})



class ShardTest(unittest.TestCase):
    def test_the_shards_select_every_model_exactly_once(self):
        models = [f"dir{i % 7}/model_{i}.stan" for i in range(1390)]
        for count in (1, 2, 16, 17):
            with self.subTest(count=count):
                shards = [g.shard_models(models, f"{index}/{count}")
                          for index in range(count)]
                chosen = [model for shard in shards for model in shard]
                self.assertEqual(sorted(chosen), sorted(models))
                sizes = [len(shard) for shard in shards]
                self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_no_shard_selects_every_model(self):
        self.assertEqual(g.shard_models(["a", "b"], ""), ["a", "b"])


class RecordScopeTest(unittest.TestCase):
    """A new ref_driver_sha256 covers the whole corpus, so only a whole
    recording may write it."""

    @staticmethod
    def args(filter="", shard=""):
        return mock.Mock(filter=filter, shard=shard)

    def test_a_new_driver_rejects_a_shard_or_a_filter(self):
        for args in (self.args(shard="0/4"), self.args(filter="brms")):
            with self.subTest(filter=args.filter, shard=args.shard), \
                    self.assertRaises(SystemExit):
                g.check_record_scope(False, args, {"a.stan": {}})

    def test_a_new_driver_allows_the_whole_corpus(self):
        g.check_record_scope(False, self.args(), {"a.stan": {}})

    def test_the_same_driver_allows_a_shard_or_a_filter(self):
        g.check_record_scope(True, self.args(shard="0/4"), {"a.stan": {}})
        g.check_record_scope(True, self.args(filter="brms"), {"a.stan": {}})

    def test_a_first_recording_may_be_partial(self):
        g.check_record_scope(False, self.args(shard="0/4"), {})


class RecordWriteTest(unittest.TestCase):
    """record() writes the new ref_driver_sha256 only when every row in
    the file comes from that driver."""

    MODELS = ["good.stan", "bad.stan"]
    NEW = "new" * 8

    def refs(self, driver, source="old", commit="pin1"):
        """A references file that `driver` recorded for every model."""
        return {"toolchain": {"ref_driver_sha256": driver,
                              "cmdstan_commit": commit,
                              "stan_commit": commit,
                              "math_commit": commit},
                "models": {m: {"outcome": "ok", "source_sha256": source}
                           for m in self.MODELS}}

    def record(self, refs, fail, real_stale=False):
        """Record both models over `refs`; return what record() wrote, the
        models that it tried, its errors and its output."""
        ctx = {"overrides": {}, "data": {"models": {}}, "refs": refs}
        tried = []

        def model_input(path, *a):
            tried.append(path)
            if fail and path == "bad.stan":
                raise RuntimeError(f"{path}: CmdStan build failed: cc_fail")
            return pathlib.Path(path), None

        cmdstan_ref = mock.Mock()
        cmdstan_ref.driver_digest.return_value = self.NEW
        cmdstan_ref.compile_cmd.return_value = [
            "clang++", "-O3", "-include", "h", "M", "D", "-lx", "-o", "E"]
        written = []
        stale = g.stale if real_stale else (lambda m, c: True)
        with tempfile.TemporaryDirectory() as tmp:
            work = pathlib.Path(tmp)
            drv_o = work / f"ref_driver-{self.NEW[:16]}.o"
            drv_o.touch()
            cmdstan_ref.compile_driver_object.return_value = drv_o
            args = mock.Mock(cmdstan=work, stanc=work / "stanc",
                             ref_objs=work / "objs", work=work, jobs=1,
                             all=False, build_objects=False, filter="",
                             shard="")
            tc = mock.MagicMock()
            tc.git_head.return_value = "pin1"
            with mock.patch.dict(sys.modules, cmdstan_ref=cmdstan_ref), \
                    mock.patch.object(g, "toolchain", tc), \
                    mock.patch.object(g, "corpus_models",
                                      lambda: list(self.MODELS)), \
                    mock.patch.object(g, "stale", stale), \
                    mock.patch.object(g, "model_input", model_input), \
                    mock.patch.object(g, "source_digest", lambda p: "new"), \
                    mock.patch.object(g, "run_process",
                                      lambda *a: (0, "v\n", "")), \
                    mock.patch.object(g, "write_xz",
                                      lambda p, v: written.append(v)), \
                    mock.patch.object(g, "load_gz",
                                      lambda p: written[-1]), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                errors = g.record(list(self.MODELS), ctx, args)
        return written, sorted(tried), errors, out.getvalue()

    def test_a_new_driver_with_a_failure_leaves_the_file_untouched(self):
        # Every row matches the current sources, so only the driver
        # decides whether a retry records them again.
        refs = self.refs("old", source="new")
        written, tried, errors, out = self.record(refs, fail=True)
        self.assertEqual(len(errors), 1)
        self.assertIn("untouched", out)
        # The retry starts from whatever the file now holds. It still
        # names the old driver, so the real stale() check records every
        # model again rather than none.
        on_disk = written[-1] if written else refs
        self.assertEqual(on_disk, self.refs("old", source="new"))
        written, _, errors, out = self.record(on_disk, fail=False,
                                              real_stale=True)
        self.assertEqual(errors, [])
        # stale() also calls model_input(), so count what record() chose.
        self.assertIn("recording 2 models", out)
        self.assertEqual(written[0]["toolchain"]["ref_driver_sha256"],
                         self.NEW)

    def test_a_first_recording_with_a_failure_writes_the_rest(self):
        refs = {"toolchain": {}, "models": {}}
        written, _, errors, out = self.record(refs, fail=True)
        self.assertEqual(len(errors), 1)
        self.assertNotIn("untouched", out)
        self.assertEqual(len(written), 1)
        self.assertEqual(list(written[0]["models"]), ["good.stan"])
        self.assertEqual(written[0]["toolchain"]["ref_driver_sha256"],
                         self.NEW)

    def test_a_new_driver_without_failures_writes_the_file(self):
        written, _, errors, _ = self.record(self.refs("old"), fail=False)
        self.assertEqual(errors, [])
        self.assertEqual(len(written), 1)
        self.assertEqual(written[0]["toolchain"]["ref_driver_sha256"],
                         self.NEW)
        self.assertEqual(written[0]["models"]["bad.stan"]["outcome"],
                         "no_data")

    def test_the_same_driver_keeps_a_partial_recording(self):
        written, _, errors, _ = self.record(self.refs(self.NEW), fail=True)
        self.assertEqual(len(errors), 1)
        self.assertEqual(len(written), 1)
        models = written[0]["models"]
        self.assertEqual(models["good.stan"]["outcome"], "no_data")
        # The failed model keeps its old row; its stale source_sha256
        # makes the next recording try it again.
        self.assertEqual(models["bad.stan"]["source_sha256"], "old")

    def test_a_pin_bump_invalidates_the_old_recording(self):
        refs = self.refs(self.NEW, source="new", commit="old-pin")
        written, _, errors, out = self.record(refs, fail=True)
        self.assertEqual(len(errors), 1)
        self.assertIn("untouched", out)
        self.assertEqual(written, [])


class GoodDataCheckTest(unittest.TestCase):
    """Tests for tools/gen_stanc3_good_data.py's corpus_sha256 and static checks."""

    def _write_fixture(self, root, *, stanc3_sha="a" * 40,
                       corpus_sha=None, models=None, ledger=None,
                       overrides=None, canonical=True):
        corpus = root / "good"
        corpus.mkdir(exist_ok=True)
        suite = root / "suite"
        suite.mkdir(exist_ok=True)
        sources = {"a.stan": b"parameters { real x; }\n",
                   "sub/b.stan": b"data { int N; }\n"}
        hashes = {}
        for rel, body in sources.items():
            p = corpus / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(body)
            hashes[rel] = gd.sha256(body)
        if models is None:
            models = {
                "a.stan": {
                    "source_sha256": hashes["a.stan"],
                    "data": {},
                    "origin": "none_needed",
                    "attempts": 1,
                    "accepted": True,
                    "note": "",
                },
                "sub/b.stan": {
                    "source_sha256": hashes["sub/b.stan"],
                    "data": {"N": 1},
                    "origin": "generated",
                    "attempts": 1,
                    "accepted": True,
                    "note": "",
                },
            }
        doc = {
            "schema": 1,
            "corpus_sha256": (gd.corpus_digest(hashes)
                              if corpus_sha is None else corpus_sha),
            "stanc3_sha": stanc3_sha,
            "models": models,
        }
        out = suite / "data.json.gz"
        if canonical:
            out.write_bytes(gd.serialize(doc))
        else:
            out.write_bytes(gzip.compress(
                (json.dumps(doc, indent=2) + "\n").encode(), mtime=0))
        ledger_path = suite / "ledger.json"
        ledger_path.write_text(json.dumps(ledger or {}, indent=1) + "\n")
        overrides_path = suite / "overrides.json"
        overrides_path.write_text(json.dumps(overrides or {}, indent=1) + "\n")
        return corpus, suite, out, ledger_path, overrides_path, hashes

    def test_check_accepts_different_stanc3_sha_when_corpus_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus, suite, out, ledger, overrides, _ = self._write_fixture(
                pathlib.Path(tmp), stanc3_sha="b" * 40)
            buf = io.StringIO()
            with mock.patch.object(gd, "pinned_sha", lambda: "c" * 40), \
                    contextlib.redirect_stdout(buf):
                rc = gd.check(out, corpus, ledger, overrides, suite)
            self.assertEqual(rc, 0)
            self.assertIn("ok: 2 models", buf.getvalue())

    def test_check_fails_when_corpus_model_changes_or_is_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus, suite, out, ledger, overrides, _ = self._write_fixture(
                pathlib.Path(tmp))
            (corpus / "a.stan").write_bytes(b"parameters { real y; }\n")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = gd.check(out, corpus, ledger, overrides, suite)
            self.assertEqual(rc, 1)
            self.assertIn("corpus_sha256", err.getvalue())
            self.assertIn("source changed: a.stan", err.getvalue())

    def test_check_static_validates_structure_canonical_and_cross_refs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, suite, out, ledger, overrides, _ = self._write_fixture(root)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    gd.check_static(out, ledger, overrides, suite), 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, suite, out, ledger, overrides, _ = self._write_fixture(
                root, canonical=False)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = gd.check_static(out, ledger, overrides, suite)
            self.assertEqual(rc, 1)
            self.assertIn("canonical form", err.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, suite, out, ledger, overrides, _ = self._write_fixture(
                root,
                ledger={"ghost.stan": {"status": "unsupported", "cause": "x"},
                        "a.stan": {"status": "unsupported", "cause": "UNTRIAGED: y"}},
                overrides={"sub/b.stan": {"note": "test", "data": "missing.json"}})
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = gd.check_static(out, ledger, overrides, suite)
            self.assertEqual(rc, 1)
            text = err.getvalue()
            self.assertIn("ledger entry for unknown model: ghost.stan", text)
            self.assertIn("UNTRIAGED", text)
            self.assertIn("missing data file: missing.json", text)

    def test_refresh_metadata_preserves_model_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus, suite, out, ledger, overrides, hashes = self._write_fixture(
                pathlib.Path(tmp), stanc3_sha="1" * 40, corpus_sha="0" * 64)
            before_models = gd.load(out)["models"]
            with contextlib.redirect_stdout(io.StringIO()):
                rc = gd.refresh_metadata(out, corpus, stanc3_sha="2" * 40)
            self.assertEqual(rc, 0)
            after = gd.load(out)
            self.assertEqual(after["models"], before_models)
            self.assertEqual(after["corpus_sha256"], gd.corpus_digest(hashes))
            self.assertEqual(after["stanc3_sha"], "2" * 40)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    gd.check(out, corpus, ledger, overrides, suite), 0)

    def test_refresh_metadata_refuses_drifted_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus, _, out, _, _, _ = self._write_fixture(pathlib.Path(tmp))
            (corpus / "new.stan").write_bytes(b"model {}\n")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = gd.refresh_metadata(out, corpus, stanc3_sha="2" * 40)
            self.assertEqual(rc, 1)
            self.assertIn("missing: new.stan", err.getvalue())


if __name__ == "__main__":
    unittest.main()
