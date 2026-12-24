#!/usr/bin/env python3
"""Tests for the corpus replay's per-point verdicts.

tools/verify_refs.py is the strongest oracle in the project and had no
test of its own. What is tested here is the part that decides whether a
run at a point with no recorded reference passed -- in particular that a
crash is reported as a crash, which is the failure a month of green
corpus runs missed while reductions_allowed segfaulted at point 2.

A stub stanli_check (a shell script that prints whatever the case wants,
or kills itself) stands in for the real binary, so the verdicts are
exercised without a build.
"""

from __future__ import annotations

import pathlib
import copy
from decimal import Decimal
import json
import math
import stat
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

from verify_refs import (ILL_CONDITIONED, KNOWN_GAPS,  # noqa: E402
                         POINTS, QUARANTINED, SCHEMA,
                         check_model, load_refs, model_files, probe_point)
import verify_sample  # noqa: E402
import toolchain  # noqa: E402
import verify_refs  # noqa: E402
import check_status  # noqa: E402
from corpus_inventory import corpus_cases, local_cases, source_digest
from verify_sample import evaluate, record_wa, write_refs  # noqa: E402

# A model that exists under tests/regressions, so model_files resolves real
# paths without unpacking a posteriordb dataset. The stub never reads
# them; they only have to be there.
MODEL = "while_counter_size"
# One point's reference: lp and two gradients, agreeing with CmdStan.
VALUES = {"values": ["-3.5", "1", "-2"], "status": "VERIFIED",
          "max_rel": 0.0, "max_ulp": 0}
REF = {"primary": 0, "points": {str(p): VALUES for p in POINTS}}


def compiled(fallbacks=(), section="graph", truncated=None):
    """Shell that writes stanli_check's compile record to $status."""
    record = {"record": "compile", "ok": True,
              "interpreter_fallbacks": list(fallbacks),
              "write_array": {"section": section, "columns": 1,
                              "truncated": truncated}}
    return f"echo '{json.dumps(record)}' > \"$status\"\n"


def stub(tmp, body, wa=True, head=""):
    """A stanli_check stub that emits unified JSONL records into --status-json.

    `body` runs inside a subshell per point; any protocol lines it prints
    (OK / EVAL_FAIL / COMPILE_FAIL / WANAMES / WAVALS) are translated into
    the corresponding JSONL fields in `$status` (unless the body explicitly
    writes a torn/custom record and kills itself or exits early).
    """
    path = pathlib.Path(tmp) / "stanli_check_stub.sh"
    helper = pathlib.Path(tmp) / "stub_emit.py"
    helper.write_text(
        "import json, pathlib, sys\n"
        "status_path, point, ok_flag, text_path = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]\n"
        "raw = pathlib.Path(text_path).read_bytes()\n"
        "text = raw.decode('utf-8', errors='replace')\n"
        "lines = [l.removesuffix('\\r') for l in text.split('\\n')]\n"
        "compile_fail = None\n"
        "eval_fail = None\n"
        "ok_vals = None\n"
        "wanames = None\n"
        "wavals = None\n"
        "for line in lines:\n"
        "    if line.startswith('COMPILE_FAIL '):\n"
        "        compile_fail = line[len('COMPILE_FAIL '):]\n"
        "    elif line.startswith('EVAL_FAIL'):\n"
        "        eval_fail = line[len('EVAL_FAIL'):].strip()\n"
        "    elif line.startswith('OK '):\n"
        "        ok_vals = line[3:].split()\n"
        "    elif line == 'OK':\n"
        "        ok_vals = []\n"
        "    elif line.startswith('WANAMES ') and not line.startswith('WANAMES FAIL'):\n"
        "        wanames = line[8:].split(',') if line[8:] else []\n"
        "    elif line.startswith('WAVALS ') and not line.startswith('WAVALS FAIL'):\n"
        "        wavals = line[7:].split()\n"
        "    elif line == 'WAVALS':\n"
        "        wavals = []\n"
        "out = pathlib.Path(status_path)\n"
        "if ok_flag == 'false' or (eval_fail is not None and ok_vals is None):\n"
        "    rec = {'record': 'point', 'point': point, 'ok': False, 'error': 'domain_error', 'message': eval_fail or ''}\n"
        "    with out.open('a') as f: f.write(json.dumps(rec) + '\\n')\n"
        "elif compile_fail is not None:\n"
        "    rec = {'record': 'compile', 'ok': False, 'stage': 'model', 'error': 'compile_error', 'message': compile_fail}\n"
        "    out.write_text(json.dumps(rec) + '\\n')\n"
        "else:\n"
        "    rec = {'record': 'point', 'point': point, 'ok': True, 'lp_grad': ok_vals if ok_vals is not None else []}\n"
        "    if wanames is not None and wavals is not None:\n"
        "        rec['wa'] = {'names': wanames, 'values': wavals}\n"
        "    with out.open('a') as f: f.write(json.dumps(rec) + '\\n')\n",
        encoding="utf-8",
    )
    row = ('if [ -n "$wa" ]; then echo "WANAMES a"; echo "WAVALS 1"; fi\n'
           if wa else "")
    record = ('{\\"record\\": \\"point\\", \\"point\\": $point, '
              '\\"ok\\": $ok}\\n')
    path.write_text("#!/bin/sh\npoint=0\npoints=\nwa=\nstatus=/dev/null\n"
                    f'echo "$*" >> "{pathlib.Path(tmp) / "calls"}"\n'
                    'while [ $# -gt 0 ]; do\n'
                    '  [ "$1" = --point ] && point=$2\n'
                    '  [ "$1" = --points ] && points=$2\n'
                    '  [ "$1" = --wa-values ] && wa=1\n'
                    '  [ "$1" = --status-json ] && status=$2\n'
                    '  shift\n'
                    "done\n" + compiled() + head + "\n"
                    f'point_record() {{ "{sys.executable}" "{helper}" "$status" "$point" "$ok" "$_out"; }}\n'
                    'run_one() {\n'
                    '  _out="${TMPDIR:-/tmp}/stanli_stub_$$_$point"\n'
                    '  ok=true\n'
                    '  (\n' + row + body + '\n'
                    '    echo "__STUB_OK__=$ok" > "$_out.ok"\n'
                    '  ) > "$_out"\n'
                    '  _rc=$?\n'
                    '  if [ "$status" = /dev/null ]; then cat "$_out"; fi\n'
                    '  if [ $_rc -ne 0 ]; then rm -f "$_out" "$_out.ok"; exit $_rc; fi\n'
                    '  if [ ! -f "$_out.ok" ]; then rm -f "$_out"; exit 0; fi\n'
                    '  _ok=true\n'
                    '  . "$_out.ok" && _ok=$__STUB_OK__\n'
                    f'  "{sys.executable}" "{helper}" "$status" "$point" "$_ok" "$_out"\n'
                    '  rm -f "$_out" "$_out.ok"\n'
                    '}\n'
                    'if [ -z "$points" ]; then\n'
                    '  run_one\n'
                    'else\n'
                    '  for point in $(echo "$points" | tr , " "); do\n'
                    '    run_one\n'
                    '  done\n'
                    'fi\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def calls(tmp):
    """The argument lists the stub in `tmp` ran with, in order."""
    log = pathlib.Path(tmp) / "calls"
    return log.read_text().splitlines() if log.exists() else []


class StatusFileTest(unittest.TestCase):
    """check_status.read, on the files a crash can leave."""

    def read(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "status.jsonl"
            path.write_bytes(data)
            return check_status.read(path)

    COMPILE = b'{"record": "compile", "ok": true}\n'
    POINT0 = b'{"record": "point", "point": 0, "ok": true}\n'

    def test_a_torn_record_keeps_the_records_before_it(self):
        # Torn in the middle of a two-byte UTF-8 character, and in the
        # middle of the JSON.
        for tail in (b'{"record": "point", "point": 1, "message": "\xc3',
                     b'{"record": "point", "poi', b"{"):
            with self.subTest(tail=tail):
                status = self.read(self.COMPILE + self.POINT0 + tail)
                self.assertTrue(status.torn)
                self.assertTrue(status.compile["ok"])
                self.assertEqual(list(status.points), [0])

    def test_a_whole_file_is_not_torn(self):
        status = self.read(self.COMPILE + self.POINT0)
        self.assertFalse(status.torn)
        self.assertEqual(list(status.points), [0])

    def test_a_line_separator_in_a_message_stays_in_its_record(self):
        record = {"record": "point", "point": 1, "ok": False,
                  "error": "domain_error",
                  "message": "bad x\u2028COMPILE_FAIL y\x85z"}
        status = self.read(self.COMPILE + json.dumps(
            record, ensure_ascii=False).encode() + b"\n")
        self.assertFalse(status.torn)
        self.assertEqual(status.points[1], record)


class ComparePointsTest(unittest.TestCase):
    """cmdstan_ref.compare_points, with canned JSONL records for both engines."""

    @staticmethod
    def compare(ref_lp_grad, got_lp_grad):
        import cmdstan_ref

        def make_status(vals):
            rec = ({"record": "point", "point": 0, "ok": True,
                    "lp_grad": vals}
                   if vals is not None
                   else {"record": "point", "point": 0, "ok": False,
                         "error": "domain_error", "message": "rejected"})
            return check_status.CheckStatus(
                compile={"record": "compile", "ok": True}, points={0: rec})

        def run(cmd):
            st = make_status(got_lp_grad if "stanli_check" in cmd[0] or "check" == cmd[0] else ref_lp_grad)
            return unittest.mock.Mock(stdout=""), st
        return cmdstan_ref.compare_points("ref", "check", "m.stan", "d.json",
                                          lambda a, b: abs(a - b), n=1,
                                          run=run)

    def test_a_stray_word_after_a_number_is_still_one_side_threw(self):
        self.assertEqual(self.compare(["1", "bogus"], None),
                         (0, 0, ("one_side_threw", "point 0")))

    def test_an_all_nan_reference_is_a_rejection(self):
        self.assertEqual(self.compare(["nan", "nan"], None),
                         (0, 0, None))

    def test_missing_or_torn_status_is_crash_not_rejection(self):
        import cmdstan_ref

        def run_crash(cmd):
            if "ref" in cmd[0]:
                st = check_status.CheckStatus(compile={"record": "compile", "ok": True}, torn=True)
            else:
                st = check_status.CheckStatus(compile={"record": "compile", "ok": True}, points={})
            return unittest.mock.Mock(stdout=""), st

        self.assertEqual(
            cmdstan_ref.compare_points("ref", "check", "m.stan", "d.json",
                                       lambda a, b: abs(a - b), n=1, run=run_crash),
            (0, 0, ("ref_crashed", "point 0")),
        )

        def run_stanli_crash(cmd):
            if "ref" in cmd[0]:
                st = check_status.CheckStatus(
                    compile={"record": "compile", "ok": True},
                    points={0: {"record": "point", "point": 0, "ok": False, "error": "domain_error"}},
                )
            else:
                st = check_status.CheckStatus(compile={"record": "compile", "ok": True}, torn=True)
            return unittest.mock.Mock(stdout=""), st

        self.assertEqual(
            cmdstan_ref.compare_points("ref", "check", "m.stan", "d.json",
                                       lambda a, b: abs(a - b), n=1, run=run_stanli_crash),
            (0, 0, ("stanli_crashed", "point 0")),
        )

    def test_compile_failure_is_not_treated_as_crash(self):
        ref_ok = (
            unittest.mock.Mock(returncode=0),
            check_status.CheckStatus(
                compile={"record": "compile", "ok": True},
                points={0: {"record": "point", "point": 0, "ok": True,
                            "lp_grad": ["-1.0", "0.5"]}},
            ),
        )
        stanli_compile_fail = (
            unittest.mock.Mock(returncode=1),
            check_status.CheckStatus(
                compile={"record": "compile", "ok": False,
                         "error": "compile_error", "message": "unsupported"},
                points={},
            ),
        )
        with unittest.mock.patch("verify_sample.check_status.run_check",
                                 side_effect=[ref_ok, stanli_compile_fail]):
            ref, _, got, _ = evaluate("ref", "check", "m.stan", "d.json", 0)
        self.assertEqual(ref, ["-1.0", "0.5"])
        self.assertIsNone(got)

        ref_crash = (
            unittest.mock.Mock(returncode=-11),
            check_status.CheckStatus(compile=None, points={}),
        )
        with unittest.mock.patch("verify_sample.check_status.run_check",
                                 return_value=ref_crash):
            with self.assertRaises(RuntimeError):
                evaluate("ref", "check", "m.stan", "d.json", 0)

    def test_compare_points_preserves_explicit_compile_rejection(self):
        import cmdstan_ref

        def compile_fail():
            return (
                unittest.mock.Mock(returncode=1),
                check_status.CheckStatus(
                    compile={"record": "compile", "ok": False,
                             "error": "data_error", "message": "invalid data"},
                    points={},
                ),
            )

        def run_both_reject(cmd):
            return compile_fail()

        self.assertEqual(
            cmdstan_ref.compare_points("ref", "check", "m.stan", "d.json",
                                       lambda a, b: abs(a - b), n=1,
                                       run=run_both_reject),
            (0, 0, None),
        )

        def run_ref_only_reject(cmd):
            if "ref" in cmd[0]:
                return compile_fail()
            return (
                unittest.mock.Mock(returncode=0),
                check_status.CheckStatus(
                    compile={"record": "compile", "ok": True},
                    points={0: {"record": "point", "point": 0, "ok": True,
                                "lp_grad": ["-1.0", "0.5"]}},
                ),
            )

        self.assertEqual(
            cmdstan_ref.compare_points("ref", "check", "m.stan", "d.json",
                                       lambda a, b: abs(a - b), n=1,
                                       run=run_ref_only_reject),
            (0, 0, ("one_side_threw", "point 0")),
        )

    def test_a_bare_ok_reference_is_a_rejection(self):
        self.assertEqual(self.compare([], None),
                         (0, 0, None))


class ProbePointTest(unittest.TestCase):
    """One run, one verdict. probe_point returns ("OK", "") or a failure."""

    def verdict(self, body, point=1):
        with tempfile.TemporaryDirectory() as tmp:
            return probe_point(MODEL, REPO / "tests" / "regressions" / f"{MODEL}.stan",
                               REPO / "tests" / "regressions" / f"{MODEL}.json",
                               stub(tmp, body), point, 60)

    def test_finite_lp_and_gradients_pass(self):
        self.assertEqual(self.verdict('echo "OK -3.5 1 -2"')[0], "OK")

    def test_printed_output_before_result_is_ignored(self):
        self.assertEqual(self.verdict(
            'echo "mother = 1"\necho "OK -3.5 1 -2"')[0], "OK")

    def test_signal_is_a_crash(self):
        status, detail = self.verdict("kill -SEGV $$")
        self.assertEqual(status, "CRASH")
        self.assertIn("signal 11", detail)

    def test_a_printed_ok_does_not_hide_a_signal(self):
        status, detail = self.verdict('echo "OK -3.5 1 -2"\nkill -SEGV $$')
        self.assertEqual(status, "CRASH")
        self.assertEqual(detail, "killed by signal 11")

    def test_silent_nonzero_exit_is_a_crash(self):
        status, detail = self.verdict("exit 3")
        self.assertEqual(status, "CRASH")
        self.assertEqual(detail, "exit 3 with no point record")

    def test_a_printed_ok_does_not_hide_a_nonzero_exit(self):
        # stanli_check exits 0 after every OK it prints, so an OK line
        # followed by exit 3 and no point record is a crash.
        status, detail = self.verdict('echo "OK -3.5 1 -2"\nexit 3')
        self.assertEqual(status, "CRASH")
        self.assertEqual(detail, "exit 3 with no point record")

    def test_a_partial_utf8_character_before_a_signal_is_a_crash(self):
        # The run dies in the middle of a two-byte UTF-8 character on
        # stdout. Decoding stdout must not raise before the signal is read.
        status, detail = self.verdict("printf '\\303'\nkill -SEGV $$")
        self.assertEqual(status, "CRASH")
        self.assertEqual(detail, "killed by signal 11")

    def test_clean_rejection_passes(self):
        # The model is outside its declared support at this point and says
        # so; CmdStan throws in the same place. Not a failure.
        self.assertEqual(self.verdict(
            'ok=false\necho "EVAL_FAIL out of range"')[0], "OK")

    def test_zero_density_passes(self):
        # log(0) is a value both engines produce and agree on.
        self.assertEqual(self.verdict('echo "OK -inf 0 0"')[0], "OK")

    def test_nan_lp_fails(self):
        self.assertEqual(self.verdict('echo "OK nan 0 0"')[0],
                         "POINT_NONFINITE_LP")

    def test_nonfinite_gradient_under_finite_lp_fails(self):
        status, detail = self.verdict('echo "OK -3.5 1 nan"')
        self.assertEqual(status, "POINT_NONFINITE_GRAD")
        self.assertIn("1/2", detail)

    def test_compile_fail_is_not_a_rejection(self):
        # Compiling does not depend on the point, so a model that
        # compiled at its recorded point must compile at every other one.
        self.assertEqual(self.verdict('echo "COMPILE_FAIL no MIR"')[0],
                         "POINT_COMPILE_FAIL")


class CheckModelPointsTest(unittest.TestCase):
    """The replay holds every point to its own recorded reference."""

    REF = REF

    def run_check(self, body, ref=None, model=MODEL, wa=True):
        with tempfile.TemporaryDirectory() as tmp:
            return check_model(model, ref or self.REF,
                               REPO / "nonexistent-pdb", stub(tmp, body, wa),
                               pathlib.Path(tmp), 60, 1e-9)

    def test_agreeing_at_every_point_passes(self):
        self.assertEqual(self.run_check('echo "OK -3.5 1 -2"')[1], "OK")

    def test_interpreter_use_must_be_listed(self):
        interp = compiled(["generated quantities"]) + 'echo "OK -3.5 1 -2"'
        self.assertEqual(self.run_check(interp)[1], "INTERPRETER")
        with unittest.mock.patch.dict(verify_refs.CORPUS_INTERPRETED,
                                      {MODEL: "a test"}):
            self.assertEqual(self.run_check(interp)[1], "OK")
            self.assertEqual(self.run_check('echo "OK -3.5 1 -2"')[1],
                             "INTERPRETER")

    def test_rounding_within_1e9_passes_the_scaled_error_gate(self):
        ref = {**REF, "recorded": {"platform": "another platform"}}
        rounded = 1.0 + 256 * math.ulp(1.0)
        result = self.run_check(f'echo "OK -3.5 {rounded!r} -2"', ref)
        self.assertEqual(result[1], "OK")
        self.assertEqual(result[3], 256)
        self.assertEqual(self.run_check('echo "OK -3.5 1.000001 -2"', ref)[1],
                         "GATE")
        self.assertEqual(self.run_check('echo "OK -3.5 nan -2"', ref)[1],
                         "GATE")

    def test_missing_ulp_reference_provenance_fails(self):
        with unittest.mock.patch.object(verify_refs, "BRMS_FIXTURES",
                                        frozenset({MODEL})):
            self.assertEqual(self.run_check('echo "OK -3.5 1 -2"')[1],
                             "REFERENCE_INCOMPLETE")

    def test_printed_output_before_each_result_is_ignored(self):
        self.assertEqual(self.run_check(
            'echo "mother = $point"\necho "OK -3.5 1 -2"')[1], "OK")

    def test_crash_away_from_the_recorded_point_fails(self):
        # reductions_allowed in miniature: the recorded point matches the
        # reference exactly, and the run still has to fail.
        _, status, _, _, _, detail, _ = self.run_check(
            'if [ "$point" = 2 ]; then kill -SEGV $$; fi\necho "OK -3.5 1 -2"')
        self.assertEqual(status, "CRASH")
        self.assertIn("point 2", detail)
        self.assertIn("signal 11", detail)

    def test_wrong_value_away_from_the_primary_point_fails(self):
        # The whole reason every point carries a reference: a finite
        # gradient that is simply wrong, where nothing used to compare it.
        _, status, rel, _, _, detail, _ = self.run_check(
            'if [ "$point" = 1 ]; then echo "OK -3.5 1 -2.5"; '
            'else echo "OK -3.5 1 -2"; fi')
        self.assertEqual(status, "GATE")
        self.assertIn("point 1", detail)
        self.assertGreater(rel, 1e-9)

    def test_every_point_is_visited(self):
        # Each point appends its number to a witness file; all three must
        # be there when the model passes.
        with tempfile.TemporaryDirectory() as tmp:
            seen = pathlib.Path(tmp) / "seen"
            result = check_model(
                MODEL, self.REF, REPO / "nonexistent-pdb",
                stub(tmp, f'echo "$point" >> {seen}\necho "OK -3.5 1 -2"'),
                pathlib.Path(tmp), 60, 1e-9)
            self.assertEqual(result[1], "OK")
            self.assertEqual(sorted(seen.read_text().split()),
                             [str(p) for p in POINTS])

    def test_a_recorded_rejection_must_be_reproduced(self):
        # CmdStan refuses this point, so the reference holds no values.
        # stanli refusing it too is agreement.
        ref = {"primary": 0, "points": dict(REF["points"],
                                            **{"1": {"status":
                                                     "REJECTED_BOTH"}})}
        self.assertEqual(self.run_check(
            'if [ "$point" = 1 ]; then ok=false; '
            'echo "EVAL_FAIL out of range"; '
            'else echo "OK -3.5 1 -2"; fi', ref)[1], "OK")

    def test_an_all_nan_row_is_the_other_spelling_of_a_rejection(self):
        # stanli_check prints its values rather than refusing them, so a
        # point it cannot evaluate comes back as OK with a row of nan.
        # The recorder reads that row as a rejection (verify_sample's
        # accepted) and records REJECTED_BOTH; the replay has to read it
        # the same way.
        ref = {"primary": 0, "points": dict(REF["points"],
                                            **{"1": {"status":
                                                     "REJECTED_BOTH"}})}
        self.assertEqual(self.run_check(
            'if [ "$point" = 1 ]; then echo "OK nan nan nan"; '
            'else echo "OK -3.5 1 -2"; fi', ref)[1], "OK")

    def test_a_partly_nan_row_is_not_a_rejection(self):
        ref = {"primary": 0, "points": dict(REF["points"],
                                            **{"1": {"status":
                                                     "REJECTED_BOTH"}})}
        _, status, _, _, _, detail, _ = self.run_check(
            'if [ "$point" = 1 ]; then echo "OK nan 1 nan"; '
            'else echo "OK -3.5 1 -2"; fi', ref)
        self.assertEqual(status, "POINT_NOT_REJECTED")
        self.assertIn("point 1", detail)

    def test_accepting_a_point_cmdstan_rejects_fails(self):
        ref = {"primary": 0, "points": dict(REF["points"],
                                            **{"1": {"status":
                                                     "REJECTED_BOTH"}})}
        _, status, _, _, _, detail, _ = self.run_check(
            'echo "OK -3.5 1 -2"', ref)
        self.assertEqual(status, "POINT_NOT_REJECTED")
        self.assertIn("point 1", detail)

    def test_a_missing_write_array_row_fails_without_a_reference(self):
        # The recorder skips the `wa` block when stanli produced no row, so
        # a model whose write_array is broken records no reference for it.
        # Presence is still demanded: every model has a row.
        _, status, _, _, _, detail, _ = self.run_check(
            'if [ "$point" = 1 ]; then echo "OK -3.5 1 -2"; else '
            'echo "WANAMES a"; echo "WAVALS 1"; echo "OK -3.5 1 -2"; fi',
            wa=False)
        self.assertEqual(status, "WA_FAIL")
        self.assertIn("point 1", detail)

    def test_a_failed_write_array_row_fails_without_a_reference(self):
        _, status, _, _, _, detail, _ = self.run_check(
            'if [ "$point" = 2 ]; then echo "WANAMES FAIL unsupported"; '
            'echo "WAVALS FAIL"; else echo "WANAMES a"; echo "WAVALS 1"; fi\n'
            'echo "OK -3.5 1 -2"', wa=False)
        self.assertEqual(status, "WA_FAIL")
        self.assertIn("point 2", detail)

    def test_a_quarantined_point_is_announced_and_not_compared(self):
        # The reference is recorded and deliberately not enforced. The
        # point still has to run without crashing, and every run has to
        # say out loud that it was skipped. Quarantining this test's own
        # model rather than reading whoever is in QUARANTINED today keeps
        # the test alive after the last real entry is deleted.
        with unittest.mock.patch.dict(QUARANTINED, {(MODEL, 1): "test"}):
            _, status, _, _, _, _, notes = self.run_check(
                'if [ "$point" = 1 ]; then echo "OK -3.5 1 nan"; '
                'else echo "OK -3.5 1 -2"; fi')
        self.assertEqual(status, "OK")
        self.assertIn(f"QUARANTINE {MODEL} point 1: test", notes)

    # Crashes that the replay of a quarantined or unreferenced point
    # (probe_point) must report: a SIGSEGV after half a UTF-8 character on
    # stdout, and exit 3 after a printed OK.
    PROBE_CRASHES = (
        ("printf '\\303'; kill -SEGV $$", "killed by signal 11"),
        ('echo "OK -3.5 1 -2"; exit 3', "exit 3 with no point record"))

    def assert_probe_crashes(self, ref=None):
        for crash, detail in self.PROBE_CRASHES:
            with self.subTest(crash=crash):
                _, status, _, _, _, got, _ = self.run_check(
                    f'if [ "$point" = 1 ]; then {crash}; fi\n'
                    'echo "OK -3.5 1 -2"', ref)
                self.assertEqual(status, "CRASH")
                self.assertEqual(got, f"point 1: {detail}")

    def test_a_quarantined_point_may_not_crash(self):
        with unittest.mock.patch.dict(QUARANTINED, {(MODEL, 1): "test"}):
            self.assert_probe_crashes()

    def test_an_unreferenced_point_may_not_crash(self):
        points = {k: v for k, v in REF["points"].items() if k != "1"}
        self.assert_probe_crashes({"primary": 0, "points": points})

    def test_a_mismatch_point_floors_only_its_named_values(self):
        # The named value is held to 4x the deviation recorded at the
        # point, plus the entry's own floor; the other values keep the
        # clean gate.
        pt = {"values": ["-3.5", "1", "-2"], "status": "MISMATCH",
              "max_rel": 1e-6, "max_ulp": 0}
        ref = {"primary": 0, "points": {str(p): pt for p in POINTS}}
        with unittest.mock.patch.dict(verify_refs.MISMATCH_OUTPUTS, {
                MODEL: verify_refs.Mismatch((1,), "a test")}):
            self.assertEqual(self.run_check('echo "OK -3.5 1.000003 -2"', ref)[1],
                             "OK")
            self.assertEqual(self.run_check('echo "OK -3.5 1.00001 -2"', ref)[1],
                             "GATE")
            self.assertEqual(self.run_check('echo "OK -3.5 1 -2.000003"', ref)[1],
                             "GATE")
        with unittest.mock.patch.dict(verify_refs.MISMATCH_OUTPUTS, {
                MODEL: verify_refs.Mismatch((1,), "a test", floor=1e-4)}):
            self.assertEqual(self.run_check('echo "OK -3.5 1.00001 -2"', ref)[1],
                             "OK")

    def test_a_mismatch_limit_holds_its_value_below_the_recorded_rule(self):
        # The point recorded a deviation of 0.5, so the 4x rule allows 2:
        # wide enough for lp to change sign. lp's own limit keeps it tight
        # while grad[1] keeps the rule.
        pt = {"values": ["-3.5", "1", "-2"], "status": "MISMATCH",
              "max_rel": 0.5, "max_ulp": 0}
        ref = {"primary": 0, "points": {str(p): pt for p in POINTS}}
        with unittest.mock.patch.dict(verify_refs.MISMATCH_OUTPUTS, {
                MODEL: verify_refs.Mismatch((0, 1), "a test",
                                            limits={0: 1e-6})}):
            self.assertEqual(self.run_check('echo "OK -3.5 2 -2"', ref)[1], "OK")
            self.assertEqual(self.run_check('echo "OK 3.5 1 -2"', ref)[1], "GATE")
            self.assertEqual(self.run_check('echo "OK -3.50001 1 -2"', ref)[1],
                             "GATE")
        with self.assertRaises(ValueError):
            verify_refs.Mismatch((1,), "a test", limits={0: 1e-6})

    def test_an_ill_conditioned_model_floors_only_its_gradient(self):
        # Which of these models' points come out clean is a property of
        # the machine that recorded them, so a clean point in one of them
        # gets the floor too, and the run says the floor carried it.
        body = ('if [ "$point" = 2 ]; then echo "OK -3.5 1 -2.000001"; '
                'else echo "OK -3.5 1 -2"; fi')
        self.assertEqual(self.run_check(body)[1], "GATE")
        with unittest.mock.patch.dict(ILL_CONDITIONED, {MODEL: "test"}):
            _, status, _, _, _, _, notes = self.run_check(body)
            self.assertEqual(status, "OK")
            self.assertIn(f"FLOORED {MODEL} point 2: 5.00e-07", " ".join(notes))
            self.assertNotIn("point 1", " ".join(notes))
            # 5e-6 is under the old 3.3% floor and over the measured one.
            self.assertEqual(self.run_check('echo "OK -3.5 1 -2.00001"')[1],
                             "GATE")
            # lp keeps the clean gate.
            self.assertEqual(self.run_check('echo "OK -3.50001 1 -2"')[1],
                             "GATE")

    def test_an_ill_conditioned_log_density_keeps_its_own_limit(self):
        lp_off = 'echo "OK -3.50000001 1 -2"'  # 2.9e-9 relative
        with unittest.mock.patch.dict(ILL_CONDITIONED, {MODEL: "test"}):
            self.assertEqual(self.run_check(lp_off)[1], "GATE")
            with unittest.mock.patch.dict(verify_refs.ILL_CONDITIONED_LP_GATE,
                                          {MODEL: 5e-8}):
                self.assertEqual(self.run_check(lp_off)[1], "OK")
                result = self.run_check('echo "OK -3.5000002 1 -2"')
                self.assertEqual(result[1], "GATE")
                self.assertIn("at lp, allowed 5.0e-08", result[5])
                # The gradient keeps the ill-conditioned gradient gate.
                self.assertEqual(
                    self.run_check('echo "OK -3.5 1 -2.000001"')[1], "OK")
                self.assertEqual(
                    self.run_check('echo "OK -3.5 1 -2.00001"')[1], "GATE")

    def test_a_known_gap_may_refuse_the_model(self):
        gap = verify_refs.Gap(verify_refs.WHOLE_MODEL, "test gap")
        with unittest.mock.patch.dict(KNOWN_GAPS, {MODEL: gap}):
            _, status, _, _, _, _, notes = self.run_check(
                'echo "COMPILE_FAIL unsupported function"')
        self.assertEqual(status, "OK")
        self.assertIn(f"KNOWN GAP {MODEL}: test gap", notes)

    def test_a_known_gap_that_passes_is_reported(self):
        for excuses in (verify_refs.WHOLE_MODEL, verify_refs.WRITE_ARRAY):
            gap = verify_refs.Gap(excuses, "test gap")
            with self.subTest(excuses=excuses), \
                    unittest.mock.patch.dict(KNOWN_GAPS, {MODEL: gap}):
                _, status, _, _, _, detail, _ = self.run_check(
                    'echo "OK -3.5 1 -2"')
                self.assertEqual(status, "GAP_CLOSED")
                self.assertIn(MODEL, detail)

    def test_a_known_gap_still_may_not_crash(self):
        for excuses in (verify_refs.WHOLE_MODEL, verify_refs.WRITE_ARRAY):
            gap = verify_refs.Gap(excuses, "test gap")
            with self.subTest(excuses=excuses), \
                    unittest.mock.patch.dict(KNOWN_GAPS, {MODEL: gap}):
                _, status, _, _, _, detail, _ = self.run_check('kill -SEGV $$')
                self.assertEqual(status, "CRASH")
                self.assertIn("signal 11", detail)

    # What stanli_check reports for a model whose generated quantities
    # call a function that only the interpreter knows, and it throws.
    WA_GAP = (compiled(["generated quantities (unsupported f)"], "graph",
                       "generated quantities (unsupported f)")
              + 'if [ -n "$wa" ]; then echo "WANAMES FAIL unsupported f"; '
                'echo "WAVALS FAIL"; fi\n')

    def test_a_write_array_gap_excuses_only_the_write_array(self):
        gap = verify_refs.Gap(verify_refs.WRITE_ARRAY, "test gap")
        with unittest.mock.patch.dict(KNOWN_GAPS, {MODEL: gap}):
            _, status, _, _, _, _, notes = self.run_check(
                self.WA_GAP + 'echo "OK -3.5 1 -2"', wa=False)
            self.assertEqual(status, "OK")
            self.assertIn(f"KNOWN GAP {MODEL}: test gap", notes)
            # lp and the gradient are still compared, at every point.
            for body in ('echo "OK -3.6 1 -2"',
                         'if [ "$point" = 2 ]; then echo "OK -3.5 1 -2.1"; '
                         'else echo "OK -3.5 1 -2"; fi'):
                with self.subTest(body=body):
                    self.assertEqual(self.run_check(self.WA_GAP + body,
                                                    wa=False)[1], "GATE")
            # A log density that runs through the interpreter is not part
            # of the gap.
            other = compiled(["generated quantities (unsupported f)",
                              "the ODE right-hand side g (unsupported h)"],
                             "graph", "generated quantities (unsupported f)")
            body = (other + 'if [ -n "$wa" ]; then echo "WANAMES FAIL x"; '
                    'echo "WAVALS FAIL"; fi\necho "OK -3.5 1 -2"')
            self.assertEqual(self.run_check(body, wa=False)[1], "INTERPRETER")
            # Neither is a model that stanli refuses.
            self.assertEqual(
                self.run_check('echo "COMPILE_FAIL unsupported function"')[1],
                "RUN_FAIL")

    def test_a_gap_says_what_it_excuses(self):
        with self.assertRaises(ValueError):
            verify_refs.Gap("generated quantities", "test gap")
        for gap in KNOWN_GAPS.values():
            self.assertIn(gap.excuses, (verify_refs.WRITE_ARRAY,
                                        verify_refs.WHOLE_MODEL))


class CmDdmGateTest(unittest.TestCase):
    """cm_ddm against its real recording and gates (numerical_gates.py).

    Only grad[4] and grad[6] carry the partial of sw that CmdStan gets
    wrong at points 1 and 2, where they take the 4x rule (up to 6.27).
    lp and the other gradients keep tight limits, so a log density of the
    wrong sign fails there.
    """

    MODEL = "cm_ddm"
    BAD = (4, 6)
    # What stanli computed when the gates were set (macOS arm64).
    STANLI = {
        0: "-569.72398317143734 0.55964100073202483 -0.79036244480404516 "
           "-6.7196674896697903 -5.819608632226319 -0.070328850654202663 "
           "-1.2242062450295785 -6.3995104899682964 -127.79089959802678 "
           "99.636458578781628",
        1: "-578.16318059868149 0.063153564019400268 0.037572788733096239 "
           "-3.509271090694297 -6.4008263913704662 -0.036604755953024551 "
           "0.071176299626241946 -3.2467774024162139 -1146.5907769296487 "
           "93.713255929583838",
        2: "-579.91699334363739 0.1000222537578182 0.0035335437941161479 "
           "-5.343467243195124 -3.7038091527889336 0.0048808892256172829 "
           "1.2622205714515853 -3.441588752907637 -1743.7999725606408 "
           "94.558411247092366",
    }

    @classmethod
    def setUpClass(cls):
        import gzip
        path = REPO / "docs" / "internal" / "artifacts" / "corpus-refs.json.gz"
        with gzip.open(path, "rt") as f:
            cls.ref = json.load(f)["models"][cls.MODEL]
        # write_array is not what these cases are about.
        for pt in cls.ref["points"].values():
            pt.pop("wa", None)

    def replay(self, values):
        body = "case $point in\n" + "".join(
            f'{p}) echo "OK {v}";;\n' for p, v in values.items()) + "esac"
        with tempfile.TemporaryDirectory() as tmp:
            return check_model(self.MODEL, self.ref, REPO / "nonexistent-pdb",
                               stub(tmp, body), pathlib.Path(tmp), 60, 1e-9)

    def changed(self, point, index, change):
        values = dict(self.STANLI)
        row = values[point].split()
        row[index] = repr(change(float(row[index])))
        values[point] = " ".join(row)
        return values

    def test_stanlis_values_pass(self):
        self.assertEqual(self.replay(self.STANLI)[1], "OK")

    def test_only_the_sw_gradients_get_the_wide_gate(self):
        for point in (0, 1, 2):
            pt = self.ref["points"][str(point)]
            floored = verify_refs.floored_outputs(self.MODEL, pt, 1e-9)
            for i in range(len(pt["values"])):
                gate = floored.gate_of(i) if i in floored.indices else 1e-9
                limit = 1e-5 if i in self.BAD and point == 0 else (
                    10.0 if i in self.BAD else 1e-5)
                self.assertLessEqual(gate, limit, (point, i))
        self.assertGreater(verify_refs.floored_outputs(
            self.MODEL, self.ref["points"]["2"], 1e-9).gate_of(6), 6)

    def test_a_flipped_lp_fails_at_points_1_and_2(self):
        for point in (1, 2):
            with self.subTest(point=point):
                result = self.replay(self.changed(point, 0, lambda v: -v))
                self.assertEqual(result[1], "GATE")
                self.assertIn(f"point {point}: ", result[5])
                self.assertIn(" at lp, allowed 2.5e-07", result[5])

    def test_a_flipped_gradient_unaffected_by_sw_fails(self):
        for point in (1, 2):
            for index in (1, 2, 3, 5, 7, 8, 9):
                with self.subTest(point=point, index=index):
                    result = self.replay(self.changed(point, index,
                                                      lambda v: -v))
                    self.assertEqual(result[1], "GATE")


class BatchedPointsTest(unittest.TestCase):
    """replay_model evaluates all of a model's points in one
    `stanli_check --points` run, and falls back to a run per point whenever
    that run cannot answer for every point the way separate runs would."""

    def replay(self, body, ref=REF, timeout=60, single=False, head=""):
        """(check_model's result, the stub's argument lists)."""
        with tempfile.TemporaryDirectory() as tmp:
            env = {verify_refs.SINGLE_POINT_ENV: "1" if single else ""}
            with unittest.mock.patch.dict(verify_refs.os.environ, env):
                result = check_model(MODEL, ref, REPO / "nonexistent-pdb",
                                     stub(tmp, body, head=head),
                                     pathlib.Path(tmp), timeout, 1e-9)
            return result, calls(tmp)

    def assert_lossless(self, body, ref=REF, timeout=60, head=""):
        """The batched replay returns exactly what the replay with a run
        per point returns: status, deviations, detail and notes."""
        batched, _ = self.replay(body, ref, timeout, head=head)
        alone, runs = self.replay(body, ref, timeout, single=True, head=head)
        self.assertEqual(batched, alone)
        self.assertFalse(any("--points" in run for run in runs))
        return batched

    @staticmethod
    def kinds(runs):
        return [("batch " + run.split("--points ")[1].split()[0]
                 if "--points" in run
                 else "point " + run.split("--point ")[1].split()[0])
                for run in runs]

    def test_one_run_answers_every_point(self):
        result, runs = self.replay('echo "OK -3.5 1 -2"')
        self.assertEqual(result[1], "OK")
        self.assertEqual(self.kinds(runs), ["batch 0,1,2"])
        self.assertIn("--wa-values", runs[0])

    def test_the_environment_switch_runs_each_point_alone(self):
        result, runs = self.replay('echo "OK -3.5 1 -2"', single=True)
        self.assertEqual(result[1], "OK")
        self.assertEqual(self.kinds(runs), ["point 0", "point 1", "point 2"])

    def test_values_a_rejection_and_a_nan_row_in_one_run(self):
        # Point 0 has values, point 1 is a rejection that CmdStan records
        # and stanli reports as EVAL_FAIL, point 2 is the all-nan spelling
        # of a rejection. One run settles all three.
        ref = {"primary": 0, "points": {"0": VALUES, "1": {}, "2": {}}}
        body = ('case $point in 1) ok=false\n'
                '  echo "EVAL_FAIL out of support";;\n'
                '2) echo "OK nan nan nan";;\n*) echo "OK -3.5 1 -2";; esac')
        result, runs = self.replay(body, ref)
        self.assertEqual(result[1], "OK")
        self.assertEqual(self.kinds(runs), ["batch 0,1,2"])
        self.assertEqual(self.assert_lossless(body, ref), result)

    def test_a_point_with_no_values_wanted_does_not_see_the_row(self):
        # The run asks for write_array because point 0 wants it; points 1 and 2
        # do not, so their batch records drop `wa`.
        proc = subprocess.CompletedProcess([], 0, "WAVALS printed by the model\n", "")
        status = check_status.CheckStatus(
            compile={"record": "compile", "ok": True},
            points={k: {"record": "point", "point": k, "ok": k == 0,
                        **({"lp_grad": ["-3.5", "1", "-2"],
                            "wa": {"names": ["a"], "values": ["1"]}}
                           if k == 0 else {"error": "domain_error", "message": "no"})}
                    for k in POINTS})
        with unittest.mock.patch.object(
                verify_refs, "run_check",
                return_value=(proc, status)) as run:
            ran = verify_refs.batch_points(
                "m.stan", "d.json", "check", {0: VALUES, 1: {}, 2: {}}, 60)
        self.assertEqual(run.call_args[0][0][3:],
                         ["--points", "0,1,2", "--wa-values"])
        self.assertEqual(ran[0][1].point_wa(0), (["a"], ["1"]))
        self.assertNotIn("wa", ran[1][1].points[1])
        self.assertEqual(ran[2][1].points[2], status.points[2])
        self.assertIs(ran[2][1].compile, status.compile)

    def test_a_crash_in_the_batch_reruns_every_point_alone(self):
        body = ('if [ "$point" = 2 ]; then kill -SEGV $$; fi\n'
                'echo "OK -3.5 1 -2"')
        result, runs = self.replay(body)
        self.assertEqual(result[1], "CRASH")
        self.assertIn("point 2", result[5])
        self.assertIn("signal 11", result[5])
        self.assertEqual(self.kinds(runs),
                         ["batch 0,1,2", "point 0", "point 1", "point 2"])
        self.assertEqual(self.assert_lossless(body), result)

    def test_a_timeout_in_the_batch_reruns_every_point_alone(self):
        # The batch gets the per-point timeout, so a point that times out
        # alone cannot pass inside it, and the timeout is still attributed
        # to its point.
        body = ('if [ "$point" = 1 ]; then exec sleep 5; fi\n'
                'echo "OK -3.5 1 -2"')
        result, runs = self.replay(body, timeout=1)
        self.assertEqual(result[1], "TIMEOUT")
        self.assertEqual(result[5], "point 1")
        self.assertEqual(self.kinds(runs),
                         ["batch 0,1,2", "point 0", "point 1"])
        self.assertEqual(self.assert_lossless(body, timeout=1), result)

    def test_a_nonzero_exit_reruns_every_point_alone(self):
        # Point 1 prints an OK line and then exits 3 without its point
        # record. stanli_check exits 0 after every OK it prints, so the
        # line is not a result, and the point crashed.
        body = ('if [ "$point" = 1 ]; then echo "OK -3.5 1 -2"; exit 3; fi\n'
                'echo "OK -3.5 1 -2"')
        result, runs = self.replay(body)
        self.assertEqual(result[1], "CRASH")
        self.assertEqual(result[5], "point 1: exit 3 with no point record")
        self.assertEqual(self.kinds(runs),
                         ["batch 0,1,2", "point 0", "point 1"])
        self.assertEqual(self.assert_lossless(body), result)

    def test_a_signal_after_a_printed_ok_is_a_crash(self):
        # The model prints a result line and the run then dies of SIGSEGV
        # before its point record. The printed `OK` must not hide the
        # crash, in the batch or in the run of its own.
        body = ('echo "OK -3.5 1 -2"\n'
                'if [ "$point" = 1 ]; then kill -SEGV $$; fi')
        result, runs = self.replay(body)
        self.assertEqual(result[1], "CRASH")
        self.assertEqual(result[5], "point 1: killed by signal 11")
        self.assertEqual(self.kinds(runs),
                         ["batch 0,1,2", "point 0", "point 1"])
        self.assertEqual(self.assert_lossless(body), result)
        # The same for a point whose reference is a rejection.
        ref = {"primary": 0, "points": dict(REF["points"], **{"1": {}})}
        self.assertEqual(self.assert_lossless(body, ref), result)

    def test_a_printed_rejection_with_no_point_record_is_a_crash(self):
        # The model prints `EVAL_FAIL`, and the run exits 3 without a point
        # record. A real rejection writes its record before it exits, so
        # this is a crash, not the rejection that the reference records.
        ref = {"primary": 0, "points": dict(REF["points"], **{"1": {}})}
        body = ('if [ "$point" = 1 ]; then echo "EVAL_FAIL x"; exit 3; fi\n'
                'echo "OK -3.5 1 -2"')
        result = self.assert_lossless(body, ref)
        self.assertEqual(result[1], "CRASH")
        self.assertEqual(result[5], "point 1: exit 3 with no point record")

    def test_a_torn_utf8_status_record_is_a_crash(self):
        # The run dies at point 2 in the middle of a two-byte UTF-8
        # character of its status record. Reading the file must not raise:
        # the batch falls back, and the run of its own reports a crash,
        # with a signal or without one.
        torn = ('printf \'{"record": "point", "point": 2, "message": "\\303\' '
                '>> "$status"\n')
        for death in ("kill -SEGV $$", "exit 0"):
            with self.subTest(death=death):
                body = ('echo "OK -3.5 1 -2"\n'
                        'if [ "$point" = 2 ]; then ' + torn + death + "; fi")
                result, runs = self.replay(body)
                self.assertEqual(result[1], "CRASH")
                self.assertTrue(result[5].startswith("point 2: "), result)
                self.assertEqual(self.kinds(runs), ["batch 0,1,2", "point 0",
                                                    "point 1", "point 2"])
                self.assertEqual(self.assert_lossless(body), result)

    def test_a_line_separator_in_a_rejection_is_not_a_line(self):
        # A rejection message holds U+2028 and then `COMPILE_FAIL`.
        # str.splitlines would split there and read COMPILE_FAIL as the
        # result; the point is the rejection that the reference records,
        # alone and in a batch.
        ref = {"primary": 0, "points": dict(REF["points"], **{"1": {}})}
        body = ('if [ "$point" = 1 ]; then ok=false\n'
                '  printf "EVAL_FAIL bad x\\342\\200\\250COMPILE_FAIL y\\n"\n'
                'else echo "OK -3.5 1 -2"; fi')
        result, runs = self.replay(body, ref)
        self.assertEqual(result[1], "OK")
        self.assertEqual(self.kinds(runs), ["batch 0,1,2"])
        self.assertEqual(self.assert_lossless(body, ref), result)

    def test_a_failed_point_record_is_the_rejection(self):
        # The point record says evaluation threw, and stdout ends with a
        # COMPILE_FAIL line. The point is the rejection, not a compile
        # failure. (test_a_block_that_disagrees_with_its_record covers a
        # last line of OK.)
        ref = {"primary": 0, "points": dict(REF["points"], **{"1": {}})}
        body = ('if [ "$point" = 1 ]; then ok=false\n'
                '  printf "EVAL_FAIL x\\nCOMPILE_FAIL y\\n"\n'
                'else echo "OK -3.5 1 -2"; fi')
        self.assertEqual(self.assert_lossless(body, ref)[1], "OK")

    def test_missing_point_records_rerun_every_point_alone(self):
        # Every block printed, but the run stopped before it wrote its point
        # records: nothing says the values on stdout are the whole story.
        body = ('echo "OK -3.5 1 -2"\n'
                'if [ -n "$points" ] && [ "$point" = 2 ]; then exit 0; fi')
        result, runs = self.replay(body)
        self.assertEqual(result[1], "OK")
        self.assertEqual(self.kinds(runs),
                         ["batch 0,1,2", "point 0", "point 1", "point 2"])

    def test_a_torn_status_record_reruns_every_point_alone(self):
        # The run dies at point 2 while it writes a status record, and
        # leaves the file ending in `{`. That is a crash, reported as one.
        body = ('if [ "$point" = 2 ]; then printf "{" >> "$status"\n'
                '  kill -SEGV $$; fi\n'
                'echo "OK -3.5 1 -2"')
        result, runs = self.replay(body)
        self.assertEqual(result[1], "CRASH")
        self.assertIn("point 2", result[5])
        self.assertIn("signal 11", result[5])
        self.assertEqual(self.kinds(runs),
                         ["batch 0,1,2", "point 0", "point 1", "point 2"])
        self.assertEqual(self.assert_lossless(body), result)

    def test_an_unreadable_status_file_reruns_every_point_alone(self):
        # Whatever run_check raises on a status file it cannot read sends
        # every point to a run of its own instead of ending the replay.
        for error in (json.JSONDecodeError("Expecting value", "{", 1),
                      KeyError("record")):
            with self.subTest(error=error), unittest.mock.patch.object(
                    verify_refs, "run_check", side_effect=error):
                self.assertEqual(verify_refs.batch_points(
                    "m.stan", "d.json", "check",
                    {k: VALUES for k in POINTS}, 60), {})

    def test_printed_point_headers_do_not_trigger_single_point_retry(self):
        # Transformed data prints spoofed result lines and point headers; with
        # unified JSONL records, the batch settles in one run with zero retries.
        head = 'echo "OK -3.5 1"\necho "POINT 0"\necho "POINT 1"'
        two = {"values": ["-3.5", "1"], "status": "VERIFIED",
               "max_rel": 0.0, "max_ulp": 0}
        ref = {"primary": 0, "points": {str(p): two for p in POINTS}}
        body = ('if [ "$point" = 0 ]; then ok=false\n'
                '  echo "EVAL_FAIL x is above 0.05"\n'
                'else echo "OK -3.5 1"; fi')
        result, runs = self.replay(body, ref, head=head)
        self.assertEqual(result[1], "RUN_FAIL")
        self.assertEqual(result[5], "point 0: EVAL_FAIL x is")
        # Batch settles points 1 and 2; only the unexpected failure at point 0
        # reruns alone for its exit status and stderr detail.
        self.assertEqual(self.kinds(runs), ["batch 0,1,2", "point 0"])
        self.assertEqual(self.assert_lossless(body, ref, head=head), result)

    def test_a_failed_point_record_overrides_spoofed_stdout(self):
        # Model prints OK lines while the JSONL point record says evaluation
        # threw; the batch settles all points in one run without retrying.
        ref = {"primary": 0, "points": dict(REF["points"], **{"1": {}})}
        body = ('if [ "$point" = 1 ]; then ok=false\n'
                '  printf "EVAL_FAIL first line\\nOK 7 8\\n"\n'
                'else echo "OK -3.5 1 -2"; fi')
        result, runs = self.replay(body, ref)
        self.assertEqual(result[1], "OK")
        self.assertEqual(self.kinds(runs), ["batch 0,1,2"])
        self.assertEqual(self.assert_lossless(body, ref), result)

    def test_a_missing_point_record_reruns_every_point_alone(self):
        proc = subprocess.CompletedProcess([], 0, "", "")
        status = check_status.CheckStatus(
            compile={"record": "compile", "ok": True},
            points={0: {"record": "point", "point": 0, "ok": True,
                        "lp_grad": ["-3.5", "1", "-2"]},
                    2: {"record": "point", "point": 2, "ok": True,
                        "lp_grad": ["-3.5", "1", "-2"]}})
        with unittest.mock.patch.object(verify_refs, "run_check",
                                        return_value=(proc, status)):
            self.assertEqual(verify_refs.batch_points(
                "m.stan", "d.json", "check", {k: VALUES for k in POINTS},
                60), {})

    def test_a_compile_failure_reruns_every_point_alone(self):
        body = 'echo "COMPILE_FAIL no MIR"'
        result, runs = self.replay(body)
        self.assertEqual(result[1], "RUN_FAIL")
        self.assertEqual(self.kinds(runs), ["batch 0,1,2", "point 0"])
        self.assertEqual(self.assert_lossless(body), result)

    def test_an_unexpected_rejection_reruns_only_its_point(self):
        # stanli refuses a point that CmdStan evaluated. The batch cannot
        # say what the separate run's exit status and stderr would have
        # been, so that point runs alone and its detail is unchanged.
        body = ('if [ "$point" = 1 ]; then echo "warning at $point" >&2\n'
                '  ok=false; echo "EVAL_FAIL x is above 0.05"\n'
                '  if [ -z "$points" ]; then point_record; exit 1; fi\n'
                'else echo "OK -3.5 1 -2"; fi')
        result, runs = self.replay(body)
        self.assertEqual(result[1], "RUN_FAIL")
        self.assertEqual(result[5], "point 1: EVAL_FAIL x is | warning at 1")
        self.assertEqual(self.kinds(runs), ["batch 0,1,2", "point 1"])
        self.assertEqual(self.assert_lossless(body), result)

    def test_scored_failures_match_runs_alone(self):
        for body in ('if [ "$point" = 1 ]; then echo "OK -3.5 1 -2.5"; '
                     'else echo "OK -3.5 1 -2"; fi',
                     'echo "mother = $point"\necho "OK -3.5 1 -2"',
                     'echo "OK -3.5 1"',
                     compiled(["generated quantities"])
                     + 'echo "OK -3.5 1 -2"'):
            with self.subTest(body=body):
                self.assert_lossless(body)

    def test_a_quarantined_point_still_runs_alone(self):
        with unittest.mock.patch.dict(verify_refs.QUARANTINED,
                                      {(MODEL, 1): "a test"}):
            result, runs = self.replay('echo "OK -3.5 1 -2"')
        self.assertEqual(result[1], "OK")
        self.assertEqual(self.kinds(runs), ["batch 0,2", "point 1"])


class PairDevTest(unittest.TestCase):
    """What the scaled-error gate accepts."""

    def test_values_below_one_are_held_to_an_absolute_error(self):
        rel, ulp = verify_refs.pair_dev(1e-4, 1e-4 + 9e-10)
        self.assertAlmostEqual(rel, 9e-10, delta=1e-20)
        self.assertGreater(ulp, 6e10)
        self.assertLess(rel, 1e-9)  # so the scaled-error gate passes it
        rel, _ = verify_refs.pair_dev(1e-12, -1e-12)
        self.assertLess(rel, 1e-9)  # a sign error passes it too

    def test_large_values_are_relative(self):
        self.assertEqual(verify_refs.pair_dev(1e4, 1e4 * (1 + 1e-8))[0] > 1e-9,
                         True)

    def test_nonfinite_values(self):
        nan, inf = float("nan"), float("inf")
        self.assertEqual(verify_refs.pair_dev(nan, nan), (0.0, 0))
        self.assertEqual(verify_refs.pair_dev(inf, inf), (0.0, 0))
        self.assertEqual(verify_refs.pair_dev(1.0, nan), (math.inf, math.inf))
        self.assertEqual(verify_refs.pair_dev(nan, 1.0), (math.inf, math.inf))
        self.assertEqual(verify_refs.pair_dev(inf, 1.0), (math.inf, math.inf))


class ScaledUlpTest(unittest.TestCase):

    def test_the_audit_cases_fail(self):
        self.assertGreater(verify_refs.scaled_ulp(1e-4, 1e-4 + 9e-10, 1e-4),
                           6e10)
        self.assertEqual(verify_refs.scaled_ulp(1e-12, -1e-12, 1.0),
                         math.ceil(2e-12 / math.ulp(1.0)))
        self.assertGreater(verify_refs.scaled_ulp(1e-12, -1e-12, 1.0),
                           verify_refs.DEFAULT_ULP_BOUND)

    def test_a_cancelled_entry_is_counted_in_ulps_of_the_scale(self):
        # A gradient entry that CmdStan cancels to 0 and stanli to one
        # rounding of a term of size 0.005.
        self.assertGreater(verify_refs.ulp_distance(0.0, 1.1102230246251566e-18),
                           1e18)
        self.assertEqual(verify_refs.scaled_ulp(0.0, 1.1102230246251566e-18,
                                                0.005), 2)

    def test_the_element_distance_is_used_when_it_is_smaller(self):
        a = 1e-3
        b = math.nextafter(math.nextafter(a, 1), 1)
        self.assertEqual(verify_refs.scaled_ulp(a, b, 0.0), 2)
        self.assertEqual(verify_refs.scaled_ulp(a, b, 1e-3), 2)

    def test_nonfinite_values(self):
        nan, inf = float("nan"), float("inf")
        self.assertEqual(verify_refs.scaled_ulp(nan, nan, 1.0), 0)
        self.assertEqual(verify_refs.scaled_ulp(-inf, -inf, 1.0), 0)
        self.assertEqual(verify_refs.scaled_ulp(inf, 1.0, 1.0), math.inf)
        self.assertEqual(verify_refs.scaled_ulp(nan, 1.0, 1.0), math.inf)

def near(x, ulps, scale=None):
    """x moved by `ulps` ULPs of scale (of x by default)."""
    return x + ulps * math.ulp(scale if scale is not None else x)


def true_entry(label, values, bound, platform="P", method=None):
    """A true_values entry with the same values at every point, each value
    the exact decimal expansion of a double."""
    return {"bound": bound, "platform": platform,
            "method": method or ("fd" if label.startswith("grad") else "direct"),
            "points": {str(p): {name: {"value": str(Decimal(t)), "scale": scale}
                                for name, (t, scale) in values.items()}
                       for p in POINTS}}


class TrueValueGateTest(unittest.TestCase):
    """Values with an 80-digit true value are held to it by the default
    contract, with the ledger's bound as a fallback."""

    CMDSTAN = 2.0
    # stanli was 1 and CmdStan 30 ULP of 2 from the true value when the
    # bound was measured.
    TRUE = near(2.0, 30)
    TRUTH = {"grad[2]": true_entry("grad[2]", {"grad[2]": (TRUE, 2.0)}, 1)}

    def gate(self, stanli, cmdstan=CMDSTAN, measured=None):
        """default_truth_gate as check_point calls it, with CmdStan's value."""
        return verify_refs.default_truth_gate(
            self.TRUTH, 0, {"grad[2]": stanli}, measured,
            cmdstan_values={"grad[2]": cmdstan})

    def test_a_move_toward_the_true_value_passes(self):
        # 30 ULP from CmdStan and 0 from the truth.
        self.assertEqual(self.gate(self.TRUE), [])

    def test_a_move_away_from_the_true_value_fails(self):
        # 11 ULP from CmdStan, on the side away from the true value, and 41
        # from the truth, which CmdStan is 30 from.
        [truth] = self.gate(near(2.0, -11))
        self.assertEqual(truth.status, "TRUTH_GATE")
        self.assertIn("grad[2] (stanli", truth.line)
        self.assertIn("failed default contract", truth.line)
        self.assertIn("41.0 scaled ULP from true value, ledger bound 10",
                      truth.line)
        self.assertEqual(self.gate(near(2.0, 20)), [])

    def test_a_value_equal_to_cmdstan_passes(self):
        # CmdStan is 30 ULP from the true value, over the bound of 1, but a
        # value that equals CmdStan's passes.
        self.assertEqual(self.gate(self.CMDSTAN), [])
        # Without CmdStan's value, the value is held to the truth.
        self.assertEqual(verify_refs.default_truth_gate(
            self.TRUTH, 0, {"grad[2]": self.CMDSTAN})[0].status, "TRUTH_GATE")

    def test_a_value_within_10_ulp_of_cmdstan_passes(self):
        # 10 ULP from CmdStan and 40 from the truth, farther than CmdStan,
        # passes; 11 from CmdStan and 41 from the truth fails.
        self.assertEqual(self.gate(near(2.0, -10)), [])
        self.assertEqual(self.gate(near(2.0, -11))[0].status, "TRUTH_GATE")
        # 10 ULP from CmdStan and 20 from the truth passes, and is not
        # measured; without CmdStan's value it is held to the truth alone,
        # and fails.
        measured = {}
        self.assertEqual(self.gate(near(2.0, 10), measured=measured), [])
        self.assertEqual(measured, {})
        [failed] = verify_refs.default_truth_gate(
            self.TRUTH, 0, {"grad[2]": near(2.0, 10)})
        self.assertIn("20.0 scaled ULP from true value", failed.line)

    def test_a_value_closer_to_the_true_value_than_cmdstan_passes(self):
        # 19 ULP from CmdStan and 11 from the true value, over the bound of
        # 10, but CmdStan is 30 from it. It is not measured, so the replay
        # does not raise the bound for it.
        measured = {}
        self.assertEqual(self.gate(near(2.0, 19), measured=measured), [])
        self.assertEqual(measured, {})
        # Without CmdStan's value, the bound holds it.
        self.assertEqual(verify_refs.default_truth_gate(
            self.TRUTH, 0, {"grad[2]": near(2.0, 19)})[0].status, "TRUTH_GATE")

    def test_a_value_as_far_from_the_true_value_as_cmdstan_passes(self):
        # The true value is 30 ULP above CmdStan's 2 and stanli is 30 ULP
        # above it, 60 ULP from CmdStan.
        self.assertEqual(self.gate(near(2.0, 60)), [])
        # One more ULP is farther than CmdStan, and fails.
        [failed] = self.gate(near(2.0, 61))
        self.assertIn("31.0 scaled ULP from true value, ledger bound 10",
                      failed.line)

    def test_a_value_farther_from_the_true_value_than_cmdstan_fails(self):
        # CmdStan is 5 ULP below the true value and stanli 20 below it.
        cmdstan = near(2.0, 25)
        [failed] = self.gate(near(2.0, 10), cmdstan)
        self.assertEqual(failed.status, "TRUTH_GATE")
        self.assertIn("20.0 scaled ULP from true value", failed.line)
        # On the other side of the true value as well.
        [failed] = self.gate(near(2.0, 50), cmdstan)
        self.assertIn("20.0 scaled ULP from true value", failed.line)

    def test_only_values_that_the_contract_fails_are_measured(self):
        # 25 ULP from CmdStan and 5 from the true value passes the contract
        # and is not measured. 41 from the true value fails it and is.
        measured = {}
        self.assertEqual(self.gate(near(2.0, 25), measured=measured), [])
        self.assertEqual(measured, {})
        self.gate(near(2.0, -11), measured=measured)
        self.assertEqual(measured, {"grad[2]": 41.0})

    def test_a_nonfinite_value_never_passes_as_closer(self):
        for stanli, cmdstan in ((math.nan, self.CMDSTAN),
                                (math.inf, self.CMDSTAN),
                                (near(2.0, 19), math.nan),
                                (near(2.0, 19), math.inf)):
            with self.subTest(stanli=stanli, cmdstan=cmdstan):
                [failed] = self.gate(stanli, cmdstan)
                self.assertEqual(failed.status, "TRUTH_GATE")

    def test_a_label_without_a_cmdstan_value_keeps_the_bound(self):
        [failed] = verify_refs.default_truth_gate(
            self.TRUTH, 0, {"grad[2]": near(2.0, 19)},
            cmdstan_values={"grad[1]": self.CMDSTAN})
        self.assertIn("11.0 scaled ULP from true value", failed.line)

    def test_a_missing_value_fails_even_with_cmdstan_values(self):
        [failed] = verify_refs.default_truth_gate(self.TRUTH, 0, {},
                                                  cmdstan_values={})
        self.assertIn("has a true value and stanli gave no value",
                      failed.line)

    def test_the_bound_counts_when_it_is_over_the_default(self):
        # The contract allows 17.5 ULP of 3.5 here; the bound allows 40.
        truth = {"lp": true_entry("lp", {"lp": (-3.5, 3.5)}, 40)}
        measured = {}
        self.assertEqual(verify_refs.default_truth_gate(
            truth, 1, {"lp": near(-3.5, 40)}, measured), [])
        self.assertEqual(measured, {"lp": 40.0})
        self.assertEqual(verify_refs.default_truth_gate(
            truth, 1, {"lp": near(-3.5, 41)})[0].status, "TRUTH_GATE")
        self.assertIn("lp has a true value and stanli gave no value",
                      verify_refs.default_truth_gate(truth, 1, {})[0].line)

    def test_the_gate_returns_every_value_too_far_from_its_true_value(self):
        truth = {"lp": true_entry("lp", {"lp": (-3.5, 3.5)}, 0),
                 "grad": true_entry("grad", {"grad[1]": (1.0, 1.0),
                                             "grad[2]": (2.0, 2.0),
                                             "grad[3]": (3.0, 4.0)}, 12)}
        measured = {}
        failed = verify_refs.default_truth_gate(
            truth, 1, {"lp": near(-3.5, 20), "grad[1]": near(1.0, 13),
                       "grad[2]": near(2.0, 5)}, measured)
        self.assertEqual([(f.entry, f.ulps) for f in failed],
                         [("grad", 13.0), ("grad", math.inf), ("lp", 20.0)])
        self.assertIn("point 1: grad[3] has a true value and stanli gave no "
                      "value for it, allowed 12", failed[1].line)
        self.assertIn("point 1: lp (stanli", failed[2].line)
        self.assertEqual(measured, {"lp": 20.0, "grad": 13.0})

    def test_a_kind_entry_holds_the_values_that_it_lists(self):
        truth = {"grad": {"bound": 2, "platform": "P", "method": "fd",
                          "points": {"0": {"grad[1]": {"value": "1", "scale": 4.0}},
                                     "1": {"grad[3]": {"value": "1", "scale": 4.0}}}}}
        self.assertEqual(verify_refs.default_truth_gate(
            truth, 0, {"grad[1]": 1.0, "grad[3]": 9.0}), [])
        self.assertEqual(verify_refs.default_truth_gate(
            truth, 1, {"grad[1]": 9.0, "grad[3]": 9.0})[0].entry, "grad")

    def test_the_measure_is_ledger_accuracys(self):
        from decimal import Decimal
        from fractions import Fraction
        value = "1.000000000000000222044604925031308084726333618164062500001"
        self.assertEqual(verify_refs.truth_ulps(1.0, value, 1.0),
                         verify_refs.hp_metrics.ulps_from_truth(
                             1.0, Fraction(Decimal(value)), 1.0))
        self.assertAlmostEqual(verify_refs.truth_ulps(1.0, value, 1.0), 1.0)
        self.assertEqual(verify_refs.truth_ulps(math.nan, value, 1.0), math.inf)

    def test_the_measure_needs_no_mpmath(self):
        # Another test module in the same process may already have imported
        # mpmath, so a fresh interpreter checks that the replay's measure
        # of the true value does not import it.
        script = (
            "import sys\n"
            f"sys.path.insert(0, {str(REPO / 'tools')!r})\n"
            "import verify_refs\n"
            "verify_refs.truth_ulps(1.0, '1.0000000000000002220446', 1.0)\n"
            "sys.exit(1 if 'mpmath' in sys.modules else 0)\n")
        proc = subprocess.run([sys.executable, "-c", script],
                              capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)


class TrueValueLedgerTest(unittest.TestCase):
    """The true_values section of the ledger file, and how the tools move it."""

    def ledger(self, truth, schema=4):
        return {"schema": schema, "true_values": {"main": {"m": truth}}}

    def load(self, ledger):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ledger.json"
            path.write_text(json.dumps(ledger))
            return verify_refs.load_ulp_ledger(path)

    def test_a_good_section_loads(self):
        good = {"lp": true_entry("lp", {"lp": (-3.5, 3.5)}, 0),
                "grad": true_entry("grad", {"grad[1]": (1.0, 2.0),
                                            "grad[2]": (2.0, 2.0)}, 12)}
        self.assertEqual(self.load(self.ledger(good))["true_values"]["main"]["m"],
                         good)
        self.assertEqual(self.load({"schema": 4})["true_values"], {})

    def test_bad_sections_are_refused(self):
        lp = true_entry("lp", {"lp": (-3.5, 3.5)}, 0)
        bad = {
            "missing key": {"lp": {k: x for k, x in lp.items() if k != "method"}},
            "negative bound": {"lp": {**lp, "bound": -1}},
            "float bound": {"lp": {**lp, "bound": 1.5}},
            "method": {"lp": {**lp, "method": "fd"}},
            "directional": {"grad[1]": true_entry(
                "grad[1]", {"grad[1]": (1.0, 1.0)}, 0, method="directional")},
            "no points": {"lp": {**lp, "points": {}}},
            "point 3": {"lp": {**lp, "points": {"3": lp["points"]["0"]}}},
            "not covered": {"lp": true_entry("lp", {"grad[1]": (1.0, 1.0)}, 0)},
            "zero scale": {"lp": true_entry("lp", {"lp": (0.0, 0.0)}, 0)},
            "integer scale": {"lp": {**lp, "points": {"0": {"lp": {
                "value": "1", "scale": 1}}}}},
            "nonfinite value": {"lp": {**lp, "points": {"0": {"lp": {
                "value": "nan", "scale": 1.0}}}}},
            "not a number": {"lp": {**lp, "points": {"0": {"lp": {
                "value": "x", "scale": 1.0}}}}},
        }
        self.assertEqual(self.load(self.ledger({"lp": lp}))["true_values"]
                         ["main"]["m"]["lp"], lp)
        for why, truth in bad.items():
            with self.subTest(why=why), self.assertRaises(SystemExit) as caught:
                self.load(self.ledger(truth))
            self.assertIn("true_values main m", str(caught.exception))
        for schema in (2, 3):
            with self.assertRaises(SystemExit) as caught:
                self.load(self.ledger({"lp": lp}, schema=schema))
            self.assertIn(f"schema {schema}", str(caught.exception))
        for extra in ("platforms", "other"):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.load({**self.ledger({"lp": lp}), extra: {}})

    def test_the_checked_in_ledger_loads(self):
        ledger = verify_refs.load_ulp_ledger()
        self.assertEqual(set(ledger), {"schema", "true_values"})
        self.assertEqual(ledger["schema"], 4)
        self.assertTrue(verify_refs.truth_section(ledger, "main"))

class PlatformTruthBoundTest(unittest.TestCase):
    """A true value may have a larger bound on a platform whose libm puts
    stanli farther from it, written from replay logs."""

    LINUX = "Linux x86_64"

    def entry(self, **extra):
        return {**true_entry("lp", {"lp": (-3.5, 3.5)}, 3, platform="P"),
                **extra}

    def ledger(self, truth):
        return {"schema": 4, "true_values": {"main": {"m": truth}}}

    def test_a_platform_bound_replaces_the_bound_on_its_platform_only(self):
        entry = self.entry(platform_bounds={self.LINUX: 40})
        self.assertEqual(verify_refs.truth_bound(entry, self.LINUX), 40)
        self.assertEqual(verify_refs.truth_bound(entry, "P"), 10)
        self.assertEqual(verify_refs.truth_bound(entry), 10)
        # 30 ULP of 3.5 fails the contract, which allows 17.5 here.
        got = {"lp": near(-3.5, 30)}
        gate = verify_refs.default_truth_gate
        self.assertEqual(gate({"lp": entry}, 0, got, platform=self.LINUX), [])
        [failed] = gate({"lp": entry}, 0, got, platform="P")
        self.assertIn("30.0 scaled ULP from true value, ledger bound 10",
                      failed.line)
        [failed] = gate({"lp": entry}, 0, {"lp": near(-3.5, 41)},
                        platform=self.LINUX)
        self.assertIn("41.0 scaled ULP from true value, ledger bound 40",
                      failed.line)

    def test_platform_bounds_are_checked_when_the_ledger_loads(self):
        good = self.entry(platform_bounds={self.LINUX: 11, "Windows AMD64": 600})
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ledger.json"
            path.write_text(json.dumps(self.ledger({"lp": good})))
            self.assertEqual(verify_refs.load_ulp_ledger(path)["true_values"]
                             ["main"]["m"]["lp"], good)
            for bad in ({}, {"Q": 40}, {self.LINUX: 10}, {self.LINUX: 40.0},
                        {self.LINUX: True}, [40]):
                with self.subTest(bad=bad), self.assertRaises(SystemExit):
                    path.write_text(json.dumps(self.ledger(
                        {"lp": self.entry(platform_bounds=bad)})))
                    verify_refs.load_ulp_ledger(path)
            with self.assertRaises(SystemExit):
                path.write_text(json.dumps(self.ledger(
                    {"lp": self.entry(other={})})))
                verify_refs.load_ulp_ledger(path)

    def test_a_replay_prints_the_entries_over_their_bound(self):
        truth = {"lp": self.entry(platform_bounds={self.LINUX: 40}),
                 "grad[1]": true_entry("grad[1]", {"grad[1]": (1.0, 1.0)}, 12)}
        measured = {"lp": 30.25, "grad[1]": 12.000001}
        lines = verify_refs.truth_measured_lines("m", truth, measured, "P")
        self.assertEqual([json.loads(line.split(" ", 1)[1]) for line in lines],
                         [{"platform": "P", "model": "m", "label": "grad[1]",
                           "measured": 12.000001},
                          {"platform": "P", "model": "m", "label": "lp",
                           "measured": 30.25}])
        self.assertEqual(verify_refs.truth_measured_lines(
            "m", truth, measured, self.LINUX), [lines[0].replace(
                '"P"', json.dumps(self.LINUX))])

    def logs(self, tmp, *rows):
        paths = []
        for i, lines in enumerate(rows):
            path = pathlib.Path(tmp) / f"{i}.log"
            path.write_text("".join(
                f"2026-11-28T21:15:43.8695187Z {verify_refs.TRUTH_MEASURED}"
                + json.dumps({"platform": platform, "model": model,
                              "label": label, "measured": got}) + "\n"
                for platform, model, label, got in lines) + "other line\n")
            paths.append(path)
        return paths

    def test_the_tool_takes_the_largest_of_its_logs_and_never_lowers(self):
        gcc = [(self.LINUX, "m", "lp", 589.9), (self.LINUX, "m", "lp", 12.0)]
        clang = [(self.LINUX, "m", "lp", 590.5), ("Windows AMD64", "m", "lp", 9.0)]
        with tempfile.TemporaryDirectory() as tmp:
            found = verify_refs.read_truth_measured(self.logs(tmp, gcc, clang))
            self.assertEqual(found, {(self.LINUX, "m", "lp"): 590.5,
                                     ("Windows AMD64", "m", "lp"): 9.0})
            ledger = self.ledger({"lp": self.entry()})
            changes, problems = verify_refs.add_truth_bounds(ledger, found)
            self.assertEqual(problems, [])
            self.assertEqual(len(changes), 1)
            entry = ledger["true_values"]["main"]["m"]["lp"]
            self.assertEqual(entry["platform_bounds"], {self.LINUX: 591})
            lower = {(self.LINUX, "m", "lp"): 100.0}
            self.assertEqual(verify_refs.add_truth_bounds(ledger, lower), ([], []))
            self.assertEqual(entry["platform_bounds"], {self.LINUX: 591})

    def test_the_tool_writes_nothing_when_a_value_has_no_bound(self):
        for found in ({("Linux x86_64", "m", "grad[1]"): 50.0},
                      {("Linux x86_64", "m", "lp"): math.inf},
                      {("Q", "m", "lp"): 50.0}):
            ledger = self.ledger({"lp": self.entry()})
            found = {**found, ("Linux x86_64", "m", "lp"): 50.0} \
                if ("Linux x86_64", "m", "lp") not in found else found
            with self.subTest(found=found):
                changes, problems = verify_refs.add_truth_bounds(ledger, found)
                self.assertEqual(changes, [])
                self.assertEqual(len(problems), 1, problems)
                self.assertNotIn("platform_bounds",
                                 ledger["true_values"]["main"]["m"]["lp"])

    def test_the_tool_writes_the_ledger_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ledger.json"
            path.write_text(json.dumps(self.ledger({"lp": self.entry()})))
            logs = self.logs(tmp, [(self.LINUX, "m", "lp", 77.5)])
            with unittest.mock.patch.object(verify_refs, "REPO", pathlib.Path(tmp)):
                self.assertEqual(verify_refs.write_truth_bounds(logs, path), 0)
            written = verify_refs.load_ulp_ledger(path)
            self.assertEqual(written["true_values"]["main"]["m"]["lp"]
                             ["platform_bounds"], {self.LINUX: 78})


class TrueValueExcuseTest(unittest.TestCase):
    """A value with its own true value, held to at most 10 ULP of it, may
    miss the 1e-9 limit against CmdStan."""

    PT = {"values": ["-3.5", "1", "2"], "status": "VERIFIED", "max_rel": 0.0,
          "wa": {"names": "a", "values": ["1"]}}
    REF = {"primary": 0, "points": dict.fromkeys(map(str, POINTS), PT)}
    # 1e-6 relative from CmdStan's 2 and from CmdStan's 1.
    FAR = 2.0 * (1 + 1e-6)
    FAR_WA = 1.0 + 1e-6

    def replay(self, truth, g1=1.0, g2=FAR, wa=1.0, platform=None):
        body = (f'echo "OK -3.5 {g1!r} {g2!r}"\n'
                'if [ -n "$wa" ]; then echo "WANAMES a"; '
                f'echo "WAVALS {wa!r}"; fi')
        with tempfile.TemporaryDirectory() as tmp:
            return check_model(MODEL, self.REF, REPO / "nonexistent-pdb",
                               stub(tmp, body, wa=False), pathlib.Path(tmp),
                               60, 1e-9, truth=truth,
                               truth_platform=platform)

    def test_a_value_at_its_true_value_is_excused_and_printed(self):
        truth = {"grad[2]": true_entry("grad[2]", {"grad[2]": (self.FAR, 2.0)}, 1)}
        result = self.replay(truth)
        self.assertEqual(result[1], "OK", result[5])
        notes = [n for n in result[6] if n.startswith("TRUE VALUE EXCUSES")]
        self.assertEqual(len(notes), len(POINTS), result[6])
        self.assertIn(f"{MODEL} point 0: grad[2] (stanli {self.FAR!r}, "
                      f"CmdStan 2.0) is 1.00e-06 from CmdStan", notes[0])
        self.assertIn("and 0.0 scaled ULP from its true value", notes[0])
        self.assertEqual(self.replay({})[1], "GATE")

    def test_an_output_at_its_true_value_is_excused(self):
        truth = {"wa a": true_entry("wa a", {"wa a": (self.FAR_WA, 1.0)}, 2)}
        result = self.replay(truth, g2=2.0, wa=self.FAR_WA)
        self.assertEqual(result[1], "OK", result[5])
        self.assertTrue(any("TRUE VALUE EXCUSES" in n and "wa a" in n
                            for n in result[6]), result[6])
        self.assertEqual(self.replay({}, g2=2.0, wa=self.FAR_WA)[1], "GATE")

    def test_a_value_closer_to_its_true_value_than_cmdstan_is_excused(self):
        # The true value is 11 ULP of 2 away from stanli's value, over the
        # bound and the contract's 10, and CmdStan's 2 is farther from it.
        truth = {"grad[2]": true_entry(
            "grad[2]", {"grad[2]": (near(self.FAR, 11, 2.0), 2.0)}, 1)}
        result = self.replay(truth)
        self.assertEqual(result[1], "OK", result[5])
        self.assertTrue(any("EXCUSES" in n and "11.0 scaled ULP" in n
                            for n in result[6]), result[6])

    def test_a_value_farther_from_its_true_value_than_cmdstan_fails(self):
        # The true value is 5 ULP of 2 above CmdStan's 2, and stanli is
        # 1e-6 from both.
        truth = {"grad[2]": true_entry(
            "grad[2]", {"grad[2]": (near(2.0, 5), 2.0)}, 1)}
        result = self.replay(truth)
        self.assertEqual(result[1], "TRUTH_GATE", result[5])
        self.assertFalse(any("EXCUSES" in n for n in result[6]))

    def test_a_kind_entry_keeps_the_1e9_check(self):
        kind = {"grad": true_entry("grad", {"grad[1]": (1.0, 2.0),
                                            "grad[2]": (self.FAR, 2.0)}, 1)}
        result = self.replay(kind)
        self.assertEqual(result[1], "GATE", result[5])
        self.assertIn("1.00e-06", result[5])

    def test_a_large_bound_excuses_a_value_that_passes_the_contract(self):
        large = {"grad[2]": true_entry("grad[2]", {"grad[2]": (self.FAR, 2.0)}, 40)}
        platform = {"grad[2]": {**true_entry(
            "grad[2]", {"grad[2]": (self.FAR, 2.0)}, 1),
            "platform_bounds": {"Linux x86_64": 40}}}
        for why, truth, on in (("bound 40", large, None),
                               ("platform bound 40", platform, "Linux x86_64"),
                               ("platform bound elsewhere", platform, "P")):
            with self.subTest(why=why):
                result = self.replay(truth, platform=on)
                self.assertEqual(result[1], "OK", result[5])
                self.assertTrue(any("EXCUSES" in n for n in result[6]))

    def test_an_excused_value_does_not_hide_another_one(self):
        truth = {"grad[2]": true_entry("grad[2]", {"grad[2]": (self.FAR, 2.0)}, 1)}
        result = self.replay(truth, g1=1.0 + 1e-7)
        self.assertEqual(result[1], "GATE", result[5])
        self.assertIn("1.00e-07", result[5])
        self.assertIn("worst at grad[1]", result[5])


class TrueValueReplayTest(unittest.TestCase):
    """check_model with true values, as the replays run it."""

    PT = {"values": ["-3.5", "1e-4", "2"], "status": "VERIFIED", "max_rel": 0.0}
    REF = {"primary": 0, "points": dict.fromkeys(map(str, POINTS), PT)}

    def test_the_replay_holds_true_values(self):
        # CmdStan's grad[2] is 2 and the true value is 50 ULP above it.
        truth = {"grad[2]": true_entry("grad[2]", {"grad[2]": (near(2.0, 50), 2.0)}, 3)}
        toward = f'echo "OK -3.5 1e-4 {near(2.0, 45)!r}"'
        # 30 ULP from the true value, which is over the bound but closer
        # to it than CmdStan.
        closer = f'echo "OK -3.5 1e-4 {near(2.0, 20)!r}"'
        # 11 ULP from CmdStan, on the side away from the true value.
        away = f'echo "OK -3.5 1e-4 {near(2.0, -11)!r}"'

        def run(body, truth, measured=None):
            with tempfile.TemporaryDirectory() as tmp:
                return check_model(MODEL, self.REF, REPO / "nonexistent-pdb",
                                   stub(tmp, body), pathlib.Path(tmp), 60, 1e-9,
                                   truth=truth, truth_measured=measured)
        self.assertEqual(run(away, None)[1], "OK")
        for body in (toward, closer):
            measured = {}
            self.assertEqual(run(body, truth, measured)[1], "OK")
            self.assertEqual(measured, {})
        result = run(away, truth)
        self.assertEqual(result[1], "TRUTH_GATE")
        self.assertIn("61.0 scaled ULP from true value, ledger bound 10",
                      result[5])

    def test_true_values_of_outputs_are_held(self):
        body = ('echo "OK -3.5 1e-4 2"\n'
                'if [ -n "$wa" ]; then echo "WANAMES a"; '
                f'echo "WAVALS {near(1.0, 30)!r}"; fi')
        ref = {"primary": 0, "points": {str(p): {
            **self.PT, "wa": {"names": "a", "values": ["1"]}} for p in POINTS}}
        for true, status in ((near(1.0, 31), "OK"), (1.0, "TRUTH_GATE")):
            truth = {"wa a": true_entry("wa a", {"wa a": (true, 1.0)}, 2)}
            with self.subTest(true=true), tempfile.TemporaryDirectory() as tmp:
                result = check_model(MODEL, ref, REPO / "nonexistent-pdb",
                                     stub(tmp, body, wa=False), pathlib.Path(tmp),
                                     60, 1e-9, truth=truth)
            self.assertEqual(result[1], status, result[5])

    def test_an_output_closer_to_its_true_value_than_cmdstan_passes(self):
        # CmdStan's wa a is 1 and its true value 50 ULP above it.
        ref = {"primary": 0, "points": {str(p): {
            **self.PT, "wa": {"names": "a", "values": ["1"]}} for p in POINTS}}
        truth = {"wa a": true_entry("wa a", {"wa a": (near(1.0, 50), 1.0)}, 2)}
        # 20 ULP from CmdStan and 30 from the true value passes; 11 ULP
        # from CmdStan on the far side, 61 from the true value, fails.
        for stanli, status in ((near(1.0, 20), "OK"),
                               (near(1.0, -11), "TRUTH_GATE")):
            body = ('echo "OK -3.5 1e-4 2"\n'
                    'if [ -n "$wa" ]; then echo "WANAMES a"; '
                    f'echo "WAVALS {stanli!r}"; fi')
            with self.subTest(stanli=stanli), \
                    tempfile.TemporaryDirectory() as tmp:
                result = check_model(MODEL, ref, REPO / "nonexistent-pdb",
                                     stub(tmp, body, wa=False), pathlib.Path(tmp),
                                     60, 1e-9, truth=truth)
            self.assertEqual(result[1], status, result[5])
        self.assertIn("wa a", result[5])
        self.assertIn("61.0 scaled ULP from true value", result[5])

    def test_a_floored_model_holds_outputs_to_their_true_value(self):
        # wa a is 30 ULP from CmdStan and 0 from its true value.
        body = ('echo "OK -3.5 1e-4 2"\n'
                'if [ -n "$wa" ]; then echo "WANAMES a"; '
                f'echo "WAVALS {near(1.0, 30)!r}"; fi')
        ref = {"primary": 0, "points": {str(p): {
            **self.PT, "wa": {"names": "a", "values": ["1"]}} for p in POINTS}}
        truth = {"wa a": true_entry("wa a", {"wa a": (near(1.0, 30), 1.0)}, 2)}
        with tempfile.TemporaryDirectory() as tmp, unittest.mock.patch.dict(
                ILL_CONDITIONED, {MODEL: "test"}):
            result = check_model(MODEL, ref, REPO / "nonexistent-pdb",
                                 stub(tmp, body, wa=False), pathlib.Path(tmp),
                                 60, 1e-9, truth=truth)
        self.assertEqual(result[1], "OK", result[5])

    def test_a_true_value_holds_in_the_main_and_the_local_replay(self):
        # grad[2] has a true value 50 ULP from CmdStan.
        truth = {"grad[2]": true_entry("grad[2]", {"grad[2]": (near(2.0, 50), 2.0)}, 3)}
        ref = {**self.REF, "recorded": {"platform": verify_refs.native_platform()}}
        source = REPO / "tests" / "regressions" / f"{MODEL}.stan"
        replays = (None, verify_refs.Replay(source, source.with_suffix(".json")))

        def run(grad2, opts):
            body = f'echo "OK -3.5 {near(1e-4, 1, 2.0)!r} {grad2!r}"'
            with tempfile.TemporaryDirectory() as tmp, \
                    unittest.mock.patch.object(verify_refs, "BRMS_FIXTURES",
                                               frozenset({MODEL})):
                return check_model(MODEL, ref, REPO / "nonexistent-pdb",
                                   stub(tmp, body), pathlib.Path(tmp), 60, 1e-9,
                                   opts=opts, truth=truth)
        for opts in replays:
            with self.subTest(local_corpus=opts is not None):
                self.assertEqual(run(near(2.0, 50), opts)[1:2], ("OK",))
                # 14 ULP from the true value, which CmdStan is 50 from.
                self.assertEqual(run(near(2.0, 36), opts)[1:2], ("OK",))
                # 11 ULP from CmdStan and 61 from the true value.
                result = run(near(2.0, -11), opts)
                self.assertEqual(result[1], "TRUTH_GATE")
                lines = result[5].split("\n")
                self.assertEqual(len(lines), len(POINTS), result[5])
                for point, line in zip(POINTS, lines):
                    self.assertIn(f"point {point}: grad[2]", line)
                    self.assertIn("from true value", line)


class EveryFailureTest(unittest.TestCase):
    """One replay reports every value that fails the true-value gate, over
    lp, gradient and write_array and over all points."""

    # A true value for each of lp, grad[1], grad[2] and wa a, equal to
    # CmdStan's value, so that any value 11 ULP or more from it fails.
    TRUTH = {"lp": true_entry("lp", {"lp": (-3.5, 3.5)}, 0),
             "grad[1]": true_entry("grad[1]", {"grad[1]": (1.0, 1.0)}, 0),
             "grad[2]": true_entry("grad[2]", {"grad[2]": (2.0, 2.0)}, 0),
             "wa a": true_entry("wa a", {"wa a": (1.0, 1.0)}, 0)}

    SOURCE = REPO / "tests" / "regressions" / f"{MODEL}.stan"
    PT = {"values": ["-3.5", "1", "2"], "status": "VERIFIED", "max_rel": 0.0,
          "wa": {"names": "a", "values": ["1"]}}
    REF = {"primary": 0, "points": dict.fromkeys(map(str, POINTS), PT)}

    def body(self, rows):
        """A stub body that prints rows[point] = (lp, grad[1], grad[2], wa a)."""
        cases = "".join(
            f'  {p}) echo "OK {lp!r} {g1!r} {g2!r}"; '
            f'v={wa!r} ;;\n' for p, (lp, g1, g2, wa) in rows.items())
        return (f'case "$point" in\n{cases}esac\n'
                'if [ -n "$wa" ]; then echo "WANAMES a"; echo "WAVALS $v"; fi')

    def run_check(self, body, opts=None, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            return check_model(MODEL, kwargs.pop("ref", self.REF),
                               REPO / "nonexistent-pdb",
                               stub(tmp, body, wa=False), pathlib.Path(tmp),
                               60, 1e-9, opts=opts, **kwargs)

    def replay(self, **options):
        return verify_refs.Replay(self.SOURCE, self.SOURCE.with_suffix(".json"),
                                  **options)

    def test_every_failing_value_at_every_point_is_listed(self):
        rows = {0: (near(-3.5, 20), 1.0, 2.0, 1.0),
                1: (-3.5, 1.0, near(2.0, 15), near(1.0, 12)),
                2: (-3.5, near(1.0, 30), 2.0, 1.0)}
        for opts in (None, self.replay()):
            with self.subTest(local_corpus=opts is not None):
                result = self.run_check(self.body(rows), opts,
                                        truth=self.TRUTH)
                self.assertEqual(result[1], "TRUTH_GATE", result[5])
                lines = result[5].split("\n")
                self.assertEqual(len(lines), 4, result[5])
                for line, want in zip(lines, (
                        "point 0: lp (stanli -3.499999999999991, true value "
                        "-3.5) failed default contract",
                        "point 1: grad[2]", "point 1: wa a", "point 2: grad[1]")):
                    self.assertTrue(line.strip().startswith(want), line)
                self.assertTrue(lines[1].startswith("    "))

    def test_a_point_over_1e9_does_not_stop_the_other_points(self):
        # Point 0 is 1e-6 from CmdStan in grad[1]; points 1 and 2 still run,
        # so the replay measures grad[2] against its true value there.
        rows = {0: (-3.5, 1.0 + 1e-6, 2.0, 1.0),
                1: (-3.5, 1.0, near(2.0, 5), 1.0),
                2: (-3.5, 1.0, near(2.0, 30), 1.0)}
        truth = {"grad[2]": true_entry("grad[2]", {"grad[2]": (2.0, 2.0)}, 3)}
        for platform, listed in ((None, True), ("Linux x86_64", False)):
            entry = dict(truth["grad[2]"])
            if platform:
                entry["platform_bounds"] = {platform: 31}
            measured = {}
            with self.subTest(platform=platform):
                result = self.run_check(self.body(rows),
                                        truth={"grad[2]": entry},
                                        truth_measured=measured,
                                        truth_platform=platform)
                self.assertEqual(result[1], "GATE", result[5])
                self.assertIn("point 0: 1.00e-06", result[5])
                self.assertEqual(measured, {"grad[2]": 30.0})
                self.assertEqual("point 2: grad[2] (stanli" in result[5],
                                 listed, result[5])

    def test_a_later_crash_keeps_the_1e9_failure_in_its_detail(self):
        rows = {0: (-3.5, 1.0 + 1e-6, 2.0, 1.0)}
        body = self.body(rows) + '\n[ "$point" = 1 ] && kill -SEGV $$'
        result = self.run_check(body)
        self.assertEqual(result[1], "CRASH", result[5])
        self.assertIn("point 0: 1.00e-06", result[5])

    def test_an_independent_value_does_not_hide_write_array_failures(self):
        rows = {p: (-3.5, near(1.0, 30), 2.0, near(1.0, 12)) for p in POINTS}
        result = self.run_check(self.body(rows),
                                self.replay(independent={1: lambda wa: 1.0}),
                                truth={"wa a": self.TRUTH["wa a"]})
        self.assertEqual(result[1], "TRUTH_GATE", result[5])
        for point in POINTS:
            self.assertIn(f"point {point}: grad[1] {near(1.0, 30)!r} is not "
                          f"within 2 ULP of 1.0", result[5])
            self.assertIn(f"point {point}: wa a (stanli", result[5])

    def test_another_failure_still_stops_the_replay_and_keeps_the_list(self):
        rows = {0: (near(-3.5, 20), 1.0, 2.0, 1.0)}
        body = self.body(rows) + '\n[ "$point" = 1 ] && kill -SEGV $$'
        result = self.run_check(body, truth={"lp": self.TRUTH["lp"]})
        self.assertEqual(result[1], "CRASH", result[5])
        self.assertIn("point 0: lp (stanli", result[5])

    def test_more_than_50_failures_show_the_worst_and_count_the_rest(self):
        n = 60
        pt = {"values": ["-3.5"] + ["1"] * n, "status": "VERIFIED",
              "max_rel": 0.0, "wa": {"names": "a", "values": ["1"]}}
        ref = {"primary": 0, "points": {str(p): pt for p in POINTS}}
        grads = " ".join(repr(near(1.0, 11 + i)) for i in range(n))
        body = (f'echo "OK -3.5 {grads}"\n'
                'if [ -n "$wa" ]; then echo "WANAMES a"; echo "WAVALS 1"; fi')
        truth = {"grad": true_entry("grad", {f"grad[{i}]": (1.0, 1.0)
                                             for i in range(1, n + 1)}, 0)}
        result = self.run_check(body, truth=truth, ref=ref)
        self.assertEqual(result[1], "TRUTH_GATE")
        lines = result[5].split("\n")
        self.assertEqual(sum("scaled ULP from true value" in x for x in lines),
                         50)
        self.assertNotIn("grad[1] ", result[5])
        self.assertIn("grad[60] ", result[5])
        self.assertIn("130 more failing values are not shown", lines[-1])
        self.assertIn("grad 70.0 from the true value", lines[-1])


class CorpusOptionsTest(unittest.TestCase):
    """The per-corpus gates CTest replays local corpora under."""

    SOURCE = REPO / "tests" / "regressions" / f"{MODEL}.stan"
    WA = {**VALUES, "wa": {"names": "a,b", "values": ["1", "2"]}}

    def run_check(self, body, pt=None, wa=True, **options):
        ref = {"points": {str(p): pt or self.WA for p in POINTS}}
        opts = verify_refs.Replay(self.SOURCE, self.SOURCE.with_suffix(".json"),
                                  **options)
        with tempfile.TemporaryDirectory() as tmp:
            return check_model(MODEL, ref, None, stub(tmp, body, wa),
                               pathlib.Path(tmp), 60, 1e-9, opts=opts)

    def row(self, values, extra=""):
        return ('if [ -n "$wa" ]; then echo "WANAMES a,b"; '
                f'echo "WAVALS {values}"; fi\n{extra}echo "OK -3.5 1 -2"')

    def test_permuted_outputs_fail_and_name_the_column(self):
        self.assertEqual(self.run_check(self.row("1 2"), wa=False)[1], "OK")
        result = self.run_check(self.row("2 1"), wa=False)
        self.assertEqual(result[1], "GATE")
        self.assertIn("worst at a", result[5])

    def test_a_gradient_failure_names_its_case(self):
        result = self.run_check('echo "OK -3.5 1 -2.5"', VALUES,
                                grad_labels=("f(real)=>real", "g(real)=>real"))
        self.assertEqual(result[1], "GATE")
        self.assertIn("grad[2] g(real)=>real", result[5])

    def test_interpreter_use_must_match_the_expectation(self):
        interp = compiled(["transformed parameters"])
        self.assertEqual(self.run_check(self.row("1 2", interp), wa=False)[1],
                         "INTERPRETER")
        self.assertEqual(self.run_check(self.row("1 2"), wa=False,
                                        interpreted=True)[1], "INTERPRETER")
        self.assertEqual(self.run_check(self.row("1 2", interp), wa=False,
                                        interpreted=True)[1], "OK")
        # A write_array fallback counts too, unless a write_array gap
        # excuses it.
        wa_fallback = compiled(["generated quantities (unsupported f)"],
                               truncated="generated quantities (unsupported f)")
        self.assertEqual(self.run_check(self.row("1 2", wa_fallback),
                                        wa=False)[1], "INTERPRETER")
        note = 'echo "write_array interpreted" >&2\n'
        self.assertEqual(self.run_check(self.row("1 2", note), wa=False)[1],
                         "OK")

    def test_a_run_that_writes_no_compile_record_is_a_crash(self):
        result = self.run_check(self.row("1 2", 'rm -f "$status"\n'),
                                wa=False)
        self.assertEqual(result[1], "CRASH")
        self.assertIn("no status record", result[5])

    def test_the_scale_floor_holds_small_values_to_an_absolute_error(self):
        pt = {"values": ["-3.5", "1e-6", "-2"]}
        body = 'echo "OK -3.5 1.00001e-06 -2"'
        self.assertEqual(self.run_check(body, pt)[1], "OK")
        self.assertEqual(self.run_check(body, pt, scale_floor=1e-3)[1], "GATE")

    def test_an_independent_value_rejects_nan_with_ulp_gate(self):
        # Finite want vs NaN gv[i] and NaN want vs NaN gv[i] must both fail
        # INDEPENDENT_VALUES with ULP_GATE rather than passing as 0 ULP.
        body = 'echo "OK -3.5 nan 0.5"'
        values = {"values": ["-3.5", "nan", "0.5"]}
        for want_fn in (lambda outputs: 1.0, lambda outputs: math.nan):
            result = self.run_check(body, values, independent={1: want_fn})
            self.assertEqual(result[1], "ULP_GATE", result[5])
            self.assertIn("not within 2 ULP", result[5])

    def test_an_independent_value_holds_a_value_within_2_ulp(self):
        near = 1.0 + 12 * math.ulp(1.0)
        body = f'echo "OK -3.5 {near!r} 0.5"'
        VALUES = {"values": ["-3.5", "1", "0.5"]}
        agrees = {1: lambda outputs: near + 2 * math.ulp(1.0)}
        self.assertEqual(self.run_check(body, VALUES,
                                        independent=agrees)[1], "OK")
        far = {1: lambda outputs: 1.0}
        result = self.run_check(body, VALUES, independent=far)
        self.assertEqual(result[1], "ULP_GATE")
        self.assertIn(f"grad[1] {near!r} is not within 2 ULP of 1.0", result[5])


class LocalCorpusTest(unittest.TestCase):
    """Models carried in the tree, resolved by name before posteriordb."""

    def test_every_local_model_is_found_where_it_lives(self):
        for name, case in local_cases().items():
            found, data = model_files(name, {}, REPO / "nonexistent",
                                      REPO / "nonexistent")
            self.assertEqual((found, data), (case.source, case.data))


class SharedHeaderWorkTest(unittest.TestCase):
    def test_equal_source_basenames_use_separate_model_build_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with unittest.mock.patch("verify_refs.tempfile.mkdtemp", return_value=tmp), \
                 unittest.mock.patch("verify_refs.corpus_models", return_value=[("a", None), ("b", None)]), \
                 unittest.mock.patch("verify_refs.corpus_input", return_value=(root / "model.stan", root / "data.json")), \
                 unittest.mock.patch("verify_refs.subprocess.run", side_effect=WriteArrayHeaderTest.columns(None)), \
                 unittest.mock.patch("verify_refs.cmdstan_header", return_value=(["theta"], "")) as header:
                self.assertEqual(verify_refs.check_wa_headers(root, root / "check", root / "cmdstan", []), 0)
            self.assertEqual([call.args[1] for call in header.call_args_list], [root / "a", root / "b"])


class WriteArrayHeaderTest(unittest.TestCase):
    """--wa-headers compares a truncated graph's columns as a prefix."""

    @staticmethod
    def columns(truncated):
        """A subprocess.run for stanli_check --columns printing theta."""
        def run(argv, **_):
            status = pathlib.Path(argv[argv.index("--status-json") + 1])
            status.write_text(json.dumps(
                {"record": "compile", "ok": True, "interpreter_fallbacks": [],
                 "write_array": {"section": "graph", "columns": 1,
                                 "truncated": truncated}}) + "\n")
            return unittest.mock.Mock(returncode=0, stdout="theta", stderr="")
        return run

    def headers(self, truncated):
        run = self.columns(truncated)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with unittest.mock.patch("verify_refs.tempfile.mkdtemp", return_value=tmp), \
                 unittest.mock.patch("verify_refs.corpus_models", return_value=[("a", None)]), \
                 unittest.mock.patch("verify_refs.corpus_input", return_value=(root / "model.stan", root / "data.json")), \
                 unittest.mock.patch("verify_refs.subprocess.run", side_effect=run), \
                 unittest.mock.patch("verify_refs.cmdstan_header", return_value=(["theta", "y"], "")):
                return verify_refs.check_wa_headers(root, root / "check", root / "cmdstan", [])

    def test_a_truncated_graph_matches_a_prefix(self):
        self.assertEqual(self.headers("unsupported function f"), 0)

    def test_a_complete_graph_must_match_every_column(self):
        self.assertEqual(self.headers(None), 1)


class WriteArrayCoverageTest(unittest.TestCase):
    """--wa-report reads the write_array outcome from the status records."""

    def coverage(self, section, truncated=None, wa=None):
        compile_ = {"record": "compile", "ok": True,
                    "interpreter_fallbacks": [],
                    "write_array": {"section": section, "columns": 2,
                                    "truncated": truncated}}
        point = {"record": "point", "point": 0, "ok": True}
        if wa is not None:
            point["write_array"] = wa
        return verify_refs.wa_coverage(
            check_status.CheckStatus(compile_, {0: point}), 0)

    def test_each_outcome(self):
        done = {"ok": True, "columns": 2, "values": 3, "nonfinite": 1}
        self.assertEqual(self.coverage("none")[:2], ("NO_GQ_SECTION", ""))
        self.assertEqual(self.coverage("graph", wa=done),
                         ("COMPLETE", "2 vars, 1/3 nonfinite", None))
        self.assertEqual(self.coverage("graph", "unsupported function f",
                                       done),
                         ("TRUNCATED", "unsupported function f, 1/3 nonfinite",
                          "unsupported function f"))
        self.assertEqual(self.coverage("graph", "unsupported function f"),
                         ("EMPTY", "unsupported function f",
                          "unsupported function f"))
        threw = {"ok": False, "error": "domain_error", "message": "bad"}
        self.assertEqual(self.coverage("graph", wa=threw),
                         ("EMPTY", "bad", "bad"))


class StrictReferenceTest(unittest.TestCase):
    """Full-output fixtures retain their stronger oracle after consolidation."""

    REF = {**REF, "strict": True,
           "points": {str(p): {**VALUES, "wa": {"names": "a", "values": ["1"]}}
                      for p in POINTS}}

    run_check = CheckModelPointsTest.run_check

    def test_missing_point_fails_instead_of_probing(self):
        ref = copy.deepcopy(self.REF)
        del ref["points"]["1"]
        self.assertEqual(self.run_check('echo "OK -3.5 1 -2"', ref)[1],
                         "REFERENCE_INCOMPLETE")

    def test_missing_output_reference_fails(self):
        ref = copy.deepcopy(self.REF)
        del ref["points"]["1"]["wa"]
        self.assertEqual(self.run_check('echo "OK -3.5 1 -2"', ref)[1],
                         "REFERENCE_INCOMPLETE")

    def test_matching_nonfinite_values_still_fail(self):
        ref = copy.deepcopy(self.REF)
        for pt in ref["points"].values():
            pt["values"] = ["-3.5", "nan", "-2"]
        self.assertEqual(self.run_check('echo "OK -3.5 nan -2"', ref)[1], "NONFINITE")

    def test_matching_nonfinite_outputs_still_fail(self):
        ref = copy.deepcopy(self.REF)
        for pt in ref["points"].values():
            pt["wa"]["values"] = ["nan"]
        result = self.run_check('echo "WANAMES a"; echo "WAVALS nan"; echo "OK -3.5 1 -2"',
                                ref, wa=False)
        self.assertEqual(result[1], "WA_NONFINITE")

    def test_output_name_order_is_exact(self):
        result = self.run_check('echo "WANAMES b"; echo "WAVALS 1"; echo "OK -3.5 1 -2"',
                                wa=False)
        self.assertEqual(result[1], "WA_NAMES_FAIL")

    def test_output_width_is_exact(self):
        result = self.run_check('echo "WANAMES a"; echo "WAVALS 1 2"; echo "OK -3.5 1 -2"',
                                wa=False)
        self.assertEqual(result[1], "WA_SHAPE_FAIL")

    def test_input_hash_drift_fails(self):
        self.assertEqual(self.run_check('echo "OK -3.5 1 -2"',
                         {**self.REF, "source_sha256": "wrong"})[1], "INPUT_HASH_FAIL")


class RecorderEvaluateTest(unittest.TestCase):
    """The recorder reads both engines' results from unified JSONL records."""

    def test_printed_output_before_results_is_ignored(self):
        st = check_status.CheckStatus(
            compile={"record": "compile", "ok": True},
            points={1: {"record": "point", "point": 1, "ok": True,
                        "lp_grad": ["-3.5", "1", "-2"],
                        "wa": {"names": ["x"], "values": ["0.125"]}}})
        runs = [
            (unittest.mock.Mock(stdout="reference print\n"), st),
            (unittest.mock.Mock(stdout="mother = 1\n"), st),
        ]
        with unittest.mock.patch("verify_sample.check_status.run_check",
                                 side_effect=runs):
            ref, ref_wa, got, got_wa = evaluate(
                pathlib.Path("ref"), pathlib.Path("stanli_check"),
                pathlib.Path("mother.stan"), pathlib.Path("mother.json"), 1)
        self.assertEqual(ref, ["-3.5", "1", "-2"])
        self.assertEqual(got, ref)
        self.assertEqual(ref_wa, (["x"], ["0.125"]))
        self.assertEqual(got_wa, ref_wa)

    def test_rng_write_array_values_are_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            stan = pathlib.Path(tmp) / "rng.stan"
            stan.write_text("generated quantities { real x = normal_rng(0, 1); }")
            point = {}
            note = record_wa(
                stan, point,
                (["x"], ["0.125"]),
                (["x"], ["0.125"]))
        self.assertEqual(point["wa"], {"names": "x", "values": ["0.125"]})
        self.assertIn("1 values recorded", note)


class StrictRecorderTest(unittest.TestCase):
    def test_valid_oracle_is_independent_of_runtime_output(self):
        ref = ["-3.5", "1", "-2"]
        ref_wa = (["a"], ["1"])
        with unittest.mock.patch("verify_sample.evaluate", return_value=(
                ref, ref_wa, None, None)):
            entry, result, _ = verify_sample.record_model(
                "fixture", pathlib.Path("fixture.stan"), pathlib.Path("fixture.json"),
                pathlib.Path("ref"), pathlib.Path("check"), strict=True)
        self.assertEqual(result["status"], "CMDSTAN_ONLY")
        self.assertEqual(len(entry["points"]), 3)
        for pt in entry["points"].values():
            self.assertEqual(pt["values"], ref)
            self.assertEqual(pt["wa"], {"names": "a", "values": ["1"]})
            self.assertEqual(pt["status"], "CMDSTAN_ONLY")

    def test_missing_nonfinite_ragged_or_duplicate_outputs_fail(self):
        cases = [None, (["a"], ["nan"]),
                 (["a", "b"], ["1"]), (["a", "a"], ["1", "2"])]
        for ref_wa in cases:
            with self.subTest(ref_wa=ref_wa), self.assertRaises(ValueError):
                verify_sample.strict_outputs("fixture", 0, ["-3.5", "1", "-2"], ref_wa)

    def test_refusal_or_nonfinite_gradient_is_not_a_strict_reference(self):
        for vals in (None, ["-3.5", "nan"]):
            with self.subTest(vals=vals), self.assertRaises(ValueError):
                verify_sample.strict_outputs("fixture", 0, vals, (["a"], ["1"]))


class SchemaTest(unittest.TestCase):
    """The committed reference file, and what happens to an older one."""

    def test_the_committed_file_loads_and_covers_every_point(self):
        models, recorded = load_refs()
        self.assertTrue(models)
        for name in ("cmdstan", "stan", "math", "stanc3", "posteriordb"):
            self.assertIn(name, recorded)
        for model, ref in models.items():
            self.assertEqual(sorted(ref["points"]),
                             sorted(str(p) for p in POINTS), model)

    def test_every_local_model_carries_a_reference(self):
        # The replay iterates the reference file, so a model that failed to
        # record is not a failure anywhere: it is simply never run.
        models = load_refs()[0]
        self.assertFalse(set(local_cases()) - set(models))

    def test_the_main_replay_runs_every_corpus_case(self):
        # A posteriordb case with no reference used to be left out of the
        # replay without a word, as sir was.
        cases = {"a": None, "b": None}
        self.assertEqual(verify_refs.main_models({"a": {}, "c": {}}, cases),
                         ["a", "b", "c"])

    @unittest.skipUnless((REPO / "deps" / "posteriordb" / "posterior_database").is_dir(),
                         "needs the posteriordb checkout")
    def test_every_posteriordb_case_carries_a_reference(self):
        cases = corpus_cases(REPO / "deps" / "posteriordb", include_language=True)
        self.assertFalse(set(cases) - set(load_refs()[0]))

    def test_imported_references_retain_identity_outputs_and_original_rig(self):
        models, _ = load_refs()
        imported = [case for case in local_cases().values()
                    if case.metadata.get("sampling_smoke")]
        self.assertTrue(imported)
        for case in imported:
            ref = models[case.name]
            self.assertTrue(ref["strict"])
            self.assertEqual(ref["source_sha256"], source_digest(case.source))
            self.assertEqual(ref["data_sha256"], source_digest(case.data))
            self.assertTrue(ref["parameter_names"])
            self.assertIn("compiler", ref["recorded"])
            self.assertIn("reference_flags", ref["recorded"])
            for pt in ref["points"].values():
                names = pt["wa"]["names"].split(",")
                self.assertEqual(len(names), len(pt["wa"]["values"]))
                self.assertFalse(set(ref["parameter_names"]) - set(names))

    def test_an_older_schema_is_refused_not_half_read(self):
        # Reading schema 1's one-point entries as if they were this format
        # would raise KeyError deep inside a worker thread, or worse,
        # compare nothing and report a pass.
        import gzip
        import json
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "old.json.gz"
            path.write_bytes(gzip.compress(json.dumps(
                {"m": {"point": 0, "values": ["1"]}}).encode()))
            with self.assertRaises(SystemExit) as caught:
                load_refs(path)
            self.assertIn(f"schema {SCHEMA}", str(caught.exception))


class CorpusArchiveTest(unittest.TestCase):
    """Every local corpus archive is the corpus schema, at the pins."""

    def test_every_archive_loads_with_hashes_at_the_pins(self):
        for name, corpus in verify_refs.CORPORA.items():
            refs, _ = verify_refs.load_corpus_refs(corpus)
            required = () if corpus.unpinned else ("cmdstan", "stan", "math")
            with tempfile.TemporaryDirectory() as tmp:
                models = (corpus.models(pathlib.Path(tmp)) if corpus.models
                          else refs)
            for model in models:
                ref = refs[model]
                with self.subTest(corpus=name, model=model):
                    self.assertEqual(
                        verify_refs.pin_drift(ref["recorded"], required), "")
                    self.assertIn("source_sha256", ref)
                    self.assertIn("data_sha256", ref)

    def test_a_pin_bump_requires_a_new_recording(self):
        recorded = {key: toolchain.pins()[pin] for key, pin in verify_refs.PINS}
        self.assertEqual(verify_refs.pin_drift(recorded), "")
        bumped = {**toolchain.pins(), "MATH_SHA": "0" * 40}
        with unittest.mock.patch.object(toolchain, "pins", lambda: bumped):
            self.assertIn("re-record", verify_refs.pin_drift(recorded))
        self.assertIn("without its math",
                      verify_refs.pin_drift({"cmdstan": recorded["cmdstan"],
                                             "stan": recorded["stan"]}))


class PlatformReferenceTest(unittest.TestCase):
    """Platform-specific answers must never silently reduce oracle coverage."""

    def setUp(self):
        self.primary = {"platform": "Darwin arm64", "cmdstan": "c",
                        "stan": "s", "math": "m", "stanc3": "f"}
        self.rig = {**self.primary, "platform": "Linux x86_64"}
        self.entry = {**REF, "source_sha256": "source", "data_sha256": "data",
                      "points": {str(p): {**VALUES, "wa": {"names": "a", "values": ["1"]}}
                                 for p in POINTS}}

    def select(self, supplement=None, rig=None, target="Linux x86_64",
               compiler=None, compiler_refs=None, compiler_rig=None):
        supplement = {MODEL: self.entry} if supplement is None else supplement
        recordings = [({MODEL: REF}, self.primary), (supplement, rig or self.rig)]
        if compiler == "gcc":
            recordings.append((compiler_refs if compiler_refs is not None else {MODEL: self.entry},
                               compiler_rig or {**self.rig, "compiler_family": "gcc"}))
        with unittest.mock.patch.object(verify_refs, "BRMS_FIXTURES",
                                        frozenset({MODEL})), \
             unittest.mock.patch("verify_refs.load_refs", side_effect=recordings):
            return verify_refs.replay_refs(target, compiler)[0]

    def test_matching_platform_selects_its_independent_values_and_provenance(self):
        selected = self.select()[MODEL]
        self.assertEqual(selected["points"], self.entry["points"])
        self.assertEqual(selected["recorded"], self.rig)
        self.assertNotIn("recorded", REF)

    def test_unrecorded_target_retains_primary_reference(self):
        selected = self.select(target="WebAssembly wasm32")[MODEL]
        self.assertEqual(selected["points"], REF["points"])
        self.assertEqual(selected["recorded"], self.primary)

    def test_missing_fixture_fails_instead_of_falling_back(self):
        with self.assertRaisesRegex(SystemExit, "cover every"):
            self.select(supplement={})

    def test_compiler_selects_one_reference_without_accepting_the_other_answer(self):
        entry = copy.deepcopy(self.entry)
        entry["source_sha256"] = source_digest(REPO / "tests/regressions" / f"{MODEL}.stan")
        entry["data_sha256"] = source_digest(REPO / "tests/regressions" / f"{MODEL}.json")
        rounded = 1.0 + 244 * math.ulp(1.0)
        for pt in entry["points"].values():
            pt["values"] = ["-3.5", str(rounded), "-2"]
        selected = self.select(compiler="gcc", compiler_refs={MODEL: entry})[MODEL]
        self.assertEqual(selected["recorded"]["compiler_family"], "gcc")
        self.assertEqual(selected["points"], entry["points"])

    def test_empty_or_wrong_compiler_recording_fails(self):
        with self.assertRaises(SystemExit):
            self.select(compiler="gcc", compiler_refs={})
        with self.assertRaisesRegex(SystemExit, "compiler mismatch"):
            self.select(compiler="gcc", compiler_rig={**self.rig, "compiler_family": "clang"})

    def test_runtime_compiler_comes_from_the_tested_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            for compiler in ("clang", "gcc"):
                checker = stub(tmp, f'echo {compiler}', wa=False)
                self.assertEqual(verify_refs.runtime_compiler(checker), compiler)
            for body in ('echo clang; exit 1', 'echo unrecognized'):
                with self.assertRaisesRegex(SystemExit, "cannot identify"):
                    verify_refs.runtime_compiler(stub(tmp, body, wa=False))

    def test_changed_pins_or_wrong_platform_fail(self):
        for key in ("platform", "cmdstan", "stan", "math", "stanc3"):
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, "mismatch"):
                self.select(rig={**self.rig, key: "different"})

    def test_incomplete_recordings_fail(self):
        for key in ("source_sha256", "data_sha256", "points"):
            entry = copy.deepcopy(self.entry)
            del entry[key]
            with self.subTest(key=key), self.assertRaises(SystemExit):
                self.select(supplement={MODEL: entry})
        for key in ("wa", "values"):
            entry = copy.deepcopy(self.entry)
            del entry["points"]["1"][key]
            with self.subTest(key=key), self.assertRaises(SystemExit):
                self.select(supplement={MODEL: entry})


class SparsePlatformReferenceTest(unittest.TestCase):
    """A platform correction must preserve the existing measured contract."""

    def setUp(self):
        self.primary = {"platform": "Darwin arm64", "cmdstan": "c",
                        "stan": "s", "math": "m", "stanc3": "f"}
        self.rig = {**self.primary, "platform": "Darwin x86_64",
                    "compiler_family": "clang"}
        self.original = copy.deepcopy(REF)
        for pt in self.original["points"].values():
            pt.update(status="MISMATCH", max_rel=0.006)
        self.entry = copy.deepcopy(self.original)
        self.entry.update(
            source_sha256=source_digest(REPO / "tests/regressions" / f"{MODEL}.stan"),
            data_sha256=source_digest(REPO / "tests/regressions" / f"{MODEL}.json"))
        for pt in self.entry["points"].values():
            pt["values"] = ["-3.5", "1.01", "-2"]

    def sparse(self, models=None):
        return unittest.mock.patch.dict(verify_refs.SPARSE_PLATFORM_REFS, {
            "Darwin x86_64": (pathlib.Path("sparse.json.gz"), "clang",
                              frozenset({MODEL} if models is None else models))},
            clear=True)

    def select(self, entry=None, rig=None, compiler="clang", models=None):
        extra = {MODEL: self.entry if entry is None else entry}
        with self.sparse(models), unittest.mock.patch(
                "verify_refs.load_refs", side_effect=[
                    ({MODEL: self.original}, self.primary), (extra, rig or self.rig)]):
            return verify_refs.replay_refs("Darwin x86_64", compiler)[0][MODEL]

    def test_selects_independent_values_preserving_gates_and_absent_wa(self):
        selected = self.select()
        self.assertEqual(selected["recorded"], self.rig)
        for point in POINTS:
            before = self.original["points"][str(point)]
            after = selected["points"][str(point)]
            self.assertEqual(after["values"], ["-3.5", "1.01", "-2"])
            self.assertNotIn("wa", after)
            with unittest.mock.patch.dict(verify_refs.MISMATCH_OUTPUTS, {
                    MODEL: verify_refs.Mismatch((1,), "a test")}):
                self.assertEqual(verify_refs.gate_for(MODEL, before, 1e-9),
                                 verify_refs.gate_for(MODEL, after, 1e-9))

    def test_platform_compiler_and_dependency_provenance_fail_closed(self):
        for key in ("platform", "compiler_family", "cmdstan", "stan", "math", "stanc3"):
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, "mismatch"):
                self.select(rig={**self.rig, key: "wrong"})
        for compiler in (None, "gcc", "unknown"):
            with self.subTest(compiler=compiler), self.assertRaisesRegex(SystemExit, "compiler"):
                self.select(compiler=compiler)

    def test_declared_fixture_set_is_required(self):
        with self.assertRaisesRegex(SystemExit, "declared fixtures"):
            self.select(models={MODEL, "missing"})

    def test_missing_hashes_or_points_fail_closed(self):
        for key in ("source_sha256", "data_sha256"):
            entry = copy.deepcopy(self.entry)
            del entry[key]
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, "hashes"):
                self.select(entry=entry)
        entry = copy.deepcopy(self.entry)
        del entry["points"]["2"]
        with self.assertRaisesRegex(SystemExit, "points are incomplete"):
            self.select(entry=entry)

    def test_changed_gate_or_coverage_is_refused(self):
        for key, value in (("max_rel", 0.1), ("status", "VERIFIED"),
                           ("wa", {"names": "a", "values": ["1"]}),
                           ("values", ["-3.5", "1"])):
            entry = copy.deepcopy(self.entry)
            entry["points"]["0"][key] = value
            with self.subTest(key=key), self.assertRaises(SystemExit):
                self.select(entry=entry)
        entry = copy.deepcopy(self.entry)
        del entry["points"]["0"]["values"]
        with self.assertRaisesRegex(SystemExit, "coverage changed"):
            self.select(entry=entry)

    def test_selected_answers_still_enforce_numerics_and_actual_input_hashes(self):
        selected = self.select()
        with tempfile.TemporaryDirectory() as tmp, unittest.mock.patch.dict(
                verify_refs.MISMATCH_OUTPUTS, {MODEL: verify_refs.Mismatch((1,), "a test")}):
            for value, verdict in (("1.01", "OK"), ("99", "GATE")):
                result = check_model(MODEL, selected, REPO / "nonexistent-pdb",
                                     stub(tmp, f'echo "OK -3.5 {value} -2"'),
                                     pathlib.Path(tmp), 60, 1e-9)
                self.assertEqual(result[1], verdict)
            for key in ("source_sha256", "data_sha256"):
                changed = {**selected, key: "wrong"}
                result = check_model(MODEL, changed, REPO / "nonexistent-pdb",
                                     stub(tmp, 'echo "OK -3.5 1.01 -2"'),
                                     pathlib.Path(tmp), 60, 1e-9)
                self.assertEqual(result[1], "INPUT_HASH_FAIL")


class WriteRefsTest(unittest.TestCase):
    """Merging one model's values into the committed file."""

    def setUp(self):
        import gzip
        import json
        self.tmp = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.tmp.name) / "refs.json.gz"
        self.old = {"cmdstan": "a", "stanc3": "old"}
        self.new = {"cmdstan": "a", "stanc3": "new"}
        self.path.write_bytes(gzip.compress(json.dumps(
            {"schema": SCHEMA, "recorded": self.old,
             "models": {"m1": REF, "m2": REF}}).encode()))
        patcher = unittest.mock.patch.object(
            verify_sample, "REFS_PATH", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def models(self):
        import gzip
        import json
        return json.loads(gzip.decompress(self.path.read_bytes()))["models"]

    def test_merging_keeps_per_model_recording_provenance(self):
        imported = {**REF, "recorded": {"compiler": "another compiler"}}
        write_refs({"imported": imported}, self.old)
        write_refs({"m1": REF}, self.old)
        self.assertEqual(self.models()["imported"]["recorded"], imported["recorded"])
        self.assertEqual(self.models()["m1"]["recorded"], self.old)

    def test_alternate_destination_preserves_primary_recording(self):
        path = self.path.with_name("other-platform.json.gz")
        original = self.path.read_bytes()
        write_refs({"m1": REF}, self.new, path=path)
        models, recorded = load_refs(path)
        self.assertEqual(recorded, self.new)
        self.assertEqual(set(models), {"m1"})
        self.assertEqual(self.path.read_bytes(), original)

    def test_a_partial_run_under_drift_is_refused(self):
        with self.assertRaises(SystemExit):
            write_refs({"m1": REF}, self.new)

    def test_a_full_rerecord_under_drift_starts_a_fresh_file(self):
        write_refs({"m1": REF}, self.new, fresh=True)
        self.assertEqual(sorted(self.models()), ["m1"])
        write_refs({"m2": REF}, self.new, fresh=True)
        self.assertEqual(sorted(self.models()), ["m1", "m2"])


class TierContractTest(unittest.TestCase):
    """PR #752 numerical contract: the default tier and the fast tier."""

    def test_default_truth_gate_passes_when_closer_to_truth_than_cmdstan(self):
        # Mirrors examplemodels_probit_multi_good pt 2 lp: stanli is 3x closer
        # to the 80-digit value than CmdStan, though 74.7 ULP from it.
        truth = {
            "lp": {
                "bound": 1,
                "method": "direct",
                "platform": "Darwin arm64",
                "points": {
                    "2": {
                        "lp": {
                            "value": "-4158.883083359671856503",
                            "scale": 4158.8830833594675,
                        }
                    }
                },
            }
        }
        stanli_val = -4158.883083359604
        cmdstan_val = -4158.8830833594675
        # Without CmdStan's value, 74.7 ULP is over the bound of 10.
        self.assertEqual(len(verify_refs.default_truth_gate(
            truth, 2, {"lp": stanli_val}, platform="Darwin arm64")), 1)
        # Default contract accepts it because |y - t| <= |c - t|.
        default_fail = verify_refs.default_truth_gate(
            truth, 2, {"lp": stanli_val}, platform="Darwin arm64",
            cmdstan_values={"lp": cmdstan_val})
        self.assertEqual(default_fail, [])
        # Moving farther from truth than BOTH K*U*S and CmdStan fails.
        bad_val = -4158.8830833590
        bad_fail = verify_refs.default_truth_gate(
            truth, 2, {"lp": bad_val}, platform="Darwin arm64",
            cmdstan_values={"lp": cmdstan_val})
        self.assertEqual(len(bad_fail), 1)
        self.assertEqual(bad_fail[0].status, "TRUTH_GATE")

    def test_default_truth_gate_enforces_k20_with_zero_condition_scale(self):
        t = 100.0
        u = 2.0 ** -53
        truth = {
            "lp": {
                "bound": 1,
                "method": "direct",
                "platform": "Darwin arm64",
                "points": {
                    "0": {
                        "lp": {
                            "value": "100.0",
                            "scale": 100.0,
                        }
                    }
                },
            }
        }
        # Within K=20 * U * |t| passes even without a CmdStan value.
        self.assertEqual(
            verify_refs.default_truth_gate(truth, 0, {"lp": t + 19 * u * t}),
            [])
        # Beyond K=20 * U * |t| (and farther than CmdStan) fails.
        failed = verify_refs.default_truth_gate(
            truth, 0, {"lp": t + 25 * u * t}, cmdstan_values={"lp": t})
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].status, "TRUTH_GATE")
        # Missing value fails.
        missing = verify_refs.default_truth_gate(truth, 0, {})
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0].status, "TRUTH_GATE")
        # The replay scores with A = 0. The ledger schema has no "A", and a
        # stray one neither widens the bound nor passes the schema check.
        truth["lp"]["points"]["0"]["lp"]["A"] = 1e10
        self.assertFalse(verify_refs.truth_value_ok(
            truth["lp"]["points"]["0"]["lp"]))
        stray = verify_refs.default_truth_gate(
            truth, 0, {"lp": t + 25 * u * t}, cmdstan_values={"lp": t})
        self.assertEqual(len(stray), 1)
        self.assertEqual(stray[0].status, "TRUTH_GATE")

    def test_default_truth_gate_uses_gradient_floor_and_10_ulp_of_cmdstan(self):
        # Gradient entry near 0 uses stored["scale"] as floor F.
        truth = {
            "grad[1]": {
                "bound": 1,
                "method": "fd",
                "platform": "Darwin arm64",
                "points": {
                    "0": {
                        "grad[1]": {
                            "value": "1e-6",
                            "scale": 1000.0,
                        }
                    }
                },
            }
        }
        u = 2.0 ** -53
        # Error of 15 * U * 1000 is huge relative to 1e-6, but within K*U*F.
        self.assertEqual(
            verify_refs.default_truth_gate(
                truth, 0, {"grad[1]": 1e-6 + 15 * u * 1000.0},
                cmdstan_values={"grad[1]": 1e-6}),
            [])
        # Within 10 ULP of CmdStan passes even if both are far from the
        # 80-digit value.
        c = 1.0
        y = c + 5 * math.ulp(c)
        self.assertEqual(
            verify_refs.default_truth_gate(
                truth, 0, {"grad[1]": y}, cmdstan_values={"grad[1]": c}),
            [])

    def test_truth_excused_in_default_tier(self):
        truth = {
            "lp": {
                "bound": 50,
                "method": "direct",
                "platform": "Darwin arm64",
                "points": {
                    "0": {
                        "lp": {
                            "value": "-100.0",
                            "scale": 100.0,
                        }
                    }
                },
            }
        }
        # bound=50 > DEFAULT_ULP_BOUND (10), but an exact match to the
        # 80-digit truth passes the contract and is excused even when
        # CmdStan is far away.
        excused = verify_refs.truth_excused(
            truth, 0, {"lp": -100.0}, cmdstan_values={"lp": -100.1})
        self.assertIn("lp", excused)
        # Within 10 ULP of CmdStan, which is far from the truth, passes the
        # contract but is not excused from the 1e-9 check.
        self.assertEqual(verify_refs.truth_excused(
            truth, 0, {"lp": -100.1}, cmdstan_values={"lp": -100.1}), {})

    def test_both_tiers_end_to_end_with_check_model(self):
        # Reference has lp=-10.0, grad=[1.0, -2.0], wa theta=0.5.
        ref = {
            "data": "d",
            "primary": 0,
            "recorded": {"platform": "Darwin arm64"},
            "points": {
                str(p): {
                    "values": [-10.0, 1.0, -2.0],
                    "wa": {"names": "theta", "values": ["0.5"]},
                }
                for p in verify_refs.POINTS
            },
        }
        # A 16-ULP FMA-like shift on lp (still ~3.5e-15 relative, well under 1e-9).
        shifted_lp = -10.0 + 16 * math.ulp(-10.0)
        with tempfile.TemporaryDirectory() as tmp:
            check_bin = stub(
                tmp,
                f'echo "WANAMES theta"\n'
                f'echo "WAVALS 0.5"\n'
                f'echo "OK {shifted_lp!r} 1.0 -2.0"',
            )
            stan = pathlib.Path(tmp) / "m.stan"
            dj = pathlib.Path(tmp) / "d.json"
            stan.write_text("parameters { real theta; }\n")
            dj.write_text("{}\n")
            opts = verify_refs.Replay(stan, dj)
            # 1. The default tier allows the 16-ULP FMA shift (within 1e-9).
            res_default = check_model(
                MODEL, ref, None, check_bin, pathlib.Path(tmp), 60, 1e-9,
                opts=opts)
            self.assertEqual(res_default[1], "OK")


if __name__ == "__main__":
    unittest.main()
