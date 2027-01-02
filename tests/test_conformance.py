#!/usr/bin/env python3
"""Fast tests for the generated conformance harness itself."""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import io
import json
import math
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "harnesses"))

from conformance.aggregate import aggregate_reports, manifest_case_ids
from conformance.catalog import CatalogError, load_construct_catalog
from conformance.compare import (Expectation, Gate, Observation,
                                 OutcomeComparison,
                                 compare_numeric, compare_observations,
                                 ulp_distance)
from conformance.construct_runner import (_apply_divergent_points,
                                          _compare_construct_point,
                                          _construction_outcome,
                                          _profile_points,
                                          _stanli_transport_outcome)
from conformance.evaluate import evaluate_generated_case
from conformance.generate import (CompositeCaseSpec, StructuredCaseSpec,
                                  composite_case_for, generated_inventory,
                                  make_scalar_shards, make_subshard_source,
                                  scalar_case_for, scalar_inventory)
from conformance.policy import PolicyError, load_policy
from conformance.protocol import (JsonLinesClient, ProtocolError,
                                  _exit_description)
from conformance.report import (ConformanceReport, ReportError, Scope,
                                SnapshotRefused, compare_snapshot,
                                load_snapshot, render_markdown, snapshot_for,
                                with_snapshot, write_generated_sources,
                                write_reproducers)
from conformance.runner import (Selection, partition_for, partition_manifest,
                                run_inventory)
from conformance.scalar_runner import _evaluate_shard, run_scalar_phase
from conformance.signatures import (ArrayType, DataType, FunctionType,
                                    SignatureParseError, TupleType,
                                    inventory_from_dump, load_inventory,
                                    parse_signature)
from conformance.status import (FINDING_STATUSES, CaseResult, ResultStatus)
from conformance.toml_compat import loads as toml_loads
import stan_conformance
from conformance.model_worker import (TransportUnavailable,
                                      _category as worker_category,
                                      _infrastructure_error, _stan_call)
from conformance.oracle import (OracleError, ReferenceBuild, ToolchainVersions,
                                prepare_reference_runtime)
from conformance.transport import transport_identity


DEFAULT_POLICY = REPO / "harnesses" / "conformance" / "policy.toml"
DEFAULT_CONSTRUCTS = REPO / "harnesses" / "conformance" / "constructs.toml"


def _write_policy(directory: pathlib.Path, body: str) -> pathlib.Path:
    path = directory / "policy.toml"
    path.write_text("schema_version = 1\npolicy_version = \"test\"\n" + body,
                    encoding="utf-8")
    return path


def _result(case_id: str, status: ResultStatus = ResultStatus.VERIFIED,
            reason: str = "exact parity", **kw) -> CaseResult:
    inventory_id = case_id.removeprefix("signature:") \
        if hasattr(str, "removeprefix") else (
            case_id[len("signature:"):] if case_id.startswith("signature:")
            else case_id)
    return CaseResult(case_id, inventory_id, inventory_id.split("(", 1)[0],
                      "signature", status, reason, **kw)


def _report(results, complete=True, total=None, **kw) -> ConformanceReport:
    total = len(results) if total is None else total
    return ConformanceReport(
        created_at="2026-08-12T00:00:00Z",
        inventory={"stanc_build_id": "stanc3 test", "raw_sha256": "abc",
                   "total_signatures": total, "total_names": total,
                   "raw_dump": ""},
        policy={"policy_version": "test", "sha256": "policy"},
        scope=Scope(complete, len(results), total),
        tools={"generator_version": "test"},
        results=tuple(results),
        **kw,
    )


class SignatureParserTests(unittest.TestCase):
    def test_scalar_canonicalization(self):
        signature = parse_signature("normal_lpdf(vector, real, vector) => real")
        self.assertEqual(signature.canonical_id,
                         "normal_lpdf(vector,real,vector)=>real")
        self.assertIsNone(signature.structural_inapplicability())

    def test_arrays_and_nested_arrays(self):
        signature = parse_signature(
            "f(array[,,] array[,] real, array[] int) => array[,] matrix")
        first = signature.arguments[0]
        self.assertIsInstance(first, ArrayType)
        self.assertEqual(first.rank, 3)
        self.assertIsInstance(first.element, ArrayType)
        self.assertEqual(first.element.rank, 2)
        self.assertEqual(signature.canonical_id,
                         "f(array[,,]array[,]real,array[]int)=>array[,]matrix")

    def test_tuple_and_complex(self):
        signature = parse_signature(
            "eigendecompose(complex_matrix) => "
            "tuple(complex_matrix, complex_vector)")
        self.assertIsInstance(signature.result, TupleType)
        self.assertTrue(signature.contains_complex)
        self.assertEqual(len(signature.result.elements), 2)

    def test_higher_order_data_qualifiers(self):
        signature = parse_signature(
            "integrate_1d((real, real, array[] real, data array[] real, "
            "data array[] int) => real, real, real, array[] real, "
            "array[] real, array[] int) => real")
        callback = signature.arguments[0]
        self.assertIsInstance(callback, FunctionType)
        self.assertIsInstance(callback.arguments[3], DataType)
        self.assertTrue(signature.has_function_argument)
        self.assertEqual(
            callback.canonical(),
            "(real,real,array[]real,data array[]real,data array[]int)=>real")

    def test_rng_and_integer_results_are_inapplicable(self):
        self.assertEqual(parse_signature("normal_rng(real, real) => real")
                         .structural_inapplicability(), "rng_only")
        self.assertEqual(parse_signature("int_step(real) => int")
                         .structural_inapplicability(),
                         "no_real_bearing_result")
        self.assertEqual(parse_signature("zeros_array(int) => array[] real")
                         .structural_inapplicability(),
                         "no_differentiable_path")

    def test_malformed_line_reports_source_position(self):
        with self.assertRaises(SignatureParseError) as caught:
            parse_signature("broken(array[,] real => real", line_number=17)
        self.assertIn("line 17", str(caught.exception))
        self.assertIn("^", str(caught.exception))

    def test_duplicate_inventory_is_fatal(self):
        with self.assertRaises(SignatureParseError) as caught:
            inventory_from_dump("f(real) => real\nf(real)=>real\n", "test")
        self.assertIn("duplicate canonical", str(caught.exception))

    def test_fake_stanc_inventory_process(self):
        with tempfile.TemporaryDirectory() as raw:
            root = pathlib.Path(raw)
            script = root / "fake_stanc.py"
            script.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "if '--version' in sys.argv: print('stanc3 fake')\n"
                "elif '--dump-stan-math-signatures' in sys.argv:\n"
                " print('f(real) => real')\n"
                "else: sys.exit(2)\n", encoding="utf-8")
            if os.name == "nt":
                executable = root / "stanc.cmd"
                executable.write_text(
                    f'@"{sys.executable}" "{script}" %*\r\n',
                    encoding="utf-8")
            else:
                executable = script
                executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
            inventory = load_inventory(executable)
            self.assertEqual(inventory.signature_count, 1)
            self.assertEqual(inventory.name_count, 1)
            self.assertEqual(inventory.stanc_build_id, "stanc3 fake")


class PolicyTests(unittest.TestCase):
    def test_toml_library_reads_multiline_arrays(self):
        parsed = toml_loads("""
schema_version = 1
names = [
  "one",
  "two", # trailing comments and commas are valid TOML
]
""")
        self.assertEqual(parsed["names"], ["one", "two"])

    def test_default_structural_rules_do_not_swallow_ordinary_real(self):
        policy = load_policy(DEFAULT_POLICY)
        ordinary = parse_signature("normal_lpdf(real, real, real) => real")
        complex_sig = parse_signature("abs(complex) => real")
        tuple_sig = parse_signature("qr(matrix) => tuple(matrix, matrix)")
        self.assertIsNone(policy.classification_for(ordinary))
        # Complex and tuple signatures are now probed directly rather than
        # classified as expected_unsupported by default.
        self.assertIsNone(policy.classification_for(complex_sig))
        self.assertIsNone(policy.classification_for(tuple_sig))

    def test_broad_rules_cannot_swallow_ordinary_real_signatures(self):
        mutations = {
            "catch-all-name": """
[[classification]]
id = "swallow-everything"
reason = "mutation"
status = "expected_unsupported"
name_regex = ".*"
max_matches = 10
""",
            "structurally-unbounded": """
[[classification]]
id = "all-probability"
reason = "mutation"
probability = true
""",
            "negated-structural": """
[[classification]]
id = "ordinary-real"
reason = "mutation"
contains_complex = false
probability = true
""",
        }
        with tempfile.TemporaryDirectory() as raw:
            root = pathlib.Path(raw)
            for label, body in mutations.items():
                with self.subTest(label=label), self.assertRaises(PolicyError):
                    load_policy(_write_policy(root, body))

    def test_named_rule_has_reviewed_match_ceiling(self):
        with tempfile.TemporaryDirectory() as raw:
            path = _write_policy(pathlib.Path(raw), """
[[classification]]
id = "two-overloads"
reason = "narrow product decision"
name = "f"
max_matches = 1
""")
            policy = load_policy(path)
            inventory = inventory_from_dump(
                "f(real) => real\nf(vector) => vector\n", "test")
            with self.assertRaises(PolicyError):
                policy.audit(inventory.signatures)

    def test_overlapping_rules_are_fatal(self):
        with tempfile.TemporaryDirectory() as raw:
            path = _write_policy(pathlib.Path(raw), """
[[classification]]
id = "complex"
reason = "complex"
contains_complex = true

[[classification]]
id = "tuple"
reason = "tuple"
return_kind = "tuple"
""")
            policy = load_policy(path)
            signature = parse_signature(
                "f(complex_matrix) => tuple(complex_matrix, real)")
            with self.assertRaises(PolicyError):
                policy.classification_for(signature)

    def test_default_gate_allows_ten_ulp(self):
        # Reviewed decision (2026-08-15, raised from 5 the same day): a
        # lane within 10 ULP of the reference is green. Anything looser
        # still needs a policy rule.
        import types
        from conformance.scalar_runner import _gate as scalar_gate
        policy = load_policy(DEFAULT_POLICY)
        ordinary = parse_signature("sin(real) => real")
        case = types.SimpleNamespace(spec=types.SimpleNamespace(
            signature=ordinary))
        gate = scalar_gate(policy, case)
        self.assertEqual(gate.max_ulp, 10)
        self.assertTrue(compare_numeric(1.0, 1.0 + 10 * 2.0 ** -52,
                                        gate).agrees)
        self.assertFalse(compare_numeric(1.0, 1.0 + 11 * 2.0 ** -52,
                                         gate).agrees)

    def test_numeric_gate_is_narrow(self):
        policy = load_policy(DEFAULT_POLICY)
        ode = parse_signature("ode_rk45(real, real) => real")
        ordinary = parse_signature("sin(real) => real")
        normal = parse_signature("normal_lpdf(real, real, real) => real")
        exp_mod_cdf = parse_signature(
            "exp_mod_normal_cdf(real, real, real, real) => real")
        beta = parse_signature("beta_lpdf(real, real, real) => real")
        nb2 = parse_signature("neg_binomial_2_lpmf(int, real, real) => real")
        # O(rtol) discretization error each side; see the policy comment.
        self.assertEqual(policy.numeric_gate_for(ode).rel_tol, 1e-6)
        self.assertIsNone(policy.numeric_gate_for(ordinary))
        self.assertEqual(policy.numeric_gate_for(normal).id,
                         "stdlib-density-instantiation-drift")
        self.assertEqual(policy.numeric_gate_for(exp_mod_cdf).id,
                         "stdlib-density-instantiation-drift")
        self.assertEqual(policy.numeric_gate_for(beta).id,
                         "beta-probe-cancellation")
        self.assertEqual(policy.numeric_gate_for(nb2).id,
                         "neg-binomial-2-mu-partial-cancellation")
        wiener = parse_signature(
            "wiener_lpdf(real, real, real, real, real) => real")
        self.assertEqual(policy.numeric_gate_for(wiener).rel_tol, 1e-12)
        self.assertEqual(policy.numeric_gate_named("iterative-ode-solvers"),
                         policy.numeric_gate_for(ode))
        with self.assertRaises(PolicyError):
            policy.numeric_gate_named("missing")

    def test_stdlib_drift_gate_loosens_only_near_zero_lanes(self):
        import types
        from conformance.scalar_runner import _gate as scalar_gate
        policy = load_policy(DEFAULT_POLICY)
        rule = policy.numeric_gate_named("stdlib-density-instantiation-drift")
        self.assertEqual((rule.max_ulp, rule.abs_tol, rule.rel_tol),
                         (10, 1e-15, 0.0))
        case = types.SimpleNamespace(spec=types.SimpleNamespace(
            signature=parse_signature(
                "normal_lpdf(real, real, real) => real")))
        gate = scalar_gate(policy, case)
        ulp = 2.0 ** -52
        # Values of order one keep the default 10-ULP gate exactly.
        self.assertTrue(compare_numeric(1.0, 1.0 + 10 * ulp, gate).agrees)
        self.assertFalse(compare_numeric(1.0, 1.0 + 11 * ulp, gate).agrees)
        self.assertFalse(compare_numeric(100.0, 100.0 * (1 + 11 * ulp),
                                         gate).agrees)
        # The largest near-zero drift that the nightly measured passes.
        self.assertTrue(compare_numeric(1e-18, 1e-18 + 9.71e-17,
                                        gate).agrees)
        self.assertFalse(compare_numeric(0.0, 2e-15, gate).agrees)

    def test_stdlib_drift_gate_lists_every_stdlib_family(self):
        # The rule's names are the STANLI_STDLIB_* lists in optable.hpp,
        # less the two families with gates of their own. A family that
        # graduates to runtime/stdlib must join the rule in the same change.
        import re
        source = (REPO / "runtime/include/stanli/optable.hpp").read_text()

        def entries(macro):
            match = re.search(r"#define " + macro + r"\(X\)(.*?)\n(?!\s*X\()",
                              source, re.S)
            self.assertIsNotNone(match, macro)
            return set(re.findall(r"X\(OP_\w+,\s*(\w+)", match.group(1)))

        stdlib = set()
        for macro in ("STANLI_STDLIB_DENSITY_LIST_A",
                      "STANLI_STDLIB_DENSITY_LIST_B",
                      "STANLI_STDLIB_LPMF_LIST",
                      "STANLI_STDLIB_CDF_LIST_A",
                      "STANLI_STDLIB_CDF_LIST_B"):
            found = entries(macro)
            self.assertTrue(found, macro)
            stdlib |= found
        own_gates = {"beta_lpdf", "neg_binomial_2_lpmf"}
        self.assertLessEqual(own_gates, stdlib)
        rule = load_policy(DEFAULT_POLICY).numeric_gate_named(
            "stdlib-density-instantiation-drift")
        names = list(rule.matchers["names"])
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), stdlib - own_gates)


class ConstructCatalogTests(unittest.TestCase):
    def test_default_catalog_is_named_deterministic_and_file_backed(self):
        catalog = load_construct_catalog(DEFAULT_CONSTRUCTS, REPO)
        self.assertGreaterEqual(catalog.count, 20)
        self.assertGreaterEqual(catalog.category_count, 8)
        self.assertEqual(len({case.case_id for case in catalog.cases}),
                         catalog.count)
        self.assertTrue(all(case.source.is_file() and case.data.is_file()
                            for case in catalog.cases))
        merged = [case for case in catalog.cases
                  if case.source.name in {"data_and_tp_checks.stan",
                                          "structured_checks.stan"}]
        self.assertGreaterEqual(len(merged), 5)
        shape_rejection = next(
            case for case in catalog.cases
            if case.id == "declaration.data-shape-mismatch")
        self.assertEqual(shape_rejection.expected_exception,
                         "invalid_argument")
        again = load_construct_catalog(DEFAULT_CONSTRUCTS, REPO)
        self.assertEqual(catalog.sha256, again.sha256)

    def test_dynamic_point_profile_and_phase_classification(self):
        self.assertEqual(_profile_points("zeros-and-asymmetric", 3)[0],
                         (0.0, 0.0, 0.0))
        self.assertEqual(len(_profile_points("zeros-and-asymmetric", 3)), 3)
        catalog = load_construct_catalog(DEFAULT_CONSTRUCTS, REPO)
        case = next(case for case in catalog.cases
                    if case.id ==
                    "validation.transformed-parameter.scalar-reject")
        reference = {"accepted": True, "parameter_count": 1,
                     "parameter_names": ["x"]}
        stanli = {"accepted": False, "phase": "construction",
                  "exception_category": "domain_error", "message": "early"}
        outcome = _construction_outcome(case, reference, stanli)
        # A construction-time refusal is a coverage gap, not a wrong answer:
        # stanli declined at compile time rather than computing something
        # different, and the reason still names the phase it should have
        # rejected in. A disagreement about a value reaches MISMATCH through
        # the evaluation comparison instead.
        self.assertEqual(outcome.status, ResultStatus.UNEXPECTED_UNSUPPORTED)
        self.assertIn("cataloged evaluation phase", outcome.reason)

    def test_cataloged_compile_refusal_is_expected_unsupported(self):
        from conformance.construct_runner import _result
        catalog = load_construct_catalog(DEFAULT_CONSTRUCTS, REPO)
        rec_case = next(case for case in catalog.cases
                        if case.id == "udf.recursion-classification")
        self.assertEqual(rec_case.oracle_gate, "write_array")
        self.assertTrue(rec_case.expected_accept)
        self.assertEqual(rec_case.points, ((-0.5,), (0.0,), (2.5,)))
        rej_case = next(case for case in catalog.cases
                        if case.id == "statement.reject-evaluation")
        self.assertEqual(rej_case.expected_exception, "runtime_error")
        case = dataclasses.replace(
            rec_case,
            oracle_gate="compile_refusal",
            expected_accept=False,
            expected_phase="construction",
            expected_refusal=(
                "recursive user-defined function 'recursive_value' is not "
                "supported"),
            points=())
        self.assertEqual(case.oracle_gate, "compile_refusal")
        self.assertFalse(case.expected_accept)
        # stanli lowers a model when its data is bound, which the worker
        # reports as the construction phase (model_worker.py).
        self.assertEqual(case.expected_phase, "construction")
        self.assertIn("recursive user-defined function 'recursive_value'",
                      case.expected_refusal)
        reference = {"accepted": True, "parameter_count": 1,
                     "parameter_names": ["theta"]}
        message = ("recursive user-defined function 'recursive_value' is "
                   "not supported beyond inlining depth 64")

        def outcome(**stanli):
            return _construction_outcome(case, reference, stanli)

        # CmdStan runs the program, so a refusal is a capability gap that
        # the catalog names, not verified parity.
        good = outcome(accepted=False, phase="construction", message=message)
        self.assertEqual(good.status, ResultStatus.EXPECTED_UNSUPPORTED)
        self.assertEqual(good.details["stanli_description"]["message"],
                         message)
        result = _result(case, good.status, good.reason, good.details, None,
                         0.0)
        self.assertEqual(result.policy_rule,
                         "constructs.toml:udf.recursion-classification")
        self.assertEqual(result.policy_reason, case.expected_refusal)
        self.assertFalse(result.status.is_blocking)
        # The row survives the report: JSON, markdown and the baseline.
        report = _report([result])
        self.assertTrue(report.green)
        reread = ConformanceReport.from_dict(
            json.loads(json.dumps(report.to_dict())))
        self.assertEqual(reread.results[0].policy_reason,
                         case.expected_refusal)
        self.assertIn("Expected unsupported", render_markdown(reread))
        record = snapshot_for(reread)["classifications"][case.inventory_id]
        self.assertEqual(record, {
            "status": "expected_unsupported", "reason": good.reason,
            "policy_rule": "constructs.toml:udf.recursion-classification",
            "policy_reason": case.expected_refusal})
        # The reason is fixed text: the baseline stores it.
        other = outcome(accepted=False, phase="construction",
                        message=message.replace("64", "12"))
        self.assertEqual(other.reason, good.reason)
        # Another message, another phase, or acceptance block.
        for stanli in (
                {"accepted": False, "phase": "construction",
                 "message": "function inlining too deep"},
                {"accepted": False, "phase": "construction",
                 "message": "std::bad_alloc"},
                {"accepted": False, "phase": "compile", "message": message},
                {"accepted": True, "parameter_count": 1,
                 "parameter_names": ["theta"]}):
            self.assertEqual(outcome(**stanli).status, ResultStatus.MISMATCH,
                             stanli)
        # When CmdStan refuses as well, the semantic comparison decides.
        both = _construction_outcome(
            case, {"accepted": False, "phase": "construction",
                   "exception_category": "domain_error", "message": "x"},
            {"accepted": False, "phase": "construction",
             "exception_category": "domain_error", "message": "x"})
        self.assertEqual(both.status, ResultStatus.VERIFIED)

    def test_catalog_requires_compile_refusal_message_and_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "m.stan").write_text("parameters { real x; }\n")
            (root / "d.json").write_text("{}")
            catalog = root / "c.toml"
            head = ('schema_version = 1\ncatalog_version = "t"\n'
                    '[[case]]\nid = "c"\ncategory = "k"\n'
                    'description = "d"\nsource = "m.stan"\n'
                    'data = "d.json"\noracle_gate = "compile_refusal"\n')
            for rows, message in (
                    ('expected_accept = false\n'
                     'expected_phase = "construction"\n',
                     "requires expected_refusal"),
                    ('expected_accept = false\n'
                     'expected_phase = "evaluation"\n'
                     'expected_refusal = "no"\n',
                     "expected_phase"),
                    ('expected_accept = true\nexpected_refusal = "no"\n',
                     "expected_accept = false")):
                catalog.write_text(head + rows)
                with self.assertRaisesRegex(CatalogError, message):
                    load_construct_catalog(catalog, root)
            catalog.write_text(head + 'expected_accept = false\n'
                               'expected_phase = "construction"\n'
                               'expected_refusal = "no"\n')
            self.assertEqual(
                load_construct_catalog(catalog, root).cases[0]
                .expected_refusal, "no")

    def test_divergent_points_accept_only_their_recorded_mismatch(self):
        catalog = load_construct_catalog(DEFAULT_CONSTRUCTS, REPO)
        case = next(case for case in catalog.cases
                    if case.id == "stanc3.reduction-autodiff-levels")
        self.assertIn("exact sum", case.divergent_points[1])

        def outcome(index, status, *, comp=None, reason=None,
                    stanli_names=("a",), ref_names=("a",)):
            details = {"point_index": index}
            if status == ResultStatus.MISMATCH and comp is not None:
                details["comparison"] = comp
                details["stanli"] = {"output_names": list(stanli_names)}
                details["reference"] = {"output_names": list(ref_names)}
            return OutcomeComparison(status, reason or status.value, details)

        in_scope = {
            "agrees": False, "compared": 3, "worst_abs": 1.0,
            "worst_relative": 0.5, "worst_ulp": 100, "worst_path": "outputs[0]",
            "reason": "outputs[0]: 1 absolute", "failed_paths": ["outputs[0]"],
            "shape_mismatch": False,
        }
        applied = _apply_divergent_points(case, [
            outcome(0, ResultStatus.VERIFIED),
            outcome(1, ResultStatus.MISMATCH, comp=in_scope),
            outcome(2, ResultStatus.MISMATCH, comp=in_scope)])
        self.assertEqual([item.status for item in applied],
                         [ResultStatus.VERIFIED, ResultStatus.VERIFIED,
                          ResultStatus.MISMATCH])
        self.assertIn("exact sum", applied[1].details["divergence"])
        # Once the listed point agrees, the entry is out of date.
        stale = _apply_divergent_points(case, [
            outcome(1, ResultStatus.VERIFIED)])
        self.assertEqual(stale[0].status, ResultStatus.MISMATCH)
        self.assertIn("remove the entry", stale[0].reason)
        crashed = _apply_divergent_points(case, [
            outcome(1, ResultStatus.CRASHED)])
        self.assertEqual(crashed[0].status, ResultStatus.CRASHED)

    def test_divergent_points_reject_structural_and_unrelated_lane_corruption(self):
        catalog = load_construct_catalog(DEFAULT_CONSTRUCTS, REPO)
        grad_case = next(case for case in catalog.cases
                         if case.id == "stanc3.dynamic-container-sizes")
        self.assertEqual(
            grad_case.divergent_lanes[1],
            ("gradient[0]", "gradient[1]", "outputs[0]", "outputs[1]"))

        # 1. Output names mismatch (no numeric comparison) MUST stay MISMATCH.
        bad_names = OutcomeComparison(
            ResultStatus.MISMATCH,
            "Constrained output names or order disagree.",
            {"point_index": 1,
             "stanli": {"output_names": ["x", "y"]},
             "reference": {"output_names": ["y", "x"]}})
        self.assertEqual(
            _apply_divergent_points(grad_case, [bad_names])[0].status,
            ResultStatus.MISMATCH)

        # 2. Shape mismatch MUST stay MISMATCH.
        bad_shape = OutcomeComparison(
            ResultStatus.MISMATCH,
            "shape mismatch: stanli (2,), reference (3,)",
            {"point_index": 1,
             "comparison": {"agrees": False, "compared": 0,
                            "worst_abs": float("inf"),
                            "worst_relative": float("inf"),
                            "worst_ulp": None, "worst_path": "outputs",
                            "reason": "shape mismatch: stanli (2,), reference (3,)",
                            "failed_paths": ["outputs"],
                            "shape_mismatch": True}})
        self.assertEqual(
            _apply_divergent_points(grad_case, [bad_shape])[0].status,
            ResultStatus.MISMATCH)

        # 3. Corrupted unrelated lane (value or gradient[2] or NaN) MUST stay MISMATCH.
        bad_val = OutcomeComparison(
            ResultStatus.MISMATCH,
            "value: 1e90 absolute",
            {"point_index": 1,
             "comparison": {"agrees": False, "compared": 4,
                            "worst_abs": 1e90, "worst_relative": 1e90,
                            "worst_ulp": 99999, "worst_path": "value",
                            "reason": "value: 1e90 absolute",
                            "failed_paths": ["value", "gradient[0]"],
                            "shape_mismatch": False}})
        res_val = _apply_divergent_points(grad_case, [bad_val])[0]
        self.assertEqual(res_val.status, ResultStatus.MISMATCH)
        self.assertIn("outside cataloged divergent_lanes", res_val.reason)

        bad_nan = OutcomeComparison(
            ResultStatus.MISMATCH,
            "gradient[0]: NaN outside an explicit semantic expectation",
            {"point_index": 1,
             "comparison": {"agrees": False, "compared": 4,
                            "worst_abs": float("inf"),
                            "worst_relative": float("inf"),
                            "worst_ulp": None, "worst_path": "gradient[0]",
                            "reason": "gradient[0]: NaN outside an explicit semantic expectation",
                            "failed_paths": ["gradient[0]"],
                            "shape_mismatch": False}})
        self.assertEqual(
            _apply_divergent_points(grad_case, [bad_nan])[0].status,
            ResultStatus.MISMATCH)

        # 4. Mixed finite + NaN/Inf failure on allowed lanes MUST stay MISMATCH
        # even though the first failing lane is finite and worst_ulp is numeric.
        for bad_val_nonfinite in (float("nan"), float("inf")):
            with self.subTest(bad_val=bad_val_nonfinite):
                ref_obs = Observation(True, 0.0, (1.0, 1.0))
                got_obs = Observation(True, 0.0, (2.0, bad_val_nonfinite))
                mixed = compare_observations(
                    got_obs, ref_obs, Expectation(), Gate(max_ulp=10))
                self.assertEqual(mixed.status, ResultStatus.MISMATCH)
                self.assertTrue(mixed.details["comparison"]["nonfinite_mismatch"])
                self.assertIsNotNone(mixed.details["comparison"]["worst_ulp"])
                mixed = dataclasses.replace(
                    mixed, details={**mixed.details, "point_index": 1})
                res_mixed = _apply_divergent_points(grad_case, [mixed])[0]
                self.assertEqual(res_mixed.status, ResultStatus.MISMATCH)
                self.assertIn("non-finite", res_mixed.reason)

        # 4. In-scope finite divergence on gradient[0]/gradient[1] passes.
        ok_grad = OutcomeComparison(
            ResultStatus.MISMATCH,
            "gradient[1]: 1e-16 absolute",
            {"point_index": 1,
             "comparison": {"agrees": False, "compared": 4,
                            "worst_abs": 1e-16, "worst_relative": 1e-15,
                            "worst_ulp": 47, "worst_path": "gradient[1]",
                            "reason": "gradient[1]: 1e-16 absolute",
                            "failed_paths": ["gradient[0]", "gradient[1]"],
                            "shape_mismatch": False}})
        self.assertEqual(
            _apply_divergent_points(grad_case, [ok_grad])[0].status,
            ResultStatus.VERIFIED)

    def test_catalog_validates_propto_value_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "m.stan").write_text("parameters { real x; }\n")
            (root / "d.json").write_text("{}")
            catalog = root / "c.toml"
            head = (
                'schema_version = 1\ncatalog_version = "t"\n'
                '[[case]]\nid = "c"\ncategory = "k"\n'
                'description = "d"\nsource = "m.stan"\n'
                'data = "d.json"\noracle_gate = "write_array"\n'
                'expected_accept = true\n'
                'point_profile = "zeros-and-asymmetric"\n')
            for extra, message in (
                ('propto_value_offset = 0.0\n'
                 'propto_value_offset_reason = "zero"\n', "finite nonzero"),
                ('propto_value_offset = true\n'
                 'propto_value_offset_reason = "bool"\n', "finite nonzero"),
                (f'propto_value_offset = {"9" * 401}\n'
                 'propto_value_offset_reason = "huge"\n', "finite nonzero"),
                ('propto_value_offset = 1.5\n', "requires propto_value_offset_reason"),
                ('propto_value_offset = 1.5\n'
                 'propto_value_offset_reason = "   "\n',
                 "requires propto_value_offset_reason"),
                ('propto_value_offset_reason = "dangling"\n',
                 "requires propto_value_offset"),
                ('propto_value_offset = 1.5\n'
                 'propto_value_offset_reason = "shift"\n'
                 'divergent_points = { "0" = "waiver" }\n',
                 "cannot be combined with divergent_points"),
            ):
                catalog.write_text(head + extra, encoding="utf-8")
                with self.assertRaisesRegex(CatalogError, message):
                    load_construct_catalog(catalog, root)

            catalog.write_text(
                'schema_version = 1\ncatalog_version = "t"\n'
                '[[case]]\nid = "c"\ncategory = "k"\n'
                'description = "d"\nsource = "m.stan"\n'
                'data = "d.json"\noracle_gate = "semantic"\n'
                'expected_accept = false\nexpected_phase = "evaluation"\n'
                'point_profile = "zeros-and-asymmetric"\n'
                'propto_value_offset = 1.5\n'
                'propto_value_offset_reason = "wrong gate"\n',
                encoding="utf-8")
            with self.assertRaisesRegex(CatalogError, "accepted numeric or write_array"):
                load_construct_catalog(catalog, root)

    def test_propto_value_offset_comparison(self):
        catalog = load_construct_catalog(DEFAULT_CONSTRUCTS, REPO)
        case = next(case for case in catalog.cases
                    if case.id == "callback.modern-variadic-ode")
        self.assertAlmostEqual(case.propto_value_offset, 5.513631199228036)
        self.assertIn("lognormal", case.propto_value_offset_reason)

        gate = Gate(max_ulp=None, abs_tol=1e-9, rel_tol=1e-6)
        expectation = Expectation(should_accept=True)
        shift = case.propto_value_offset

        def obs(val, grad, out):
            return Observation(accepted=True, value=val, gradient=grad,
                               outputs=out, output_names=("a",))

        # Exact cataloged offset passes and keeps raw unshifted observation.
        ok = _compare_construct_point(
            case, obs(43.38636880077196 + shift, (1.0,), [2.0]),
            obs(43.38636880077196, (1.0,), [2.0]), expectation, gate)
        self.assertEqual(ok.status, ResultStatus.VERIFIED)
        self.assertAlmostEqual(ok.details["propto_value_offset"], shift)
        self.assertAlmostEqual(ok.details["stanli"]["value"],
                               43.38636880077196 + shift)

        # Unrelated log-density bug (e.g. -5.0) is NEVER hidden.
        unrelated = _compare_construct_point(
            case, obs(43.38636880077196 + shift - 5.0, (1.0,), [2.0]),
            obs(43.38636880077196, (1.0,), [2.0]), expectation, gate)
        self.assertEqual(unrelated.status, ResultStatus.MISMATCH)

        # Stale cataloged offset (if reference also dropped constant) fails.
        stale = _compare_construct_point(
            case, obs(43.38636880077196, (1.0,), [2.0]),
            obs(43.38636880077196, (1.0,), [2.0]), expectation, gate)
        self.assertEqual(stale.status, ResultStatus.MISMATCH)

        # Gradient, write_array, and nonfinite mismatches still fail.
        bad_grad = _compare_construct_point(
            case, obs(43.3 + shift, (2.0,), [2.0]),
            obs(43.3, (1.0,), [2.0]), expectation, gate)
        self.assertEqual(bad_grad.status, ResultStatus.MISMATCH)

        bad_out = _compare_construct_point(
            case, obs(43.3 + shift, (1.0,), [3.0]),
            obs(43.3, (1.0,), [2.0]), expectation, gate)
        self.assertEqual(bad_out.status, ResultStatus.MISMATCH)

        bad_inf = _compare_construct_point(
            case, obs(float("inf"), (1.0,), [2.0]),
            obs(43.3, (1.0,), [2.0]), expectation, gate)
        self.assertEqual(bad_inf.status, ResultStatus.MISMATCH)

    def test_catalog_rejects_divergent_points_without_a_cause(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "m.stan").write_text("parameters { real x; }\n")
            (root / "d.json").write_text("{}")
            catalog = root / "c.toml"
            for table, message in (('{ "1" = "" }', "needs a cause"),
                                   ('{ "one" = "x" }', "not a point index")):
                catalog.write_text(
                    'schema_version = 1\ncatalog_version = "t"\n'
                    '[[case]]\nid = "c"\ncategory = "k"\n'
                    'description = "d"\nsource = "m.stan"\n'
                    'data = "d.json"\noracle_gate = "write_array"\n'
                    'expected_accept = true\n'
                    'point_profile = "zeros-and-asymmetric"\n'
                    f'divergent_points = {table}\n')
                with self.assertRaisesRegex(CatalogError, message):
                    load_construct_catalog(catalog, root)

    def test_stanli_process_failure_blocks_as_a_crash(self):
        catalog = load_construct_catalog(DEFAULT_CONSTRUCTS, REPO)
        case = next(case for case in catalog.cases
                    if case.id == "phase.data.valid")
        outcome = _stanli_transport_outcome(
            case, {"accepted": True}, "evaluation",
            ProtocolError("stanli process exited before replying "
                          "(killed by signal 11 (SIGSEGV))"))
        # A worker that died said nothing about the construct, so it is not
        # a coverage gap: coverage gaps do not block, and a segfault
        # wearing that status passed the gate for a month.
        self.assertEqual(outcome.status, ResultStatus.CRASHED)
        self.assertTrue(outcome.status.is_blocking)
        self.assertIn("SIGSEGV", outcome.reason)

    def test_signal_deaths_are_named_not_numbered(self):
        self.assertEqual(_exit_description(-11),
                         "killed by signal 11 (SIGSEGV)")
        self.assertEqual(_exit_description(2), "exit 2")
        self.assertEqual(_exit_description(None), "still running")

    def test_worker_phase_is_where_the_call_failed(self):
        from conformance import model_worker
        source = pathlib.Path("m.stan")

        def describe(backend, module, name):
            with mock.patch.dict(sys.modules, {name: module}):
                worker = model_worker.Worker(source, backend)
                with mock.patch.object(pathlib.Path, "read_text",
                                       return_value="model {}"):
                    return worker.describe({"request_id": 1})["phase"]

        def bridgestan(compile_error=None, construct_error=None):
            module = types.SimpleNamespace()

            def compile_model(path):
                if compile_error:
                    raise compile_error
                return pathlib.Path("m_model.so")

            def construct(*args, **kwargs):
                raise construct_error

            module.compile_model, module.StanModel = compile_model, construct
            return module

        self.assertEqual(describe("reference", bridgestan(
            compile_error=RuntimeError("make: no rule")), "bridgestan"),
            "compile")
        self.assertEqual(describe("reference", bridgestan(
            construct_error=RuntimeError("stanc failed with a syntax error")),
            "bridgestan"), "construction")

        def stanli(mir_error=None):
            module = types.SimpleNamespace()

            def stan_to_mir(code):
                if mir_error:
                    raise mir_error
                return "mir"

            def bridgestan_model(**kwargs):
                raise RuntimeError("Semantic error in the data")

            module.stan_to_mir = stan_to_mir
            module.bridgestan_model = bridgestan_model
            return module

        self.assertEqual(describe("stanli", stanli(ValueError("bad")),
                                  "stanli"), "compile")
        self.assertEqual(describe("stanli", stanli(), "stanli"),
                         "construction")

    def test_reference_worker_loads_a_prebuilt_library(self):
        from conformance import model_worker
        loaded = []
        module = types.SimpleNamespace()

        def compile_model(path):
            raise ValueError(f"File '{path}' does not end in .stan")

        def construct(library, *args, **kwargs):
            loaded.append(library)
            raise RuntimeError("stop after construction")

        module.compile_model, module.StanModel = compile_model, construct
        with mock.patch.dict(sys.modules, {"bridgestan": module}):
            worker = model_worker.Worker(pathlib.Path("m_model.so"),
                                         "reference")
            phase = worker.describe({"request_id": 1})["phase"]
        self.assertEqual(loaded, ["m_model.so"])
        self.assertEqual(phase, "construction")

    def test_worker_normalizes_public_error_categories(self):
        self.assertEqual(worker_category(RuntimeError(
            "x does not satisfy lower constraint")), "domain_error")
        self.assertEqual(worker_category(RuntimeError(
            "dimension mismatch for x")), "invalid_argument")
        self.assertTrue(_infrastructure_error(ModuleNotFoundError("client")))
        self.assertTrue(_infrastructure_error(
            TransportUnavailable("facade missing")))
        protocol, diagnostics = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(protocol), \
                contextlib.redirect_stderr(diagnostics):
            _stan_call(print, "Stan says hello")
        self.assertEqual(protocol.getvalue(), "")
        self.assertEqual(diagnostics.getvalue(), "Stan says hello\n")

    def test_catalog_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as raw:
            root = pathlib.Path(raw)
            (root / "case.stan").write_text("model {}", encoding="utf-8")
            (root / "data.json").write_text("{}", encoding="utf-8")
            table = """
[[case]]
id = "same"
category = "test"
description = "duplicate"
source = "case.stan"
data = "data.json"
oracle_gate = "numeric"
point_profile = "zeros"
"""
            path = root / "constructs.toml"
            path.write_text(
                "schema_version=1\ncatalog_version='test'\n" + table + table,
                encoding="utf-8")
            with self.assertRaises(CatalogError):
                load_construct_catalog(path, root)

    def test_catalog_rejects_missing_fixture(self):
        with tempfile.TemporaryDirectory() as raw:
            root = pathlib.Path(raw)
            path = root / "constructs.toml"
            path.write_text("""
schema_version = 1
catalog_version = "test"
[[case]]
id = "missing"
category = "test"
description = "missing source"
source = "absent.stan"
data = "absent.json"
oracle_gate = "numeric"
point_profile = "zeros"
""", encoding="utf-8")
            with self.assertRaises(CatalogError):
                load_construct_catalog(path, root)

    def test_census_row_requires_a_machine_readable_reason(self):
        with tempfile.TemporaryDirectory() as raw:
            root = pathlib.Path(raw)
            (root / "case.stan").write_text("model {}", encoding="utf-8")
            (root / "data.json").write_text("{}", encoding="utf-8")
            path = root / "constructs.toml"
            path.write_text("""
schema_version = 1
catalog_version = "test"
[[case]]
id = "census"
category = "test"
description = "compile only"
source = "case.stan"
data = "data.json"
oracle_gate = "census"
""", encoding="utf-8")
            with self.assertRaisesRegex(CatalogError, "census_reason"):
                load_construct_catalog(path, root)


class NumericComparisonTests(unittest.TestCase):
    def test_exact_and_signed_zero(self):
        result = compare_numeric([-0.0, 1.0], [0.0, 1.0], Gate())
        self.assertTrue(result.agrees)
        self.assertEqual(ulp_distance(-0.0, 0.0), 0)

    def test_nonfinite_rules(self):
        self.assertTrue(compare_numeric(float("-inf"), float("-inf"),
                                        Gate()).agrees)
        self.assertFalse(compare_numeric(float("inf"), float("-inf"),
                                         Gate()).agrees)
        self.assertFalse(compare_numeric(float("nan"), float("nan"),
                                         Gate()).agrees)
        self.assertTrue(compare_numeric(float("nan"), float("nan"), Gate(),
                                        nan_paths=("lp",), root="lp").agrees)
        reference = Observation(True, float("-inf"), (0.0,))
        outcome = compare_observations(reference, reference, Expectation(),
                                       Gate())
        self.assertEqual(outcome.status, ResultStatus.GENERATOR_GAP)
        expected = Expectation(infinity_paths=("value",))
        self.assertEqual(compare_observations(
            reference, reference, expected, Gate()).status,
            ResultStatus.VERIFIED)
        decoded = Observation.from_dict({
            "accepted": True, "value": 0.0, "gradient": [],
            "outputs": ["Infinity", "-Infinity", "NaN"]})
        self.assertEqual(decoded.outputs[:2], [float("inf"), float("-inf")])
        self.assertTrue(math.isnan(decoded.outputs[2]))

    def test_shape_and_every_gradient_lane(self):
        self.assertFalse(compare_numeric([1.0, 2.0], [[1.0, 2.0]],
                                         Gate()).agrees)
        reference = Observation(True, 1.5, (0.1, 0.2, 0.3))
        got = Observation(True, 1.5, (0.1, 0.2, 0.4))
        outcome = compare_observations(got, reference, Expectation(), Gate())
        self.assertEqual(outcome.status, ResultStatus.MISMATCH)
        self.assertIn("gradient[2]", outcome.reason)

    def test_write_array_names_and_order_are_exact(self):
        reference = Observation(True, 1.0, (2.0,), (3.0,), ("x",))
        got = Observation(True, 1.0, (2.0,), (3.0,), ("y",))
        outcome = compare_observations(got, reference, Expectation(), Gate())
        self.assertEqual(outcome.status, ResultStatus.MISMATCH)
        self.assertIn("names", outcome.reason)

    def test_explicit_tolerance_still_reports_deviation(self):
        comparison = compare_numeric(1.0 + 5e-10, 1.0,
                                     Gate(max_ulp=None, rel_tol=1e-9))
        self.assertTrue(comparison.agrees)
        self.assertGreater(comparison.worst_relative, 0)
        self.assertGreater(comparison.worst_ulp, 0)

    def test_semantic_status_transitions(self):
        accepted = Observation(True, 1.0, (2.0,))
        rejected = Observation(False, phase="evaluation",
                               exception_category="domain_error")
        self.assertEqual(
            compare_observations(rejected, accepted, Expectation(), Gate()).status,
            ResultStatus.UNEXPECTED_UNSUPPORTED)
        self.assertEqual(
            compare_observations(rejected, rejected, Expectation(), Gate()).status,
            ResultStatus.GENERATOR_GAP)
        expected_rejection = Expectation(False, "evaluation", "domain_error")
        self.assertEqual(compare_observations(
            rejected, rejected, expected_rejection, Gate()).status,
            ResultStatus.VERIFIED)
        wrong_phase = Observation(False, phase="construction",
                                  exception_category="domain_error")
        self.assertEqual(compare_observations(
            wrong_phase, rejected, expected_rejection, Gate()).status,
            ResultStatus.MISMATCH)
        wrong_reference = Observation(False, phase="construction",
                                      exception_category="domain_error")
        self.assertEqual(compare_observations(
            wrong_reference, wrong_reference, expected_rejection,
            Gate()).status, ResultStatus.GENERATOR_GAP)


class GeneratorTests(unittest.TestCase):
    def test_scalar_generation_uses_one_lane_per_real_argument(self):
        signature = parse_signature("f(real, int, real) => real")
        spec = scalar_case_for(signature)
        self.assertIsNotNone(spec)
        self.assertEqual(spec.parameter_count, 2)
        call = spec.render_call(3)
        self.assertIn("theta[4]", call)
        self.assertIn("theta[5]", call)
        self.assertIn(", 2,", call)

    def test_probability_is_profiled_and_container_routes_elsewhere(self):
        probability = scalar_case_for(
            parse_signature("normal_lpdf(real, real, real) => real"))
        self.assertEqual(probability.domain_profile, "probability:normal")
        self.assertIn(" | ", probability.render_call(0))
        self.assertIsNone(scalar_case_for(
            parse_signature("sum(vector) => real")))

    def test_discrete_probability_outcome_stays_data(self):
        spec = scalar_case_for(
            parse_signature("binomial_lpmf(int, int, real) => real"))
        self.assertEqual(spec.parameter_count, 1)
        self.assertEqual(spec.centers, (3, 10, 0.4))

    def test_uniform_outcome_is_an_explicit_zero_partial(self):
        spec = scalar_case_for(
            parse_signature("uniform_lpdf(real, real, real) => real"))
        self.assertEqual(spec.expected_zero_lanes, (0,))

    def test_domain_profile_is_semantic_not_support_metadata(self):
        spec = scalar_case_for(
            parse_signature("log_diff_exp(real, real) => real"))
        self.assertEqual(spec.domain_profile, "ordered-pair")
        self.assertEqual(spec.centers, (1.5, 0.5))

    def test_shard_source_is_stable(self):
        inventory = inventory_from_dump(
            "z(real) => real\na(real, int, real) => real\n", "test")
        specs = scalar_inventory(inventory)
        first = make_scalar_shards(specs, shard_size=2)
        second = make_scalar_shards(tuple(reversed(specs)), shard_size=2)
        self.assertEqual(first, second)
        shard = first[0]
        self.assertEqual(shard.parameter_count, 3)
        self.assertEqual(len(shard.cases), 2)
        self.assertIn("else if (active_case == 2)", shard.source)

    def test_points_touch_only_active_case_lanes(self):
        inventory = inventory_from_dump(
            "a(real, real) => real\nz(real) => real\n", "test")
        shard = make_scalar_shards(scalar_inventory(inventory), 2)[0]
        first, second = shard.cases
        self.assertEqual(first.active_slice(first.points[1]), (0.3, -0.2))
        self.assertTrue(all(value == 0.0 for value in
                            first.points[1][second.parameter_offset:]))
        self.assertEqual(second.active_slice(second.points[2]), (-0.4,))
        retry = make_subshard_source((second,), shard.parameter_count)
        self.assertIn("int<lower=1, upper=1> active_case", retry)
        self.assertIn("vector[3] theta", retry)
        self.assertIn("theta[3]", retry)
        self.assertNotIn(first.case_id, retry)

    def test_invalid_shard_size_is_loud(self):
        with self.assertRaises(ValueError):
            make_scalar_shards((), 0)

    def test_elementwise_container_gets_independent_lanes_and_reduction(self):
        inventory = inventory_from_dump(
            "abs(real) => real\nabs(vector) => vector\n", "test")
        specs = generated_inventory(inventory)
        container = next(spec for spec in specs
                         if spec.inventory_id == "abs(vector)=>vector")
        self.assertEqual(container.parameter_count, 2)
        body = "\n".join(container.render_body(4, 1.0))
        self.assertIn("theta[5]", body)
        self.assertIn("theta[6]", body)
        self.assertIn("conformance_result[1]", body)
        self.assertIn("conformance_result[2]", body)

    def test_structural_container_generates_structured_probe_and_unknown_stays_gap(self):
        inventory = inventory_from_dump(
            "sum(vector) => real\nunknown_op(vector) => real\n", "test")
        specs = generated_inventory(inventory)
        self.assertEqual([s.inventory_id for s in specs], ["sum(vector)=>real"])
        self.assertIsInstance(specs[0], StructuredCaseSpec)
        self.assertEqual(specs[0].parameter_count, 2)

    def test_structured_generator_covers_transforms_prob_linalg_and_hof(self):
        inventory = inventory_from_dump(
            "simplex_unconstrain(vector) => vector\n"
            "sum_to_zero_jacobian(matrix) => matrix\n"
            "normal_id_glm_lpdf(real, vector, real, vector, real) => real\n"
            "multi_normal_cholesky_lpdf(vector, vector, matrix) => real\n"
            "qr_Q(matrix) => matrix\n"
            "log_determinant_spd(matrix) => real\n"
            "min(matrix) => real\n"
            "algebra_solver((vector, vector, data array[] real, data array[] int) => vector, "
            "vector, vector, array[] real, array[] int) => vector\n"
            "integrate_ode_rk45((real, array[] real, array[] real, data array[] real, data array[] int) => array[] real, "
            "array[] real, real, array[] real, array[] real, array[] real, array[] int) => array[,] real\n"
            "block(matrix, int, int, int, int) => matrix\n"
            "sub_col(matrix, int, int, int) => vector\n"
            "sub_row(matrix, int, int, int) => row_vector\n"
            "segment(array[] vector, int, int) => array[] vector\n"
            "lkj_corr_cholesky_lpdf(matrix, real) => real\n"
            "cholesky_factor_corr_unconstrain(matrix) => vector\n"
            "corr_matrix_unconstrain(matrix) => vector\n"
            "cholesky_factor_cov_constrain(vector, int, int) => matrix\n"
            "cholesky_factor_cov_unconstrain(matrix) => vector\n"
            "quantile(vector, real) => real\n"
            "linspaced_vector(int, real, real) => vector\n"
            "hmm_hidden_state_prob(matrix, matrix, vector) => matrix\n",
            "test")
        specs = {spec.inventory_id: spec for spec in generated_inventory(inventory)}
        # Data-only signatures (quantile, linspaced_vector, hmm_hidden_state_prob)
        # are semantically inapplicable and not generated.
        self.assertEqual(len(specs), 18)
        for spec in specs.values():
            self.assertIsInstance(spec, StructuredCaseSpec)
        self.assertEqual(specs["qr_Q(matrix)=>matrix"].parameter_count, 6)
        self.assertEqual(specs["log_determinant_spd(matrix)=>real"].parameter_count, 3)
        self.assertEqual(specs["min(matrix)=>real"].parameter_count, 2)
        self.assertEqual(
            specs["normal_id_glm_lpdf(real,vector,real,vector,real)=>real"].parameter_count,
            6)
        # ODE probe differentiates wrt y0(2), t0(1), ts(2), theta(2) = 7 lanes.
        ode_id = ("integrate_ode_rk45((real,array[]real,array[]real,"
                  "data array[]real,data array[]int)=>array[]real,"
                  "array[]real,real,array[]real,array[]real,array[]real,"
                  "array[]int)=>array[,]real")
        self.assertEqual(specs[ode_id].parameter_count, 7)
        # Non-identity slice probes exclude outer/unused lanes explicitly.
        self.assertEqual(specs["block(matrix,int,int,int,int)=>matrix"].parameter_count, 9)
        self.assertEqual(specs["block(matrix,int,int,int,int)=>matrix"].expected_zero_lanes,
                         (0, 1, 2, 3, 6))
        self.assertEqual(specs["sub_col(matrix,int,int,int)=>vector"].parameter_count, 9)
        self.assertEqual(specs["sub_col(matrix,int,int,int)=>vector"].expected_zero_lanes,
                         (0, 1, 2, 3, 4, 6, 7))
        self.assertEqual(specs["sub_row(matrix,int,int,int)=>row_vector"].parameter_count, 9)
        self.assertEqual(specs["sub_row(matrix,int,int,int)=>row_vector"].expected_zero_lanes,
                         (0, 1, 2, 3, 4, 5, 6))
        self.assertEqual(specs["segment(array[]vector,int,int)=>array[]vector"].parameter_count, 8)
        self.assertEqual(specs["segment(array[]vector,int,int)=>array[]vector"].expected_zero_lanes,
                         (0, 1, 6, 7))
        # K=3 correlation / LKJ probes and rectangular 3x2 cholesky_factor_cov probes.
        self.assertEqual(specs["lkj_corr_cholesky_lpdf(matrix,real)=>real"].parameter_count, 4)
        self.assertEqual(specs["cholesky_factor_corr_unconstrain(matrix)=>vector"].parameter_count, 3)
        self.assertEqual(specs["corr_matrix_unconstrain(matrix)=>vector"].parameter_count, 3)
        self.assertEqual(specs["cholesky_factor_cov_constrain(vector,int,int)=>matrix"].parameter_count, 5)
        self.assertEqual(specs["cholesky_factor_cov_unconstrain(matrix)=>vector"].parameter_count, 5)
        shard = make_scalar_shards(tuple(specs.values()), shard_size=32)[0]
        self.assertIn("conformance_make_simplex3(", shard.source)
        self.assertIn("conformance_make_sym_spd2(", shard.source)
        self.assertIn("conformance_make_chol_corr3(", shard.source)
        self.assertIn("conformance_make_chol_cov32(", shard.source)
        self.assertIn("conformance_alg_sys", shard.source)
        self.assertIn("sin(t)", shard.source)
        self.assertIn("square(", shard.source)
        sub = make_subshard_source(shard.cases[:2], shard.parameter_count)
        self.assertIn("conformance_", sub)
        # Policy keeps scalar 3-arg log_mix strict while gating 2-arg container log_mix.
        policy = load_policy(REPO / "harnesses" / "conformance" / "policy.toml")
        lm_inv = inventory_from_dump(
            "log_mix(real, real, real) => real\n"
            "log_mix(vector, vector) => real\n", "test")
        lm_by_id = {s.canonical_id: s for s in lm_inv.signatures}
        self.assertIsNone(policy.numeric_gate_for(lm_by_id["log_mix(real,real,real)=>real"]))
        self.assertEqual(
            policy.numeric_gate_for(lm_by_id["log_mix(vector,vector)=>real"]).id,
            "structured-log-mix-vjp-order")

        # rep_vector and rep_row_vector bind outputs to a local conformance_res
        # so upstream stanc3 --O1 does not inline var_value<Matrix> into an
        # Eigen::Matrix helper parameter.
        rep_inv = inventory_from_dump(
            "rep_vector(real, int) => vector\n"
            "rep_row_vector(real, int) => row_vector\n"
            "rep_matrix(real, int, int) => matrix\n", "test")
        for rep_spec in generated_inventory(rep_inv):
            rep_body = "\n".join(rep_spec.render_body(0, 1.0))
            self.assertIn("conformance_res = " + rep_spec.signature.name + "(", rep_body)
            self.assertIn("(conformance_res)", rep_body)

        # hmm_marginal, lkj_cov_lpdf, and matrix_exp use a narrow max_ulp = 16
        # gate (abs_tol = 0.0) for Linux x86-64 summation-order drift.
        vjp_inv = inventory_from_dump(
            "hmm_marginal(matrix, matrix, vector) => real\n"
            "lkj_cov_lpdf(matrix, vector, vector, real) => real\n"
            "matrix_exp(matrix) => matrix\n", "test")
        for vjp_sig in vjp_inv.signatures:
            gate = policy.numeric_gate_for(vjp_sig)
            self.assertEqual(gate.id, "structured-linux-x64-vjp-order")
            self.assertEqual(gate.max_ulp, 16)
            self.assertEqual(gate.abs_tol, 0.0)

        # Vectorized 8/9-arg wiener_lpdf shifts st0 center to 0.1 so
        # ELEMENT_OFFSETS[0] = -0.05 + POINT_LANES never goes negative, while
        # keeping legacy scalar 8/9-arg centers at 0.05.
        w_inv = inventory_from_dump(
            "wiener_lpdf(real, real, real, real, real, real, real, real) => real\n"
            "wiener_lpdf(real, real, real, real, real, real, real, real, real) => real\n"
            "wiener_lpdf(vector, vector, vector, vector, vector, vector, vector, vector) => real\n"
            "wiener_lpdf(vector, vector, vector, vector, vector, vector, vector, vector, real) => real\n",
            "test")
        w_specs = {spec.inventory_id: spec for spec in generated_inventory(w_inv)}
        from conformance.generate import POINT_LANES
        for sid in (
            "wiener_lpdf(real,real,real,real,real,real,real,real)=>real",
            "wiener_lpdf(real,real,real,real,real,real,real,real,real)=>real",
        ):
            self.assertEqual(w_specs[sid].centers[7], 0.05)
        for vid in (
            "wiener_lpdf(vector,vector,vector,vector,vector,vector,vector,vector)=>real",
            "wiener_lpdf(vector,vector,vector,vector,vector,vector,vector,vector,real)=>real",
        ):
            vspec = w_specs[vid]
            self.assertEqual(vspec.centers[7], 0.1)
            body = "\n".join(vspec.render_body(0, 1.0))
            st0_line = next(ln for ln in body.splitlines()
                            if "conformance_arg_8 =" in ln)
            rhs = st0_line.split("=", 1)[1].strip().rstrip(";").rstrip(chr(39))
            for pattern in POINT_LANES:
                theta = [0.0] + [
                    pattern[i % len(pattern)] if pattern else 0.0
                    for i in range(vspec.parameter_count)
                ]
                vals = eval(rhs, {"__builtins__": {}}, {"theta": theta})
                for val in vals:
                    self.assertGreater(val, 0.0, f"{vid} produced nonpositive st0={val}")

    def test_structured_specs_do_not_alter_legacy_shard_hashes(self):
        base_inv = inventory_from_dump(
            "sin(real) => real\ncos(real) => real\nexp(real) => real\n", "test")
        full_inv = inventory_from_dump(
            "sin(real) => real\ncos(real) => real\nexp(real) => real\n"
            "sum(vector) => real\nprod(vector) => real\n", "test")
        base_shards = make_scalar_shards(generated_inventory(base_inv), shard_size=2)
        full_shards = make_scalar_shards(generated_inventory(full_inv), shard_size=2)
        self.assertEqual(len(full_shards), len(base_shards) + 1)
        for before, after in zip(base_shards, full_shards[:len(base_shards)]):
            self.assertEqual(before.id, after.id)
            self.assertEqual(before.source_sha256, after.source_sha256)
            self.assertEqual(before.source, after.source)

    def test_matrix_container_has_four_parameter_lanes(self):
        inventory = inventory_from_dump(
            "exp(real) => real\nexp(matrix) => matrix\n", "test")
        matrix = next(spec for spec in generated_inventory(inventory)
                      if spec.inventory_id == "exp(matrix)=>matrix")
        self.assertEqual(matrix.parameter_count, 4)
        self.assertIn("matrix[2, 2]", "\n".join(matrix.render_body(0, 1.0)))

    def test_recursive_array_and_vector_share_vectorization_axes(self):
        inventory = inventory_from_dump(
            "bessel_first_kind(int, real) => real\n"
            "bessel_first_kind(array[,] int, array[] vector) "
            "=> array[] vector\n", "test")
        spec = next(spec for spec in generated_inventory(inventory)
                    if spec.inventory_id.startswith(
                        "bessel_first_kind(array[,]"))
        self.assertEqual(len(spec.dimensions), 2)
        self.assertEqual(math.prod(spec.dimensions), 4)
        self.assertEqual(spec.parameter_count, 4)
        outer, inner = spec.dimensions
        body = "\n".join(spec.render_body(0, 1.0))
        self.assertIn(f"array[{outer}, {inner}] int", body)
        self.assertIn(f"array[{outer}] vector[{inner}]", body)
        self.assertIn("conformance_result", body)

    def test_data_only_argument_is_inlined_not_bound_to_a_local(self):
        # Stan has no data-only local: binding the value to a name loses the
        # property the signature demands, stanc rejects the whole shard, and
        # every unrelated case packed beside it is reported as a generator
        # gap. That cost 490 rows across two shards, 279 of them wiener's own
        # and the rest collateral from weibull, von_mises and the bound
        # transforms that happened to share them.
        inventory = inventory_from_dump(
            "wiener_lpdf(real, real, real, real, real, real, real) => real\n"
            "wiener_lpdf(vector, vector, vector, vector, vector, vector, "
            "real) => real\n", "test")
        spec = next(spec for spec in generated_inventory(inventory)
                    if spec.inventory_id.startswith("wiener_lpdf(vector"))
        self.assertEqual(spec.data_positions, (6,))
        body = "\n".join(spec.render_body(0, 1.0))
        # The data-only argument is the only one without a declaration, and
        # its literal reaches the call directly.
        self.assertNotIn("conformance_arg_7 =", body)
        for index in range(1, 7):
            self.assertIn(f"conformance_arg_{index} =", body)
        call = next(line for line in body.splitlines() if "wiener_lpdf(" in line)
        self.assertNotIn("conformance_arg_7", call)
        self.assertIn("1e-05", call.replace("1.0000000000000001e-05", "1e-05"))
        # And it consumes no parameter lane, since it is not perturbed.
        self.assertEqual(spec.parameter_count, 12)

    def test_mixed_depth_matrix_multiply_uses_compatible_square_shapes(self):
        inventory = inventory_from_dump(
            "multiply(real, real) => real\n"
            "multiply(matrix, vector) => vector\n", "test")
        spec = next(spec for spec in generated_inventory(inventory)
                    if spec.inventory_id.startswith("multiply(matrix"))
        self.assertEqual(spec.dimensions, (2, 2))
        body = "\n".join(spec.render_body(0, 1.0))
        self.assertIn("matrix[2, 2]", body)
        self.assertIn("vector[2]", body)

    def test_high_rank_recursive_case_stays_bounded(self):
        inventory = inventory_from_dump(
            "Phi(real) => real\n"
            "Phi(array[,,,,,,] matrix) => array[,,,,,,] matrix\n", "test")
        spec = next(spec for spec in generated_inventory(inventory)
                    if spec.inventory_id.startswith("Phi(array"))
        # Seven array axes plus two matrix axes, with one later lane total.
        self.assertEqual(len(spec.dimensions), 9)
        self.assertEqual(math.prod(spec.dimensions), 2)
        self.assertEqual(spec.parameter_count, 2)
        body = "\n".join(spec.render_body(0, 1.0))
        self.assertEqual(body.count(" * conformance_result"), 2)

    def test_vectorized_probability_profiles_every_real_leaf(self):
        inventory = inventory_from_dump(
            "normal_lpdf(real, real, real) => real\n"
            "normal_lpdf(array[] real, vector, array[] real) => real\n",
            "test")
        spec = next(spec for spec in generated_inventory(inventory)
                    if spec.inventory_id.startswith("normal_lpdf(array"))
        self.assertEqual(spec.parameter_count, 6)
        body = "\n".join(spec.render_body(2, 1.0))
        self.assertIn(" | ", body)
        for lane in range(3, 9):
            self.assertIn(f"theta[{lane}]", body)

    def test_vectorized_zero_partial_maps_to_every_outcome_lane(self):
        inventory = inventory_from_dump(
            "uniform_lpdf(real, real, real) => real\n"
            "uniform_lpdf(array[] real, real, real) => real\n", "test")
        spec = next(spec for spec in generated_inventory(inventory)
                    if spec.inventory_id.startswith("uniform_lpdf(array"))
        self.assertEqual(spec.expected_zero_lanes, (0, 1))

    def test_composite_complex_scalars_containers_and_rank8_arrays(self):
        inventory = inventory_from_dump(
            "abs(complex) => real\n"
            "acos(complex) => complex\n"
            "get_real(complex_vector) => vector\n"
            "get_imag(complex_vector) => vector\n"
            "fft2(complex_matrix) => complex_matrix\n"
            "to_matrix(complex_vector, int, int, int) => complex_matrix\n"
            "to_complex(array[,,,,,,,] real, array[,,,,,,,] real) => array[,,,,,,,] complex\n",
            "test")
        specs = {spec.inventory_id: spec for spec in generated_inventory(inventory)}
        self.assertEqual(len(specs), 7)
        self.assertIsInstance(specs["abs(complex)=>real"], CompositeCaseSpec)
        self.assertEqual(specs["abs(complex)=>real"].parameter_count, 2)
        self.assertEqual(specs["get_real(complex_vector)=>vector"].expected_zero_lanes,
                         (1, 3))
        self.assertEqual(specs["get_imag(complex_vector)=>vector"].expected_zero_lanes,
                         (0, 2))
        self.assertEqual(
            specs["to_matrix(complex_vector,int,int,int)=>complex_matrix"].dimensions,
            (4,))
        self.assertEqual(
            specs["to_matrix(complex_vector,int,int,int)=>complex_matrix"].parameter_count,
            8)
        shard = make_scalar_shards(tuple(specs.values()), shard_size=16)[0]
        # Rank-8 arrays must use range-based `for` loops (stanc3 `size()` stops at rank 7).
        self.assertIn("for (el_0_0 in x)", shard.source)
        self.assertNotIn("size(x)", shard.source)
        self.assertIn("to_complex(", shard.source)
        self.assertIn("get_real(", shard.source)
        self.assertIn("get_imag(", shard.source)

    def test_composite_tuple_results_and_tuple_arguments(self):
        inventory = inventory_from_dump(
            "qr(matrix) => tuple(matrix, matrix)\n"
            "svd(complex_matrix) => tuple(complex_matrix, vector, complex_matrix)\n"
            "eigendecompose_sym(complex_matrix) => tuple(complex_matrix, complex_vector)\n"
            "csr_extract(matrix) => tuple(vector, array[] int, array[] int)\n"
            "generate_laplace_options(vector) => tuple(vector, real, int, int, int, int)\n"
            "pair_mix(tuple(real, complex)) => tuple(real, complex)\n",
            "test")
        specs = {spec.inventory_id: spec for spec in generated_inventory(inventory)}
        self.assertEqual(len(specs), 6)
        self.assertEqual(
            specs["eigendecompose_sym(complex_matrix)=>tuple(complex_matrix,complex_vector)"].parameter_count,
            3)
        self.assertEqual(
            specs["pair_mix(tuple(real,complex))=>tuple(real,complex)"].parameter_count,
            3)
        shard = make_scalar_shards(tuple(specs.values()), shard_size=16)[0]
        # Gauge-invariant helpers for QR, SVD, and eigendecompose_sym.
        self.assertIn("conformance_reduce_qr(", shard.source)
        self.assertIn("conformance_reduce_col_proj_complex(", shard.source)
        # Generic tuple reduction accesses .1, .2, .3 fields cleanly.
        self.assertIn("x.1", shard.source)
        self.assertIn("x.2", shard.source)
        # Subshard retry preserves helper definitions cleanly.
        sub = make_subshard_source(shard.cases[:2], shard.parameter_count)
        self.assertIn("real conformance_reduce_", sub)

    def test_composite_nested_tuples_and_schur_coupling(self):
        inventory = inventory_from_dump(
            "complex_schur_decompose(complex_matrix) => tuple(complex_matrix, complex_matrix)\n"
            "nested_out(complex) => tuple(tuple(complex, complex), complex)\n"
            "nested_in(tuple(real, tuple(int, complex))) => complex\n",
            "test")
        specs = {spec.inventory_id: spec for spec in generated_inventory(inventory)}
        self.assertEqual(len(specs), 3)
        self.assertEqual(
            specs["nested_in(tuple(real,tuple(int,complex)))=>complex"].parameter_count,
            3)
        shard = make_scalar_shards(tuple(specs.values()), shard_size=16)[0]
        # Nested tuple output must not collide on local weight variable names.
        import re
        w_decls = re.findall(r"\breal (w_\d+)\b", shard.source)
        self.assertEqual(len(w_decls), len(set(w_decls)), w_decls)
        # Nested int inside tuple argument renders without IndexError.
        self.assertIn("tuple(real, tuple(int, complex)) conformance_arg_1",
                      shard.source)
        # Schur tuple helper includes coupled U * T * U^H and full off-diagonal T check.
        self.assertIn("conj(s.1[b, j])", shard.source)
        self.assertIn("if (j != i)", shard.source)

    def test_ordinary_real_shards_emit_no_composite_helpers(self):
        inventory = inventory_from_dump(
            "sin(real) => real\n"
            "cos(real) => real\n", "test")
        shard = make_scalar_shards(generated_inventory(inventory), shard_size=8)[0]
        self.assertNotIn("conformance_reduce_", shard.source)


class GeneratedEvaluationTests(unittest.TestCase):
    class Client:
        def __init__(self, mutate=None):
            self.mutate = mutate

        def request(self, payload):
            point = list(payload["point"])
            gradient = [0.0] * len(point)
            # Test case occupies lanes 0 and 1.  Keep both informative at all
            # points, including the all-zero input.
            gradient[0:2] = [1.0, -2.0]
            value = point[0] - 2.0 * point[1]
            response = {"accepted": True, "value": value,
                        "gradient": gradient}
            if self.mutate:
                self.mutate(response)
            return response

    def case(self):
        spec = scalar_case_for(parse_signature("f(real, real) => real"))
        return make_scalar_shards((spec,), 1)[0].cases[0]

    def test_verified_case_checks_all_points(self):
        result = evaluate_generated_case(
            self.case(), self.Client(), self.Client(), Gate())
        self.assertEqual(result.status, ResultStatus.VERIFIED)
        self.assertTrue(result.probe_attempted)
        self.assertEqual(len(result.details["points"]), 3)

    def test_backend_process_failures_have_distinct_statuses(self):
        class FailingClient:
            def __init__(self, label):
                self.label = label

            def request(self, payload):
                raise ProtocolError(f"{self.label} process exited")

        # Both block, and which process died stays readable: the rig
        # failing and the runtime under test failing are different
        # findings for whoever reads the report.
        scenarios = (
            (FailingClient("reference"), self.Client(),
             ResultStatus.HARNESS_ERROR, "reference"),
            (self.Client(), FailingClient("stanli"),
             ResultStatus.CRASHED, "stanli"),
        )
        for reference, stanli, status, label in scenarios:
            with self.subTest(label=label):
                result = evaluate_generated_case(
                    self.case(), reference, stanli, Gate())
                self.assertEqual(result.status, status)
                self.assertIn(label, result.reason)

    def test_inactive_reference_dependency_is_generator_gap(self):
        # Put the case in a two-case shard so lane 2 is inactive.
        specs = (scalar_case_for(parse_signature("f(real, real) => real")),
                 scalar_case_for(parse_signature("z(real) => real")))
        case = make_scalar_shards(specs, 2)[0].cases[0]

        def bad_reference(response):
            response["gradient"][2] = 0.5

        result = evaluate_generated_case(
            case, self.Client(bad_reference), self.Client(), Gate())
        self.assertEqual(result.status, ResultStatus.GENERATOR_GAP)

    def test_report_records_active_slices_not_repeated_shard_vectors(self):
        specs = (scalar_case_for(parse_signature("f(real, real) => real")),
                 scalar_case_for(parse_signature("z(real) => real")))
        case = make_scalar_shards(specs, 2)[0].cases[0]
        result = evaluate_generated_case(
            case, self.Client(), self.Client(), Gate())
        point = result.details["points"][0]
        self.assertEqual(point["point"], [0.0, 0.0])
        self.assertEqual(point["point_total"], 3)
        self.assertEqual(point["reference"]["gradient"], [1.0, -2.0])
        self.assertEqual(point["reference"]["gradient_total"], 3)
        self.assertEqual(point["reference"]["gradient_encoding"],
                         "active_slice")

    def test_numeric_refusal_and_informativeness_mutations_turn_red(self):
        def bad_gradient(response):
            response["gradient"][1] += 0.25

        def bad_value(response):
            response["value"] += 0.125

        def refuse(response):
            response.clear()
            response.update(accepted=False, phase="construction",
                            exception_category="runtime_error",
                            message="deliberate compile refusal")

        def zero_second(response):
            response["gradient"][1] = 0.0

        scenarios = (
            ("wrong gradient", None, bad_gradient, ResultStatus.MISMATCH,
             "gradient"),
            ("wrong reference value", bad_value, None, ResultStatus.MISMATCH,
             "value"),
            ("compile refusal", None, refuse,
             ResultStatus.UNEXPECTED_UNSUPPORTED, "compile refusal"),
            ("zero reference lane", zero_second, zero_second,
             ResultStatus.GENERATOR_GAP, "uninformative"),
        )
        for label, reference_mutation, stanli_mutation, status, reason in scenarios:
            with self.subTest(label=label):
                result = evaluate_generated_case(
                    self.case(), self.Client(reference_mutation),
                    self.Client(stanli_mutation), Gate())
                self.assertEqual(result.status, status)
                self.assertIn(reason, result.reason)

    def test_abs_tol_gate_requires_reference_gradient_above_floor(self):
        def tiny_second(response):
            response["gradient"][1] = 1e-12

        def strong_second(response):
            response["gradient"][1] = 1e-8

        gate = Gate(max_ulp=10, abs_tol=1e-14)
        weak = evaluate_generated_case(
            self.case(), self.Client(tiny_second),
            self.Client(tiny_second), gate)
        self.assertEqual(weak.status, ResultStatus.GENERATOR_GAP)
        self.assertIn("uninformative", weak.reason)
        strong = evaluate_generated_case(
            self.case(), self.Client(strong_second),
            self.Client(strong_second), gate)
        self.assertEqual(strong.status, ResultStatus.VERIFIED)


class ReportAndSnapshotTests(unittest.TestCase):
    def test_command_line_baseline_is_opt_in(self):
        args = stan_conformance._parser().parse_args([])
        self.assertIsNone(args.baseline)
        with self.assertRaisesRegex(
                ReportError, "--update-snapshot requires --baseline PATH"):
            stan_conformance._update_configured_snapshot(
                _report([_result("signature:f(real)=>real")]), args)

    def _rejected(self, argv) -> str:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit):
                stan_conformance._parser().parse_args(argv)
        return stderr.getvalue()

    def test_selectors_are_single_use_and_mutually_exclusive(self):
        parser = stan_conformance._parser()
        self.assertEqual(parser.parse_args(["--case", "a"]).case, "a")
        self.assertEqual(parser.parse_args(["--filter", "b"]).filter, "b")
        # A second --case used to win silently, so `--case A --case B`
        # reported on B while reading as a claim about A.
        for argv in (["--case", "a", "--case", "b"],
                     ["--filter", "a", "--filter", "b"]):
            with self.subTest(argv=argv):
                self.assertIn("only once", self._rejected(argv))
        self.assertIn("not allowed", self._rejected(["--case", "a",
                                                     "--filter", "b"]))

    def test_snapshot_is_optional_but_explicit_snapshot_is_enforced(self):
        report = _report([_result("signature:f(real)=>real")])
        self.assertTrue(report.green)
        missing = with_snapshot(report, None, required=True)
        self.assertFalse(missing.green)
        self.assertTrue(missing.snapshot_delta.stale)
        snapshot = snapshot_for(report)
        checked = with_snapshot(report, snapshot, required=True)
        self.assertTrue(checked.green)
        self.assertTrue(checked.snapshot_delta.required)
        self.assertFalse(checked.snapshot_delta.stale)

    def test_disagreement_and_harness_failure_block(self):
        # The gate asks whether stanli answered differently, or whether the
        # harness failed to ask. Those two fail the run.
        for status in (ResultStatus.MISMATCH, ResultStatus.HARNESS_ERROR):
            with self.subTest(status=status):
                report = _report([_result("signature:f(real)=>real", status,
                                          "deliberate mutation")])
                self.assertFalse(report.green)
                self.assertTrue(any(issue.startswith(status.value)
                                    for issue in report.gate_issues))

    def test_coverage_gaps_are_reported_without_blocking(self):
        # An unimplemented function is a to-do, not a failure. It still has
        # to be counted, listed, and given a reproducer -- a gate that goes
        # quiet about the backlog is as useless as one that never goes green.
        for status in (ResultStatus.UNEXPECTED_UNSUPPORTED,
                       ResultStatus.GENERATOR_GAP):
            with self.subTest(status=status):
                report = _report([_result("signature:f(real)=>real", status,
                                          "not wired up yet")])
                self.assertTrue(report.green)
                self.assertEqual(report.gate_issues, ())
                self.assertEqual(report.status_counts[status.value], 1)
                self.assertIn(status, FINDING_STATUSES)

    def test_snapshot_refuses_partial_and_failed_runs(self):
        partial = _report([_result("signature:f(real)=>real")],
                          complete=False, total=2)
        with self.assertRaises(SnapshotRefused):
            snapshot_for(partial)
        failed = _report([_result("signature:f(real)=>real",
                                  ResultStatus.HARNESS_ERROR, "protocol died")])
        with self.assertRaises(SnapshotRefused):
            snapshot_for(failed)
        aggregate_error = _report(
            [_result("signature:f(real)=>real")],
            extra_gate_issues=("duplicate_case_ids:1",))
        with self.assertRaises(SnapshotRefused):
            snapshot_for(aggregate_error)

    def test_expected_unsupported_requires_reviewed_policy(self):
        with self.assertRaises(ValueError):
            _result("signature:f(real)=>real",
                    ResultStatus.EXPECTED_UNSUPPORTED, "not supported")
        result = _result(
            "signature:f(complex)=>real", ResultStatus.EXPECTED_UNSUPPORTED,
            "complex deferred", policy_rule="complex",
            policy_reason="complex deferred")
        snapshot = snapshot_for(_report([result]))
        self.assertEqual(snapshot["classifications"]["f(complex)=>real"]
                         ["policy_rule"], "complex")

    def test_snapshot_detects_removed_and_changed_inventory(self):
        initial = _report([_result("signature:f(real)=>real"),
                           _result("signature:g(real)=>real")])
        snapshot = snapshot_for(initial)
        changed = _report([_result("signature:f(real)=>real",
                                   ResultStatus.MISMATCH, "mutation")],
                          complete=False, total=2)
        delta = compare_snapshot(changed, snapshot)
        self.assertEqual(delta.changed_ids, ("f(real)=>real",))
        # Missing IDs are expected in a partial developer run and are checked
        # by the partial gate, not misreported as removed inventory.
        self.assertEqual(delta.missing_ids, ())

    def test_lost_coverage_blocks_and_gained_coverage_does_not(self):
        # The ratchet. Wiring a function up is the point of the project, so
        # a gate that went red for it would be re-baselined on reflex until
        # nobody read it. Losing a function that used to match CmdStan is
        # the thing worth stopping a run for, and nothing else caught it:
        # a lowering regression that turns a verified case into a compile
        # refusal lands in unexpected_unsupported, which does not block.
        baseline = snapshot_for(_report([_result("signature:f(real)=>real"),
                                         _result("signature:g(real)=>real")]))

        gained = _report([_result("signature:f(real)=>real"),
                          _result("signature:g(real)=>real",
                                  ResultStatus.VERIFIED)])
        self.assertEqual(compare_snapshot(gained, baseline).regressed_ids, ())

        wired_up = snapshot_for(_report([
            _result("signature:f(real)=>real"),
            _result("signature:g(real)=>real",
                    ResultStatus.UNEXPECTED_UNSUPPORTED, "not wired yet")]))
        now_works = with_snapshot(
            _report([_result("signature:f(real)=>real"),
                     _result("signature:g(real)=>real")]), wired_up)
        self.assertEqual(now_works.snapshot_delta.regressed_ids, ())
        self.assertFalse(now_works.snapshot_delta.stale)
        self.assertTrue(now_works.green)
        # Still reported, just not fatal.
        self.assertEqual(now_works.snapshot_delta.changed_ids,
                         ("g(real)=>real",))

        lost = with_snapshot(
            _report([_result("signature:f(real)=>real"),
                     _result("signature:g(real)=>real",
                             ResultStatus.UNEXPECTED_UNSUPPORTED,
                             "lowering stopped accepting it")]), baseline)
        self.assertEqual(lost.snapshot_delta.regressed_ids,
                         ("g(real)=>real",))
        self.assertTrue(lost.snapshot_delta.stale)
        self.assertFalse(lost.green)
        self.assertIn("coverage_regressed:1", lost.gate_issues)

    def test_checked_in_baseline_carries_all_metadata_keys(self):
        path = REPO / "docs/internal/artifacts/conformance-baseline.json.gz"
        snapshot = load_snapshot(path)
        self.assertIsNotNone(snapshot)
        required_inventory = (
            "stanc_build_id",
            "stanc_sha256",
            "raw_sha256",
            "total_signatures",
            "total_names",
            "total_constructs",
            "total_items",
            "construct_catalog_sha256",
        )
        required_policy = ("policy_version", "sha256")
        for key in required_inventory:
            with self.subTest(section="inventory", key=key):
                self.assertIn(key, snapshot["inventory"])
                self.assertIsNotNone(snapshot["inventory"][key])
        for key in required_policy:
            with self.subTest(section="policy", key=key):
                self.assertIn(key, snapshot["policy"])
                self.assertIsNotNone(snapshot["policy"][key])

    def test_a_vanished_case_blocks_on_a_complete_run(self):
        baseline = snapshot_for(_report([_result("signature:f(real)=>real"),
                                         _result("signature:g(real)=>real")]))
        vanished = with_snapshot(
            _report([_result("signature:f(real)=>real")], total=1), baseline)
        self.assertEqual(vanished.snapshot_delta.missing_ids,
                         ("g(real)=>real",))
        self.assertFalse(vanished.green)
        self.assertIn("cases_vanished:1", vanished.gate_issues)

    def test_markdown_is_generated_and_deterministic(self):
        gap = _result("signature:f(real)=>real", ResultStatus.GENERATOR_GAP,
                      "generator missing", repro_command="run f")
        report = _report([gap])
        first = render_markdown(report)
        self.assertEqual(first, render_markdown(report))
        self.assertIn("do not edit", first)
        self.assertIn("generator missing", first)
        self.assertIn("run f", first)

    def test_reproducer_index_is_compact_and_probed_case_is_materialized(self):
        gap = _result("signature:plain(real)=>real",
                      ResultStatus.GENERATOR_GAP, "generator missing",
                      repro_command="run plain")
        probed = _result(
            "signature:f(real)=>real", ResultStatus.MISMATCH,
            "deliberate mismatch", repro_command="run f",
            probe_attempted=True,
            details={"active_case": 3,
                     "points": [{"point_index": 0, "point": [0.25]}]})
        with tempfile.TemporaryDirectory() as raw:
            target = pathlib.Path(raw) / "repro"
            write_reproducers(_report([gap, probed]), target)
            index = json.loads((target / "index.json").read_text(
                encoding="utf-8"))
            self.assertEqual(len(index), 2)
            self.assertNotIn("directory", index[1] if index[1]["case_id"]
                             == gap.case_id else index[0])
            probed_row = next(row for row in index
                              if row["case_id"] == probed.case_id)
            case_dir = target / probed_row["directory"]
            self.assertEqual(json.loads((case_dir / "data.json").read_text(
                encoding="utf-8")), {"active_case": 3})
            self.assertTrue((case_dir / "points.json").is_file())
            write_reproducers(_report([gap]), target)
            self.assertFalse(case_dir.exists())
            refreshed = json.loads((target / "index.json").read_text(
                encoding="utf-8"))
            self.assertEqual([row["case_id"] for row in refreshed],
                             [gap.case_id])

    def test_keep_materializes_each_generated_source_once(self):
        with tempfile.TemporaryDirectory() as raw:
            root = pathlib.Path(raw)
            source = root / "shard.stan"
            source.write_text("parameters { real x; } model { target += x; }",
                              encoding="utf-8")
            first = _result(
                "signature:f(real)=>real", details={
                    "source_path": str(source),
                    "shard": {"id": "shard-one", "source_sha256": "abc"}})
            second = _result(
                "signature:g(real)=>real", details={
                    "source_path": str(source),
                    "shard": {"id": "shard-one", "source_sha256": "abc"}})
            report = dataclasses.replace(
                _report([first, second]), tools={"keep": True})
            target = root / "generated"
            write_generated_sources(report, target)
            index = json.loads((target / "index.json").read_text(
                encoding="utf-8"))
            self.assertEqual(len(index), 1)
            self.assertEqual(index[0]["case_ids"],
                             [first.case_id, second.case_id])
            report = dataclasses.replace(report, tools={"keep": False})
            write_generated_sources(report, target)
            self.assertFalse(target.exists())

    def test_red_cases_share_one_content_addressed_repro_source(self):
        with tempfile.TemporaryDirectory() as raw:
            root = pathlib.Path(raw)
            source = root / "shard.stan"
            source.write_text("parameters { real x; } model { target += x; }",
                              encoding="utf-8")
            results = [
                _result(
                    f"signature:{name}(real)=>real", ResultStatus.MISMATCH,
                    "mutation", probe_attempted=True,
                    details={"source_path": str(source)})
                for name in ("f", "g")
            ]
            target = root / "repro"
            write_reproducers(_report(results), target)
            sources = list((target / "sources").glob("*.stan"))
            self.assertEqual(len(sources), 1)
            index = json.loads((target / "index.json").read_text(
                encoding="utf-8"))
            self.assertEqual(len({row["source"] for row in index}), 1)
            for row in index:
                pointer = json.loads(
                    (target / row["directory"] / "source.json").read_text(
                        encoding="utf-8"))
                self.assertTrue(pointer["sha256"].startswith(sources[0].stem))


class RunnerAndAggregateTests(unittest.TestCase):
    def setUp(self):
        self.inventory = inventory_from_dump(
            "f(real) => real\n"
            "abs(complex) => real\n"
            "normal_rng(real, real) => real\n", "stanc3 fake")
        self.policy = load_policy(DEFAULT_POLICY)

    def test_phase_one_classification_is_honest(self):
        report = run_inventory(
            self.inventory, self.policy, Selection(), pathlib.Path("stanc"),
            None, pathlib.Path("build"), REPO,
            created_at="2026-08-12T00:00:00Z")
        statuses = {result.family: result.status for result in report.results}
        self.assertEqual(statuses["f"], ResultStatus.GENERATOR_GAP)
        self.assertEqual(statuses["abs"], ResultStatus.GENERATOR_GAP)
        self.assertEqual(statuses["normal_rng"], ResultStatus.INAPPLICABLE)
        self.assertEqual(sum(report.status_counts.values()), 3)
        with tempfile.TemporaryDirectory() as raw:
            policy_path = _write_policy(pathlib.Path(raw), """
[[classification]]
id = "complex-types"
status = "expected_unsupported"
reason = "synthetic policy test"
contains_complex = true
""")
            report_pol = run_inventory(
                self.inventory, load_policy(policy_path), Selection(),
                pathlib.Path("stanc"), None, pathlib.Path("build"), REPO,
                created_at="2026-08-12T00:00:00Z")
            pol_statuses = {r.family: r.status for r in report_pol.results}
            self.assertEqual(pol_statuses["abs"],
                             ResultStatus.EXPECTED_UNSUPPORTED)

    def test_selection_and_partitions_are_stable_and_exhaustive(self):
        ids = [signature.case_id for signature in self.inventory.signatures]
        for case_id in ids:
            self.assertEqual(partition_for(case_id, 7),
                             partition_for(case_id, 7))
        manifest = partition_manifest(self.inventory, 7)
        self.assertEqual(manifest["stanc_build_id"], "stanc3 fake")
        assigned = manifest_case_ids(manifest)
        self.assertEqual(set(assigned), set(ids))
        self.assertEqual(len(assigned), len(ids))
        selected = [signature for signature in self.inventory.signatures
                    if Selection(case="f(real)=>real").matches(signature)]
        self.assertEqual([signature.name for signature in selected], ["f"])

    def test_construct_catalog_rows_are_honest_generator_gaps(self):
        catalog = load_construct_catalog(DEFAULT_CONSTRUCTS, REPO)
        selection = Selection(case="construct:phase.data.valid")
        report = run_inventory(
            self.inventory, self.policy, selection, pathlib.Path("stanc"),
            None, pathlib.Path("build"), REPO,
            created_at="2026-08-12T00:00:00Z", catalog=catalog)
        self.assertEqual(len(report.results), 1)
        self.assertEqual(report.results[0].kind, "construct")
        self.assertEqual(report.results[0].status, ResultStatus.GENERATOR_GAP)
        self.assertEqual(report.scope.total_cases,
                         self.inventory.signature_count + catalog.count)
        manifest = partition_manifest(self.inventory, 4, catalog)
        self.assertEqual(manifest["total_constructs"], catalog.count)
        self.assertEqual(len(manifest_case_ids(manifest)),
                         self.inventory.signature_count + catalog.count)

    def test_missing_conformance_runtime_is_a_harness_error(self):
        inventory = inventory_from_dump("f(real) => real\n", "stanc3 fake")
        report = run_inventory(
            inventory, self.policy, Selection(), pathlib.Path("stanc"),
            pathlib.Path("cmdstan"), pathlib.Path("build"), REPO,
            created_at="2026-08-12T00:00:00Z")
        checked = run_scalar_phase(
            report, inventory, self.policy, pathlib.Path("cmdstan"),
            pathlib.Path("stanc"), pathlib.Path("build"),
            pathlib.Path("deps"), pathlib.Path("cache"),
            python_executable=pathlib.Path("/definitely/missing/python"))
        self.assertEqual(checked.results[0].status,
                         ResultStatus.HARNESS_ERROR)
        self.assertIn("runtime", checked.results[0].reason)

    def test_aggregate_rejects_missing_and_duplicate_results(self):
        inventory_meta = self.inventory.to_metadata()
        policy_meta = self.policy.to_metadata()
        one = ConformanceReport(
            "2026-08-12T00:00:00Z", inventory_meta, policy_meta,
            Scope(False, 1, 3, shard="1/3"), {},
            (_result("signature:f(real)=>real"),))
        two = ConformanceReport(
            "2026-08-12T00:00:00Z", inventory_meta, policy_meta,
            Scope(False, 2, 3, shard="2/3"), {},
            (_result("signature:abs(complex)=>real",
                     ResultStatus.EXPECTED_UNSUPPORTED, "complex deferred",
                     policy_rule="complex", policy_reason="complex deferred"),
             _result("signature:normal_rng(real,real)=>real",
                     ResultStatus.INAPPLICABLE, "rng")))
        manifest = {
            "schema_version": 1,
            "inventory_sha256": self.inventory.raw_sha256,
            "total_cases": 3,
            "partitions": [{"shard": "1/1", "count": 3,
                            "case_ids": [result.case_id
                                         for result in one.results + two.results]}],
        }
        merged = aggregate_reports([one, two], manifest,
                                   created_at="2026-08-12T00:00:00Z")
        self.assertTrue(merged.scope.complete)
        self.assertEqual(len(merged.results), 3)
        broken = aggregate_reports([one, one], manifest,
                                   created_at="2026-08-12T00:00:00Z")
        self.assertIn("duplicate_case_ids:1", broken.extra_gate_issues)
        self.assertIn("missing_case_ids:2", broken.extra_gate_issues)


@unittest.skipIf(sys.platform == "win32",
                 "the reference runtime harness requires POSIX make")
class ReferenceRuntimeTests(unittest.TestCase):
    # Match BridgeStan's dependency graph: the adapter alone does not need
    # the shared libraries, but every model links all of them. Refuse shared
    # builds after the parallel phase starts, making the cold-build race
    # deterministic without needing a C++ toolchain or timing assumptions.
    MAKEFILE = """
BRIDGE_O = $(CURDIR)/src/bridgestan.o
SUNDIALS_TARGETS = $(CURDIR)/math/libcvodes.a $(CURDIR)/math/libidas.a
MPI_TARGETS = $(CURDIR)/mpi/libmpi.a
TBB_TARGETS = $(CURDIR)/tbb/libtbb.so
SHARED_TARGETS = $(BRIDGE_O) $(SUNDIALS_TARGETS) $(MPI_TARGETS) $(TBB_TARGETS)

$(SHARED_TARGETS):
	@test ! -f parallel-started
	@if test -f fail-$(@F); then echo 'dependency build failed' >&2; exit 1; fi
	@mkdir -p $(dir $@)
	@touch $@
	@echo $@ >> built.log

.PHONY: model-one model-two
model-one model-two: $(SHARED_TARGETS)
"""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name)
        self.deps = self.root / "deps"
        self.bridge = self.deps / "bridgestan"
        self.bridge.mkdir(parents=True)
        (self.bridge / "Makefile").write_text(self.MAKEFILE, encoding="utf-8")
        self.metadata = self.bridge / ".stanli-conformance-runtime.json"
        self.versions = ToolchainVersions(
            "cmdstan", "stan", "math", "stanc", "stanc-sha",
            "bridgestan", "test", "test-compiler", ())
        patcher = mock.patch("conformance.oracle._PREPARED", set())
        patcher.start()
        self.addCleanup(patcher.stop)

    def prepare(self):
        prepare_reference_runtime(self.deps / "cmdstan", self.deps / "stanc",
                                  self.deps, self.versions)

    def build_parallel_models(self):
        (self.bridge / "parallel-started").touch()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            builds = tuple(pool.map(
                lambda target: subprocess.run(
                    ["make", "-s", "-C", str(self.bridge), target],
                    capture_output=True, text=True, timeout=10),
                ("model-one", "model-two")))
        for build in builds:
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)

    def test_cold_dependencies_are_ready_before_parallel_models(self):
        self.prepare()
        self.build_parallel_models()
        self.assertTrue(self.metadata.exists())
        self.prepare()
        built = (self.bridge / "built.log").read_text().splitlines()
        self.assertEqual(len(built), 5)
        self.assertEqual(len(set(built)), 5)

    def test_restored_adapter_metadata_does_not_skip_missing_libraries(self):
        self.prepare()
        (self.bridge / "math/libidas.a").unlink(missing_ok=True)
        with mock.patch("conformance.oracle._PREPARED", set()):
            self.prepare()
        self.build_parallel_models()

    def test_dependency_failure_is_not_marked_prepared_and_can_retry(self):
        failure = self.bridge / "fail-libidas.a"
        failure.touch()
        with self.assertRaisesRegex(OracleError, "dependency build failed"):
            self.prepare()
        self.assertFalse(self.metadata.exists())
        failure.unlink()
        self.prepare()
        self.build_parallel_models()


class ProtocolSmokeTests(unittest.TestCase):
    SERVER = r"""
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    case = request['case']
    value = 1.0 if case == 'one' else 2.0
    response = {'request_id': request['request_id'], 'accepted': True,
                'value': value, 'gradient': [value, -value]}
    print(json.dumps(response), flush=True)
"""

    POISON_WORKER = r"""
import argparse, json, pathlib, re, sys
p = argparse.ArgumentParser()
p.add_argument('model', type=pathlib.Path)
p.add_argument('--backend', required=True)
p.add_argument('--data')
a = p.parse_args()
source = a.model.read_text() if a.backend == 'stanli' else ''
poisoned = 'a_bad(' in source
lanes = [int(x) - 1 for x in re.findall(r'theta\[(\d+)\]', source)]
for line in sys.stdin:
    request = json.loads(line)
    response = {'request_id': request['request_id']}
    if request.get('action') == 'describe':
        if poisoned:
            response.update(accepted=False, phase='construction',
                            exception_category='runtime_error',
                            message='unsupported a_bad')
        else:
            response.update(accepted=True, parameter_count=2,
                            parameter_names=['theta.1', 'theta.2'])
    elif poisoned:
        response.update(accepted=False, phase='construction',
                        exception_category='runtime_error',
                        message='unsupported a_bad')
    else:
        point = request['point']
        lane = lanes[0] if lanes else request['active_case'] - 1
        gradient = [0.0] * len(point)
        gradient[lane] = 1.0
        response.update(accepted=True, value=point[lane], gradient=gradient)
    print(json.dumps(response), flush=True)
"""

    def test_two_case_fake_reference_and_mutation(self):
        with JsonLinesClient([sys.executable, "-u", "-c", self.SERVER],
                             timeout=3) as client:
            first = Observation.from_dict(client.request({"case": "one"}))
            second = Observation.from_dict(client.request({"case": "two"}))
        self.assertEqual(compare_observations(
            Observation(True, 1.0, (1.0, -1.0)), first,
            Expectation(), Gate()).status, ResultStatus.VERIFIED)
        # Deliberately perturb one gradient lane: the smoke oracle must turn
        # red as a mismatch, not pass because the log density still agrees.
        mutated = Observation(True, 2.0, (2.0, -1.5))
        outcome = compare_observations(mutated, second, Expectation(), Gate())
        self.assertEqual(outcome.status, ResultStatus.MISMATCH)
        self.assertIn("gradient[1]", outcome.reason)

    def test_protocol_id_mismatch_is_infrastructure_failure(self):
        server = ("import json,sys; r=json.loads(sys.stdin.readline()); "
                  "print(json.dumps({'request_id':999}), flush=True)")
        with JsonLinesClient([sys.executable, "-u", "-c", server],
                             timeout=3, label="stanli") as client:
            with self.assertRaisesRegex(
                    ProtocolError, "stanli response ID mismatch"):
                client.request({"case": "one"})

    def test_compile_poison_is_bisected_without_harming_its_neighbor(self):
        inventory = inventory_from_dump(
            "a_bad(real) => real\nz_good(real) => real\n", "test")
        shard = make_scalar_shards(scalar_inventory(inventory), 2)[0]
        with tempfile.TemporaryDirectory() as raw:
            root = pathlib.Path(raw)
            source = root / "shard.stan"
            source.write_text(shard.source, encoding="utf-8")
            dummy = root / "reference.so"
            dummy.touch()
            worker = root / "worker.py"
            worker.write_text(self.POISON_WORKER, encoding="utf-8")
            results = _evaluate_shard(
                shard, ReferenceBuild(dummy, None, source,
                                      shard.source_sha256),
                load_policy(DEFAULT_POLICY), pathlib.Path("stanc"),
                pathlib.Path("cmdstan"), pathlib.Path("build"),
                pathlib.Path(sys.executable), None, 3.0, worker)
        by_id = {result.inventory_id: result for result in results}
        self.assertEqual(by_id["a_bad(real)=>real"].status,
                         ResultStatus.UNEXPECTED_UNSUPPORTED)
        supported = by_id["z_good(real)=>real"]
        self.assertEqual(supported.status, ResultStatus.VERIFIED)
        self.assertTrue(supported.details["stanli_shard"]["retry"])

    def test_transport_identity_records_public_client_versions(self):
        with tempfile.TemporaryDirectory() as raw:
            root = pathlib.Path(raw)
            (root / "stanli.py").write_text(
                "__version__='test-stanli'\n"
                "def build_id(): return 'test-build'\n"
                "def stan_to_mir(source): return source\n"
                "def bridgestan_model(): pass\n", encoding="utf-8")
            (root / "bridgestan.py").write_text(
                "__version__='test-bridge'\n", encoding="utf-8")
            identity = transport_identity(
                pathlib.Path(sys.executable), root, "test-bridge")
        self.assertEqual(identity["stanli_build_id"], "test-build")
        self.assertEqual(identity["bridgestan_version"], "test-bridge")




ULP1 = 2.0 ** -52  # one ULP of a number in [1, 2)


def _require_mpmath(test: unittest.TestCase) -> None:
    """Skip without mpmath, unless CI asked for it (STANLI_REQUIRE_MPMATH)."""
    from conformance.mpmath_arbitrate import (mpmath_available,
                                              mpmath_unavailable_reason)
    if mpmath_available():
        return
    reason = f"mpmath is not importable: {mpmath_unavailable_reason()}"
    if os.environ.get("STANLI_REQUIRE_MPMATH") == "1":
        test.fail(reason + " (STANLI_REQUIRE_MPMATH=1)")
    test.skipTest(reason)


def _scalar_case(sig_text="normal_lpdf(real, real, real) => real"):
    spec = scalar_case_for(parse_signature(sig_text))
    assert spec is not None, sig_text
    return make_scalar_shards((spec,), shard_size=8)[0].cases[0]


def _client(value, gradient, outputs=None):
    class _Client:
        def request(self, payload):
            del payload
            response = {"accepted": True, "value": value,
                        "gradient": list(gradient)}
            if outputs is not None:
                response.update(outputs=list(outputs), output_names=["c"])
            return response
    return _Client()


def _fixed(value, gradient):
    from conformance.mpmath_arbitrate import MpmathReference

    def evaluate(_case, _point_index):
        return MpmathReference(value=value, gradient=tuple(gradient), dps=80)
    return evaluate


class MpmathArbitrationTests(unittest.TestCase):
    """The arbitration rule, with chosen true values."""

    def setUp(self):
        _require_mpmath(self)

    def _evaluate(self, reference, stanli, truth):
        return evaluate_generated_case(
            _scalar_case(), reference, stanli, Gate(max_ulp=10),
            mpmath_evaluator=_fixed(*truth))

    def test_no_worse_than_cmdstan_within_1e9_passes(self):
        # CmdStan's grad[0] is 1e-10 from the truth and stanli's 1e-13:
        # outside the contract's bound, but no farther than CmdStan and
        # within 1e-9 of it, the contract's second clause.
        result = self._evaluate(_client(1.0, (2.0 + 1e-10, 3.0, 4.0)),
                                _client(1.0, (2.0 + 1e-13, 3.0, 4.0)),
                                (1.0, (2.0, 3.0, 4.0)))
        self.assertEqual(result.status, ResultStatus.VERIFIED)
        self.assertTrue(result.details["arbitrated_mpmath"])
        self.assertTrue(result.details["closer_to_mpmath_than_cmdstan"])
        self.assertIn("arbitrated_mpmath", result.reason)
        point = result.details["points"][0]
        self.assertIn("gradient[0]", point["comparison_reason"])
        lane, = point["mpmath_arbitration"]["lanes"]
        self.assertEqual(lane["contract_verdict"], "cmdstan")

        report = _report([result])
        self.assertTrue(report.green)
        self.assertEqual(
            report.to_dict()["mpmath_arbitration"]["arbitrated_mpmath"], 1)
        self.assertIn("mpmath arbitration", render_markdown(report))

    def test_within_the_contract_bound_passes(self):
        # 5 ULP from the truth is inside 20 * 2^-53 * |t|; CmdStan is 25.
        result = self._evaluate(_client(1.0 + 25 * ULP1, (2.0, 3.0, 4.0)),
                                _client(1.0 + 5 * ULP1, (2.0, 3.0, 4.0)),
                                (1.0, (2.0, 3.0, 4.0)))
        self.assertEqual(result.status, ResultStatus.VERIFIED)
        lane, = result.details["points"][0]["mpmath_arbitration"]["lanes"]
        self.assertEqual(lane["contract_verdict"], "pass")

    def test_fifty_percent_error_never_passes_against_fifty_one(self):
        # Closer to the truth than CmdStan, so the contract alone says
        # "cmdstan"; the 1e-9 bound against CmdStan rejects it.
        result = self._evaluate(_client(1.51, (2.0, 3.0, 4.0)),
                                _client(1.50, (2.0, 3.0, 4.0)),
                                (1.0, (2.0, 3.0, 4.0)))
        self.assertEqual(result.status, ResultStatus.MISMATCH)
        self.assertNotIn("arbitrated_mpmath", result.details)
        point = result.details["points"][0]
        lane, = point["mpmath_arbitration"]["lanes"]
        self.assertEqual(lane["contract_verdict"], "cmdstan")
        self.assertFalse(lane["passed"])
        # The comparison's reason survives, followed by arbitration's.
        self.assertTrue(result.reason.startswith("value:"), result.reason)
        self.assertIn("scaled error", result.reason)

    def test_farther_than_cmdstan_outside_the_bound_fails(self):
        # stanli is 40 half-ULPs below the truth, CmdStan 20 above it.
        result = self._evaluate(_client(1.0 + 10 * ULP1, (2.0, 3.0, 4.0)),
                                _client(1.0 - 40 * ULP1 / 2, (2.0, 3.0, 4.0)),
                                (1.0, (2.0, 3.0, 4.0)))
        self.assertEqual(result.status, ResultStatus.MISMATCH)
        lane, = result.details["points"][0]["mpmath_arbitration"]["lanes"]
        self.assertEqual(lane["contract_verdict"], "fail")
        self.assertLess(lane["scaled_error_vs_cmdstan"], 1e-9)
        self.assertIn("contract verdict fail", result.reason)
        self.assertNotIn("arbitrated_mpmath", result.details)
        self.assertEqual(
            _report([result]).to_dict()["mpmath_arbitration"]
            ["arbitrated_mpmath"], 0)

    def test_a_case_counts_as_arbitrated_only_when_it_verifies(self):
        class _PerPoint:
            def __init__(self, values):
                self.values = iter(values)

            def request(self, payload):
                del payload
                return {"accepted": True, "value": next(self.values),
                        "gradient": [2.0, 3.0, 4.0]}

        # Point 0 is arbitrated to a pass; point 1 fails arbitration.
        result = evaluate_generated_case(
            _scalar_case(),
            _PerPoint([1.0 + 30 * ULP1, 1.51, 1.0]),
            _PerPoint([1.0 + ULP1, 1.50, 1.0]), Gate(max_ulp=10),
            mpmath_evaluator=_fixed(1.0, (2.0, 3.0, 4.0)))
        self.assertEqual(result.status, ResultStatus.MISMATCH)
        attempts = result.details["mpmath_arbitration"]
        self.assertEqual([entry["passed"] for entry in attempts],
                         [True, False])
        self.assertNotIn("arbitrated_mpmath", result.details)
        self.assertEqual(_report([result]).mpmath_arbitration_summary
                         ["arbitrated_mpmath"], 0)

    def test_cmdstan_nonfinite_classification_stands(self):
        from conformance.mpmath_arbitrate import (MpmathReference,
                                                  arbitrate_observations)
        truth = MpmathReference(value=1.0, gradient=(2.0,), dps=80)
        for cmdstan, ours in ((math.nan, 1.0), (math.inf, 1.0),
                              (-math.inf, 1.0), (1.0 + 30 * ULP1, math.nan),
                              (math.nan, math.nan)):
            arbitration = arbitrate_observations(
                Observation(True, ours, (2.0,)),
                Observation(True, cmdstan, (2.0,)), truth, Gate(max_ulp=10))
            self.assertFalse(arbitration.passed, (cmdstan, ours))
            self.assertIn("non-finite", arbitration.reason)
        # A finite truth does not excuse a finite stanli where CmdStan is
        # infinite in a gradient lane either.
        arbitration = arbitrate_observations(
            Observation(True, 1.0, (1e300,)), Observation(True, 1.0, (math.inf,)),
            MpmathReference(value=1.0, gradient=(1e300,), dps=80),
            Gate(max_ulp=10))
        self.assertFalse(arbitration.passed)

    def test_lanes_outside_the_active_case_must_agree(self):
        from conformance.mpmath_arbitrate import (MpmathReference,
                                                  arbitrate_observations)
        truth = MpmathReference(value=1.0, gradient=(2.0, 3.0), dps=80)
        cmdstan = Observation(True, 1.0 + 30 * ULP1, (2.0, 3.0, 0.0, 0.7))

        def arbitrate(gradient):
            return arbitrate_observations(
                Observation(True, 1.0 + ULP1, gradient), cmdstan, truth,
                Gate(max_ulp=10), parameter_offset=0, parameter_count=2)

        self.assertTrue(arbitrate((2.0, 3.0, 0.0, 0.7)).passed)
        leaked = arbitrate((2.0, 3.0, 1e-3, 0.7))
        self.assertFalse(leaked.passed)
        self.assertIn("lanes outside", leaked.reason)
        self.assertIn("gradient[2]", leaked.reason)
        self.assertFalse(arbitrate((2.0, 3.0, 0.0, 0.5)).passed)
        short = arbitrate((2.0, 3.0, 0.0))
        self.assertFalse(short.passed)
        self.assertIn("gradient length", short.reason)

    def test_outputs_must_agree(self):
        reference = _client(1.0 + 30 * ULP1, (2.0, 3.0, 4.0), outputs=[5.0])
        truth = (1.0, (2.0, 3.0, 4.0))
        same = self._evaluate(
            reference, _client(1.0 + ULP1, (2.0, 3.0, 4.0), outputs=[5.0]),
            truth)
        self.assertEqual(same.status, ResultStatus.VERIFIED)
        other = self._evaluate(
            reference, _client(1.0 + ULP1, (2.0, 3.0, 4.0), outputs=[6.0]),
            truth)
        self.assertEqual(other.status, ResultStatus.MISMATCH)
        self.assertIn("lanes outside", other.reason)
        self.assertIn("outputs", other.reason)

    def test_a_point_without_a_true_value_stays_a_mismatch(self):
        from conformance.mpmath_arbitrate import MpmathReference
        result = evaluate_generated_case(
            _scalar_case(), _client(1.0 + 30 * ULP1, (2.0, 3.0, 4.0)),
            _client(1.0, (2.0, 3.0, 4.0)), Gate(max_ulp=10),
            mpmath_evaluator=lambda _c, _i: MpmathReference(
                value=None, gradient=(), error="StanReject: sigma <= 0"))
        self.assertEqual(result.status, ResultStatus.MISMATCH)
        self.assertTrue(result.reason.startswith("value:"), result.reason)
        self.assertIn("StanReject: sigma <= 0", result.reason)

    def test_an_evaluator_bug_is_a_harness_error_for_the_point(self):
        def broken(_case, _point_index):
            raise TypeError("unsupported operand type(s)")

        result = evaluate_generated_case(
            _scalar_case(), _client(1.0 + 30 * ULP1, (2.0, 3.0, 4.0)),
            _client(1.0, (2.0, 3.0, 4.0)), Gate(max_ulp=10),
            mpmath_evaluator=broken)
        self.assertEqual(result.status, ResultStatus.HARNESS_ERROR)
        self.assertIn("TypeError: unsupported operand", result.reason)


class MpmathArbitrationWithoutMpmathTests(unittest.TestCase):
    """What does not need mpmath itself."""

    def test_missing_mpmath_evaluator_preserves_mismatch(self):
        result = evaluate_generated_case(
            _scalar_case(), _client(1.0, (2.0, 3.0, 4.0)),
            _client(1.0, (2.0 + 1e-6, 3.0, 4.0)), Gate(max_ulp=10),
            mpmath_evaluator=lambda _c, _i: None)
        self.assertEqual(result.status, ResultStatus.MISMATCH)
        self.assertNotIn("arbitrated_mpmath", result.details)
        self.assertNotIn("mpmath_arbitration", result.details)

    def test_mpmath_dps_requires_high_precision(self):
        from conformance.mpmath_arbitrate import default_mpmath_evaluator
        with self.assertRaises(ValueError):
            default_mpmath_evaluator(dps=20)

    def test_arbitration_is_off_and_reported_without_mpmath(self):
        from conformance import scalar_runner
        custom = _fixed(1.0, (2.0,))
        with mock.patch.object(scalar_runner, "mpmath_available",
                               return_value=False):
            self.assertIsNone(
                scalar_runner._mpmath_evaluator_for(True, None, 80))
            self.assertIs(
                scalar_runner._mpmath_evaluator_for(True, custom, 80), custom)
        with mock.patch.object(scalar_runner, "mpmath_available",
                               return_value=True):
            self.assertIsNotNone(
                scalar_runner._mpmath_evaluator_for(True, None, 80))
            self.assertIsNone(
                scalar_runner._mpmath_evaluator_for(False, None, 80))
            self.assertIsNone(
                scalar_runner._mpmath_evaluator_for(False, custom, 80))


# Families that runtime/stdlib implements and tools/hp has no 80-digit
# evaluator for, so their mismatches are not arbitrated. Adding an
# evaluator to tools/hp removes a name here; a new gap fails the test.
HP_UNCOVERED_STDLIB = frozenset({
    "beta_neg_binomial_lpmf",
    "double_exponential_cdf", "double_exponential_lccdf",
    "double_exponential_lcdf", "exp_mod_normal_cdf", "exp_mod_normal_lccdf",
    "exp_mod_normal_lcdf", "frechet_cdf", "frechet_lccdf", "frechet_lcdf",
    "loglogistic_cdf", "neg_binomial_lpmf",
    "pareto_cdf", "pareto_lccdf", "pareto_lcdf",
    "pareto_type_2_cdf", "pareto_type_2_lccdf", "pareto_type_2_lcdf",
    "rayleigh_cdf", "rayleigh_lccdf", "rayleigh_lcdf",
    "skew_double_exponential_cdf", "skew_double_exponential_lccdf",
    "skew_double_exponential_lcdf",
    "yule_simon_lpmf",
})


class LiveMpmathTests(unittest.TestCase):
    """The 80-digit evaluator itself, against closed forms."""

    def setUp(self):
        _require_mpmath(self)
        import mpmath
        self.mp = mpmath

    def _inputs(self, case, point_index):
        # The engines' inputs: center + perturbation * theta in doubles.
        theta = case.active_slice(case.points[point_index])
        return [float(c) + case.spec.perturbation * float(t)
                for c, t in zip(case.spec.centers, theta)]

    def assertClose(self, got, want, digits=40):
        mp = self.mp
        with mp.workdps(80):
            scale = max(abs(mp.mpf(want)), mp.mpf(1))
            self.assertLess(abs(mp.mpf(got) - mp.mpf(want)) / scale,
                            mp.mpf(10) ** -digits, (got, want))

    def test_normal_lpdf_value_and_gradient_match_the_closed_form(self):
        from conformance.mpmath_arbitrate import evaluate_scalar_case_mpmath
        mp = self.mp
        case = _scalar_case("normal_lpdf(real, real, real) => real")
        for point_index in range(len(case.points)):
            got = evaluate_scalar_case_mpmath(case, point_index, dps=80)
            self.assertIsNone(got.error)
            self.assertEqual(len(got.gradient), case.parameter_count)
            y, mu, sigma = self._inputs(case, point_index)
            with mp.workdps(80):
                y, mu, sigma = mp.mpf(y), mp.mpf(mu), mp.mpf(sigma)
                w, p = mp.mpf(case.weight), mp.mpf(case.spec.perturbation)
                z = (y - mu) / sigma
                value = w * (-z * z / 2 - mp.log(sigma)
                             - mp.log(2 * mp.pi) / 2)
                # The analytic partials, times d(x)/d(theta) = p.
                gradient = (w * p * (-z / sigma), w * p * (z / sigma),
                            w * p * (z * z / sigma - 1 / sigma))
            self.assertClose(got.value, value)
            for ours, analytic in zip(got.gradient, gradient):
                self.assertClose(ours, analytic)

    def test_inputs_are_rounded_like_the_engines(self):
        from conformance.mpmath_arbitrate import evaluate_scalar_case_mpmath
        mp = self.mp
        case = _scalar_case("normal_lpdf(real, real, real) => real")
        got = evaluate_scalar_case_mpmath(case, 1, dps=80)
        theta = case.active_slice(case.points[1])
        with mp.workdps(80):
            p = mp.mpf(case.spec.perturbation)
            exact = [mp.mpf(c) + p * mp.mpf(t)
                     for c, t in zip(case.spec.centers, theta)]
            rounded = [mp.mpf(x) for x in self._inputs(case, 1)]
            # The point is one where rounding moves the input ...
            self.assertNotEqual(exact, rounded)
            y, mu, sigma = exact
            z = (y - mu) / sigma
            at_exact = mp.mpf(case.weight) * (
                -z * z / 2 - mp.log(sigma) - mp.log(2 * mp.pi) / 2)
            # ... and the reference is not the value at the unrounded one.
            self.assertGreater(abs(got.value - at_exact), mp.mpf(10) ** -30)

    def test_cdfs_resolve_and_match_closed_forms(self):
        from conformance.mpmath_arbitrate import evaluate_scalar_case_mpmath
        mp = self.mp
        forms = {
            "normal_cdf": lambda y, m, s: mp.ncdf((y - m) / s),
            "weibull_lccdf": lambda y, a, s: -((y / s) ** a),
            # Through exp(weibull_lcdf): tools/hp has no weibull_cdf.
            "weibull_cdf": lambda y, a, s: -mp.expm1(-((y / s) ** a)),
            "normal_lcdf": lambda y, m, s: mp.log(mp.ncdf((y - m) / s)),
        }
        for name, form in forms.items():
            case = _scalar_case(f"{name}(real, real, real) => real")
            got = evaluate_scalar_case_mpmath(case, 1, dps=80)
            self.assertIsNotNone(got, name)
            self.assertIsNone(got.error, name)
            with mp.workdps(80):
                want = mp.mpf(case.weight) * form(
                    *[mp.mpf(x) for x in self._inputs(case, 1)])
            self.assertClose(got.value, want)

    def test_vectorized_cdfs_resolve_and_match_closed_forms(self):
        from conformance.generate import (GeneratedCase, POINT_LANES,
                                          vectorized_case_for)
        from conformance.mpmath_arbitrate import evaluate_scalar_case_mpmath
        from conformance.signatures import parse_signature
        mp = self.mp
        scalar_sigs = {}
        for text in (
                "gamma_lcdf(real, real, real) => real",
                "gamma_lccdf(real, real, real) => real",
                "beta_lcdf(real, real, real) => real",
                "beta_lccdf(real, real, real) => real",
                "poisson_lcdf(int, real) => real",
                "neg_binomial_cdf(int, real, real) => real",
                "neg_binomial_lcdf(int, real, real) => real",
                "neg_binomial_lccdf(int, real, real) => real",
                "neg_binomial_2_lcdf(int, real, real) => real",
                "neg_binomial_2_lccdf(int, real, real) => real",
        ):
            sig = parse_signature(text)
            scalar_sigs[sig.canonical_id] = sig
        vec_sig = parse_signature(
            "gamma_lcdf(real, array[] real, array[] real) => real")
        spec = vectorized_case_for(vec_sig, scalar_sigs)
        self.assertIsNotNone(spec)
        case = GeneratedCase(
            spec=spec, active_case=0, parameter_offset=0,
            parameter_count=spec.parameter_count, weight=1.375,
            points=(tuple(0.0 for _ in range(spec.parameter_count)),
                    POINT_LANES[1][:spec.parameter_count]),
        )
        got = evaluate_scalar_case_mpmath(case, 0, dps=80)
        self.assertIsNotNone(got)
        self.assertIsNone(got.error)
        self.assertEqual(len(got.gradient), spec.parameter_count)
        with mp.workdps(80):
            y = mp.mpf(1.4)
            want = mp.mpf(1.375) * (
                mp.log(mp.gammainc(mp.mpf(1.95), 0, mp.mpf(1.25) * y,
                                  regularized=True))
                + mp.log(mp.gammainc(mp.mpf(2.04), 0, mp.mpf(1.34) * y,
                                    regularized=True)))
        self.assertClose(got.value, want)
        # Integer array + vector CDF also resolves cleanly.
        nb_sig = parse_signature(
            "neg_binomial_2_lcdf(array[] int, vector, row_vector) => real")
        nb_spec = vectorized_case_for(nb_sig, scalar_sigs)
        nb_case = GeneratedCase(
            spec=nb_spec, active_case=0, parameter_offset=0,
            parameter_count=nb_spec.parameter_count, weight=1.25,
            points=(tuple(0.0 for _ in range(nb_spec.parameter_count)),),
        )
        nb_got = evaluate_scalar_case_mpmath(nb_case, 0, dps=80)
        self.assertIsNotNone(nb_got)
        self.assertIsNone(nb_got.error)
        self.assertEqual(len(nb_got.gradient), nb_spec.parameter_count)
        for text in (
                "neg_binomial_cdf(array[] int, real, row_vector) => real",
                "neg_binomial_lcdf(array[] int, real, row_vector) => real",
                "neg_binomial_lccdf(array[] int, real, vector) => real",
        ):
            sig = parse_signature(text)
            sp = vectorized_case_for(sig, scalar_sigs)
            self.assertIsNotNone(sp)
            cs = GeneratedCase(
                spec=sp, active_case=0, parameter_offset=0,
                parameter_count=sp.parameter_count, weight=1.0,
                points=(tuple(0.0 for _ in range(sp.parameter_count)),),
            )
            res = evaluate_scalar_case_mpmath(cs, 0, dps=80)
            self.assertIsNotNone(res)
            self.assertIsNone(res.error)
            self.assertEqual(len(res.gradient), sp.parameter_count)

    def test_every_stdlib_family_with_an_evaluator_evaluates(self):
        from conformance.mpmath_arbitrate import (evaluate_scalar_case_mpmath,
                                                  has_hp_evaluator)
        import re
        source = (REPO / "runtime/include/stanli/optable.hpp").read_text()
        arities = {}
        for macro, pattern in (
                ("STANLI_STDLIB_DENSITY_LIST_[AB]",
                 r"X\(OP_\w+,\s*(\w+),\s*(\d+)\)"),
                ("STANLI_STDLIB_CDF_LIST_[AB]", r"X\(OP_\w+,\s*(\w+),\s*(\d+)\)")):
            for body in re.findall(r"#define " + macro + r"\(X\)(.*?)\n(?!\s*X\()",
                                   source, re.S):
                for name, reals in re.findall(pattern, body):
                    arities[name] = (0, int(reals))
        lpmf = re.search(r"#define STANLI_STDLIB_LPMF_LIST\(X\)(.*?)\n(?!\s*X\()",
                         source, re.S).group(1)
        for name, ints, reals in re.findall(
                r"X\(OP_\w+,\s*(\w+),\s*(\d+),\s*(\d+)\)", lpmf):
            arities[name] = (int(ints), int(reals))
        self.assertEqual(len(arities), 93)
        uncovered = set()
        for name, (ints, reals) in sorted(arities.items()):
            if not has_hp_evaluator(name):
                uncovered.add(name)
                continue
            case = _scalar_case(
                f"{name}({', '.join(['int'] * ints + ['real'] * reals)})"
                " => real")
            for point_index in range(len(case.points)):
                got = evaluate_scalar_case_mpmath(case, point_index, dps=50)
                self.assertIsNone(got.error, (name, point_index))
                self.assertTrue(
                    all(self.mp.isfinite(x)
                        for x in (got.value,) + got.gradient),
                    (name, point_index))
        self.assertEqual(uncovered, HP_UNCOVERED_STDLIB)

    def test_vectorized_density_and_beta_proportion_arbitration(self):
        from conformance.generate import make_scalar_shards, vectorized_case_for
        from conformance.mpmath_arbitrate import evaluate_scalar_case_mpmath
        from conformance.signatures import parse_signature

        for vec_sig_text, scalar_sig_text in (
            ("beta_binomial_lpmf(int, array[] int, real, real) => real",
             "beta_binomial_lpmf(int, int, real, real) => real"),
            ("beta_proportion_lccdf(real, row_vector, real) => real",
             "beta_proportion_lccdf(real, real, real) => real"),
            ("beta_proportion_lccdf(real, vector, real) => real",
             "beta_proportion_lccdf(real, real, real) => real"),
            ("beta_proportion_lcdf(real, vector, real) => real",
             "beta_proportion_lcdf(real, real, real) => real"),
        ):
            scalar_sig = parse_signature(scalar_sig_text)
            vec_sig = parse_signature(vec_sig_text)
            spec = vectorized_case_for(
                vec_sig, {scalar_sig.canonical_id: scalar_sig})
            self.assertIsNotNone(spec, vec_sig_text)
            case = make_scalar_shards((spec,), shard_size=8)[0].cases[0]
            for pt_idx in range(len(case.points)):
                got = evaluate_scalar_case_mpmath(case, pt_idx, dps=80)
                self.assertIsNotNone(got, (vec_sig_text, pt_idx))
                self.assertIsNone(got.error, (vec_sig_text, pt_idx, got.error))
                self.assertTrue(
                    all(self.mp.isfinite(x)
                        for x in (got.value,) + got.gradient),
                    (vec_sig_text, pt_idx))

    def test_beta_proportion_cdf_domain_and_endpoints(self):
        from conformance import mpmath_arbitrate

        hp = mpmath_arbitrate._hp()
        self.assertIsNotNone(hp)
        from mpvals import StanReject

        lcdf = hp.mpextra.CDFS["beta_proportion_lcdf"]
        lccdf = hp.mpextra.CDFS["beta_proportion_lccdf"]
        mpf = self.mp.mpf

        # Valid boundary endpoints.
        self.assertEqual(lcdf(mpf(0), mpf("0.5"), mpf(2)), mpf("-inf"))
        self.assertEqual(lcdf(mpf(1), mpf("0.5"), mpf(2)), mpf(0))
        self.assertEqual(lccdf(mpf(0), mpf("0.5"), mpf(2)), mpf(0))
        self.assertEqual(lccdf(mpf(1), mpf("0.5"), mpf(2)), mpf("-inf"))

        # Empty vector yields log-probability 0.
        self.assertEqual(lcdf([], mpf("0.5"), mpf(2)), mpf(0))
        self.assertEqual(lccdf([], mpf("0.5"), mpf(2)), mpf(0))

        # Out-of-domain inputs reject with StanReject.
        for fn in (lcdf, lccdf):
            for bad_args in (
                (mpf("-0.1"), mpf("0.5"), mpf(2)),
                (mpf(2), mpf("0.5"), mpf(2)),
                (mpf("nan"), mpf("0.5"), mpf(2)),
                (mpf("0.5"), mpf(0), mpf(2)),
                (mpf("0.5"), mpf(1), mpf(2)),
                (mpf("0.5"), mpf("nan"), mpf(2)),
                (mpf("0.5"), mpf("0.5"), mpf(0)),
                (mpf("0.5"), mpf("0.5"), mpf("-1")),
                (mpf("0.5"), mpf("0.5"), mpf("inf")),
            ):
                with self.assertRaises(StanReject, msg=(fn, bad_args)):
                    fn(*bad_args)

    def test_live_arbitration_end_to_end(self):
        from conformance.mpmath_arbitrate import (default_mpmath_evaluator,
                                                  evaluate_scalar_case_mpmath)
        case = _scalar_case("weibull_lccdf(real, real, real) => real")
        truth = evaluate_scalar_case_mpmath(case, 0)
        value = float(truth.value)
        gradient = tuple(float(g) for g in truth.gradient)
        cmdstan = _client(value * (1 + 30 * 2.0 ** -53), gradient)
        result = evaluate_generated_case(
            dataclasses.replace(case, points=case.points[:1]), cmdstan,
            _client(value, gradient), Gate(max_ulp=10),
            mpmath_evaluator=default_mpmath_evaluator())
        self.assertEqual(result.status, ResultStatus.VERIFIED, result.reason)
        self.assertTrue(result.details["arbitrated_mpmath"])
        worse = evaluate_generated_case(
            dataclasses.replace(case, points=case.points[:1]), cmdstan,
            _client(value * (1 - 40 * 2.0 ** -53), gradient),
            Gate(max_ulp=10), mpmath_evaluator=default_mpmath_evaluator())
        self.assertEqual(worse.status, ResultStatus.MISMATCH)

    def test_threads_do_not_change_each_others_precision(self):
        # tools/hp works in mpmath's one global context. Hold thread A
        # inside an 80-digit evaluation and start thread B at 50 digits:
        # B must not begin (and set the precision to 50) until A is done.
        import threading
        from conformance import mpmath_arbitrate
        mp = self.mp.mp
        case = _scalar_case("normal_lcdf(real, real, real) => real")
        real_resolve = mpmath_arbitrate._resolve_hp_callable
        a_inside, release = threading.Event(), threading.Event()
        b_entered = threading.Event()
        seen = {}

        def resolve(name, hp):
            fn = real_resolve(name, hp)

            def held(args, ads):
                who = threading.current_thread().name
                if who == "A" and not a_inside.is_set():
                    a_inside.set()
                    release.wait(10)
                    seen["A"] = mp.prec
                elif who == "B":
                    b_entered.set()
                return fn(args, ads)
            return held

        def run(dps):
            seen[threading.current_thread().name + "_result"] = (
                mpmath_arbitrate.evaluate_scalar_case_mpmath(case, 1, dps))

        before = mp.dps
        with mock.patch.object(mpmath_arbitrate, "_resolve_hp_callable",
                               resolve):
            a = threading.Thread(target=run, args=(80,), name="A")
            b = threading.Thread(target=run, args=(50,), name="B")
            a.start()
            self.assertTrue(a_inside.wait(10))
            b.start()
            # With the lock B cannot get here; without it B enters at once.
            entered_early = b_entered.wait(0.5)
            release.set()
            a.join(10)
            b.join(10)
        self.assertFalse(entered_early,
                         "B evaluated while A held the 80-digit context")
        with self.mp.workdps(80):
            self.assertEqual(seen["A"], mp.prec)
        self.assertEqual(mp.dps, before)
        serial = mpmath_arbitrate.evaluate_scalar_case_mpmath(case, 1, 80)
        self.assertEqual(seen["A_result"].value._mpf_, serial.value._mpf_)


if __name__ == "__main__":
    unittest.main()
