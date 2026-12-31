"""Evaluate generated cases through paired JSON-lines shard processes."""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Dict, Mapping, Optional, Protocol, Tuple

from .compare import (Expectation, Gate, NumericComparison, Observation,
                      OutcomeComparison, compare_observations)
from .generate import GeneratedCase
from .mpmath_arbitrate import MpmathEvaluator, arbitrate_observations
from .policy import ClassificationRule
from .status import CaseResult, ResultStatus


class RequestClient(Protocol):
    def request(self, payload: Mapping[str, object]) -> Dict[str, object]:
        ...


@dataclasses.dataclass(frozen=True)
class _PointResult:
    comparison: OutcomeComparison
    reference: Optional[Observation] = None
    stanli: Optional[Observation] = None


_PRECEDENCE = {
    ResultStatus.HARNESS_ERROR: 0,
    ResultStatus.CRASHED: 1,
    ResultStatus.GENERATOR_GAP: 2,
    ResultStatus.MISMATCH: 3,
    ResultStatus.UNEXPECTED_UNSUPPORTED: 4,
    ResultStatus.EXPECTED_UNSUPPORTED: 5,
    ResultStatus.INAPPLICABLE: 6,
    ResultStatus.VERIFIED: 7,
}


def _inactive_nonzero(observation: Observation, case: GeneratedCase) \
        -> Tuple[int, ...]:
    active = range(case.parameter_offset,
                   case.parameter_offset + case.parameter_count)
    active_set = frozenset(active)
    return tuple(index for index, value in enumerate(observation.gradient)
                 if index not in active_set and value != 0.0)


def _active_point(case: GeneratedCase, point_index: int) \
        -> Dict[str, object]:
    return {
        "point_index": point_index,
        "point": list(case.active_slice(case.points[point_index])),
        "point_offset": case.parameter_offset,
        "point_total": len(case.points[point_index]),
        "point_encoding": "active_slice",
    }


def _compact_observation(observation: Observation,
                         case: GeneratedCase) -> Dict[str, object]:
    result = observation.to_dict()
    result["gradient"] = list(case.active_slice(observation.gradient))
    result["gradient_offset"] = case.parameter_offset
    result["gradient_total"] = len(observation.gradient)
    result["gradient_encoding"] = "active_slice"
    return result


def _point_outcome(case: GeneratedCase, point_index: int,
                   reference_client: RequestClient,
                   stanli_client: RequestClient, gate: Gate,
                   mpmath_evaluator: Optional[MpmathEvaluator] = None) \
        -> _PointResult:
    payload = {"active_case": case.active_case,
               "point": list(case.points[point_index])}
    details = _active_point(case, point_index)
    try:
        reference_response = reference_client.request(payload)
        if reference_response.get("protocol_error"):
            raise RuntimeError(reference_response.get("message",
                                                      "reference protocol error"))
        reference = Observation.from_dict(reference_response)
    except Exception as exc:
        return _PointResult(OutcomeComparison(
            ResultStatus.HARNESS_ERROR,
            f"point {point_index}: reference protocol failure: {exc}",
            details))

    try:
        stanli_response = stanli_client.request(payload)
    except Exception as exc:
        # The worker stopped answering rather than declining the case: a
        # refusal comes back as a response with accepted=False. Blocking
        # either way, whatever the reference did with the point -- a
        # process that died reported no capability (status.py).
        details["reference"] = _compact_observation(reference, case)
        return _PointResult(OutcomeComparison(
            ResultStatus.CRASHED,
            f"point {point_index}: the stanli worker stopped answering: "
            + str(exc), details), reference)

    try:
        if stanli_response.get("protocol_error"):
            raise RuntimeError(stanli_response.get("message",
                                                   "stanli protocol error"))
        stanli = Observation.from_dict(stanli_response)
    except Exception as exc:
        details["reference"] = _compact_observation(reference, case)
        return _PointResult(OutcomeComparison(
            ResultStatus.HARNESS_ERROR,
            f"point {point_index}: stanli protocol failure: {exc}",
            details), reference)

    if reference.accepted:
        inactive_reference = _inactive_nonzero(reference, case)
        if inactive_reference:
            details.update({"reference": _compact_observation(reference, case),
                            "inactive_lanes": list(inactive_reference)})
            return _PointResult(OutcomeComparison(
                ResultStatus.GENERATOR_GAP,
                "The generated reference case depends on inactive shard lanes.",
                details), reference, stanli)
    if stanli.accepted:
        inactive_stanli = _inactive_nonzero(stanli, case)
        if inactive_stanli:
            details.update({"stanli": _compact_observation(stanli, case),
                            "inactive_lanes": list(inactive_stanli)})
            return _PointResult(OutcomeComparison(
                ResultStatus.MISMATCH,
                "stanli's active case depends on inactive shard lanes.",
                details), reference, stanli)
    outcome = compare_observations(stanli, reference, Expectation(), gate)
    outcome_details = dict(outcome.details)
    if (outcome.status == ResultStatus.MISMATCH
            and stanli.accepted and reference.accepted
            and mpmath_evaluator is not None):
        arb = None
        try:
            mpmath_ref = mpmath_evaluator(case, point_index)
            if mpmath_ref is not None:
                arb = arbitrate_observations(
                    stanli, reference, mpmath_ref, gate,
                    parameter_offset=case.parameter_offset,
                    parameter_count=case.parameter_count)
        except Exception as exc:  # a bug in the evaluator or tools/hp
            # Blocking and per point: a broken oracle has measured nothing,
            # and an exception here must not end the whole shard's thread.
            outcome_details["mpmath_arbitration"] = {
                "passed": False, "error": f"{type(exc).__name__}: {exc}"}
            outcome = dataclasses.replace(
                outcome, status=ResultStatus.HARNESS_ERROR,
                reason=(f"{outcome.reason}; mpmath arbitration raised "
                        f"{type(exc).__name__}: {exc}"))
        if arb is not None:
            outcome_details["mpmath_arbitration"] = arb.to_dict()
            if arb.passed:
                outcome_details["arbitrated_mpmath"] = True
                outcome_details["closer_to_mpmath_than_cmdstan"] = (
                    arb.closer_to_mpmath_than_cmdstan)
                outcome_details["comparison_reason"] = outcome.reason
                outcome = dataclasses.replace(
                    outcome, status=ResultStatus.VERIFIED, reason=arb.reason)
            else:
                # The comparison's reason names the lane that failed the
                # gate; the arbitration's says why mpmath did not excuse it.
                outcome = dataclasses.replace(
                    outcome, reason=f"{outcome.reason}; {arb.reason}")
    if "reference" in outcome_details:
        outcome_details["reference"] = _compact_observation(reference, case)
    if "stanli" in outcome_details:
        outcome_details["stanli"] = _compact_observation(stanli, case)
    comparison = dataclasses.replace(
        outcome, details={**details, **outcome_details})
    return _PointResult(comparison, reference, stanli)


def evaluate_generated_case(
        case: GeneratedCase,
        reference_client: RequestClient,
        stanli_client: RequestClient, gate: Gate,
        policy_rule: Optional[ClassificationRule] = None,
        repro_command: Optional[str] = None,
        mpmath_evaluator: Optional[MpmathEvaluator] = None) -> CaseResult:
    started = time.monotonic()
    point_results = [
        _point_outcome(case, index, reference_client, stanli_client, gate,
                       mpmath_evaluator=mpmath_evaluator)
        for index in range(len(case.points))
    ]
    outcomes = [item.comparison for item in point_results]
    chosen = min(outcomes, key=lambda item: _PRECEDENCE[item.status])

    # A deliberate capability exception still gets probed.  Refusal after the
    # reference succeeds is expected; successful parity is an improvement and
    # carries the rule so the report makes the policy stale.
    status = chosen.status
    if (status == ResultStatus.UNEXPECTED_UNSUPPORTED
            and policy_rule is not None):
        status = ResultStatus.EXPECTED_UNSUPPORTED

    if status == ResultStatus.VERIFIED:
        # Every differentiable input lane must be informative at at least one
        # reference point.  A zero gradient throughout is not proof that the
        # signature is inapplicable; it is a deterministic generator gap.
        reference_gradients = []
        for point_result in point_results:
            if point_result.reference is None:
                status = ResultStatus.HARNESS_ERROR
                chosen = OutcomeComparison(
                    status, "numeric comparison omitted its reference result", {})
                break
            reference_gradients.append(point_result.reference.gradient)
        if status == ResultStatus.VERIFIED:
            min_grad = 1e4 * gate.abs_tol if gate.abs_tol > 0.0 else 0.0
            missing = []
            for lane in range(case.parameter_count):
                if lane in case.spec.expected_zero_lanes:
                    continue
                absolute = case.parameter_offset + lane
                if not any(absolute < len(gradient)
                           and math.isfinite(gradient[absolute])
                           and abs(gradient[absolute]) > min_grad
                           for gradient in reference_gradients):
                    missing.append(absolute)
            if missing:
                status = ResultStatus.GENERATOR_GAP
                chosen = OutcomeComparison(
                    status,
                    "Reference gradients are uninformative for generated "
                    f"lanes {missing}.", {"uninformative_lanes": missing})

    reason = chosen.reason
    if status == ResultStatus.EXPECTED_UNSUPPORTED and policy_rule is not None:
        reason = policy_rule.reason
    attempted = [
        outcome.details["mpmath_arbitration"]
        for outcome in outcomes
        if isinstance(outcome.details.get("mpmath_arbitration"), dict)
    ]
    arbitrated_points = [entry for entry in attempted if entry.get("passed")]
    case_details: Dict[str, object] = {
        "domain_profile": case.spec.domain_profile,
        "active_case": case.active_case,
        "parameter_offset": case.parameter_offset,
        "parameter_count": case.parameter_count,
        "weight": case.weight,
        "points": [dict(outcome.details) for outcome in outcomes],
        "selected_outcome": {
            "point_index": chosen.details.get("point_index"),
            "status": chosen.status.value,
            "reason": chosen.reason,
        },
    }
    if attempted:
        case_details["mpmath_arbitration"] = attempted
    if arbitrated_points and status == ResultStatus.VERIFIED:
        # Only a case that verified because arbitration turned its
        # mismatching points into passes counts. A failed attempt, or a
        # passed one beside a point that still fails, leaves it a mismatch.
        case_details["arbitrated_mpmath"] = True
        case_details["closer_to_mpmath_than_cmdstan"] = any(
            bool(entry.get("closer_to_mpmath_than_cmdstan"))
            for entry in arbitrated_points
        )
    return CaseResult(
        case_id=case.case_id,
        inventory_id=case.inventory_id,
        family=case.spec.signature.name,
        kind="signature",
        status=status,
        reason=reason,
        policy_rule=policy_rule.id if policy_rule else None,
        policy_reason=policy_rule.reason if policy_rule else None,
        repro_command=repro_command,
        probe_attempted=True,
        details=case_details,
        timings={"evaluation_seconds": time.monotonic() - started},
    )
