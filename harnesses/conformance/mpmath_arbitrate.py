"""High-precision mpmath arbitration for scalar/density conformance mismatches.

When Stanli and CmdStan/BridgeStan disagree beyond tight ULP tolerance on a
scalar or density case that has an mpmath reference evaluator (via tools/hp),
this module evaluates the exact mathematical value and gradient at high
precision (>= 50 decimal digits, default 80) and arbitrates the disagreement:

- Passes when every disagreeing lane is either within the case gate tolerance
  of the mpmath value OR strictly closer to mpmath than CmdStan.
- Fails when any disagreeing lane is outside tolerance of mpmath AND not
  strictly closer to mpmath than CmdStan.

Degrades gracefully to ``None`` (no arbitration) when mpmath is not installed
or the function has no high-precision reference evaluator.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .compare import Gate, Observation, _finite_agrees
from .generate import GeneratedCase, ScalarCaseSpec
from .signatures import AtomicType

DEFAULT_MPMATH_DPS = 80
MIN_MPMATH_DPS = 50

_REPO = pathlib.Path(__file__).resolve().parent.parent.parent
_HP_DIR = _REPO / "tools" / "hp"


@dataclasses.dataclass(frozen=True)
class MpmathReference:
    """High-precision reference value and active-slice gradient."""

    value: Any
    gradient: Tuple[Any, ...]
    dps: int = DEFAULT_MPMATH_DPS


@dataclasses.dataclass(frozen=True)
class MpmathArbitration:
    """Outcome of arbitrating a Stanli vs CmdStan mismatch against mpmath."""

    arbitrated_mpmath: bool
    passed: bool
    closer_to_mpmath_than_cmdstan: bool
    within_mpmath_tolerance: bool
    dps: int
    worst_stanli_err: float
    worst_cmdstan_err: float
    reason: str
    lanes: Tuple[Dict[str, object], ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "arbitrated_mpmath": self.arbitrated_mpmath,
            "passed": self.passed,
            "closer_to_mpmath_than_cmdstan": self.closer_to_mpmath_than_cmdstan,
            "within_mpmath_tolerance": self.within_mpmath_tolerance,
            "dps": self.dps,
            "worst_stanli_err": self.worst_stanli_err,
            "worst_cmdstan_err": self.worst_cmdstan_err,
            "reason": self.reason,
            "lanes": [dict(lane) for lane in self.lanes],
        }


MpmathEvaluator = Callable[[GeneratedCase, int], Optional[MpmathReference]]


def _load_hp_modules():
    """Lazily import mpmath and tools/hp evaluators; return None if unavailable."""
    try:
        import mpmath  # type: ignore[import-not-found]
    except ImportError:
        return None
    hp_path = str(_HP_DIR)
    if hp_path not in sys.path:
        sys.path.insert(0, hp_path)
    try:
        import mpdens  # type: ignore[import-not-found]
        import mpextra  # type: ignore[import-not-found]
        import mpfun  # type: ignore[import-not-found]
        from mpvals import StanReject, Unsupported  # type: ignore[import-not-found]
    except ImportError:
        return None
    return mpmath, mpdens, mpfun, mpextra, StanReject, Unsupported


def _resolve_hp_callable(name: str, mpdens, mpfun, mpextra):
    """Return a callable (args, ads) -> mpf for a scalar/density signature, or None."""
    for suffix, propto in (("_lpdf", False), ("_lpmf", False),
                           ("_lupdf", True), ("_lupmf", True)):
        if name.endswith(suffix):
            base = name[:-len(suffix)]
            if base in mpdens.TERMS:
                return lambda args, ads, b=base, p=propto: mpdens.lpdf(b, args, ads, p)
            extra_dens = getattr(mpextra, "EXTRA_DENS", {})
            if base in extra_dens:
                fn = extra_dens[base]
                return lambda args, ads, f=fn, p=propto: f(args, ads, p)
            return None
    if name in mpfun.F:
        fn = mpfun.F[name]
        return lambda args, _ads, f=fn: f(*args)
    extra_funs = getattr(mpextra, "EXTRA_FUNS", {})
    if name in extra_funs:
        fn = extra_funs[name]
        return lambda args, _ads, f=fn: f(*args)
    return None


def evaluate_scalar_case_mpmath(case: GeneratedCase, point_index: int,
                                dps: int = DEFAULT_MPMATH_DPS) \
        -> Optional[MpmathReference]:
    """Evaluate a generated scalar/density case at high precision via mpmath."""
    if dps < MIN_MPMATH_DPS:
        raise ValueError(f"mpmath dps must be >= {MIN_MPMATH_DPS}, got {dps}")
    if not isinstance(case.spec, ScalarCaseSpec):
        return None
    loaded = _load_hp_modules()
    if loaded is None:
        return None
    mpmath, mpdens, mpfun, mpextra, StanReject, Unsupported = loaded
    evaluator = _resolve_hp_callable(
        case.spec.signature.name, mpdens, mpfun, mpextra)
    if evaluator is None:
        return None

    spec = case.spec
    active_point = case.active_slice(case.points[point_index])
    mp = mpmath.mp
    mpf = mpmath.mpf

    try:
        with mp.workdps(dps):
            theta = [mpf(value) for value in active_point]
            weight = mpf(case.weight)
            perturb = mpf(spec.perturbation)

            def build_args(theta_vec: Sequence[Any]) -> Tuple[List[Any], List[bool]]:
                args: List[Any] = []
                ads: List[bool] = []
                lane = 0
                for index, (argument, center) in enumerate(
                        zip(spec.signature.arguments, spec.centers)):
                    if (isinstance(argument, AtomicType)
                            and argument.name == "real"
                            and index not in spec.data_positions):
                        args.append(mpf(center) + perturb * theta_vec[lane])
                        ads.append(True)
                        lane += 1
                    elif isinstance(argument, AtomicType) and argument.name == "int":
                        args.append(int(center))
                        ads.append(False)
                    elif isinstance(argument, AtomicType) and argument.name == "real":
                        args.append(mpf(center))
                        ads.append(False)
                    else:
                        raise Unsupported(f"non-scalar argument {argument}")
                return args, ads

            def eval_weighted(theta_vec: Sequence[Any]):
                args, ads = build_args(theta_vec)
                raw = evaluator(args, ads)
                return weight * mpf(raw)

            hp_value = eval_weighted(theta)
            h = mpf(10) ** (-(dps // 3))
            two_h = mpf(2) * h
            hp_gradient = []
            for lane in range(len(theta)):
                plus = list(theta)
                minus = list(theta)
                plus[lane] = theta[lane] + h
                minus[lane] = theta[lane] - h
                deriv = (eval_weighted(plus) - eval_weighted(minus)) / two_h
                hp_gradient.append(deriv)
            return MpmathReference(
                value=hp_value, gradient=tuple(hp_gradient), dps=dps)
    except (StanReject, Unsupported, ValueError, TypeError,
            ZeroDivisionError, OverflowError, ArithmeticError):
        return None


def default_mpmath_evaluator(dps: int = DEFAULT_MPMATH_DPS) -> MpmathEvaluator:
    """Build a default mpmath evaluator bound to the configured precision."""
    if dps < MIN_MPMATH_DPS:
        raise ValueError(f"mpmath dps must be >= {MIN_MPMATH_DPS}, got {dps}")

    def _evaluate(case: GeneratedCase, point_index: int) \
            -> Optional[MpmathReference]:
        return evaluate_scalar_case_mpmath(case, point_index, dps=dps)

    return _evaluate


def _hp_abs_error(actual: float, target: Any) -> Any:
    """High-precision |actual - target| when target is an mpf, else float."""
    if not math.isfinite(actual):
        return math.inf
    if hasattr(target, "_mpf_"):
        return abs(type(target)(actual) - target)
    return abs(actual - float(target))


def arbitrate_observations(
        stanli: Observation,
        reference: Observation,
        mpmath_ref: MpmathReference,
        gate: Gate,
        parameter_offset: int = 0,
        parameter_count: Optional[int] = None) -> MpmathArbitration:
    """Arbitrate a numeric mismatch between Stanli and CmdStan using mpmath."""
    lanes_to_check: List[Tuple[str, float, float, Any]] = []
    if (stanli.value is not None and reference.value is not None
            and mpmath_ref.value is not None):
        lanes_to_check.append(
            ("value", stanli.value, reference.value, mpmath_ref.value))

    count = (len(mpmath_ref.gradient) if parameter_count is None
             else min(parameter_count, len(mpmath_ref.gradient)))
    for local_idx in range(count):
        abs_idx = parameter_offset + local_idx
        if abs_idx < len(stanli.gradient) and abs_idx < len(reference.gradient):
            lanes_to_check.append((
                f"gradient[{abs_idx}]",
                stanli.gradient[abs_idx],
                reference.gradient[abs_idx],
                mpmath_ref.gradient[local_idx],
            ))

    lane_reports: List[Dict[str, object]] = []
    all_passed = True
    any_closer = False
    all_within_tol = True
    worst_stanli_err = 0.0
    worst_cmdstan_err = 0.0
    first_failure: Optional[str] = None

    for path, s_val, r_val, hp_val in lanes_to_check:
        if math.isfinite(s_val) and math.isfinite(r_val):
            agrees, _, _, _ = _finite_agrees(s_val, r_val, gate)
            if agrees:
                continue

        hp_float = float(hp_val)
        if not math.isfinite(s_val) or not math.isfinite(hp_float):
            s_err_f = math.inf
            r_err_f = (math.inf if not math.isfinite(r_val)
                       or not math.isfinite(hp_float)
                       else float(_hp_abs_error(r_val, hp_val)))
            within_tol = False
            closer = False
            lane_passed = False
        else:
            s_err = _hp_abs_error(s_val, hp_val)
            r_err = _hp_abs_error(r_val, hp_val)
            s_err_f = float(s_err)
            r_err_f = float(r_err)
            within_tol, _, _, _ = _finite_agrees(s_val, hp_float, gate)
            closer = bool(s_err < r_err)
            lane_passed = within_tol or closer

        worst_stanli_err = max(worst_stanli_err, s_err_f)
        worst_cmdstan_err = max(worst_cmdstan_err, r_err_f)
        if closer:
            any_closer = True
        if not within_tol:
            all_within_tol = False
        if not lane_passed:
            all_passed = False
            if first_failure is None:
                first_failure = (
                    f"{path}: stanli_err={s_err_f:.3e} >= "
                    f"cmdstan_err={r_err_f:.3e} (outside mpmath tolerance)"
                )

        lane_reports.append({
            "path": path,
            "stanli": s_val,
            "reference": r_val,
            "mpmath": hp_float,
            "stanli_err": s_err_f,
            "cmdstan_err": r_err_f,
            "within_mpmath_tolerance": within_tol,
            "closer_to_mpmath_than_cmdstan": closer,
            "passed": lane_passed,
        })

    if not lane_reports:
        return MpmathArbitration(
            arbitrated_mpmath=True,
            passed=False,
            closer_to_mpmath_than_cmdstan=False,
            within_mpmath_tolerance=False,
            dps=mpmath_ref.dps,
            worst_stanli_err=0.0,
            worst_cmdstan_err=0.0,
            reason="arbitrated_mpmath: mismatch had no comparable mpmath lanes",
            lanes=(),
        )

    if all_passed:
        if any_closer and not all_within_tol:
            reason = (
                f"arbitrated_mpmath (closer_to_mpmath_than_cmdstan): "
                f"stanli_err={worst_stanli_err:.3e} < "
                f"cmdstan_err={worst_cmdstan_err:.3e} at {mpmath_ref.dps} dps"
            )
        elif any_closer:
            reason = (
                f"arbitrated_mpmath (within tolerance and "
                f"closer_to_mpmath_than_cmdstan): "
                f"stanli_err={worst_stanli_err:.3e}, "
                f"cmdstan_err={worst_cmdstan_err:.3e} at {mpmath_ref.dps} dps"
            )
        else:
            reason = (
                f"arbitrated_mpmath (within mpmath tolerance): "
                f"stanli_err={worst_stanli_err:.3e}, "
                f"cmdstan_err={worst_cmdstan_err:.3e} at {mpmath_ref.dps} dps"
            )
    else:
        reason = (
            f"arbitrated_mpmath failed at {mpmath_ref.dps} dps: "
            + (first_failure or "stanli less accurate than CmdStan")
        )

    return MpmathArbitration(
        arbitrated_mpmath=True,
        passed=all_passed,
        closer_to_mpmath_than_cmdstan=all_passed and any_closer,
        within_mpmath_tolerance=all_passed and all_within_tol,
        dps=mpmath_ref.dps,
        worst_stanli_err=worst_stanli_err,
        worst_cmdstan_err=worst_cmdstan_err,
        reason=reason,
        lanes=tuple(lane_reports),
    )
