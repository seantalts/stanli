"""High-precision arbitration of scalar conformance mismatches.

When Stanli and CmdStan (through BridgeStan) disagree beyond the case gate
on a generated scalar case, and tools/hp has an 80-digit evaluator for the
function, this module computes the true value and gradient at the point and
decides whether Stanli's answer meets the project's numerical contract
(TESTING.md#the-default-tier). A disagreeing lane passes only when all
three of these hold:

- Stanli and CmdStan agree on the lane's class (finite, NaN, +inf, -inf),
  and both are finite. Arbitration never upgrades a non-finite lane, so
  CmdStan's non-finite classifications stay the reference.
- Stanli is within 1e-9 scaled error of CmdStan (tools/numerical_gates.py,
  measured with tools/hp/metrics.lp_error).
- tools/hp/contract.check gives "pass" or "cmdstan" against the true value.

Arbitration judges only the value and the active gradient lanes. Every
other lane (inactive gradient entries, outputs and the gradient's length)
must still agree with CmdStan under compare_observations, or the point
stays a mismatch.

The engines evaluate the function at x = fl(c + fl(p * theta)) in double
precision; the reference evaluates it at that same double x, and
differentiates in x and multiplies by p (the chain rule), so a mismatch at
an ill-conditioned point is not blamed on a different input.

tools/hp sets the precision on mpmath's global context, so every
evaluation holds _MP_LOCK: the scalar runner evaluates shards on threads.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .compare import (Expectation, Gate, Observation, compare_numeric,
                      compare_observations)
from .generate import (ELEMENT_OFFSETS, GeneratedCase, ScalarCaseSpec,
                       VectorizedCaseSpec, _real_lane_count)
from .signatures import ArrayType, AtomicType
from .status import ResultStatus

DEFAULT_MPMATH_DPS = 80
MIN_MPMATH_DPS = 50

_REPO = pathlib.Path(__file__).resolve().parent.parent.parent
_TOOLS_DIR = _REPO / "tools"
_HP_DIR = _TOOLS_DIR / "hp"

# mpmath.mp is one context for the whole process. workdps changes it for
# every thread, so a thread that leaves workdps can drop another thread's
# evaluation to 53 bits without any error.
_MP_LOCK = threading.Lock()


@dataclasses.dataclass(frozen=True)
class MpmathReference:
    """The true value and active-slice gradient, or why there is none.

    value and gradient hold mpf numbers at `dps` digits. When tools/hp
    rejected the point (a Stan domain error, an mpmath domain error or a
    complex result), value is None and `error` says why; arbitration then
    fails and the mismatch stands."""

    value: Any
    gradient: Tuple[Any, ...]
    dps: int = DEFAULT_MPMATH_DPS
    error: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class MpmathArbitration:
    """Outcome of arbitrating a Stanli vs CmdStan mismatch against mpmath."""

    passed: bool
    closer_to_mpmath_than_cmdstan: bool
    dps: int
    worst_stanli_err: float
    worst_cmdstan_err: float
    reason: str
    lanes: Tuple[Dict[str, object], ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "closer_to_mpmath_than_cmdstan": self.closer_to_mpmath_than_cmdstan,
            "dps": self.dps,
            "worst_stanli_err": self.worst_stanli_err,
            "worst_cmdstan_err": self.worst_cmdstan_err,
            "reason": self.reason,
            "lanes": [dict(lane) for lane in self.lanes],
        }


MpmathEvaluator = Callable[[GeneratedCase, int], Optional[MpmathReference]]


class _HpModules:
    def __init__(self) -> None:
        import mpmath  # type: ignore[import-not-found]
        for path in (str(_HP_DIR), str(_TOOLS_DIR)):
            if path not in sys.path:
                sys.path.insert(0, path)
        import contract  # type: ignore[import-not-found]
        import metrics  # type: ignore[import-not-found]
        import mpdens  # type: ignore[import-not-found]
        import mpextra  # type: ignore[import-not-found]
        import mpfun  # type: ignore[import-not-found]
        import numerical_gates  # type: ignore[import-not-found]
        from mpvals import StanReject, Unsupported  # type: ignore[import-not-found]
        self.mpmath = mpmath
        self.contract = contract
        self.metrics = metrics
        self.mpdens = mpdens
        self.mpextra = mpextra
        self.mpfun = mpfun
        self.cmdstan_limit = numerical_gates.DEFAULT.limit
        self.StanReject = StanReject
        self.Unsupported = Unsupported


_HP: Optional[_HpModules] = None
_HP_ERROR: Optional[str] = None
_HP_LOAD_LOCK = threading.Lock()


def _hp() -> Optional[_HpModules]:
    """mpmath and the tools/hp modules, or None when mpmath is missing."""
    global _HP, _HP_ERROR
    with _HP_LOAD_LOCK:
        if _HP is None and _HP_ERROR is None:
            try:
                _HP = _HpModules()
            except ImportError as exc:
                _HP_ERROR = str(exc)
        return _HP


def mpmath_available() -> bool:
    """Whether arbitration can run: mpmath and tools/hp import."""
    return _hp() is not None


def mpmath_unavailable_reason() -> Optional[str]:
    """The import error that turned arbitration off, or None."""
    _hp()
    return _HP_ERROR


def _resolve_hp_callable(name: str, hp: _HpModules):
    """A callable (args, ads) -> mpf for a scalar signature, or None."""
    for suffix, propto in (("_lpdf", False), ("_lpmf", False),
                           ("_lupdf", True), ("_lupmf", True)):
        if name.endswith(suffix):
            base = name[:-len(suffix)]
            if base in hp.mpdens.TERMS:
                return lambda args, ads, b=base, p=propto: \
                    hp.mpdens.lpdf(b, args, ads, p)
            if base in hp.mpextra.EXTRA_DENS:
                fn = hp.mpextra.EXTRA_DENS[base]
                return lambda args, ads, f=fn, p=propto: f(args, ads, p)
            return None
    if name in hp.mpextra.CDFS:
        fn = hp.mpextra.CDFS[name]
        return lambda args, _ads, f=fn: f(*args)
    if name.endswith("_cdf") and name[:-len("_cdf")] + "_lcdf" in hp.mpextra.CDFS:
        # A CDF is the exponential of its log CDF, also when vectorized:
        # Stan's _cdf is the product and its _lcdf the sum of the logs.
        fn = hp.mpextra.CDFS[name[:-len("_cdf")] + "_lcdf"]
        return lambda args, _ads, f=fn: hp.mpmath.exp(f(*args))
    if name in hp.mpfun.F:
        fn = hp.mpfun.F[name]
        return lambda args, _ads, f=fn: f(*args)
    return None


def has_hp_evaluator(name: str) -> bool:
    """Whether tools/hp can evaluate the function `name`."""
    hp = _hp()
    return hp is not None and _resolve_hp_callable(name, hp) is not None


class _Domain(Exception):
    """tools/hp has no real value at this point."""


def _is_1d_vec_arg(argument: Any) -> Optional[str]:
    """Return 'int' or 'real' for a 1D container argument, else None."""
    if isinstance(argument, AtomicType) and argument.name in ("vector", "row_vector"):
        return "real"
    if (isinstance(argument, ArrayType) and argument.rank == 1
            and isinstance(argument.element, AtomicType)
            and argument.element.name in ("int", "real")):
        return argument.element.name
    return None


def _is_vectorized_cdf(name: str, hp: _HpModules) -> bool:
    """Whether tools/hp evaluates `name` via a broadcasting CDF helper."""
    return (name in hp.mpextra.CDFS
            or (name.endswith("_cdf")
                and name[:-len("_cdf")] + "_lcdf" in hp.mpextra.CDFS))


_VECTORIZED_EXTRA_DENS = frozenset({"beta_binomial", "von_mises", "wiener"})


def _is_vectorized_density(name: str, hp: _HpModules) -> bool:
    """Whether tools/hp evaluates `name` via a broadcasting density helper."""
    for suffix in ("_lpdf", "_lpmf", "_lupdf", "_lupmf"):
        if name.endswith(suffix):
            base = name[:-len(suffix)]
            return base in hp.mpdens.TERMS or base in _VECTORIZED_EXTRA_DENS
    return False


def evaluate_scalar_case_mpmath(case: GeneratedCase, point_index: int,
                                dps: int = DEFAULT_MPMATH_DPS) \
        -> Optional[MpmathReference]:
    """The true value and gradient of a generated scalar or 1D broadcast case at a point.

    None when mpmath is missing, the case is unsupported, or tools/hp
    has no evaluator for the function. A point where tools/hp has no real
    value gives a reference whose `error` says why. Any other exception is
    a bug in this module or tools/hp and propagates."""
    if dps < MIN_MPMATH_DPS:
        raise ValueError(f"mpmath dps must be >= {MIN_MPMATH_DPS}, got {dps}")
    spec = case.spec
    is_vec = isinstance(spec, VectorizedCaseSpec)
    if not isinstance(spec, ScalarCaseSpec) and not is_vec:
        return None
    hp = _hp()
    if hp is None:
        return None
    if is_vec:
        name = spec.signature.name
        if not (isinstance(spec.signature.result, AtomicType)
                and spec.signature.result.name == "real"
                and (_is_vectorized_cdf(name, hp)
                     or _is_vectorized_density(name, hp))):
            return None
        if len(spec.dimensions) != 1:
            return None
        if not all((isinstance(arg, AtomicType) and arg.name in ("int", "real"))
                   or _is_1d_vec_arg(arg) is not None
                   for arg in spec.signature.arguments):
            return None
    evaluator = _resolve_hp_callable(spec.signature.name, hp)
    if evaluator is None:
        return None

    theta = case.active_slice(case.points[point_index])
    perturbation = float(spec.perturbation)
    mpmath = hp.mpmath
    mp, mpf = mpmath.mp, mpmath.mpf

    # The engines' inputs, rounded as the generated Stan source computes
    # them: element_center + perturbation * theta[k] in double precision.
    rounded: List[float] = []
    arg_layout: List[Tuple[str, Any]] = []
    for index, (argument, center) in enumerate(
            zip(spec.signature.arguments, spec.centers)):
        vec_atom = _is_1d_vec_arg(argument) if is_vec else None
        if vec_atom is not None:
            length = spec.dimensions[0]
            if vec_atom == "int":
                arg_layout.append(("int_vec", [int(center)] * length))
            elif index in spec.data_positions:
                real_lanes = _real_lane_count(argument, spec.dimensions)
                vals = [float(center) + (
                    ELEMENT_OFFSETS[k % len(ELEMENT_OFFSETS)]
                    if real_lanes > 1 else 0.0) for k in range(length)]
                arg_layout.append(("data_vec", vals))
            else:
                real_lanes = _real_lane_count(argument, spec.dimensions)
                start = len(rounded)
                for k in range(length):
                    element_center = float(center) + (
                        ELEMENT_OFFSETS[k % len(ELEMENT_OFFSETS)]
                        if real_lanes > 1 else 0.0)
                    rounded.append(
                        float(element_center) + perturbation * float(theta[len(rounded)]))
                arg_layout.append(("real_vec", (start, length)))
        elif isinstance(argument, AtomicType) and argument.name == "int":
            arg_layout.append(("int", int(center)))
        elif isinstance(argument, AtomicType) and argument.name == "real":
            if index in spec.data_positions:
                arg_layout.append(("data", float(center)))
            else:
                arg_layout.append(("real", len(rounded)))
                rounded.append(float(center)
                               + perturbation * float(theta[len(rounded)]))
        else:
            return None

    with _MP_LOCK, mp.workdps(dps):
        def build_args(xs: Sequence[Any]) -> Tuple[List[Any], List[bool]]:
            args: List[Any] = []
            ads: List[bool] = []
            for kind, payload in arg_layout:
                if kind == "int":
                    args.append(payload)
                    ads.append(False)
                elif kind == "int_vec":
                    args.append(list(payload))
                    ads.append(False)
                elif kind == "data":
                    args.append(mpf(payload))
                    ads.append(False)
                elif kind == "data_vec":
                    args.append([mpf(v) for v in payload])
                    ads.append(False)
                elif kind == "real":
                    args.append(xs[payload])
                    ads.append(True)
                else:
                    start, length = payload
                    args.append(list(xs[start:start + length]))
                    ads.append(True)
            return args, ads

        def evaluate(xs: Sequence[Any]):
            args, ads = build_args(xs)
            raw = evaluator(args, ads)
            if isinstance(raw, (int, float)):
                raw = mpf(raw)
            if not isinstance(raw, mpmath.mpf):
                raise _Domain(f"tools/hp returned {type(raw).__name__} "
                              f"{raw!r}, not a real number")
            return raw

        try:
            x = [mpf(value) for value in rounded]
            weight = mpf(case.weight)
            value = weight * evaluate(x)
            gradient = []
            for lane, x_lane in enumerate(x):
                h = mpf(10) ** (-(dps // 3)) * max(mpf(1), abs(x_lane))
                plus, minus = list(x), list(x)
                plus[lane] = x_lane + h
                minus[lane] = x_lane - h
                derivative = (evaluate(plus) - evaluate(minus)) / (2 * h)
                gradient.append(weight * mpf(perturbation) * derivative)
        except hp.Unsupported:
            return None
        except (hp.StanReject, _Domain, ValueError, ArithmeticError) as exc:
            return MpmathReference(value=None, gradient=(), dps=dps,
                                   error=f"{type(exc).__name__}: {exc}")
        return MpmathReference(value=value, gradient=tuple(gradient), dps=dps)


def default_mpmath_evaluator(dps: int = DEFAULT_MPMATH_DPS) -> MpmathEvaluator:
    """Build a default mpmath evaluator bound to the configured precision."""
    if dps < MIN_MPMATH_DPS:
        raise ValueError(f"mpmath dps must be >= {MIN_MPMATH_DPS}, got {dps}")

    def _evaluate(case: GeneratedCase, point_index: int) \
            -> Optional[MpmathReference]:
        return evaluate_scalar_case_mpmath(case, point_index, dps=dps)

    return _evaluate


def _class(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    return "finite"


def _failed(reference: MpmathReference, reason: str,
            lanes: Sequence[Dict[str, object]] = ()) -> MpmathArbitration:
    return MpmathArbitration(
        passed=False, closer_to_mpmath_than_cmdstan=False,
        dps=reference.dps, worst_stanli_err=math.nan,
        worst_cmdstan_err=math.nan,
        reason=f"mpmath arbitration failed at {reference.dps} dps: {reason}",
        lanes=tuple(lanes))


def arbitrate_observations(
        stanli: Observation,
        reference: Observation,
        mpmath_ref: MpmathReference,
        gate: Gate,
        parameter_offset: int = 0,
        parameter_count: Optional[int] = None) -> MpmathArbitration:
    """Whether Stanli's disagreeing lanes meet the contract (module doc)."""
    hp = _hp()
    if hp is None:
        raise RuntimeError("arbitration needs mpmath and tools/hp: "
                           + str(_HP_ERROR))
    if mpmath_ref.error is not None or mpmath_ref.value is None:
        return _failed(mpmath_ref, "no 80-digit value at this point: "
                       + str(mpmath_ref.error))
    if not (stanli.accepted and reference.accepted
            and stanli.value is not None and reference.value is not None):
        return _failed(mpmath_ref, "both engines must return a value")
    if len(stanli.gradient) != len(reference.gradient):
        return _failed(mpmath_ref, (
            f"gradient length {len(stanli.gradient)} differs from "
            f"CmdStan's {len(reference.gradient)}"))
    count = (len(mpmath_ref.gradient) if parameter_count is None
             else parameter_count)
    if count != len(mpmath_ref.gradient) \
            or parameter_offset + count > len(reference.gradient):
        return _failed(mpmath_ref, (
            f"the 80-digit gradient has {len(mpmath_ref.gradient)} lanes, "
            f"the active case {count} at offset {parameter_offset}"))

    # (path, stanli, cmdstan, truth, floor). The floor of a gradient entry
    # is the largest reference gradient entry (tools/hp/contract.py).
    grad_floor = max((abs(float(g)) for g in mpmath_ref.gradient),
                     default=0.0)
    lanes: List[Tuple[str, float, float, Any, float]] = [
        ("value", stanli.value, reference.value, mpmath_ref.value, 0.0)]
    lanes.extend(
        (f"gradient[{parameter_offset + k}]",
         stanli.gradient[parameter_offset + k],
         reference.gradient[parameter_offset + k],
         mpmath_ref.gradient[k], grad_floor)
        for k in range(count))

    reports: List[Dict[str, object]] = []
    first_failure: Optional[str] = None
    worst_stanli = worst_cmdstan = 0.0
    any_closer = False
    for path, ours, cmdstan, truth, floor in lanes:
        if compare_numeric(ours, cmdstan, gate).agrees:
            continue
        lane: Dict[str, object] = {
            "path": path, "stanli": ours, "reference": cmdstan,
            "mpmath": float(truth), "floor": floor}
        if _class(ours) != "finite" or _class(cmdstan) != "finite" \
                or _class(float(truth)) != "finite":
            lane.update(passed=False, why=(
                f"non-finite lane (stanli {_class(ours)}, CmdStan "
                f"{_class(cmdstan)}, mpmath {_class(float(truth))}); CmdStan's "
                "classification stands"))
        else:
            scaled = hp.metrics.lp_error(ours, cmdstan)
            verdict = hp.contract.check(ours, truth, 0.0, floor, cmdstan)
            stanli_err = float(verdict["err"])
            cmdstan_err = float(hp.contract.check(
                cmdstan, truth, 0.0, floor)["err"])
            within_cmdstan = scaled <= hp.cmdstan_limit
            meets_contract = verdict["verdict"] in ("pass", "cmdstan")
            closer = stanli_err < cmdstan_err
            any_closer = any_closer or closer
            worst_stanli = max(worst_stanli, stanli_err)
            worst_cmdstan = max(worst_cmdstan, cmdstan_err)
            lane.update(
                stanli_err=stanli_err, cmdstan_err=cmdstan_err,
                scaled_error_vs_cmdstan=scaled,
                contract_verdict=verdict["verdict"],
                closer_to_mpmath_than_cmdstan=closer,
                passed=within_cmdstan and meets_contract)
            if not within_cmdstan:
                lane["why"] = (f"scaled error {scaled:.3e} from CmdStan "
                               f"exceeds {hp.cmdstan_limit:g}")
            elif not meets_contract:
                lane["why"] = (
                    f"contract verdict {verdict['verdict']}: |stanli - true| "
                    f"= {stanli_err:.3e} > bound {verdict['bound']:.3e} and "
                    f"> |CmdStan - true| = {cmdstan_err:.3e}")
        reports.append(lane)
        if not lane["passed"] and first_failure is None:
            first_failure = f"{path}: {lane['why']}"

    if first_failure is not None:
        return _failed(mpmath_ref, first_failure, reports)

    # Every lane outside the arbitrated ones must agree as compare_observations
    # sees it. Copy Stanli's observation, put CmdStan's numbers on the lanes
    # that arbitration judges, and require the rest to verify.
    masked_gradient = list(stanli.gradient)
    for k in range(count):
        masked_gradient[parameter_offset + k] = \
            reference.gradient[parameter_offset + k]
    masked = dataclasses.replace(stanli, value=reference.value,
                                 gradient=tuple(masked_gradient))
    rest = compare_observations(masked, reference, Expectation(), gate)
    if rest.status != ResultStatus.VERIFIED:
        return _failed(mpmath_ref,
                       "lanes outside the arbitrated value and active "
                       "gradient disagree with CmdStan: " + rest.reason,
                       reports)
    if not reports:
        # compare_observations said MISMATCH, yet every lane agrees here.
        return _failed(mpmath_ref, "no disagreeing lane to arbitrate")
    return MpmathArbitration(
        passed=True,
        closer_to_mpmath_than_cmdstan=any_closer,
        dps=mpmath_ref.dps,
        worst_stanli_err=worst_stanli,
        worst_cmdstan_err=worst_cmdstan,
        reason=(f"arbitrated_mpmath: {len(reports)} lane(s) meet the "
                f"default-tier contract at {mpmath_ref.dps} dps "
                f"(worst |stanli - true| {worst_stanli:.3e}, "
                f"|CmdStan - true| {worst_cmdstan:.3e}"
                + ("; closer_to_mpmath_than_cmdstan)" if any_closer
                   else ")")),
        lanes=tuple(reports))
