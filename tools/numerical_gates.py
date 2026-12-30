"""Single source of truth for model-specific numerical gates, exceptions, and notes.

Every model whose numerical comparison against CmdStan or high-precision
references uses a custom limit, an ill-conditioning floor, a known mismatch
allowlist, or a diagnostic note is declared once in EXCEPTIONS below.

Consumers derive their views from this registry:
- harnesses/corpus_bench.py and tools/corpus_table.py read GATES / gate()
- tools/verify_refs.py and tools/testing_table.py read ILL_CONDITIONED*,
  MISMATCH_OUTPUTS, and floored_models()
- tools/corpus.py reads NOTES
- tools/hp/report.py reads ILL_CONDITIONED, HP_DIAGNOSIS, and HP_EXCLUDED
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Gate:
    limit: float
    lp_only: bool
    reason: str


@dataclass(frozen=True)
class Mismatch:
    """The lp/gradient value indices of a MISMATCH model that disagree with
    CmdStan, why, and the smallest gate they get (see verify_refs.gate_for).

    An index in `limits` is held to that fixed gate instead. Use it when only
    some of the values carry the large deviation: 4x the point's largest
    deviation would otherwise also be the gate of every other value in
    `indices`, wide enough to pass a log density with the wrong sign."""
    indices: tuple[int, ...]
    reason: str
    floor: float = 0.0
    limits: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not set(self.limits) <= set(self.indices):
            raise ValueError("Mismatch.limits names an index not in indices")


@dataclass(frozen=True)
class ModelException:
    """Declarative numerical exception record for one model."""
    bench_gate: Gate | None = None
    ill_conditioned: str | None = None
    ill_conditioned_lp_gate: float | None = None
    mismatch: Mismatch | None = None
    corpus_note: str | None = None
    hp_diagnosis: str | None = None
    hp_excluded: tuple[tuple[str, str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.ill_conditioned_lp_gate is not None and self.ill_conditioned is None:
            raise ValueError("ill_conditioned_lp_gate requires ill_conditioned")


DEFAULT = Gate(limit=1e-9, lp_only=False, reason="every model without its own gate")

# Gradient gate for ILL_CONDITIONED models off the platforms whose recordings
# they match (lp and write_array keep the clean gate unless the model also sets
# ill_conditioned_lp_gate). Every brms entry factors an exponentiated-quadratic
# covariance that brms holds up with a 1e-12 jitter on the diagonal, and the
# smallest Cholesky pivot at the evaluation points is 3.7e-12 for
# brms_gp_expquad, 1.1e-12 for brms_gp and 1.8e-12 for brms_gp_by_gr against a
# diagonal of 1, so the factorization is singular to machine precision. About
# 4x the largest gradient deviation measured against the arm64 recording on
# another platform:
# - brms_gp_by_gr: 3.58e-7 on macOS x86-64 (main run 44727913083), and 4.15e-7
#   before the CmdStan 2.40 refresh (tests/brms/README.md)
# - brms_gp: 1.72e-7 on Linux aarch64
# - brms_gp_expquad: 1.03e-7 on Linux x86-64 before that platform had its own
#   recording
# Moving the GP covariates by 1 ULP on arm64 moves the latent-GP gradients at
# point 2 by 1.9e-7 and 4.7e-8 relative. stanli matches the arm64 recording to
# 4.4e-16 on arm64, and the Linux x86-64 recording within 10 ULP there; the
# Linux x86-64 CmdStan recording is within 5.7e-11 of the arm64 one on lp and
# 1.6e-16 on write_array for all three brms GP models.
ILL_CONDITIONED_GATE = 1.5e-6

_NORMAL_LCDF_DIAGNOSIS = (
    "Stan Math's normal_lcdf, normal_lccdf and std_normal_lcdf gradients are approximate "
    "(relative error 2e-7 to 7e-7 at sample arguments); both arms agree"
)
_HMM_FORWARD_DIAGNOSIS = (
    "forward recursion over the data; double-precision gradient error 1e-11 of the "
    "largest entry, equal in all arms"
)

EXCEPTIONS: dict[str, ModelException] = {
    "kronecker_gp": ModelException(
        bench_gate=Gate(1e-9, lp_only=True, reason=(
            "eigenvectors_sym of a covariance with eigenvalue gaps near 1e-17: against a "
            "160-digit reference CmdStan's d/d var1 is -27.2 where the truth is -11.44")),
        # Floor is 4x the largest deviation measured on another platform,
        # 8.2e-3 at point 2 on x86_64 (CI run 32637919029), because the
        # amplification is not proportional to arm64's 1.05e-3 deviation.
        mismatch=Mismatch(
            (1, 2),
            "the two gradient entries that flow through eigenvectors_sym "
            "of a covariance with eigenvalue gaps down to 6.5e-17",
            floor=4.0 * 8.2e-3,
        ),
        corpus_note=(
            "lp matches CmdStan to 1e-13 and 436/438 gradients match; the two "
            "that flow through eigenvectors_sym differ by 0.7%. The covariance "
            "at this data has 8 of 29 eigenvalue gaps below 1e-12 (smallest "
            "6.5e-17), and eigenvector derivatives scale as 1/(lambda_i - "
            "lambda_j), so last-bit differences in the input are amplified by "
            "~1e16. Every component op (eigen decomposition, transpose, matrix "
            "product, the whole chain with one operand held constant) matches "
            "CmdStan bitwise in isolation."),
        hp_diagnosis=(
            "eigendecomposition of repeated eigenvalues; 435 of 438 gradients "
            "non-finite in CmdStan at point 2 (excluded there)"),
        hp_excluded=(("2", "grad", "non-finite reference gradient"),),
    ),
    "stanguide_ode_adjoint": ModelException(
        bench_gate=Gate(1e-9, lp_only=True, reason=(
            "the adjoint ODE solve runs at the guide's 1e-6 tolerances (MISMATCH_OUTPUTS in "
            "tools/verify_refs.py), so gradient entries 1, 2 and 5 differ from CmdStan by up "
            "to 4.0e-5; the log density agrees to 1e-14")),
        mismatch=Mismatch(
            (1, 2, 5),
            "the gradient entries of y0 and theta come from the "
            "adjoint ODE solve at the guide's tolerances of 1e-6; "
            "solved at 1e-11 the two engines agree to 1e-10, and "
            "at 1e-6 both are up to 4.4e-5 from that solution "
            "(NOTES in tools/corpus.py)",
        ),
        corpus_note=(
            "With the guide's adjoint call and tolerances of 1e-6, stanli and "
            "CmdStan differ by 3.9e-6 and 3.3e-6 relative at the first two "
            "points and agree to 3.8e-14 at the third. With every tolerance at "
            "1e-11 the two agree to 5e-11 and 9e-11 at the first two points. "
            "Against that tight-tolerance solution at the first point, the log "
            "density is off by 3.0e-6 in both engines, the first gradient entry "
            "by 4.0e-6 in stanli and 1.5e-5 in CmdStan, and the second by 4.0e-5 "
            "in stanli and 4.4e-5 in CmdStan (absolute differences)."),
    ),
    "examplemodels_gp_fit_multi_output": ModelException(
        bench_gate=Gate(3e-7, lp_only=True, reason=(
            "it factors a covariance with condition number 5.6e10: after a 1-ULP nudge of the "
            "inputs, CmdStan's gradient moves by up to 3.9e-5 and its log density by up to 1.6e-8, "
            "and stanli's log density moves by up to 7.2e-8; stanli and CmdStan differ by up to "
            "2.3e-5 in the gradient and 7.7e-8 in the log density")),
        ill_conditioned=(
            "cholesky_decompose of an exp-quad covariance of 101 points with a "
            "1e-9 jitter, condition number 5.6e10 at point 0"),
        # ILL_CONDITIONED models whose log density is held to its own gate as
        # well, because the likelihood reads the ill-conditioned factor.
        # 89 of the covariance's 101 eigenvalues sit at the jitter. At point 0,
        # against an 80-digit evaluation, the macOS arm64 log density (stanli
        # and CmdStan alike) is 7.3e-9 off and grad[1] 6.6e-8 off; Linux x86-64
        # measured grad[1] 3.9e-7 from the arm64 recording. Moving log(rho) by
        # up to 2.4e-15 on arm64 moves lp by up to 1.1e-8 and the gradient by
        # up to 6.2e-7 (point 1) from the recording; Stan Math's true change
        # over that step is below 1e-14. The lp gate is about 4x the largest
        # of these.
        ill_conditioned_lp_gate=5e-8,
        corpus_note=(
            "The covariance of 101 points 0.04 apart with a 1e-9 jitter has "
            "condition number 5.6e10 at point 0, with 89 of its 101 eigenvalues "
            "at the jitter. Against an 80-digit evaluation at point 0 the log "
            "density is 7.3e-9 off on macOS arm64, in stanli and CmdStan alike, "
            "and the gradient of log(rho) is 6.6e-8 off; Linux x86-64 measured "
            "that gradient 3.9e-7 from the arm64 recording. Moving log(rho) by "
            "2.4e-15 moves the arm64 log density by up to 1.1e-8 and the "
            "gradient by up to 6.2e-7."),
    ),
    "cm_ddm": ModelException(
        bench_gate=Gate(1.6e-4, lp_only=True, reason=(
            "wiener_lpdf with sw and st0 at precision 1e-3 is an adaptive integral, which "
            "stanli stops within its tolerance where CmdStan runs it to its evaluation cap "
            "(see the mismatch). Over the 10 posterior benchmark points (lp around -20 to -25), "
            "the log density agrees to 3.84e-5 (scaled, point 7; 1.59e-5 at point 0, 2.13e-5 at "
            "point 6), and the limit is 4x that; gradients through the partial of sw differ by "
            "order 1 wherever st0 > y - t0, where CmdStan's is wrong")),
        # Measured against the arm64 recording (scaled): at point 0 the
        # integrals' stopping moves lp by 3.6e-9 and the gradient by up to
        # 2.2e-6 (grad[3]; Linux x86-64 measured the same); at points 1 and 2
        # lp by 1e-11 and the other gradients by up to 5.5e-8 (grad[1]), and
        # grad[7] by 9.9e-10. Only grad[4] and grad[6] carry the partial of
        # sw and keep the 4x rule: up to 8.7e-6 at point 0, 4.14 at point 1
        # and 6.27 at point 2. lp is held to the benchmark gate and the rest
        # to 1e-5, about 4x the largest of these.
        mismatch=Mismatch(
            (0, 1, 2, 3, 4, 5, 6, 7, 8),
            "wiener_lpdf(..., 1e-3) with sw and st0 integrates numerically. The pinned Stan "
            "Math's hcubature never tests its running error, so every integral that "
            "subdivides runs to the 6000-evaluation cap; stanli's stops once within the "
            "tolerance (runtime/kernels/wiener_math.hpp). At point 0 that moves lp by 3.6e-9 "
            "and the gradient by up to 2.2e-6 (scaled). At points 1 and 2, st0 is about 1 s, "
            "longer than many decision times, and there Stan Math integrates the partial of "
            "sw over the whole range of st0, past the end of the density's support, where it "
            "is 0. On one observation it gets -1/sw = -2.06; stanli gets 30.77, as a finite "
            "difference does. That moves grad[4] and grad[6], the gradients of Intercept_bias "
            "and Intercept_sigmabias, by up to 157%; only they get 4x that. Point 0 measured "
            "2.18e-6 on Linux x86-64 too",
            limits={0: 2.5e-7, **{i: 1e-5 for i in (1, 2, 3, 5, 7, 8)}},
        ),
        corpus_note=(
            "wiener_lpdf with sw and st0 integrates numerically. stanli stops each integral "
            "once it is within the requested precision (1e-3 here); the pinned Stan Math runs "
            "every integral that subdivides to its 6000-evaluation cap. At points 1 and 2 st0 "
            "is longer than many decision times, and there CmdStan's partial of sw is wrong: "
            "it integrates past the end of the density's support. stanli's agrees with a "
            "finite difference."),
    ),
    "examplemodels_dlm_fx_equicorr": ModelException(
        bench_gate=Gate(1e-8, lp_only=True, reason=(
            "stanli uses the Joseph covariance update in gaussian_dlm_obs, matching a "
            "55-digit reference to 1.15e-15 across all 10 benchmark points (0.00 on 6/10); "
            "CmdStan's non-Joseph update over T=2465 steps diverges by up to 2.88e-9 on lp "
            "(pt 3) and 4.52e-4 on grad[1] (pt 2)")),
        corpus_note=(
            "stanli uses the Joseph covariance update (I - K*F)*R*(I - K*F)' + K*V*K' in "
            "gaussian_dlm_obs. Against a 55-digit Decimal reference across all 10 benchmark "
            "points (T=2465, r=3), stanli's max relative error is 1.15e-15 (0.00 on 6/10), "
            "while CmdStan's non-Joseph update differs by up to 2.88e-9 on lp (point 3) and "
            "4.52e-4 on grad[1] (point 2)."),
    ),
    "examplemodels_dlm_fx_factor": ModelException(
        bench_gate=Gate(2e-5, lp_only=True, reason=(
            "two distinct effects over the 10 benchmark points: (1) CmdStan declares the "
            "local constant matrix identity as local_scalar_t__, so inv_wishart_lpdf<true> "
            "keeps -nu*k*HALF_LOG_TWO (-0.34657359, 1.34e-5 relative) while stanli's propto "
            "pruning drops it (after removing that constant, max lp diff is 9.17e-10); "
            "(2) stanli's Joseph covariance update matches a 55-digit reference to 5.33e-15 "
            "while CmdStan's non-Joseph update diverges by up to 1.28e-5 on grad[2] (pt 8)")),
        corpus_note=(
            "stanli uses the Joseph covariance update in gaussian_dlm_obs, matching a "
            "55-digit Decimal reference to 5.33e-15 across all 10 benchmark points "
            "(T=2465, r=3) while CmdStan's non-Joseph update differs by up to 1.28e-5 on "
            "grad[2] (point 8). On lp, CmdStan keeps inv_wishart_lpdf's constant "
            "-0.5*log(2) because identity is declared as local_scalar_t__, shifting lp by "
            "1.34e-5 relative (9.17e-10 max after removing that constant)."),
    ),
    "nn_rbm1bJ100": ModelException(
        bench_gate=Gate(1e-8, lp_only=False, reason=(
            "at the fixed points each gradient entry is a sum over 60,000 rows that cancel: after "
            "a 1-ULP nudge of the inputs, CmdStan's gradient moves by up to 2.1e-9, and stanli "
            "and CmdStan differ by up to 2.2e-9")),
    ),
    "epinow2_estimate_secondary": ModelException(
        bench_gate=Gate(2e-7, lp_only=False, reason=(
            "at points 3 and 7 the reporting overdispersion parameter gives phi = 7.17e6 and "
            "6.28e6 in neg_binomial_2_lpmf, where d(phi)/d(theta[3]) = -2*phi (~ -1.4e7) amplifies "
            "1-ULP digamma/log differences to ~1e-7: against a 60-digit mpmath reference, stanli's "
            "grad[3] error is 2.29e-7 at pt 3 and 2.41e-8 at pt 7 vs CmdStan's 2.81e-7 and 1.01e-7 "
            "(stanli is strictly closer at both points; lp agrees to 4.1e-14 and grad[0..2] to 5.4e-13)")),
    ),
    "brms_gp_expquad": ModelException(
        bench_gate=Gate(ILL_CONDITIONED_GATE, lp_only=False, reason=(
            "cholesky_decompose of a jittered exp-quad covariance whose smallest pivot is 3.7e-12: "
            "a 1-2 ULP shift in exp_tab_vec moves the latent-GP gradient by up to 1.14e-8 across "
            "the 10 benchmark points, over 130x below ILL_CONDITIONED_GATE")),
        ill_conditioned=(
            "cholesky_decompose of a jittered exp-quad covariance whose "
            "smallest pivot is 3.7e-12"),
        hp_diagnosis="Cholesky pivot 3.7e-12; reference converged (80 against 160 digits)",
    ),
    "brms_gp_by_gr": ModelException(
        bench_gate=Gate(ILL_CONDITIONED_GATE, lp_only=False, reason=(
            "cholesky_decompose of five jittered exp-quad covariances whose smallest pivot is 1.8e-12: "
            "a 1-2 ULP shift in exp_tab_vec moves the latent-GP gradient by up to 7.45e-9 across "
            "the 10 benchmark points, over 200x below ILL_CONDITIONED_GATE")),
        ill_conditioned=(
            "cholesky_decompose of five jittered exp-quad covariances whose "
            "smallest pivot is 1.8e-12"),
        hp_diagnosis="Cholesky pivot 1.8e-12; reference converged",
    ),
    "brms_gp": ModelException(
        bench_gate=Gate(ILL_CONDITIONED_GATE, lp_only=False, reason=(
            "cholesky_decompose of a jittered exp-quad covariance whose smallest pivot is 1.1e-12: "
            "factoring with Accelerate dpotrf instead of Eigen LLT shifts d/d(lscale) by up to "
            "2.31e-7 across the 10 benchmark points while lp agrees to 2.77e-14 (moving the GP "
            "covariates by 1 ULP on arm64 moves the latent-GP gradients by up to 1.9e-7, and "
            "against a 60-digit mpmath reference both CmdStan and stanli carry ~3e-9 to 2e-8 "
            "gradient error)")),
        ill_conditioned=(
            "cholesky_decompose of a jittered exp-quad covariance whose "
            "smallest pivot is 1.1e-12"),
        hp_diagnosis="Cholesky pivot 1.1e-12; reference converged",
    ),
    "dogs": ModelException(
        corpus_note=(
            "CmdStan sums Bernoulli terms one call per iteration; stanli's "
            "merged call uses Eigen reductions and vectorized exp/log1p. "
            "The different reduction order can change final rounding in the "
            "log density and gradient."),
    ),
    "dogs_log": ModelException(
        corpus_note=(
            "As for dogs, merging Bernoulli terms changes their reduction "
            "order and can change final rounding. The primary point need "
            "not have the largest deviation of the three probes."),
    ),
    "tuple_array_params": ModelException(
        corpus_note=(
            "At the third point the gradient of grid[1, 2].1's free value is "
            "1 - x - x^2 * sum(v^2) / 9 with x = 1 and v = (1/3, 1/3, 1/3), "
            "which cancels to -1/27. Its terms are summed in a different "
            "order: evaluated exactly at the same inputs, stanli is 8 ulp from "
            "the result and CmdStan 24 ulp, 32 ulp apart."),
    ),
    "logistic_regression_rhs": ModelException(
        hp_diagnosis=(
            "bernoulli_logit_glm drops log1p(exp(eta)) for eta below -20, up to "
            "2e-9 per observation; mirroring the cutoff brings the log density to 1e-14"),
    ),
    "brms_com_poisson": ModelException(
        hp_diagnosis=(
            "gradient of shape at points 1 and 2 is 0 in all arms because the "
            "model branches on nu == 1 (excluded)"),
        hp_excluded=(
            ("1", "grad", "nu == 1 branch"),
            ("2", "grad", "nu == 1 branch"),
        ),
    ),
    "cm_lba1": ModelException(hp_diagnosis=_NORMAL_LCDF_DIAGNOSIS),
    "brms_cens_interval": ModelException(hp_diagnosis=_NORMAL_LCDF_DIAGNOSIS),
    "brms_cumulative_probit": ModelException(hp_diagnosis=_NORMAL_LCDF_DIAGNOSIS),
    "brms_mi_trunc_lb": ModelException(hp_diagnosis=_NORMAL_LCDF_DIAGNOSIS),
    "brms_weights_trunc": ModelException(hp_diagnosis=_NORMAL_LCDF_DIAGNOSIS),
    "brms_cens": ModelException(hp_diagnosis=_NORMAL_LCDF_DIAGNOSIS),
    "brms_trunc": ModelException(hp_diagnosis=_NORMAL_LCDF_DIAGNOSIS),
    "hmm_drive_0": ModelException(hp_diagnosis=_HMM_FORWARD_DIAGNOSIS),
    "hmm_drive_1": ModelException(hp_diagnosis=_HMM_FORWARD_DIAGNOSIS),
    "hmm_gaussian": ModelException(hp_diagnosis=_HMM_FORWARD_DIAGNOSIS),
    "iohmm_reg": ModelException(hp_diagnosis=_HMM_FORWARD_DIAGNOSIS),
}

GATES: dict[str, Gate] = {
    model: exc.bench_gate
    for model, exc in EXCEPTIONS.items()
    if exc.bench_gate is not None
}

ILL_CONDITIONED: dict[str, str] = {
    model: exc.ill_conditioned
    for model, exc in EXCEPTIONS.items()
    if exc.ill_conditioned is not None
}

ILL_CONDITIONED_LP_GATE: dict[str, float] = {
    model: exc.ill_conditioned_lp_gate
    for model, exc in EXCEPTIONS.items()
    if exc.ill_conditioned_lp_gate is not None
}

MISMATCH_OUTPUTS: dict[str, Mismatch] = {
    model: exc.mismatch
    for model, exc in EXCEPTIONS.items()
    if exc.mismatch is not None
}

NOTES: dict[str, str] = {
    model: exc.corpus_note
    for model, exc in EXCEPTIONS.items()
    if exc.corpus_note is not None
}

HP_DIAGNOSIS: dict[str, str] = {
    model: exc.hp_diagnosis
    for model, exc in EXCEPTIONS.items()
    if exc.hp_diagnosis is not None
}

HP_EXCLUDED: dict[tuple[str, str, str], str] = {
    (model, point, key): reason
    for model, exc in EXCEPTIONS.items()
    for point, key, reason in exc.hp_excluded
}


def gate(model: str) -> Gate:
    return GATES.get(model, DEFAULT)


def floored_models() -> frozenset[str]:
    return frozenset(ILL_CONDITIONED) | frozenset(MISMATCH_OUTPUTS)
