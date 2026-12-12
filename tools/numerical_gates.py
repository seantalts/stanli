"""How closely stanli must match CmdStan before the corpus benchmark times a model.

The harness compares the log density and every gradient entry at each point by
scaled error abs(a-b)/max(abs(a),abs(b),1) and requires at most 1e-9. The models
in GATES have their own limit, or have only the log density compared because
CmdStan's gradient is no reference for them. Each reason gives the numbers that
we measured.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Gate:
    limit: float
    lp_only: bool
    reason: str


DEFAULT = Gate(limit=1e-9, lp_only=False, reason="every model without its own gate")

GATES = {
    "kronecker_gp": Gate(1e-9, lp_only=True, reason=(
        "eigenvectors_sym of a covariance with eigenvalue gaps near 1e-17: against a "
        "160-digit reference CmdStan's d/d var1 is -27.2 where the truth is -11.44")),
    "stanguide_ode_adjoint": Gate(1e-9, lp_only=True, reason=(
        "the adjoint ODE solve runs at the guide's 1e-6 tolerances (MISMATCH_OUTPUTS in "
        "tools/verify_refs.py), so gradient entries 1, 2 and 5 differ from CmdStan by up "
        "to 4.0e-5; the log density agrees to 1e-14")),
    "examplemodels_gp_fit_multi_output": Gate(3e-7, lp_only=True, reason=(
        "it factors a covariance with condition number 5.6e10: after a 1-ULP nudge of the "
        "inputs, CmdStan's gradient moves by up to 3.9e-5 and its log density by up to 1.6e-8, "
        "and stanli's log density moves by up to 7.2e-8; stanli and CmdStan differ by up to "
        "2.3e-5 in the gradient and 7.7e-8 in the log density")),
    "nn_rbm1bJ100": Gate(1e-8, lp_only=False, reason=(
        "at the fixed points each gradient entry is a sum over 60,000 rows that cancel: after "
        "a 1-ULP nudge of the inputs, CmdStan's gradient moves by up to 2.1e-9, and stanli "
        "and CmdStan differ by up to 2.2e-9")),
    "epinow2_estimate_secondary": Gate(2e-7, lp_only=False, reason=(
        "at points 3 and 7 the reporting overdispersion parameter gives phi = 7.17e6 and "
        "6.28e6 in neg_binomial_2_lpmf, where d(phi)/d(theta[3]) = -2*phi (~ -1.4e7) amplifies "
        "1-ULP digamma/log differences to ~1e-7: against a 60-digit mpmath reference, stanli's "
        "grad[3] error is 2.29e-7 at pt 3 and 2.41e-8 at pt 7 vs CmdStan's 2.81e-7 and 1.01e-7 "
        "(stanli is strictly closer at both points; lp agrees to 4.1e-14 and grad[0..2] to 5.4e-13)")),
}


def gate(model):
    return GATES.get(model, DEFAULT)
