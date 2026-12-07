"""The default tier's numerical contract (TESTING.md#the-default-tier), as code.

An engine's value y of a log density, a gradient entry, a directional
derivative or an output passes against its 80-digit reference t when

    |y - t| <= max(K * U * S, |c - t|)    or    |y - c| <= 10 * ulp(c)

where U = 2^-53, K = 20, c is CmdStan's value where one is recorded, and

    S = max(|t|, min(A, KAPPA_CAP * B), F),   B = max(|t|, F).

A is the value's absolute condition scale (condition_scale below) and F its
floor: 0 for the log density and outputs, the largest reference gradient
entry for a gradient entry, and the 2-norm of CmdStan's gradient for a
directional derivative along a unit vector. If S is 0 (t is exactly 0 and
nothing is sensitive), y must be within K subnormal steps of 0.

With A = 0 the bound is K * U * |t| = 20 * 2^-53 * |t|, between 10 and 20
ULP of t: the strict tier's 10 ULP, measured from the true value.

The second clause nests the strict tier in this one: a finite CmdStan value c
that y is within STRICT_ULPS ULP of (the strict rule, measured from c) always
passes, as `cmdstan`, even when c is itself farther from t than K * U * S.
Without it, t = 1000, c = t * (1 + 25 U) and y = c + 8 ULP would fail a
value that the strict tier accepts. The price of the nesting is that a y
that matches CmdStan passes even where t is wrong, so the checks on the
oracle itself (--dps-check and the 80-digit tests) carry that risk.

A value whose A exceeds KAPPA_CAP * B is ill-conditioned: the bound would be
looser than the corpus benchmark's 1e-9 gate (K * U * KAPPA_CAP = 1.2e-9),
so it is capped there, and a value that passes only with the uncapped A is
reported as `ill_conditioned`, which needs a named exception as the
ILL_CONDITIONED list of tools/verify_refs.py and the gates of
tools/numerical_gates.py do today.

A, S and every floor come from the 80-digit reference and from CmdStan,
never from the engine under test, so a wrong value cannot widen its own
bound.
"""
import math
import random
from fractions import Fraction

U = 2.0 ** -53
K = 20
KAPPA_CAP = 2 ** 19
STRICT_ULPS = 10
SUBNORMAL = 2.0 ** -1074

VERDICTS = ("pass", "cmdstan", "method", "ill_conditioned", "fail")


def to_fraction(x):
    """The exact value of a float, int, Fraction, mpf or 80-digit string, or
    None if it is not finite."""
    if x is None:
        return None
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        return Fraction(x) if math.isfinite(x) else None
    if isinstance(x, str):
        from decimal import Decimal
        d = Decimal(x)
        return Fraction(d) if d.is_finite() else None
    mpf_ = getattr(x, "_mpf_", None)
    if mpf_ is not None:
        sign, man, exp, _ = mpf_
        if not man:
            return None if exp else Fraction(0)  # mpmath codes inf and nan with man 0
        v = Fraction(int(man)) * (Fraction(2) ** int(exp))
        return -v if sign else v
    raise TypeError("cannot read %r exactly" % (x,))


def _cls(x):
    """'finite', 'nan', '+inf' or '-inf' of a float, mpf or string."""
    f = float(x)
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "+inf" if f > 0 else "-inf"
    return "finite"


def scale(t, A, floor):
    """S of the gate, and whether A was capped."""
    b = max(abs(float(t)), floor)
    if A <= KAPPA_CAP * b:
        return max(b, A), False
    return max(b, KAPPA_CAP * b), True


def check(y, t, A=0.0, floor=0.0, cmdstan=None, method=False):
    """The verdict of value y against reference t. Returns a dict with the
    verdict, the error |y - t|, the bound K*U*S, the error in units of U*S
    (`ratio`, so a value passes the bound when ratio <= K) and the condition
    number A / max(|t|, floor) (`kappa`).

    With method, the value went through a function that approximates by
    design (an ODE or algebraic solver, integrate_1d, wiener_lpdf's series),
    and CmdStan's error there is mostly that method's error, not rounding.
    Such a value passes as `cmdstan` within |c - t| + K*U*S, CmdStan's error
    plus the rounding bound; without a CmdStan value it is `method`, which
    the rounding gate cannot score."""
    out = {"A": float(A), "floor": float(floor)}
    if y is None:
        return dict(out, verdict="fail", reason="no value")
    cy, ct = _cls(y), _cls(t)
    if cy != "finite" or ct != "finite":
        ok = cy == ct
        return dict(out, verdict="pass" if ok else "fail", err=0.0 if ok else math.inf,
                    reason="non-finite")
    tf, yf = to_fraction(t), to_fraction(y)
    err = float(abs(yf - tf))
    S, capped = scale(t, A, floor)
    tol = K * U * S if S > 0 else K * SUBNORMAL
    b = max(abs(float(t)), floor)
    out.update(err=err, bound=tol, ratio=(err / (U * S)) if S > 0 else err / SUBNORMAL,
               kappa=(float(A) / b) if b > 0 else (math.inf if A > 0 else 0.0),
               capped=capped)
    if err <= tol:
        return dict(out, verdict="pass")
    if cmdstan is not None and _cls(cmdstan) == "finite":
        # The strict tier is nested in this one: within 10 ULP of CmdStan.
        sdist = abs(yf - to_fraction(cmdstan))
        if sdist <= STRICT_ULPS * Fraction(math.ulp(float(cmdstan))):
            return dict(out, verdict="cmdstan", reason="strict",
                        cmdstan_err=float(abs(to_fraction(cmdstan) - tf)))
        cerr = float(abs(to_fraction(cmdstan) - tf))
        out["cmdstan_err"] = cerr
        if err <= (cerr + tol if method else cerr):
            return dict(out, verdict="cmdstan")
    elif method:
        return dict(out, verdict="method")
    if capped and math.isfinite(A) and err <= K * U * A:
        return dict(out, verdict="ill_conditioned")
    return dict(out, verdict="fail")


def worst(verdicts):
    """The worst of several verdicts, in the order of VERDICTS."""
    return max(verdicts, key=VERDICTS.index) if verdicts else "pass"


def summarize(checks):
    """{verdict: count}, the worst verdict and the largest ratio of a list of
    checks."""
    counts = {}
    for c in checks:
        counts[c["verdict"]] = counts.get(c["verdict"], 0) + 1
    ratios = [c["ratio"] for c in checks if "ratio" in c]
    return {"counts": counts, "worst": worst([c["verdict"] for c in checks]),
            "max_ratio": max(ratios) if ratios else 0.0,
            "max_kappa": max([c.get("kappa", 0.0) for c in checks] or [0.0])}


# --- the condition scale ----------------------------------------------------

def term_scale(terms):
    """A of a log density: the sum of the magnitudes of the terms that make
    up the target. Adding n terms in any order has an error of at most about
    (n-1) * U * sum|term|, so this is the condition scale of the summation
    that reordering, vectorizing or splitting the target changes."""
    return float(sum(abs(t) for t in terms))


def term_derivative_scale(terms_plus, terms_minus, h):
    """A of a derivative by central differences of the target's terms:
    sum_k |d term_k| over the terms, so that A bounds the rounding of the
    sum that reverse mode accumulates for the gradient entry. None if the
    two evaluations recorded different numbers of terms (a branch moved)."""
    if terms_plus is None or terms_minus is None or len(terms_plus) != len(terms_minus):
        return None
    return float(sum(abs(p - m) for p, m in zip(terms_plus, terms_minus)) / (2 * h))


def nudge(theta, seed):
    """theta with each coordinate moved by one ULP up or down, the direction
    from a seeded Rademacher draw; a coordinate at 0 moves by U. This is the
    1-ULP input nudge that the reasons in tools/numerical_gates.py measure."""
    rng = random.Random(seed)
    out = []
    for x in theta:
        x = float(x)
        up = rng.random() < 0.5
        if x == 0.0:
            out.append(U if up else -U)
        else:
            out.append(math.nextafter(x, math.inf if up else -math.inf))
    return out


def nudge_scale(value, nudged_values):
    """A from 1-ULP nudges: max |value(nudged) - value| / U."""
    diffs = [abs(float(v - value)) for v in nudged_values]
    return max(diffs) / U if diffs else 0.0


# --- evaluation points -------------------------------------------------------

def _mix(i):
    """stanli_check's splitmix64 hash of index i, as a double in [0, 1)
    (check_point in tests/cross_path.hpp)."""
    m = (1 << 64) - 1
    z = (i + 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    z ^= z >> 31
    return float(z >> 11) * 2.0 ** -53


def point_value(i, variant):
    """Coordinate i of stanli_check's point `variant` (check_point in
    tests/cross_path.hpp): 0 to 2 are the recorded CmdStan points, 3 and 4
    are stanli_check's extra variants."""
    if variant == 1:
        return 0.02 * float((i % 5) - 2)
    if variant == 2:
        return 0.0
    if variant in (3, 4):
        u = _mix(i)
        return -1.5 + 3.0 * u if variant == 3 else 0.1 + 0.8 * u
    return 0.1 + 0.05 * float(i % 7) - 0.15 * float(i % 3)


NEAR_DELTA = 1e-3
NEAR_COUNT = 3
TAIL_SCALES = (4.0, 8.0)

PROFILES = {
    "default": ["0", "1", "2"],
    "extended": ["0", "1", "2", "3", "4"],
    "near-mode": ["near%d" % m for m in range(NEAR_COUNT)],
    "tail": ["tail%g" % s for s in TAIL_SCALES],
}
PROFILES["all"] = PROFILES["extended"] + PROFILES["near-mode"] + PROFILES["tail"]


def profile_points(spec):
    """The point names of a comma-separated list of profiles and names."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        for name in PROFILES.get(part, [part]):
            if name not in out:
                out.append(name)
    return out


def theta_of(name, n, center=None, model=""):
    """The unconstrained point `name` as a list of n doubles.

    - "0" to "4": stanli_check's points (point_value).
    - "nearM": the centre plus 1e-3 times a Rademacher vector seeded by
      "MODEL:nearM". The centre is --center (a posterior mode or draw on the
      unconstrained scale) or, without one, point 2 (zero), which is a
      reference point and not a mode.
    - "tailS": S times point 3's coordinates over 1.5, so each coordinate is
      in [-S, S): large unconstrained values, which put scales and
      probabilities far into their tails.
    """
    if name.isdigit():
        return [point_value(i, int(name)) for i in range(n)]
    if name.startswith("near"):
        base = list(center) if center is not None else [0.0] * n
        if len(base) != n:
            raise ValueError("--center has %d values, the model %d" % (len(base), n))
        rng = random.Random("%s:%s" % (model, name))
        return [float(b) + (NEAR_DELTA if rng.random() < 0.5 else -NEAR_DELTA) for b in base]
    if name.startswith("tail"):
        s = float(name[4:])
        return [s * point_value(i, 3) / 1.5 for i in range(n)]
    raise ValueError("unknown point " + name)


def coordinate_sample(model, point, n, k):
    """k distinct 0-based coordinates drawn with the seed "MODEL:POINT:coords"."""
    if k <= 0:
        return []
    rng = random.Random("%s:%s:coords" % (model, point))
    return sorted(rng.sample(range(n), min(k, n)))


# --- evaluations, in parallel ------------------------------------------------

_WORK = {}


def _eval(task):
    from mpmath import mpf
    from mpvals import StanReject
    it = _WORK["it"]
    theta = [mpf(x) if not hasattr(x, "_mpf_") else x for x in task]
    try:
        lp = it.logp(theta, record=True)
        return lp, list(it.terms)
    except (StanReject, ArithmeticError, ValueError):
        # The model rejects this point, or a function leaves its domain.
        return mpf("nan"), None


def evaluate(it, thetas, jobs=1):
    """[(lp, terms)] at each point of thetas, with jobs processes forked
    from this one so that they share its prepared data."""
    _WORK["it"] = it
    if jobs <= 1 or len(thetas) <= 1:
        return [_eval(t) for t in thetas]
    import multiprocessing as mpc
    ctx = mpc.get_context("fork")
    with ctx.Pool(min(jobs, len(thetas))) as pool:
        return pool.map(_eval, thetas, chunksize=1)


def fd_gradient(it, theta, h, coords, jobs=1):
    """Central differences of the log density along each 0-based coordinate in
    coords, with the condition scale of each from the target's terms:
    {coord: (derivative, A or None)}. A coordinate where one side is not
    finite uses a one-sided difference, as Interp.grad_fd does."""
    tasks = []
    for j in coords:
        tp, tm = list(theta), list(theta)
        tp[j] += h
        tm[j] -= h
        tasks += [tp, tm]
    res = evaluate(it, tasks, jobs)
    out = {}
    f0 = None
    from mpmath import mp
    for k, j in enumerate(coords):
        (fp, tp_), (fm, tm_) = res[2 * k], res[2 * k + 1]
        if mp.isfinite(fp) and mp.isfinite(fm):
            out[j] = ((fp - fm) / (2 * h), term_derivative_scale(tp_, tm_, h))
            continue
        if f0 is None:
            f0 = it.logp(list(theta))
        if mp.isfinite(fp):
            out[j] = ((fp - f0) / h, None)
        elif mp.isfinite(fm):
            out[j] = ((f0 - fm) / h, None)
        else:
            out[j] = ((fp - fm) / (2 * h), None)
    return out


def directional(it, theta, h, vecs, jobs=1):
    """[(derivative, A or None)] along each unit vector in vecs."""
    from mpmath import mpf
    tasks = []
    for v in vecs:
        tasks.append([t + h * mpf(c) for t, c in zip(theta, v)])
        tasks.append([t - h * mpf(c) for t, c in zip(theta, v)])
    res = evaluate(it, tasks, jobs)
    out = []
    for k in range(len(vecs)):
        (fp, tp_), (fm, tm_) = res[2 * k], res[2 * k + 1]
        out.append(((fp - fm) / (2 * h), term_derivative_scale(tp_, tm_, h)))
    return out
