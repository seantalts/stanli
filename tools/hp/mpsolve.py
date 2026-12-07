"""Roots of algebraic systems at the working precision, for algebra_solver,
solve_newton and solve_powell.

Newton's method with a Jacobian by central differences, both at mp.prec. A
step is damped by halving while it does not reduce |f|, and the iteration
stops when the step is below 2^(16 - prec) of |x| (or of 1) and |f| has
stopped falling, which is the root to the working precision. Stan's solvers
stop at their own tolerances (a function tolerance of 1e-6 by default), so
the root here is what CmdStan's solution approximates, and the distance
between the two is a method error of CmdStan, not a rounding error.

A system with several roots can make this solver and Stan's find different
ones from the same guess; a singular Jacobian at the root raises StanReject,
as Stan's solvers reject.
"""
from mpmath import matrix, mp, mpf

from mpvals import StanReject

MAX_STEPS = 200


def _norm(v):
    return mp.sqrt(mp.fsum(e * e for e in v))


def jacobian(f, x, fx=None):
    h = mpf(2) ** (-(mp.prec // 3))
    cols = []
    for j in range(len(x)):
        step = h * max(1, abs(x[j]))
        xp, xm = list(x), list(x)
        xp[j] += step
        xm[j] -= step
        fp, fm = f(xp), f(xm)
        cols.append([(a - b) / (2 * step) for a, b in zip(fp, fm)])
    return matrix([[cols[j][i] for j in range(len(x))] for i in range(len(cols[0]))])


def _accepted(x, nf, limit):
    """x if its residual |f(x)| = nf is within `limit`, and otherwise a
    refusal: the iteration stalled at a point that is not a root, such as the
    minimum of a function that has none."""
    if not nf <= limit:  # also refuses a NaN residual
        raise StanReject("the solver stopped at a point that is not a root (|f| = %s)" % mp.nstr(nf, 5))
    return x


def newton(f, guess):
    x = [mpf(e) for e in guess]
    fx = f(x)
    if len(fx) != len(x):
        raise StanReject("the system has %d equations and %d unknowns" % (len(fx), len(x)))
    tiny = mpf(2) ** (16 - mp.prec)
    nf = _norm(fx)
    # A root has a residual of rounding size, far below sqrt(eps) of the
    # size of f at the guess.
    limit = mp.sqrt(mp.eps) * max(1, nf)
    for _ in range(MAX_STEPS):
        if nf == 0:
            return x
        J = jacobian(f, x, fx)
        try:
            dx = mp.lu_solve(J, matrix([-e for e in fx]))
        except ZeroDivisionError:
            raise StanReject("singular Jacobian")
        dx = [dx[i] for i in range(len(x))]
        t = mpf(1)
        while True:
            xn = [a + t * b for a, b in zip(x, dx)]
            fn = f(xn)
            nn = _norm(fn)
            if nn < nf or t < tiny:
                break
            t /= 2
        small = _norm([t * b for b in dx]) <= tiny * max(1, _norm(x))
        if nn >= nf and small:
            return _accepted(x, nf, limit)
        x, fx, nf = xn, fn, nn
        if small:
            return _accepted(x, nf, limit)
    raise StanReject("Newton's method did not converge in %d steps" % MAX_STEPS)
