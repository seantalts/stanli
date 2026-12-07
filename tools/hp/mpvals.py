import math
from mpmath import mp, mpf


class Vec(list):
    pass


class RVec(list):
    pass


class Mat(list):
    pass


class Packed(Mat):
    """A read-only matrix kept outside the list (mpdense.DMat). It makes its
    rows on demand and has flat(), transpose(), ncols() and entry(i, j)."""


class Unsupported(Exception):
    pass


class StanReject(Exception):
    pass


# The individual terms of each density call, while an interpreter records
# them (TERM_LOG[0] is then a list). tools/hp/contract.py turns them into the
# condition scale of the log density and of each gradient entry.
TERM_LOG = [None]


def term_sum(terms):
    """The sum of a density's terms, which it also records when a log is on."""
    log = TERM_LOG[0]
    if log is not None:
        log.extend(terms)
    return mp.fsum(terms)


def is_real(x):
    return isinstance(x, mpf) or isinstance(x, float)


def is_scalar(x):
    return not isinstance(x, list)


def copy(x):
    if isinstance(x, Packed):
        return x
    if isinstance(x, list):
        return type(x)(copy(e) for e in x)
    return x


def to_real(x):
    if isinstance(x, list):
        return type(x)(to_real(e) for e in x)
    if isinstance(x, bool):
        return mpf(int(x))
    return mpf(x) if not isinstance(x, mpf) else x


def flat(x):
    if isinstance(x, Packed):
        return x.flat()
    if isinstance(x, Mat):
        r = len(x)
        c = len(x[0]) if r else 0
        return [x[i][j] for j in range(c) for i in range(r)]
    if isinstance(x, list):
        out = []
        for e in x:
            out.extend(flat(e) if isinstance(e, list) else [e])
        return out
    return [x]


def map1(f, x):
    if isinstance(x, list):
        return type(x)(map1(f, e) for e in x)
    return f(x)


def map2(f, a, b):
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise StanReject("size mismatch")
        return type(a)(map2(f, x, y) for x, y in zip(a, b))
    if isinstance(a, list):
        return type(a)(map2(f, x, b) for x in a)
    if isinstance(b, list):
        return type(b)(map2(f, a, y) for y in b)
    return f(a, b)


def mat_cols(m):
    if isinstance(m, Packed):
        return m.ncols()
    return len(m[0]) if len(m) else 0


def transpose(x):
    if isinstance(x, Vec):
        return RVec(x)
    if isinstance(x, RVec):
        return Vec(x)
    if isinstance(x, Packed):
        return x.transpose()
    if isinstance(x, Mat):
        r = len(x)
        c = mat_cols(x)
        return Mat([[x[i][j] for i in range(r)] for j in range(c)]) if c else Mat()
    raise Unsupported("transpose")


def matmul(a, b):
    if is_scalar(a) or is_scalar(b):
        return map2(lambda p, q: p * q, a, b)
    fast = _dense(a, b)
    if fast is not None:
        return fast
    if isinstance(a, RVec) and isinstance(b, Vec):
        return mp.fsum(p * q for p, q in zip(a, b))
    if isinstance(a, Vec) and isinstance(b, RVec):
        return Mat([[p * q for q in b] for p in a])
    if isinstance(a, Mat) and isinstance(b, Vec):
        return Vec([mp.fsum(p * q for p, q in zip(row, b)) for row in a])
    if isinstance(a, RVec) and isinstance(b, Mat):
        c = mat_cols(b)
        return RVec([mp.fsum(a[k] * b[k][j] for k in range(len(a))) for j in range(c)])
    if isinstance(a, Mat) and isinstance(b, Mat):
        c = mat_cols(b)
        n = len(b)
        return Mat([[mp.fsum(row[k] * b[k][j] for k in range(n)) for j in range(c)]
                    for row in a])
    raise Unsupported("matmul %s %s" % (type(a).__name__, type(b).__name__))


def _dense(a, b):
    """The exact product of mpdense for large Mat x Mat and Mat x Vec, or None."""
    import mpdense
    if not mpdense.enabled() or not isinstance(a, Mat):
        return None
    if isinstance(b, Vec):
        rows = mpdense.product(a, Mat([[e] for e in b]))
        return None if rows is None else Vec([r[0] for r in rows])
    if isinstance(b, Mat):
        rows = mpdense.product(a, b)
        return None if rows is None else Mat(rows)
    return None
