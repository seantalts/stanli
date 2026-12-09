"""Exact dense matrix products for the high-precision reference.

The interpreter holds a matrix as rows of mpf values, and its product as an
mp.fsum of mpf products for each entry. At nn_rbm1bJ100's size (a 60,000 x
785 data matrix times a 785 x 100 parameter matrix) that is 4.7e9 mpf
multiplications, and the data alone take 9 GB as mpf objects.

With numpy, this module

- keeps a large matrix of doubles from the data as a DMat, a numpy array of
  float64 that behaves as a read-only Mat and makes mpf values on demand, and
- multiplies large matrices exactly. Each row of the left factor and each
  column of the right factor is written as integers times a power of two,
  the integers are split into limbs of 8 to 40 bits that float64 holds
  exactly, and BLAS multiplies the limb matrices. The limb widths satisfy
  bits_a + bits_b + ceil(log2 K) <= 53, so every sum of K products is an
  integer below 2^53 and BLAS computes it without rounding, in any order and
  with or without FMA. The limb products are added up exactly in int64
  digits, and each entry is rounded once, to the working precision.

So the fast product is the exact product rounded once, at least as accurate
as the mp.fsum of rounded mpf products that it replaces. Without numpy, for
small matrices, for non-finite entries, or when a row spans more than
MAX_BITS bits, the callers keep the mpmath path. STANLI_HP_DENSE=0 turns the
fast path off, which the tests use to compare the two.
"""
import math
import os

from mpmath import mp, mpf
from mpmath.libmp import from_man_exp

from mpvals import Mat, Packed, RVec, Vec

# contract.evaluate forks worker processes after the parent has multiplied
# matrices. A multithreaded BLAS (Accelerate's or OpenBLAS's thread pool)
# deadlocks in a forked child, so BLAS runs on one thread; the parallelism
# comes from the processes.
for _var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
             "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

try:
    import numpy as np
except ImportError:  # the mpmath path needs nothing else
    np = None

DMAT_MIN = 1 << 16      # elements of a data matrix kept as a DMat
FAST_MIN = 1 << 15      # multiply-adds of a product that takes the fast path
MAX_BITS = 4096         # widest row or column, in bits, that the fast path takes
CHUNK = 4096            # rows of the result per block of int64 digits


def enabled():
    return np is not None and os.environ.get("STANLI_HP_DENSE", "1") != "0"


class DMat(Packed):
    """A read-only matrix of doubles backed by a float64 array. Rows and
    entries become mpf values when read. Making a DMat from anything but an
    array gives an ordinary Mat, so map1, copy and friends work unchanged."""

    def __new__(cls, arr=None):
        if np is not None and isinstance(arr, np.ndarray):
            obj = list.__new__(cls)
            obj.a = arr
            return obj
        return Mat(arr if arr is not None else [])

    def __init__(self, arr=None):
        pass

    def __len__(self):
        return self.a.shape[0]

    def __bool__(self):
        return self.a.shape[0] > 0

    def row(self, i):
        return [mpf(float(x)) for x in self.a[i]]

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self.row(k) for k in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError("DMat row out of range")
        return self.row(i)

    def __iter__(self):
        for i in range(len(self)):
            yield self.row(i)

    def __setitem__(self, i, v):
        raise TypeError("a DMat is read-only; materialize() it first")

    def ncols(self):
        return self.a.shape[1]

    def entry(self, i, j):
        return mpf(float(self.a[i, j]))

    def flat(self):
        """Column-major, as mpvals.flat orders a matrix."""
        return [mpf(float(x)) for x in self.a.T.ravel()]

    def materialize(self):
        return Mat([self.row(i) for i in range(len(self))])

    def transpose(self):
        return DMat(np.ascontiguousarray(self.a.T))


def from_data(value, rows, cols):
    """A DMat of a JSON matrix of numbers when it is large, or None."""
    if not enabled() or rows * cols < DMAT_MIN:
        return None
    try:
        a = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if a.shape != (rows, cols):
        return None
    return DMat(np.ascontiguousarray(a))


def doubles(x):
    """A float64 array of a DMat, or of a Vec, RVec or Mat whose entries are
    all doubles exactly; None otherwise."""
    if np is None:
        return None
    if isinstance(x, DMat):
        return x.a
    if isinstance(x, Mat):
        rows = [doubles_row(r) for r in x]
        if any(r is None for r in rows):
            return None
        return np.array(rows, dtype=np.float64).reshape(len(x), len(rows[0]) if rows else 0)
    if isinstance(x, (Vec, RVec)):
        r = doubles_row(x)
        return None if r is None else np.array(r, dtype=np.float64)
    return None


def doubles_row(xs):
    out = []
    for e in xs:
        f = float(e)
        if not math.isfinite(f) or mpf(f) != e:
            return None
        out.append(f)
    return out


def append_col(a, b):
    """append_col of a DMat with a matrix or vector of doubles, as a DMat;
    None if either side is not all doubles or the result is small."""
    if not enabled() or not (isinstance(a, DMat) or isinstance(b, DMat)):
        return None
    A, B = doubles(a), doubles(b)
    if A is None or B is None:
        return None
    A = A.reshape(-1, 1) if A.ndim == 1 else A
    B = B.reshape(-1, 1) if B.ndim == 1 else B
    if A.shape[0] != B.shape[0]:
        return None
    return DMat(np.ascontiguousarray(np.hstack([A, B])))


def append_row(a, b):
    if not enabled() or not (isinstance(a, DMat) or isinstance(b, DMat)):
        return None
    A, B = doubles(a), doubles(b)
    if A is None or B is None:
        return None
    A = A.reshape(1, -1) if A.ndim == 1 else A
    B = B.reshape(1, -1) if B.ndim == 1 else B
    if A.shape[1] != B.shape[1]:
        return None
    return DMat(np.ascontiguousarray(np.vstack([A, B])))


# --- exact products ---------------------------------------------------------

def _limbs_of_doubles(a, beta):
    """(limbs, e) for a float64 matrix: a[i, k] = sum_p limbs[p, i, k] *
    2^(p*beta) * 2^e[i], every limb an integer of at most beta bits with the
    entry's sign. None if a row spans more than 53 bits or is not finite."""
    if not np.all(np.isfinite(a)):
        return None
    m, ex = np.frexp(a)
    # frexp returns int32 exponents; widen them so the int64 sentinels below
    # stay in range under NumPy 2's type promotion rules.
    ex = ex.astype(np.int64)
    nz = a != 0
    mant = np.where(nz, np.ldexp(np.abs(m), 53), 0.0).astype(np.int64)
    low = np.where(nz, mant & -mant, 1)
    lowexp = ex - 53 + np.round(np.log2(low)).astype(np.int64)
    big = np.iinfo(np.int64).max
    e_lo = np.where(nz, lowexp, big).min(axis=1)
    e_hi = np.where(nz, ex, -big).max(axis=1)
    e_lo = np.where(e_lo == big, 0, e_lo)
    e_hi = np.where(e_hi == -big, 0, e_hi)
    width = int((e_hi - e_lo).max(initial=0))
    if width > 53:
        return None
    width = max(width, 1)
    ints = np.ldexp(np.abs(a), -e_lo[:, None])  # exact integers below 2^53
    n = max(1, -(-width // beta))
    sign = np.sign(a)
    limbs = np.empty((n,) + a.shape)
    base = float(2 ** beta)
    for p in range(n):
        limbs[p] = np.fmod(ints, base) * sign
        ints = np.floor(ints / base)
    return limbs, e_lo, width


def _limbs_of_mp(rows, ncols, beta):
    """The same for rows of mpf values or ints. None if an entry is not
    finite or a row spans more than MAX_BITS bits."""
    nrows = len(rows)
    e_lo = [0] * nrows
    width = 0
    parts = []
    for i, row in enumerate(rows):
        lo, hi, items = None, None, []
        for x in row:
            if isinstance(x, int):
                x = mpf(x)
            sign, man, exp, bc = x._mpf_
            if not man:
                if exp:  # inf or nan
                    return None
                items.append(None)
                continue
            items.append((sign, int(man), exp))
            lo = exp if lo is None or exp < lo else lo
            hi = exp + bc if hi is None or exp + bc > hi else hi
        if lo is not None:
            e_lo[i] = lo
            width = max(width, hi - lo)
        parts.append(items)
    if width > MAX_BITS:
        return None
    n = max(1, -(-width // beta))
    lb = beta // 8
    nbytes = n * lb
    buf = bytearray()
    signs = np.ones((nrows, ncols))
    zero = bytes(nbytes)
    for i, items in enumerate(parts):
        lo = e_lo[i]
        for k, it in enumerate(items):
            if it is None:
                buf += zero
                continue
            s, man, exp = it
            buf += (man << (exp - lo)).to_bytes(nbytes, "little")
            if s:
                signs[i, k] = -1.0
    b = np.frombuffer(bytes(buf), dtype=np.uint8).reshape(nrows, ncols, n, lb).astype(np.float64)
    weights = 256.0 ** np.arange(lb)
    limbs = np.moveaxis((b * weights).sum(axis=3), 2, 0) * signs
    return limbs, np.array(e_lo, dtype=np.int64), width


def _limbs(x, beta, by_cols=False):
    """Limbs of the rows of x, or of its columns with by_cols."""
    if isinstance(x, DMat):
        a = x.a.T if by_cols else x.a
        got = _limbs_of_doubles(np.ascontiguousarray(a), beta)
        if got is not None:
            return got
        # A row spans more than 53 bits: take the exponents one by one.
        rows = [[mpf(float(v)) for v in r] for r in a]
        return _limbs_of_mp(rows, a.shape[1], beta)
    rows = [list(r) for r in x]
    if by_cols:
        rows = [list(c) for c in zip(*rows)] if rows else []
    return _limbs_of_mp(rows, len(rows[0]) if rows else 0, beta)


def _widths(k):
    """Pairs of limb widths, multiples of 8, with a + b + ceil(log2 k) <= 53."""
    room = 53 - max(0, math.ceil(math.log2(k))) if k > 1 else 53
    out = []
    for a in range(8, room, 8):
        b = (room - a) // 8 * 8
        if b >= 8:
            out.append((a, b))
    return out


def _bits(x, by_cols=False):
    """The bits of the widest row (or column) of x, from its exponents."""
    if isinstance(x, DMat):
        key = "_wc" if by_cols else "_wr"
        if not hasattr(x, key):
            got = _limbs_of_doubles(np.ascontiguousarray(x.a.T if by_cols else x.a), 53)
            setattr(x, key, MAX_BITS if got is None else got[2])
        return getattr(x, key)
    rows = list(x)
    if by_cols:
        rows = list(zip(*rows)) if rows else []
    w = 0
    for r in rows:
        lo = hi = None
        for e in r:
            if isinstance(e, int):
                if e == 0:
                    continue
                e = mpf(e)
            sign, man, exp, bc = e._mpf_
            if not man:
                continue
            lo = exp if lo is None or exp < lo else lo
            hi = exp + bc if hi is None or exp + bc > hi else hi
        if lo is not None:
            w = max(w, hi - lo)
    return w


def product(A, B):
    """The exact product of an r x k and a k x c matrix, each entry rounded
    once to the working precision, as rows of mpf; None if the fast path does
    not apply (then the caller multiplies with mpmath)."""
    if not enabled():
        return None
    r = len(A)
    k = A.ncols() if isinstance(A, DMat) else (len(A[0]) if r else 0)
    c = B.ncols() if isinstance(B, DMat) else (len(B[0]) if len(B) else 0)
    if r * k * c < FAST_MIN or k == 0 or len(B) != k:
        return None
    wa, wb = _bits(A), _bits(B, by_cols=True)
    best = None
    for ba, bb in _widths(k):
        cost = max(1, -(-wa // ba)) * max(1, -(-wb // bb))
        if best is None or cost < best[0]:
            best = (cost, ba, bb)
    if best is None:
        return None
    _, ba, bb = best
    la = _limbs(A, ba)
    lb = _limbs(B, bb, by_cols=True)
    if la is None or lb is None:
        return None
    (LA, ea, _), (LB, eb, _) = la, lb
    LB = np.ascontiguousarray(np.swapaxes(LB, 1, 2))  # (n, k, c)
    na, nb = LA.shape[0], LB.shape[0]
    # Byte offset of each limb product, and room for the carries and sign.
    offs = [[(p * ba + q * bb) // 8 for q in range(nb)] for p in range(na)]
    ndig = (na * ba + nb * bb) // 8 + 16
    prec, rnd = mp.prec, "n"
    out = []
    for r0 in range(0, r, CHUNK):
        r1 = min(r, r0 + CHUNK)
        acc = np.zeros((ndig, r1 - r0, c), dtype=np.int64)
        for p in range(na):
            Ap = LA[p, r0:r1]
            for q in range(nb):
                acc[offs[p][q]] += (Ap @ LB[q]).astype(np.int64)
        for d in range(ndig - 1):
            carry = acc[d] >> 8
            acc[d] -= carry << 8
            acc[d + 1] += carry
        digits = np.ascontiguousarray(np.moveaxis(acc.astype(np.uint8), 0, 2))  # (rows, c, ndig)
        raw = digits.tobytes()
        step = ndig
        pos = 0
        for i in range(r0, r1):
            row = []
            ei = int(ea[i])
            for j in range(c):
                man = int.from_bytes(raw[pos:pos + step], "little", signed=True)
                pos += step
                row.append(mp.make_mpf(from_man_exp(man, ei + int(eb[j]), prec, rnd)))
            out.append(row)
    return out
