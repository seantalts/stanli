import collections
import itertools
import json
import math
import sys

from mpmath import matrix, mp, mpf

import mpdens
import mpdense
import mptrans
from mpfun import F, divide, minus, plus
from mpvals import (TERM_LOG, Mat, Packed, RVec, StanReject, Unsupported, Vec, copy, flat, is_scalar, map1,
                    map2, mat_cols, matmul, to_real, transpose)
from portable_mir import UnsizedView


class Return(Exception):
    def __init__(self, v):
        self.v = v


class Break(Exception):
    pass


class Continue(Exception):
    pass


class Draw(Exception):
    """Raised by an `_rng` call, and by reading a variable that holds one."""

    def __init__(self, fn):
        self.fn = fn


class Drawn:
    """The value of a variable that depends on the draw of `fn`."""

    def __init__(self, fn):
        self.fn = fn


Row = collections.namedtuple("Row", "columns refused stopped")


def columns(name, val):
    """[(column, value)] of one variable in Stan's column-major order, the
    first index varying fastest, as CmdStan names the output."""
    dims = []
    t = val
    while isinstance(t, list):
        dims.append(len(t))
        if not t:
            break
        t = t[0]
    out = []
    for rev in itertools.product(*[range(d) for d in reversed(dims)]):
        ix = rev[::-1]
        x = val
        for i in ix:
            x = x[i]
        out.append((".".join([name] + [str(i + 1) for i in ix]), x))
    return out


def ty_of(n):
    return n.unsized


def ad_of(n):
    return not n.data_only


def jflat(x, want_int):
    if isinstance(x, list):
        dims = []
        t = x
        while isinstance(t, list):
            dims.append(len(t))
            if not t:
                break
            t = t[0]
        total = 1
        for d in dims:
            total *= d
        out = [None] * total
        stride = [1]
        for d in dims[:-1]:
            stride.append(stride[-1] * d)

        def go(node, depth, off):
            if depth == len(dims):
                out[off] = node
                return
            for i, e in enumerate(node):
                go(e, depth + 1, off + i * stride[depth])
        if total:
            go(x, 0, 0)
        vals = out
    else:
        vals = [x]
    res = []
    for e in vals:
        if isinstance(e, str):
            e = {"Inf": math.inf, "-Inf": -math.inf, "NaN": math.nan, "inf": math.inf,
                 "-inf": -math.inf, "nan": math.nan}[e]
        if want_int:
            res.append(int(e))
        else:
            res.append(mpf(e))
    return res


def sel(idx, n):
    k = idx[0]
    if k == "S":
        return idx[1]
    if k == "A":
        return list(range(1, n + 1))
    if k == "U":
        return list(range(idx[1], n + 1))
    if k == "D":
        return list(range(1, idx[1] + 1))
    if k == "B":
        return list(range(idx[1], idx[2] + 1))
    if k == "M":
        return list(idx[1])
    raise Unsupported("index " + k)


def get_idx(base, idxs):
    if not idxs:
        return base
    if isinstance(base, Packed):
        # Make only the rows (or the entry) that the index reads.
        rs = sel(idxs[0], len(base))
        if len(idxs) == 2 and isinstance(rs, int):
            cs = sel(idxs[1], base.ncols())
            if isinstance(cs, int):
                if not (1 <= rs <= len(base) and 1 <= cs <= base.ncols()):
                    raise StanReject("index out of range")
                return base.entry(rs - 1, cs - 1)
        if isinstance(rs, int):
            if not 1 <= rs <= len(base):
                raise StanReject("index out of range")
            return get_idx(Mat([base[rs - 1]]), [("S", 1)] + list(idxs[1:]))
        return get_idx(Mat([base[r - 1] for r in rs]), [("A",)] + list(idxs[1:]))
    if isinstance(base, Mat):
        rs = sel(idxs[0], len(base))
        if len(idxs) == 1:
            if isinstance(rs, int):
                return RVec(base[rs - 1])
            return Mat([list(base[r - 1]) for r in rs])
        cs = sel(idxs[1], mat_cols(base))
        if isinstance(rs, int) and isinstance(cs, int):
            return base[rs - 1][cs - 1]
        if isinstance(rs, int):
            return RVec([base[rs - 1][c - 1] for c in cs])
        if isinstance(cs, int):
            return Vec([base[r - 1][cs - 1] for r in rs])
        return Mat([[base[r - 1][c - 1] for c in cs] for r in rs])
    s = sel(idxs[0], len(base))
    if isinstance(s, int):
        if s < 1 or s > len(base):
            raise StanReject("index out of range")
        return get_idx(base[s - 1], idxs[1:])
    return type(base)(get_idx(base[k - 1], idxs[1:]) for k in s)


def set_idx(base, idxs, val):
    if not idxs:
        return copy(val)
    if isinstance(base, Packed):
        base = base.materialize()
    if isinstance(base, Mat):
        rs = sel(idxs[0], len(base))
        if len(idxs) == 1:
            if isinstance(rs, int):
                base[rs - 1] = list(val)
            else:
                for r, row in zip(rs, val):
                    base[r - 1] = list(row)
            return base
        cs = sel(idxs[1], mat_cols(base))
        if isinstance(rs, int) and isinstance(cs, int):
            base[rs - 1][cs - 1] = val
        elif isinstance(rs, int):
            for c, v in zip(cs, val):
                base[rs - 1][c - 1] = v
        elif isinstance(cs, int):
            for r, v in zip(rs, val):
                base[r - 1][cs - 1] = v
        else:
            for r, row in zip(rs, val):
                for c, v in zip(cs, row):
                    base[r - 1][c - 1] = v
        return base
    s = sel(idxs[0], len(base))
    if isinstance(s, int):
        if s < 1 or s > len(base):
            raise StanReject("index out of range")
        base[s - 1] = set_idx(base[s - 1], idxs[1:], val)
    else:
        for k, v in zip(s, val):
            base[k - 1] = set_idx(base[k - 1], idxs[1:], v)
    return base


def promote(v, view):
    if view.leaf in ("Real", "Vector", "RowVector", "Matrix"):
        return to_real(v)
    return v


def nan_fill(x):
    if isinstance(x, list):
        return type(x)(nan_fill(e) for e in x)
    return mpf("nan")


class Interp:
    def __init__(self, mir, data):
        self.mir = mir
        self.data = data
        self.funcs = {}
        self.bodies = {}
        self.target = mpf(0)
        self.theta = None
        self.pos = 0
        self.dyn = [True]
        self.frames = [{}]
        self.cache = {}
        self.terms = None
        self._mark = 0
        # Functions that approximate by design (solvers, quadrature, ODEs,
        # wiener's series) that an evaluation has called: their values carry
        # CmdStan's method error (contract.check's `method`).
        self.methods = set()
        for fd in mir.fun_defs:
            self.funcs.setdefault(fd.name, []).append(fd)
        self.env = {}
        for s in mir.prepare_data:
            self.stmt(s)(self.env)

    def logp(self, theta, record=False):
        """The log density at unconstrained theta. With record, self.terms
        holds afterwards the terms that make up the target, in program
        order: each term of a density whose value went straight into the
        target, and otherwise each increment as one term (see add_target)."""
        self.theta = theta
        self.pos = 0
        self.target = mpf(0)
        self.terms = [] if record else None
        self._mark = 0
        TERM_LOG[0] = self.terms
        env = dict(self.env)
        try:
            for s in self.mir.log_prob:
                self.stmt(s)(env)
        finally:
            TERM_LOG[0] = None
            if self.terms is not None:
                del self.terms[self._mark:]
        if self.pos != len(theta):
            raise RuntimeError("consumed %d of %d unconstrained" % (self.pos, len(theta)))
        return self.target

    def add_target(self, v):
        """target += v. While recording, keep the density terms logged since
        the last increment if they add up to v, and otherwise replace them
        by v itself, so that the terms always sum to the target."""
        self.target += v
        log = self.terms
        if log is None:
            return
        new = log[self._mark:]
        if not (new and _sums_to(new, v)):
            del log[self._mark:]
            log.append(mpf(v))
        self._mark = len(log)

    def write_array(self, theta):
        """The write_array row at unconstrained theta: its transformed
        parameters and generated quantities as well as the parameters.

        A variable whose value depends on an `_rng` call is left out of
        `columns` and named in `refused` with that function. Any statement
        other than an assignment that depends on one, such as a branch
        condition, ends the run, and `stopped` names the function; later
        variables are then missing."""
        self.theta = theta
        self.pos = 0
        self.target = mpf(0)
        self.terms = None
        self.row, self.refused, stopped = [], {}, None
        env = dict(self.env)
        env["emit_transformed_parameters__"] = 1
        env["emit_generated_quantities__"] = 1
        try:
            for s in self.mir.generate_quantities:
                self.stmt(s)(env)
        except Return:
            pass
        except Draw as d:
            stopped = d.fn
        if stopped is None and self.pos != len(theta):
            raise RuntimeError("consumed %d of %d unconstrained" % (self.pos, len(theta)))
        row = Row(self.row, self.refused, stopped)
        self.row = self.refused = None
        return row

    def nparams(self):
        saved = self.theta
        self.theta = None
        self.count_mode = True
        env = dict(self.env)
        self.pos = 0
        self.target = mpf(0)
        self.terms = None
        self.theta = _Zeros()
        try:
            for s in self.mir.log_prob:
                self.stmt(s)(env)
        except (ArithmeticError, ValueError, StanReject):
            pass
        n = self.pos
        self.theta = saved
        return n

    def grad_fd(self, theta, h=None):
        mp_dps = mp.dps
        h = h if h is not None else mpf(10) ** (-(mp_dps // 3))
        f0 = None
        g = []
        for i in range(len(theta)):
            t = list(theta)
            t[i] = theta[i] + h
            fp = self.logp(t)
            t[i] = theta[i] - h
            fm = self.logp(t)
            if not (mp.isfinite(fp) and mp.isfinite(fm)):
                if f0 is None:
                    f0 = self.logp(theta)
                if mp.isfinite(fp):
                    g.append((fp - f0) / h)
                    continue
                if mp.isfinite(fm):
                    g.append((f0 - fm) / h)
                    continue
            g.append((fp - fm) / (2 * h))
        return g

    def stmt(self, node):
        key = id(node)
        c = self.cache.get(key)
        if c is None:
            c = self._stmt(node)
            self.cache[key] = c
        return c

    def expr(self, node):
        key = id(node)
        c = self.cache.get(key)
        if c is None:
            c = self._expr(node)
            self.cache[key] = c
        return c

    def idx(self, i):
        k = i.kind
        if k == "IndexSingle":
            e = self.expr(i.args[0])
            return lambda env: ("S", e(env)) if not isinstance(e(env), list) else ("M", e(env))
        if k == "IndexAll":
            return lambda env: ("A",)
        if k == "IndexUpfrom":
            e = self.expr(i.args[0])
            return lambda env: ("U", e(env))
        if k == "IndexBetween":
            a, b = self.expr(i.args[0]), self.expr(i.args[1])
            return lambda env: ("B", a(env), b(env))
        if k == "IndexMulti":
            e = self.expr(i.args[0])
            return lambda env: ("M", e(env))
        raise Unsupported("index kind " + k)

    def _expr_core(self, node):
        k = node.kind
        if k == "Var":
            name = node.name

            def var(env):
                try:
                    x = env[name]
                except KeyError:
                    raise RuntimeError("unbound " + name)
                if isinstance(x, Drawn):
                    raise Draw(x.fn)
                return x
            return var
        if k == "LitInt":
            v = node.lit_i
            return lambda env: v
        if k == "LitReal":
            v = mpf(node.lit_s) if node.lit_s else mpf(node.lit_f)
            return lambda env: v
        if k == "LitStr":
            v = node.lit_s
            return lambda env: v
        if k == "EAnd":
            a, b = self.expr(node.args[0]), self.expr(node.args[1])
            return lambda env: int(bool(a(env)) and bool(b(env)))
        if k == "EOr":
            a, b = self.expr(node.args[0]), self.expr(node.args[1])
            return lambda env: int(bool(a(env)) or bool(b(env)))
        if k == "TernaryIf":
            c, a, b = self.expr(node.args[0]), self.expr(node.args[1]), self.expr(node.args[2])
            return lambda env: a(env) if c(env) else b(env)
        if k == "Indexed":
            e = self.expr(node.args[0])
            idxs = [self.idx(i) for i in node.args[1:]]
            return lambda env: get_idx(e(env), [f(env) for f in idxs])
        if k == "FunApp":
            return self.funapp(node)
        raise Unsupported("expr " + k)

    def _expr(self, node):
        inner = self._expr_core(node)
        if node.promoted:
            view = node.unsized
            return lambda env: promote(inner(env), view)
        return inner

    def ad(self, node):
        """Whether `node` is an autodiff value at run time, as Stan's
        template types decide it: inside a function, a formal is autodiff
        only if its argument was, and any other variable only if some
        argument was."""
        if not ad_of(node):
            return lambda: False
        names = []

        def walk(n):
            if n.data_only:
                return
            if n.kind == "Var":
                names.append(n.name)
                return
            for arg in n.args:
                walk(arg)
        walk(node)
        frames, dyn = self.frames, self.dyn
        if not names:
            return lambda: dyn[-1]
        return lambda: any(frames[-1].get(nm, dyn[-1]) for nm in names)

    def funapp(self, node):
        kind = node.fn_lib
        name = node.name
        args = node.args
        ev = [self.expr(a) for a in args]
        if kind == "Internal":
            return self.internal(node, args, ev)
        if kind == "UserDefined":
            return self.user_call(name, args, ev)
        if name in ("reduce_sum", "reduce_sum_static") and args[0].kind == "Var":
            sl = ev[1]
            ev2 = [sl, lambda env: 1, lambda env: len(sl(env))] + ev[3:]
            flags2 = [self.ad(args[1]), lambda: False, lambda: False] + [self.ad(a) for a in args[3:]]
            return self.user_call(args[0].name, None, ev2, flags2)
        if name in METHOD_FUNCTIONS:
            inner = self._funapp_method(name, args, ev)
            methods = self.methods

            def marked(env):
                methods.add(name)
                return inner(env)
            return marked
        return self._funapp_rest(node, name, args, ev)

    def _funapp_method(self, name, args, ev):
        if args[0].kind != "Var":
            raise Unsupported("fn " + name)
        udf = args[0].name
        if name in SOLVERS:
            return self.solver(name, udf, ev[1:])
        if name in QUADRATURES:
            return self.integrate_1d(name, udf, ev[1:])
        return self.ode(name, udf, ev[1:])

    def _funapp_rest(self, node, name, args, ev):
        if name == "map_rect" and args[0].kind == "Var":
            return self.map_rect(args[0].name, ev[1:])
        flags = [self.ad(a) for a in args]
        if node.fn_suffix in ("Lpdf", "Lpmf"):
            base = name
            for s in ("_lpdf", "_lpmf", "_lupdf", "_lupmf"):
                if base.endswith(s):
                    base = base[: -len(s)]
            return self.density(base, ev, flags, node.fn_propto)
        if name.endswith("__"):
            return self.operator(name, ev)
        if name.endswith(("_lpdf", "_lpmf", "_lupdf", "_lupmf")):
            base = name.rsplit("_", 1)[0]
            return self.density(base, ev, flags, node.fn_propto)
        if name.endswith(("_lcdf", "_lccdf", "_cdf")):
            return self.cdf(name, ev)
        f = F.get(name)
        if f is None and name.endswith("_rng"):
            def draw(env):
                raise Draw(name)
            return draw
        if f is None:
            raise Unsupported("fn " + name)
        if ty_of(node) == UnsizedView(0, "Int"):
            # An int-valued call (the sum of an empty int array, say) can
            # come back as an mpf when the value alone does not show its type.
            def int_call(env):
                r = f(*[e(env) for e in ev])
                return r if isinstance(r, int) else int(r)
            return int_call
        return lambda env: f(*[e(env) for e in ev])

    def call_with(self, udf, values):
        """Call the user function udf with the given values as arguments."""
        ev = [(lambda env, x=x: x) for x in values]
        flags = [(lambda: True) for _ in values]
        return self.user_call(udf, None, ev, flags)({})

    def solver(self, name, udf, ev):
        """algebra_solver, solve_newton and solve_powell: the root of the
        system near the guess, by Newton's method at the working precision
        (mpsolve.newton). Stan's solvers stop at their tolerances; this one
        stops when the root is exact to the working precision, so it is the
        true root that CmdStan approximates."""
        import mpsolve
        legacy = name.startswith("algebra_solver")
        ntail = 0
        if legacy:
            ntail = max(0, len(ev) - 4)  # rel_tol, f_tol, max_steps
        elif name.endswith("_tol"):
            ntail = 3  # scaling_step or rel_tol, f_tol, max_steps
        guess_e = ev[0]
        if name.endswith("_tol"):
            rest = ev[4:]
        else:
            rest = ev[1:len(ev) - ntail] if ntail else ev[1:]

        def run(env):
            guess = Vec(to_real(guess_e(env)))
            extra = [r(env) for r in rest]

            def f(x):
                return flat(self.call_with(udf, [Vec(x)] + extra))
            return Vec(mpsolve.newton(f, list(guess)))
        return run

    def integrate_1d(self, name, udf, ev):
        """integrate_1d(f, a, b, theta, x_r, x_i[, rel_tol]) and the variadic
        integrate_1d_double_exponential and integrate_1d_gauss_kronrod
        (f, a, b, [rel_tol, abs_tol, max_steps,] args...) by mpmath's
        tanh-sinh quadrature at the working precision. xc is Stan Math's:
        the signed distance to the nearest limit of the piece (a - x, -x or
        b - x, splitting at 0 an integral that crosses it), NaN when a limit
        is infinite, and always NaN for Gauss-Kronrod. The tolerances are
        Stan's and are not used."""
        legacy = name == "integrate_1d"
        nan_xc = name.startswith("integrate_1d_gauss_kronrod")
        ntol = 3 if name.endswith("_tol") else 0

        def run(env):
            a, b = mpf(ev[0](env)), mpf(ev[1](env))
            if legacy:
                extra = [e(env) for e in ev[2:5]]
            else:
                extra = [e(env) for e in ev[2 + ntol:]]
            if a == b:
                return mpf(0)
            infinite = not (mp.isfinite(a) and mp.isfinite(b))

            def piece(lo, hi):
                def g(x):
                    if infinite or nan_xc:
                        xc = mpf("nan")
                    else:
                        xc = (lo - x) if x - lo < hi - x else (hi - x)
                    return self.call_with(udf, [x, xc] + extra)
                return mp.quad(g, [lo, hi])
            if not infinite and a < 0 < b:
                return piece(a, mpf(0)) + piece(mpf(0), b)
            return piece(a, b)
        return run

    def ode(self, name, udf, ev):
        """The non-stiff and stiff ODE solvers (ode_rk45, ode_bdf, ode_adams,
        ode_ckrk, their _tol forms and integrate_ode_*): the solution at each
        output time by mpmath's Taylor-series integrator (mp.odefun) at the
        working precision, which is the exact solution that Stan's solvers
        approximate within their tolerances. Too slow for stiff systems,
        which then reach the timeout. The adjoint solver is not supported.

        A Taylor series is exact only where the right-hand side is smooth.
        A kink, such as linear interpolation of data or a branch, makes
        mp.odefun wrong without warning, so check_ode compares its solution
        with an independent integrator and refuses a disagreement."""
        legacy = name.startswith("integrate_ode")
        if legacy:
            ntail = 3 if len(ev) == 9 else 0  # rel_tol, abs_tol, max_num_steps
        else:
            ntail = 3 if name.endswith("_tol") else 0

        def run(env):
            y0 = [mpf(e) for e in flat(ev[0](env))]
            t0 = mpf(ev[1](env))
            ts = [mpf(t) for t in flat(ev[2](env))]
            if legacy:
                extra = [e(env) for e in ev[3:6]]
            else:
                extra = [e(env) for e in ev[3 + ntail:]]
            if any(t <= t0 for t in ts) or any(b < a for a, b in zip(ts, ts[1:])):
                raise StanReject("ODE output times must increase and follow t0")

            def F(t, y):
                arg = list(y) if legacy else Vec(y)
                return flat(self.call_with(udf, [t, arg] + extra))
            sol = mp.odefun(F, t0, y0)
            ys = []
            for t in ts:
                y = sol(t)
                ys.append(list(y) if isinstance(y, (list, tuple)) else [y])
            check_ode(F, t0, y0, ts, ys)
            return [list(y) if legacy else Vec(y) for y in ys]
        return run

    def map_rect(self, udf, ev):
        """map_rect(f, shared, job_params, x_r, x_i): the concatenated f of
        each job."""
        def run(env):
            shared, jobs, xr, xi = [e(env) for e in ev]
            out = []
            for j in range(len(jobs)):
                out.extend(flat(self.call_with(udf, [shared, jobs[j], xr[j], xi[j]])))
            return Vec(out)
        return run

    def cdf(self, name, ev):
        from mpextra import CDFS
        f = CDFS.get(name)
        if f is None:
            raise Unsupported("fn " + name)
        return lambda env: f(*[e(env) for e in ev])

    def density(self, base, ev, flags, propto):
        if base == "wiener":
            g = EXTRA_DENS[base]
            methods = self.methods

            def wiener(env):
                methods.add("wiener_lpdf")
                return g([e(env) for e in ev], [f() for f in flags], propto)
            return wiener
        if base not in mpdens.TERMS:
            if base in EXTRA_DENS:
                g = EXTRA_DENS[base]
                return lambda env: g([e(env) for e in ev], [f() for f in flags], propto)
            raise Unsupported("density " + base)
        return lambda env: mpdens.lpdf(base, [e(env) for e in ev], [f() for f in flags], propto)

    def operator(self, name, ev):
        if len(ev) == 1:
            e = ev[0]
            if name == "PMinus__":
                return lambda env: map1(lambda x: -x, e(env))
            if name == "PPlus__":
                return lambda env: e(env)
            if name == "PNot__":
                return lambda env: int(not e(env))
            if name == "Transpose__":
                return lambda env: transpose(e(env))
            raise Unsupported("op " + name)
        a, b = ev
        if name == "Plus__":
            return lambda env: plus(a(env), b(env))
        if name == "Minus__":
            return lambda env: minus(a(env), b(env))
        if name == "Times__":
            def times(env):
                x, y = a(env), b(env)
                if isinstance(x, int) and isinstance(y, int):
                    return x * y
                return matmul(x, y)
            return times
        if name == "Divide__":
            def dv(env):
                x, y = a(env), b(env)
                if isinstance(y, list):
                    raise Unsupported("matrix right-divide")
                return divide(x, y)
            return dv
        if name == "IntDivide__":
            return lambda env: divide(a(env), b(env))
        if name == "LDivide__":
            def ld(env):
                from mpextra import to_mp
                A, B = a(env), b(env)
                sol = mp.lu_solve(to_mp(A), matrix(list(B)) if not isinstance(B, Mat) else to_mp(B))
                if isinstance(B, Mat):
                    return Mat([[sol[i, j] for j in range(sol.cols)] for i in range(sol.rows)])
                return Vec([sol[i] for i in range(sol.rows)])
            return ld
        if name == "EltTimes__":
            return lambda env: map2(lambda p, q: p * q, a(env), b(env))
        if name == "EltDivide__":
            return lambda env: map2(lambda p, q: p / q if not (isinstance(p, int) and isinstance(q, int)) else divide(p, q), a(env), b(env))
        if name == "Pow__" or name == "EltPow__":
            return lambda env: map2(lambda p, q: mp.power(p, q), a(env), b(env))
        if name == "Modulo__":
            def _mod(env):
                x, y = a(env), b(env)
                if isinstance(x, int) and isinstance(y, int):
                    r = abs(x) % abs(y)
                    return -r if x < 0 else r
                q = mp.floor(x / y) if (x >= 0) == (y >= 0) else mp.ceil(x / y)
                return int(x - y * q)
            return _mod
        cmpops = {"Less__": lambda x, y: x < y, "Leq__": lambda x, y: x <= y,
                  "Greater__": lambda x, y: x > y, "Geq__": lambda x, y: x >= y,
                  "Equals__": lambda x, y: x == y, "NEquals__": lambda x, y: x != y}
        if name in cmpops:
            f = cmpops[name]
            return lambda env: int(f(a(env), b(env)))
        raise Unsupported("op " + name)

    def internal(self, node, args, ev):
        what = node.name
        if what == "FnReadData":
            name = args[0].lit_s
            want_int = node.unsized.leaf == "Int"

            def rd(env):
                if name not in self.data:
                    raise RuntimeError("missing data " + name)
                return jflat(self.data[name], want_int)
            return rd
        if what == "FnInf":
            return lambda env: mpf("+inf")
        if what == "FnNegInf":
            return lambda env: mpf("-inf")
        if what == "FnLength":
            return lambda env: len(ev[0](env))
        if what == "FnMakeArray":
            return lambda env: [e(env) for e in ev]
        if what == "FnMakeRowVec":
            def mk(env):
                vals = [e(env) for e in ev]
                if vals and isinstance(vals[0], RVec):
                    return Mat([list(v) for v in vals])
                return RVec(vals)
            return mk
        raise Unsupported("internal " + what)

    def read_param(self, node, trans, read_dims):
        dims_e = [self.expr(d) for d in read_dims]
        view = ty_of(node)
        kind = trans.kind if trans is not None else "Identity"
        bexpr = [self.expr(b) for b in trans.args] if trans is not None else []
        na = view.depth
        bt = view.leaf
        el = mptrans.elementwise(kind, bexpr)

        def run(env):
            dims = [d(env) for d in dims_e]
            adims, idims = dims[:na], dims[na:]
            bvals = [e(env) for e in bexpr]
            bflat = [flat(b) if isinstance(b, list) else None for b in bvals]
            ctr = [0]
            th = self.theta

            def take(n):
                s = [th[self.pos + i] for i in range(n)]
                self.pos += n
                return s

            def bnd():
                i = ctr[0]
                ctr[0] += 1
                return [bv if bf is None else bf[i] for bv, bf in zip(bvals, bflat)]

            def leaf():
                if el is not None:
                    n = 1
                    for d in idims:
                        n *= d
                    xs = []
                    for u in take(n):
                        x, j = el(u, bnd())
                        self.add_target(j)
                        xs.append(x)
                    return shape(xs)
                n = idims[0] if idims else 1
                if kind == "Ordered":
                    x, j = mptrans.ordered(take(n))
                elif kind == "PositiveOrdered":
                    x, j = mptrans.positive_ordered(take(n))
                elif kind == "Simplex":
                    x, j = mptrans.simplex(take(n - 1))
                elif kind == "SumToZero":
                    x, j = mptrans.sum_to_zero(take(n - 1))
                elif kind == "UnitVector":
                    u = take(n)
                    if isinstance(th, _Zeros):
                        # nparams counts with zeros, which a unit vector
                        # rejects; any nonzero vector counts the same.
                        u = [mpf(1)] * n
                    x, j = mptrans.unit_vector(u)
                elif kind == "CholeskyCorr":
                    m, j = mptrans.cholesky_corr(take(n * (n - 1) // 2), n)
                    self.add_target(j)
                    return m
                elif kind == "Correlation":
                    m, j = mptrans.corr_matrix(take(n * (n - 1) // 2), n)
                    self.add_target(j)
                    return m
                elif kind == "CholeskyCov":
                    M, N = idims[0], idims[1]
                    m, j = mptrans.cholesky_cov(take(N * (N + 1) // 2 + (M - N) * N), M, N)
                    self.add_target(j)
                    return m
                else:
                    raise Unsupported("transform " + kind)
                self.add_target(j)
                return Vec(x) if bt != "RowVector" else RVec(x)

            def shape(xs):
                if bt == "Real":
                    return xs[0]
                if bt == "Vector":
                    return Vec(xs)
                if bt == "RowVector":
                    return RVec(xs)
                if bt == "Matrix":
                    r, c = idims
                    return Mat([[xs[j * r + i] for j in range(c)] for i in range(r)])
                raise Unsupported("shape " + str(bt))

            def build(level):
                if level == na:
                    return leaf()
                return [build(level + 1) for _ in range(adims[level])]
            return build(0)
        return run

    def overload(self, name, args):
        """The definition of `name` whose argument types match the call."""
        fds = self.funcs.get(name, [])
        fds = [fd for fd in fds if fd.body] or fds
        if len(fds) < 2:
            return fds[-1] if fds else None
        actual = [ty_of(a) for a in args]
        real_v = UnsizedView(0, "Real")
        int_v = UnsizedView(0, "Int")
        for promote in (False, True):
            for fd in fds:
                formal = fd.arg_views
                if len(formal) == len(actual) and all(
                        f == a or (promote and f == real_v and a == int_v)
                        for f, a in zip(formal, actual)):
                    return fd
        raise Unsupported("no overload of %s for %s" % (name, actual))

    def user_call(self, name, args, ev, flags=None):
        fd = self.overload(name, args)
        if fd is None:
            raise Unsupported("udf " + name)
        body = fd.body
        if flags is None:
            flags = [self.ad(a) for a in args]
        names = fd.arg_names
        fad = [not d for d in fd.arg_data_only]
        # Compiled on the first call and shared, so a recursive function
        # does not compile its own body forever.
        compiled = self.bodies.setdefault(id(fd), [])

        def call(env):
            if not compiled:
                compiled.append([self.stmt(s) for s in body])
            local = {n: copy(e(env)) for n, e in zip(names, ev)}
            frame = {n: a and f() for n, f, a in zip(names, flags, fad)}
            self.dyn.append(any(frame.values()))
            self.frames.append(frame)
            try:
                for s in compiled[0]:
                    s(local)
            except Return as r:
                return r.v
            finally:
                self.dyn.pop()
                self.frames.pop()
            return None
        return call

    def _elem_default(self, elem_base, elem_dims):
        if elem_base == "SInt":
            return lambda env: 0
        if elem_base == "SReal":
            return lambda env: mpf("nan")
        if elem_base == "SVector":
            e = self.expr(elem_dims[0])
            return lambda env: Vec([mpf("nan")] * e(env))
        if elem_base == "SRowVector":
            e = self.expr(elem_dims[0])
            return lambda env: RVec([mpf("nan")] * e(env))
        if elem_base == "SMatrix":
            r, c = self.expr(elem_dims[0]), self.expr(elem_dims[1])

            def smat(env):
                nr, nc = r(env), c(env)
                if mpdense.enabled() and nr * nc >= mpdense.DMAT_MIN:
                    return mpdense.DMat(mpdense.np.full((nr, nc), mpdense.np.nan))
                return Mat([[mpf("nan")] * nc for _ in range(nr)])
            return smat
        raise Unsupported("sized " + elem_base)

    def decl_default(self, s):
        if s.base != "SArray":
            return self._elem_default(s.base, s.dims)
        elem_arity = {"SVector": 1, "SRowVector": 1, "SMatrix": 2}.get(s.elem_base, 0)
        split = len(s.dims) - elem_arity
        array_dims = [self.expr(d) for d in s.dims[:split]]
        inner = self._elem_default(s.elem_base, s.dims[split:])
        for dim_e in reversed(array_dims):
            prev = inner
            inner = (lambda env, p=prev, n=dim_e: [p(env) for _ in range(n(env))])
        return inner

    def _stmt(self, node):
        k = node.kind
        if k == "Skip":
            return lambda env: None
        if k in ("Block", "SList"):
            ss = [self.stmt(s) for s in node.body]

            def blk(env):
                for s in ss:
                    s(env)
            return blk
        if k == "Decl":
            name = node.decl_id
            dt = node.decl_type
            if not node.has_init:
                if dt.is_sized:
                    d = self.decl_default(dt.sized)

                    def decl(env):
                        env[name] = d(env)
                    return decl
                return lambda env: env.__setitem__(name, None)
            if (node.init.kind == "FunApp" and node.init.fn_lib == "Internal"
                    and node.init.name == "FnReadParam"):
                e = self.read_param(node.init, node.read_transform, node.read_dims)
            else:
                e = self.expr(node.init)

            def decl2(env):
                try:
                    env[name] = copy(e(env))
                except Draw as d:
                    env[name] = Drawn(d.fn)
            return decl2
        if k == "Assignment":
            name = node.lhs
            idxs = [self.idx(i) for i in node.lhs_indices]
            rhs = self.expr(node.rhs)
            if not idxs:
                def asg(env):
                    try:
                        env[name] = copy(rhs(env))
                    except Draw as d:
                        env[name] = Drawn(d.fn)
                return asg

            def asg2(env):
                if isinstance(env[name], Drawn):
                    return
                try:
                    v = rhs(env)
                    env[name] = set_idx(env[name], [f(env) for f in idxs], v)
                except Draw as d:
                    env[name] = Drawn(d.fn)
            return asg2
        if k == "MultiAssign":
            targets = node.targets
            call_e = self.expr(node.call)

            def masg(env):
                vals = call_e(env)
                for target, val in zip(targets, vals):
                    env[target] = copy(val)
            return masg
        if k == "TargetPE":
            e = self.expr(node.target)

            def tpe(env):
                v = e(env)
                # target += of a container adds the sum of its elements.
                self.add_target(mp.fsum(flat(v)) if isinstance(v, list) else v)
            return tpe
        if k == "For":
            var = node.loopvar
            lo = self.expr(node.lower)
            hi = self.expr(node.upper)
            body = self.stmt(node.body[0])

            def loop(env):
                a, b = lo(env), hi(env)
                for i in range(a, b + 1):
                    env[var] = i
                    try:
                        body(env)
                    except Continue:
                        pass
                    except Break:
                        break
            return loop
        if k == "While":
            c = self.expr(node.cond)
            body = self.stmt(node.body[0])

            def wh(env):
                while c(env):
                    try:
                        body(env)
                    except Continue:
                        pass
                    except Break:
                        break
            return wh
        if k == "IfElse":
            c = self.expr(node.cond)
            a = self.stmt(node.body[0])
            b = self.stmt(node.body[1]) if len(node.body) > 1 else None

            def ife(env):
                if c(env):
                    a(env)
                elif b is not None:
                    b(env)
            return ife
        if k == "Return":
            if not node.values:
                return lambda env: (_ for _ in ()).throw(Return(None))
            if len(node.values) == 1:
                e = self.expr(node.values[0])

                def ret1(env):
                    raise Return(e(env))
                return ret1
            es = [self.expr(v) for v in node.values]

            def ret_n(env):
                raise Return(tuple(e(env) for e in es))
            return ret_n
        if k == "Break":
            def br(env):
                raise Break()
            return br
        if k == "Continue":
            def co(env):
                raise Continue()
            return co
        if k == "NRFunApp":
            if node.fn_lib == "Internal":
                nm = node.fn_name
                if nm == "FnReject" or nm == "FnFatalError":
                    def rj(env):
                        raise StanReject("reject")
                    return rj
                if nm == "FnReadData":
                    return self.read_data_stmt(node.args)
                if nm == "FnWriteParam":
                    return self.write_param(node.args[0])
                return lambda env: None
            if node.fn_lib == "UserDefined":
                ev = [self.expr(a) for a in node.args]
                return self.user_call(node.fn_name, node.args, ev)
            return lambda env: None
        raise Unsupported("stmt " + k)

    def write_param(self, node):
        """Write one variable, or one element of it, which stanc writes
        inside loops for some containers; the column takes its name from
        the variable and the element's indices."""
        e = self.expr(node)
        idxs = []
        if node.kind == "Indexed":
            idx_nodes = node.args[1:]
            if any(i.kind != "IndexSingle" for i in idx_nodes):
                raise Unsupported("write of a slice")
            idxs = [self.expr(i.args[0]) for i in idx_nodes]
            node = node.args[0]
        name = node.name

        def wr(env):
            try:
                value = e(env)
            except Draw as d:
                self.refused[name] = d.fn
                return
            prefix = ".".join([name] + [str(f(env)) for f in idxs])
            self.row.extend(columns(prefix, value))
        return wr

    def read_data_stmt(self, args):
        """FnReadData__(x, context__, "x"): the named input, whole, into the
        declared x, whose default value gives the shape to fill."""
        var = args[0].name
        key = args[2].lit_s

        def scalar(template, value):
            value = jflat(value, isinstance(template, int))[0]
            return value

        def holds_none(template):
            if isinstance(template, list):
                return all(holds_none(t) for t in template)
            if isinstance(template, (Vec, RVec, Mat)):
                return len(flat(template)) == 0
            return False

        def fill(template, value):
            if isinstance(value, list) and not value and holds_none(template):
                # Stan's JSON may write an array[2, 0] or a matrix[3, 0] as
                # []; the declared default already has the shape.
                return template
            if isinstance(template, (Vec, RVec)):
                return type(template)([scalar(mpf(0), v) for v in value])
            if isinstance(template, Mat):
                packed = mpdense.from_data(value, len(template), mat_cols(template))
                if packed is not None:
                    return packed
                return Mat([[scalar(mpf(0), v) for v in row] for row in value])
            if isinstance(template, list):
                inner = template[0] if template else None
                return [fill(inner, v) for v in value]
            return scalar(template, value)

        def rd(env):
            if key not in self.data:
                raise RuntimeError("missing data " + key)
            env[var] = fill(env[var], self.data[key])
        return rd


from mpextra import EXTRA_DENS  # noqa: E402

ODES = ("ode_rk45", "ode_bdf", "ode_adams", "ode_ckrk", "ode_rk45_tol", "ode_bdf_tol",
        "ode_adams_tol", "ode_ckrk_tol", "integrate_ode_rk45", "integrate_ode_bdf",
        "integrate_ode_adams", "integrate_ode")
# Dormand-Prince 5(4) coefficients: c, a (lower triangle), b5, b4.
_DP_C = ("0", "1/5", "3/10", "4/5", "8/9", "1", "1")
_DP_A = (
    (),
    ("1/5",),
    ("3/40", "9/40"),
    ("44/45", "-56/15", "32/9"),
    ("19372/6561", "-25360/2187", "64448/6561", "-212/729"),
    ("9017/3168", "-355/33", "46732/5247", "49/176", "-5103/18656"),
    ("35/384", "0", "500/1113", "125/192", "-2187/6784", "11/84"),
)
_DP_B5 = ("35/384", "0", "500/1113", "125/192", "-2187/6784", "11/84", "0")
_DP_B4 = ("5179/57600", "0", "7571/16695", "393/640", "-92097/339200", "187/2100", "1/40")
ODE_CHECK_TOL = 1e-12  # relative to the largest |y| of each component
ODE_CHECK_STEP_TOL = mpf("1e-16")  # the integrator's tolerance per step
ODE_CHECK_MAX_STEPS = 200000


def _q(x):
    n, _, d = x.partition("/")
    return mpf(int(n)) / int(d or 1)


def dormand_prince(F, t0, y0, ts, tol, scale):
    """y at each of ts by the Dormand-Prince 5(4) pair with error control at
    tolerance tol. A kink in F only shortens the steps near it, so the result
    stays within about tol * scale of the solution, unlike a Taylor series.
    scale is one number for every component, or one for each."""
    C = [_q(c) for c in _DP_C]
    A = [[_q(a) for a in row] for row in _DP_A]
    B5 = [_q(b) for b in _DP_B5]
    B4 = [_q(b) for b in _DP_B4]
    t, y = mpf(t0), [mpf(v) for v in y0]
    h = (mpf(ts[-1]) - t) / 100
    scales = list(scale) if isinstance(scale, (list, tuple)) else [scale] * len(y)
    out, steps = [], 0
    for target in ts:
        target = mpf(target)
        while t < target:
            steps += 1
            if steps > ODE_CHECK_MAX_STEPS:
                raise Unsupported("ODE check: too many steps")
            h = min(h, target - t)
            k = []
            for i in range(7):
                yi = [y[j] + h * sum(A[i][m] * k[m][j] for m in range(i)) for j in range(len(y))]
                k.append([mpf(v) for v in F(t + C[i] * h, yi)])
            y5 = [y[j] + h * sum(B5[m] * k[m][j] for m in range(7)) for j in range(len(y))]
            y4 = [y[j] + h * sum(B4[m] * k[m][j] for m in range(7)) for j in range(len(y))]
            err = max(abs(a - b) / (tol * max(abs(a), sc))
                      for a, b, sc in zip(y5, y4, scales))
            if not mp.isfinite(err):
                raise Unsupported("ODE check: non-finite step")
            if err <= 1:
                t, y = t + h, y5
            h = h * min(5, max(mpf("0.2"), mpf("0.9") * (1 / max(err, mpf(10) ** -10)) ** mpf("0.2")))
        out.append(y)
    return out


def check_ode(F, t0, y0, ts, ys):
    """Refuse the Taylor solution ys when an independent Dormand-Prince
    solution at a tolerance of 1e-16 per step differs from it, in any
    component, by more than ODE_CHECK_TOL times that component's largest |y|
    (over y0 and the output times). A component that is 0 throughout uses the
    largest |y| of any component. One scale for the whole solution would
    check a state of size 1e-3 beside one of size 1e6 only to 1e-6."""
    n = len(y0)
    big = max([abs(mpf(v)) for v in y0] + [abs(v) for y in ys for v in y])
    if not big or not mp.isfinite(big):
        return
    scales = [max([abs(mpf(y0[j]))] + [abs(y[j]) for y in ys]) or big for j in range(n)]
    with mp.workprec(80):
        ref = dormand_prince(F, t0, y0, ts, ODE_CHECK_STEP_TOL, scales)
    for t, a, b in zip(ts, ys, ref):
        if any(abs(u - v) > ODE_CHECK_TOL * sc for u, v, sc in zip(a, b, scales)):
            raise Unsupported("ODE right-hand side is not smooth enough for a "
                              "Taylor series: the solution at t=%s differs from "
                              "an independent integrator" % mp.nstr(t, 6))


METHOD_FUNCTIONS = None  # set below
SOLVERS = ("algebra_solver", "algebra_solver_newton", "solve_newton", "solve_powell",
           "solve_newton_tol", "solve_powell_tol")


def _sums_to(terms, v):
    if not mp.isfinite(v):
        return False
    total = mp.fsum(terms)
    mag = mp.fsum(abs(t) for t in terms)
    return mp.isfinite(mag) and abs(total - v) <= mag * mpf(2) ** (8 - mp.prec)


class _Zeros:
    def __getitem__(self, i):
        return mpf(0)

    def __len__(self):
        return 1 << 30
QUADRATURES = ("integrate_1d", "integrate_1d_double_exponential",
               "integrate_1d_double_exponential_tol", "integrate_1d_gauss_kronrod",
               "integrate_1d_gauss_kronrod_tol")
METHOD_FUNCTIONS = frozenset(SOLVERS + ODES + QUADRATURES)
