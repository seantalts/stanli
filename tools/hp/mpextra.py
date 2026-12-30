from mpmath import mp, mpf, matrix
import mpdens
from mpdens import lg, lchoose, log1m, log_inv_logit, log1m_inv_logit
from mpfun import F, Phi, inv_logit, lse
from mpmath import matrix
from mpvals import StanReject, term_sum, is_scalar, map2, Mat, RVec, Unsupported, Vec, flat, map1, mat_cols, matmul, transpose

EXTRA_DENS = {}
CDFS = {}


def inc(propto, flags, deps):
    return (not propto) or any(flags[i] for i in deps)


def rows_of(x):
    if isinstance(x, Mat):
        return [list(r) for r in x]
    if isinstance(x, list) and x and isinstance(x[0], list):
        return [list(r) for r in x]
    return [list(x)]


def bcast(args):
    cols = [flat(a) if isinstance(a, list) else None for a in args]
    n = max([len(c) for c in cols if c is not None] + [1])
    return cols, n


def pick(cols, args, i, n):
    return [args[k] if c is None else (c[i] if len(c) == n else c[0]) for k, c in enumerate(cols)]


def vec_density(deps_terms):
    def g(args, flags, propto):
        cols, n = bcast(args)
        if any(c is not None and len(c) == 0 for c in cols):
            return mpf(0)
        tot = []
        for deps, fn in deps_terms:
            if inc(propto, flags, deps):
                for i in range(n):
                    tot.append(fn(*pick(cols, args, i, n)))
        return term_sum(tot) if tot else mpf(0)
    return g


def xlogy(x, y):
    return mpf(0) if x == 0 else x * mp.log(y)


def dirichlet(args, flags, propto):
    th, al = args
    ths = rows_of(th)
    als = rows_of(al)
    n = max(len(ths), len(als))
    tot = []
    for i in range(n):
        t = ths[i if len(ths) > 1 else 0]
        a = als[i if len(als) > 1 else 0]
        if inc(propto, flags, (1,)):
            tot.append(lg(mp.fsum(a)) - mp.fsum(lg(x) for x in a))
        if inc(propto, flags, (0, 1)):
            tot.append(mp.fsum((x - 1) * mp.log(y) for x, y in zip(a, t)))
    return term_sum(tot) if tot else mpf(0)


def to_mp(m):
    if m and not isinstance(m[0], list):
        return matrix(list(m)) if not isinstance(m, RVec) else matrix([list(m)])
    return matrix([list(r) for r in m])


def logdet_chol(S):
    L = mp.cholesky(to_mp(S))
    return 2 * mp.fsum(mp.log(L[i, i]) for i in range(L.rows)), L


def multi_normal(args, flags, propto):
    y, mu, S = args
    ys, mus = rows_of(y), rows_of(mu)
    n = max(len(ys), len(mus))
    K = len(S)
    tot = []
    if inc(propto, flags, ()):
        tot.append(mpdens.nlsp() * K * n)
    if inc(propto, flags, (0, 1, 2)):
        ld, L = logdet_chol(S)
        for i in range(n):
            d = matrix([a - b for a, b in zip(ys[i if len(ys) > 1 else 0], mus[i if len(mus) > 1 else 0])])
            z = mp.cholesky_solve(to_mp(S), d)
            tot.append(-mp.fsum(d[j] * z[j] for j in range(K)) / 2)
        if inc(propto, flags, (2,)):
            tot.append(-ld / 2 * n)
    return term_sum(tot) if tot else mpf(0)


def multi_normal_cholesky(args, flags, propto):
    y, mu, L = args
    ys, mus = rows_of(y), rows_of(mu)
    n = max(len(ys), len(mus))
    K = len(L)
    tot = []
    if inc(propto, flags, ()):
        tot.append(mpdens.nlsp() * K * n)
    if inc(propto, flags, (0, 1, 2)):
        Lm = to_mp(L)
        for i in range(n):
            d = matrix([a - b for a, b in zip(ys[i if len(ys) > 1 else 0], mus[i if len(mus) > 1 else 0])])
            z = mp.lu_solve(Lm, d)
            tot.append(-mp.fsum(z[j] ** 2 for j in range(K)) / 2)
        if inc(propto, flags, (2,)):
            tot.append(-mp.fsum(mp.log(L[j][j]) for j in range(K)) * n)
    return term_sum(tot) if tot else mpf(0)


def lin_pred(x, alpha, beta):
    if isinstance(x, RVec):
        x = Mat([list(x)])
    eta = matmul(x, beta)
    eta = [eta] if not isinstance(eta, list) else list(eta)
    a = flat(alpha) if isinstance(alpha, list) else [alpha]
    return [e + (a[i] if len(a) > 1 else a[0]) for i, e in enumerate(eta)]


def glm_n(y, eta):
    return max(len(flat(y)) if isinstance(y, list) else 1, len(eta))


def bernoulli_logit_glm(args, flags, propto):
    y, x, a, b = args
    if not inc(propto, flags, (1, 2, 3)):
        return mpf(0)
    ys = flat(y) if isinstance(y, list) else [y]
    eta = lin_pred(x, a, b)
    n = max(len(ys), len(eta))
    return term_sum([(log_inv_logit(eta[i if len(eta) > 1 else 0]) if ys[i if len(ys) > 1 else 0]
                      else log1m_inv_logit(eta[i if len(eta) > 1 else 0])) for i in range(n)])


def poisson_log_glm(args, flags, propto):
    y, x, a, b = args
    if not inc(propto, flags, (1, 2, 3)):
        return mpf(0)
    ys = flat(y) if isinstance(y, list) else [y]
    eta = lin_pred(x, a, b)
    n = max(len(ys), len(eta))
    tot = [(-lg(ys[i if len(ys) > 1 else 0] + 1) if inc(propto, flags, ()) else 0)
           + ys[i if len(ys) > 1 else 0] * eta[i if len(eta) > 1 else 0] - mp.exp(eta[i if len(eta) > 1 else 0])
           for i in range(n)]
    return term_sum(tot)


def neg_binomial_2_log_glm(args, flags, propto):
    y, x, a, b, phi = args
    if not inc(propto, flags, (1, 2, 3, 4)):
        return mpf(0)
    ys = flat(y) if isinstance(y, list) else [y]
    eta = lin_pred(x, a, b)
    ph = flat(phi) if isinstance(phi, list) else [phi]
    n = max(len(ys), len(eta), len(ph))
    tot = []
    for i in range(n):
        yi = ys[i if len(ys) > 1 else 0]
        th = eta[i if len(eta) > 1 else 0]
        p = ph[i if len(ph) > 1 else 0]
        if inc(propto, flags, ()):
            tot.append(-lg(yi + 1))
        if inc(propto, flags, (4,)):
            tot.append(xlogy(p, p) - lg(p) + lg(yi + p))
        tot.append(-(yi + p) * lse([th, mp.log(p)]))
        if inc(propto, flags, (1, 2, 3)):
            tot.append(yi * th)
    return term_sum(tot)


def normal_id_glm(args, flags, propto):
    y, x, a, b, s = args
    ys = flat(y) if isinstance(y, list) else [y]
    eta = lin_pred(x, a, b)
    ss = flat(s) if isinstance(s, list) else [s]
    n = max(len(ys), len(eta), len(ss))
    tot = []
    for i in range(n):
        yi = ys[i if len(ys) > 1 else 0]
        mu = eta[i if len(eta) > 1 else 0]
        sg = ss[i if len(ss) > 1 else 0]
        if inc(propto, flags, ()):
            tot.append(mpdens.nlsp())
        if inc(propto, flags, (4,)):
            tot.append(-mp.log(sg))
        tot.append(-((yi - mu) / sg) ** 2 / 2)
    return term_sum(tot)


def categorical(args, flags, propto):
    y, th = args
    if not inc(propto, flags, (1,)):
        return mpf(0)
    ys = flat(y) if isinstance(y, list) else [y]
    return term_sum([mp.log(th[k - 1]) for k in ys])


def categorical_logit(args, flags, propto):
    y, be = args
    if not inc(propto, flags, (1,)):
        return mpf(0)
    ys = flat(y) if isinstance(y, list) else [y]
    l = lse(be)
    return term_sum([be[k - 1] - l for k in ys])


def beta_binomial(args, flags, propto):
    if not inc(propto, flags, (2, 3)):
        return mpf(0)
    cols, n = bcast(args)
    tot = []
    for i in range(n):
        k, N, a, b = pick(cols, args, i, n)
        if k < 0 or k > N:
            return mpf("-inf")
        if inc(propto, flags, ()):
            tot.append(lchoose(N, k))
        tot.append(lg(k + a) + lg(N - k + b) - lg(N + a + b) - (lg(a) + lg(b) - lg(a + b)))
    return term_sum(tot)


def ordered_logistic(args, flags, propto):
    k, eta, c = args
    if not inc(propto, flags, (1, 2)):
        return mpf(0)
    ks = flat(k) if isinstance(k, list) else [k]
    es = flat(eta) if isinstance(eta, list) else [eta]
    n = max(len(ks), len(es))
    cs = c if (c and isinstance(c[0], list)) else None
    tot = []
    for i in range(n):
        ki = ks[i if len(ks) > 1 else 0]
        e = es[i if len(es) > 1 else 0]
        cc = cs[i if len(cs) > 1 else 0] if cs else c
        K = len(cc) + 1
        if ki == 1:
            tot.append(log1m_inv_logit(e - cc[0]) if False else log_inv_logit(cc[0] - e))
        elif ki == K:
            tot.append(log_inv_logit(e - cc[K - 2]))
        else:
            tot.append(mp.log(inv_logit(e - cc[ki - 2]) - inv_logit(e - cc[ki - 1])))
    return term_sum(tot)


def ordered_probit(args, flags, propto):
    k, eta, c = args
    if not inc(propto, flags, (1, 2)):
        return mpf(0)
    ks = flat(k) if isinstance(k, list) else [k]
    es = flat(eta) if isinstance(eta, list) else [eta]
    cs = c if (c and isinstance(c[0], list)) else None
    n = max(len(ks), len(es), len(cs) if cs else 1)
    tot = []
    for i in range(n):
        ki = ks[i if len(ks) > 1 else 0]
        e = es[i if len(es) > 1 else 0]
        cc = cs[i if len(cs) > 1 else 0] if cs else c
        K = len(cc) + 1
        if ki == 1:
            tot.append(mp.log(Phi(cc[0] - e)))
        elif ki == K:
            tot.append(mp.log(Phi(e - cc[K - 2])))
        else:
            tot.append(mp.log(Phi(cc[ki - 1] - e) - Phi(cc[ki - 2] - e)))
    return term_sum(tot)


EXTRA_DENS.update({
    "dirichlet": dirichlet, "multi_normal": multi_normal,
    "multi_normal_cholesky": multi_normal_cholesky,
    "bernoulli_logit_glm": bernoulli_logit_glm, "poisson_log_glm": poisson_log_glm,
    "neg_binomial_2_log_glm": neg_binomial_2_log_glm, "normal_id_glm": normal_id_glm,
    "categorical": categorical, "categorical_logit": categorical_logit,
    "beta_binomial": beta_binomial, "ordered_logistic": ordered_logistic,
    "ordered_probit": ordered_probit,
})


def summed(f):
    def g(*args):
        cols, n = bcast(args)
        if any(c is not None and len(c) == 0 for c in cols):
            return mpf(0)
        return term_sum([f(*pick(cols, args, i, n)) for i in range(n)])
    return g


def multiplied(f):
    """A vectorised _cdf: Stan returns the product over elements."""
    def g(*args):
        cols, n = bcast(args)
        if any(c is not None and len(c) == 0 for c in cols):
            return mpf(1)
        out = mpf(1)
        for i in range(n):
            out *= f(*pick(cols, args, i, n))
        return out
    return g


def t_cdf(z, nu):
    x = nu / (nu + z * z)
    tail = mp.betainc(nu / 2, mpf(1) / 2, 0, x, regularized=True) / 2
    return 1 - tail if z > 0 else tail


def t_ccdf(z, nu):
    return t_cdf(-z, nu)


def reg_lower(a, x):
    return mp.gammainc(a, 0, x, regularized=True)


def reg_upper(a, x):
    return mp.gammainc(a, x, mp.inf, regularized=True)


def std_cdf(z):
    return Phi(z)


def _check_beta_proportion_cdf_domain(name, y, mu, kappa):
    if not (mp.isfinite(mu) and 0 < mu < 1):
        raise StanReject(f"{name}: mu must be finite and in (0, 1)")
    if not (mp.isfinite(kappa) and kappa > 0):
        raise StanReject(f"{name}: kappa must be finite and positive")
    if not (mp.isfinite(y) and 0 <= y <= 1):
        raise StanReject(f"{name}: y must be in [0, 1]")


def _beta_proportion_lcdf(y, mu, kappa):
    _check_beta_proportion_cdf_domain("beta_proportion_lcdf", y, mu, kappa)
    if y == 0:
        return mpf("-inf")
    if y == 1:
        return mpf(0)
    return mp.log(mp.betainc(mu * kappa, (1 - mu) * kappa, 0, y, regularized=True))


def _beta_proportion_lccdf(y, mu, kappa):
    _check_beta_proportion_cdf_domain("beta_proportion_lccdf", y, mu, kappa)
    if y == 0:
        return mpf(0)
    if y == 1:
        return mpf("-inf")
    return mp.log(mp.betainc((1 - mu) * kappa, mu * kappa, 0, 1 - y, regularized=True))


CDFS.update({
    "student_t_lcdf": summed(lambda y, nu, m, s: mp.log(t_cdf((y - m) / s, nu))),
    "student_t_lccdf": summed(lambda y, nu, m, s: mp.log(t_ccdf((y - m) / s, nu))),
    "student_t_cdf": multiplied(lambda y, nu, m, s: t_cdf((y - m) / s, nu)),
    "normal_lcdf": summed(lambda y, m, s: mp.log(Phi((y - m) / s))),
    "normal_lccdf": summed(lambda y, m, s: mp.log(Phi(-(y - m) / s))),
    "normal_cdf": multiplied(lambda y, m, s: Phi((y - m) / s)),
    "std_normal_lcdf": summed(lambda y: mp.log(Phi(y))),
    "std_normal_lccdf": summed(lambda y: mp.log(Phi(-y))),
    "lognormal_lcdf": summed(lambda y, m, s: mp.log(Phi((mp.log(y) - m) / s)) if y > 0 else mpf("-inf")),
    "lognormal_lccdf": summed(lambda y, m, s: mp.log(Phi(-(mp.log(y) - m) / s)) if y > 0 else mpf(0)),
    "gamma_lcdf": summed(lambda y, a, b: mp.log(reg_lower(a, b * y))),
    "gamma_lccdf": summed(lambda y, a, b: mp.log(reg_upper(a, b * y))),
    "inv_gamma_lcdf": summed(lambda y, a, b: mp.log(reg_upper(a, b / y))),
    "inv_gamma_lccdf": summed(lambda y, a, b: mp.log(reg_lower(a, b / y))),
    "exponential_lcdf": summed(lambda y, b: mp.log(-mp.expm1(-b * y))),
    "exponential_lccdf": summed(lambda y, b: -b * y),
    "weibull_lcdf": summed(lambda y, a, s: mp.log(-mp.expm1(-(y / s) ** a))),
    "weibull_lccdf": summed(lambda y, a, s: -(y / s) ** a),
    "uniform_lcdf": summed(lambda y, a, b: mp.log((min(max(y, a), b) - a) / (b - a))),
    "uniform_lccdf": summed(lambda y, a, b: mp.log((b - min(max(y, a), b)) / (b - a))),
    "cauchy_lcdf": summed(lambda y, m, s: mp.log(mp.atan((y - m) / s) / mp.pi + mpf(1) / 2)),
    "cauchy_lccdf": summed(lambda y, m, s: mp.log(mpf(1) / 2 - mp.atan((y - m) / s) / mp.pi)),
    "logistic_lcdf": summed(lambda y, m, s: log_inv_logit((y - m) / s)),
    "logistic_lccdf": summed(lambda y, m, s: log1m_inv_logit((y - m) / s)),
    "poisson_lcdf": summed(lambda n, l: mp.log(reg_upper(n + 1, l)) if n >= 0 else mpf("-inf")),
    "poisson_lccdf": summed(lambda n, l: mp.log(reg_lower(n + 1, l))),
    "beta_lcdf": summed(lambda y, a, b: mp.log(mp.betainc(a, b, 0, y, regularized=True))),
    "beta_lccdf": summed(lambda y, a, b: mp.log(mp.betainc(b, a, 0, 1 - y, regularized=True))),
    "beta_proportion_lcdf": summed(_beta_proportion_lcdf),
    "beta_proportion_lccdf": summed(_beta_proportion_lccdf),
    "binomial_lcdf": summed(lambda n, N, t: mp.log(mp.betainc(N - n, n + 1, 0, 1 - t, regularized=True)) if n < N else mpf(0)),
    "binomial_lccdf": summed(lambda n, N, t: mp.log(mp.betainc(n + 1, N - n, 0, t, regularized=True)) if n < N else mpf("-inf")),
    "neg_binomial_lcdf": summed(lambda n, a, b: mp.log(mp.betainc(a, n + 1, 0, b / (b + 1), regularized=True)) if n >= 0 else mpf("-inf")),
    "neg_binomial_lccdf": summed(lambda n, a, b: mp.log(mp.betainc(n + 1, a, 0, 1 / (b + 1), regularized=True)) if n >= 0 else mpf(0)),
    "neg_binomial_2_lcdf": summed(lambda n, m, p: mp.log(mp.betainc(p, n + 1, 0, p / (m + p), regularized=True))),
    "neg_binomial_2_lccdf": summed(lambda n, m, p: mp.log(mp.betainc(n + 1, p, 0, m / (m + p), regularized=True))),
})


def log_mix(*a):
    if len(a) == 3:
        t, l1, l2 = a
        return lse([mp.log(t) + l1, mp.log1p(-t) + l2])
    if len(a) == 2:
        t, l = a
        return lse([mp.log(x) + y for x, y in zip(flat(t), flat(l))])
    raise Unsupported("log_mix arity")


def cholesky_decompose(m):
    L = mp.cholesky(to_mp(m))
    return Mat([[L[i, j] for j in range(L.cols)] for i in range(L.rows)])


def dims(x):
    out = []
    t = x
    while isinstance(t, list):
        if isinstance(t, Mat):
            out += [len(t), mat_cols(t)]
            break
        out.append(len(t))
        if not t:
            break
        t = t[0]
    return out


def choose(n, k):
    from math import comb
    return comb(n, k) if 0 <= k <= n else 0


F.update({
    "negative_infinity": lambda: mpf("-inf"), "positive_infinity": lambda: mpf("inf"),
    "not_a_number": lambda: mpf("nan"), "pi": lambda: +mp.pi, "e": lambda: mp.e,
    "log10": lambda *x: mp.log(10) if not x else map1(mp.log10, x[0]),
    "log2": lambda *x: mp.log(2) if not x else map1(lambda v: mp.log(v) / mp.log(2), x[0]),
    "log1m_exp": lambda x: map1(lambda v: mp.log(-mp.expm1(v)), x),
    "log_mix": log_mix, "cholesky_decompose": cholesky_decompose, "dims": dims,
    "choose": choose,
    "diag_pre_multiply": lambda v, m: Mat([[v[i] * e for e in row] for i, row in enumerate(m)]),
    "diag_post_multiply": lambda m, v: Mat([[e * v[j] for j, e in enumerate(row)] for row in m]),
    "quad_form_diag": lambda m, v: Mat([[v[i] * m[i][j] * v[j] for j in range(len(v))] for i in range(len(v))]),
    "multiply_lower_tri_self_transpose": lambda m: matmul(Mat([[e if j <= i else mpf(0) for j, e in enumerate(r)] for i, r in enumerate(m)]), transpose(Mat([[e if j <= i else mpf(0) for j, e in enumerate(r)] for i, r in enumerate(m)]))),
    "sub_col": lambda m, i, j, n: Vec([m[i - 1 + k][j - 1] for k in range(n)]),
    "sub_row": lambda m, i, j, n: RVec([m[i - 1][j - 1 + k] for k in range(n)]),
    "col": lambda m, j: Vec([r[j - 1] for r in m]),
    "row": lambda m, i: RVec(list(m[i - 1])),
    "log_inv_logit_diff": lambda a, b: mp.log(inv_logit(a) - inv_logit(b)),
    "logical_negation": lambda x: int(not x),
})


def lkj_const(eta, K):
    Km1 = K - 1
    if eta == 1:
        c = -mp.fsum(lg(mpf(2 * k)) for k in range(1, Km1 // 2 + 1))
        if K % 2 == 1:
            c -= (mpf(K * K - 1) / 4 * mp.log(mp.pi) - mpf(Km1 * Km1) / 4 * mp.log(2)
                  - Km1 * lg(mpf(K + 1) / 2))
        else:
            c -= (mpf(K * (K - 2)) / 4 * mp.log(mp.pi) + mpf(3 * K * K - 4 * K) / 4 * mp.log(2)
                  + K * lg(mpf(K) / 2) - Km1 * lg(mpf(K)))
        return c
    c = Km1 * lg(eta + mpf(Km1) / 2)
    for k in range(1, Km1 + 1):
        c -= mpf(k) / 2 * mp.log(mp.pi) + lg(eta + mpf(Km1 - k) / 2)
    return c


def lkj_corr_cholesky(args, flags, propto):
    L, eta = args
    K = len(L)
    if K == 0:
        return mpf(0)
    tot = []
    if inc(propto, flags, (1,)):
        tot.append(lkj_const(eta, K))
    if inc(propto, flags, (0, 1)):
        Km1 = K - 1
        ld = [mp.log(L[i + 1][i + 1]) for i in range(Km1)]
        vals = [(Km1 - k - 1) * ld[k] + (2 * eta - 2) * ld[k] for k in range(Km1)]
        tot.append(mp.fsum(vals))
    return term_sum(tot)


def lkj_corr(args, flags, propto):
    Y, eta = args
    K = len(Y)
    if K == 0:
        return mpf(0)
    tot = []
    if inc(propto, flags, (1,)):
        tot.append(lkj_const(eta, K))
    if inc(propto, flags, (0, 1)):
        ld, _ = logdet_chol(Y)
        tot.append((eta - 1) * ld)
    return term_sum(tot)


EXTRA_DENS.update({"lkj_corr_cholesky": lkj_corr_cholesky, "lkj_corr": lkj_corr})


def sqdist(a, b):
    a = flat(a) if isinstance(a, list) else [a]
    b = flat(b) if isinstance(b, list) else [b]
    return mp.fsum((p - q) ** 2 for p, q in zip(a, b))


def gp_cov(kern):
    def f(x, *rest):
        sg, ell = rest
        n = len(x)
        return Mat([[sg ** 2 if i == j else kern(sg, ell, mp.sqrt(sqdist(x[i], x[j]))) for j in range(n)] for i in range(n)])
    return f


def gp_cov_cross(kern):
    def f(*a):
        if len(a) == 3:
            return gp_cov(kern)(*a)
        x1, x2, sg, ell = a
        return Mat([[kern(sg, ell, mp.sqrt(sqdist(p, q))) for q in x2] for p in x1])
    return f


def gp_periodic_cov(*a):
    x1, x2, sg, ell, per = a if len(a) == 5 else (a[0], a[0]) + a[1:]
    def kern(p, q):
        s = mp.sin(mp.pi * mp.sqrt(sqdist(p, q)) / per)
        return sg ** 2 * mp.exp(-2 * s * s / (ell * ell))
    return Mat([[kern(p, q) for q in x2] for p in x1])


def multinomial(args, flags, propto):
    ns, th = args
    ns = flat(ns)
    th = flat(th)
    tot = []
    if inc(propto, flags, ()):
        tot.append(lg(mpf(sum(ns)) + 1) - mp.fsum(lg(mpf(n) + 1) for n in ns))
    if inc(propto, flags, (1,)):
        tot.append(mp.fsum(xlogy(mpf(n), t) for n, t in zip(ns, th)))
    return term_sum(tot)


EXTRA_DENS["multinomial"] = multinomial


def add_diag(m, d):
    n = len(m)
    dd = flat(d) if isinstance(d, list) else [d] * n
    return Mat([[e + (dd[i] if i == j else 0) for j, e in enumerate(r)] for i, r in enumerate(m)])


F.update({
    "fma": lambda a, b, c: map2(lambda p, q: p + q, map2(lambda p, q: p * q, a, b), c), "add_diag": add_diag,
    "gp_exp_quad_cov": gp_cov_cross(lambda s, l, d: s ** 2 * mp.exp(-d * d / (2 * l * l))),
    "gp_matern32_cov": gp_cov_cross(lambda s, l, d: s ** 2 * (1 + mp.sqrt(3) * d / l) * mp.exp(-mp.sqrt(3) * d / l)),
    "gp_matern52_cov": gp_cov_cross(lambda s, l, d: s ** 2 * (1 + mp.sqrt(5) * d / l + 5 * d * d / (3 * l * l)) * mp.exp(-mp.sqrt(5) * d / l)),
    "gp_exponential_cov": gp_cov_cross(lambda s, l, d: s ** 2 * mp.exp(-d / l)),
    "gp_periodic_cov": gp_periodic_cov,
    "append_array": lambda a, b: list(a) + list(b),
    "sqrt2": lambda: mp.sqrt(2),
})


EXTRA_DENS["von_mises"] = vec_density([
    ((0, 1, 2), lambda y, m, k: k * mp.cos(m - y)),
    ((), lambda y, m, k: -mp.log(2 * mp.pi)),
    ((2,), lambda y, m, k: -mp.log(mp.besseli(0, k)))])


def categorical_logit_glm(args, flags, propto):
    y, x, a, b = args
    if not inc(propto, flags, (1, 2, 3)):
        return mpf(0)
    ys = flat(y) if isinstance(y, list) else [y]
    xr = [list(x)] if isinstance(x, RVec) else [list(r) for r in x]
    nc = len(b[0])
    tot = []
    n = len(ys) if len(xr) == 1 else len(xr)
    for i in range(n):
        row = xr[i if len(xr) > 1 else 0]
        lin = [mp.fsum(row[k] * b[k][c] for k in range(len(row))) + a[c] for c in range(nc)]
        tot.append(lin[ys[i if len(ys) > 1 else 0] - 1] - lse(lin))
    return term_sum(tot)


def ordered_logistic_glm(args, flags, propto):
    y, x, b, c = args
    if not inc(propto, flags, (1, 2, 3)):
        return mpf(0)
    eta = lin_pred(x, [mpf(0)], b)
    return ordered_logistic([y, Vec(eta), c], [False, False, False], False)


EXTRA_DENS["categorical_logit_glm"] = categorical_logit_glm
EXTRA_DENS["ordered_logistic_glm"] = ordered_logistic_glm


def eigen_sym(m):
    E, Q = mp.eigsy(to_mp(m))
    return E, Q


def eigenvectors_sym(m):
    E, Q = eigen_sym(m)
    return Mat([[Q[i, j] for j in range(Q.cols)] for i in range(Q.rows)])


def eigenvalues_sym(m):
    E, Q = eigen_sym(m)
    return Vec([E[i] for i in range(len(E))])


def matrix_exp(m):
    X = mp.expm(to_mp(m))
    return Mat([[X[i, j] for j in range(X.cols)] for i in range(X.rows)])


F.update({"eigenvectors_sym": eigenvectors_sym, "eigenvalues_sym": eigenvalues_sym,
          "matrix_exp": matrix_exp})


def mat_of(m):
    return Mat([[m[i, j] for j in range(m.cols)] for i in range(m.rows)])


def quad_form(A, B):
    if not isinstance(B, Mat):
        return mp.fsum(p * q for p, q in zip(B, matmul(A, Vec(B))))
    return matmul(transpose(B), matmul(A, B))


def quad_form_sym(A, B):
    r = quad_form(A, B)
    if isinstance(r, Mat):
        n = len(r)
        return Mat([[(r[i][j] + r[j][i]) / 2 for j in range(n)] for i in range(n)])
    return r


F.update({
    "quad_form": quad_form, "quad_form_sym": quad_form_sym,
    "determinant": lambda m: mp.det(to_mp(m)),
    "log_determinant": lambda m: mp.log(abs(mp.det(to_mp(m)))),
    "inverse": lambda m: mat_of(mp.inverse(to_mp(m))),
    "inverse_spd": lambda m: mat_of(mp.inverse(to_mp(m))),
    "trace": lambda m: mp.fsum(m[i][i] for i in range(len(m))),
    "symmetrize_from_lower_tri": lambda m: Mat([[m[max(i, j)][min(i, j)] for j in range(len(m))] for i in range(len(m))]),
    "bessel_first_kind": lambda v, x: map1(lambda t: mp.besselj(v, t), x),
    "modified_bessel_first_kind": lambda v, x: map1(lambda t: mp.besseli(v, t), x),
    "log_modified_bessel_first_kind": lambda v, x: map1(lambda t: mp.log(mp.besseli(v, t)), x),
    "rank": lambda x, s: sum(1 for e in flat(x) if e < flat(x)[s - 1]),
    "sort_asc": lambda x: type(x)(sorted(flat(x))),
    "sort_desc": lambda x: type(x)(sorted(flat(x), reverse=True)),
    "cov_exp_quad": lambda *a: F["gp_exp_quad_cov"](*a),
})


def solve_left(A, b):
    Am = to_mp(A)
    if isinstance(b, Mat):
        cols = [mp.lu_solve(Am, matrix([row[j] for row in b])) for j in range(len(b[0]))]
        return Mat([[cols[j][i] for j in range(len(cols))] for i in range(len(b))])
    return Vec([x for x in mp.lu_solve(Am, matrix(list(b)))])


def solve_right(b, A):
    At = transpose(A)
    if isinstance(b, Mat):
        return transpose(solve_left(At, transpose(b)))
    return RVec(list(solve_left(At, Vec(list(b)))))


F.update({"mdivide_left": solve_left, "mdivide_left_tri_low": solve_left, "mdivide_left_spd": solve_left,
          "mdivide_right": solve_right, "mdivide_right_tri_low": solve_right, "mdivide_right_spd": solve_right})


def linspaced(n, lo, hi):
    if n == 0:
        return []
    if n == 1:
        return [mpf(hi)]
    step = (mpf(hi) - lo) / (n - 1)
    return [mpf(lo) + i * step for i in range(n - 1)] + [mpf(hi)]


F.update({
    "linspaced_vector": lambda n, lo, hi: Vec(linspaced(n, lo, hi)),
    "linspaced_row_vector": lambda n, lo, hi: RVec(linspaced(n, lo, hi)),
    "linspaced_array": lambda n, lo, hi: linspaced(n, lo, hi),
    "to_int": lambda x: [F["to_int"](v) for v in x] if isinstance(x, list) else int(mp.floor(x) if x >= 0 else mp.ceil(x)),
})

F.update({
    "gamma_p": lambda a, x: map2(reg_lower, a, x) if not (is_scalar(a) and is_scalar(x)) else reg_lower(a, x),
    "gamma_q": lambda a, x: map2(reg_upper, a, x) if not (is_scalar(a) and is_scalar(x)) else reg_upper(a, x),
})


def csr_matrix_times_vector(m, n, w, v, u, b):
    """The m x n matrix with values w, 1-based column indices v and 1-based
    row starts u (compressed sparse rows), times the vector b."""
    w, b = flat(w), flat(b)
    if len(u) != m + 1 or len(v) != len(w) or len(b) != n:
        raise StanReject("csr_matrix_times_vector: sizes of u, v, w and b do not match m and n")
    if u[0] != 1 or u[m] - 1 != len(w) or any(u[i] > u[i + 1] for i in range(m)):
        raise StanReject("csr_matrix_times_vector: u must start at 1, not decrease, and end at size(w) + 1")
    if any(not 1 <= j <= n for j in v):
        raise StanReject("csr_matrix_times_vector: v has a column index outside 1..n")
    return Vec([mp.fsum(w[k] * b[v[k] - 1] for k in range(u[i] - 1, u[i + 1] - 1))
                for i in range(m)])


F.update({"csr_matrix_times_vector": csr_matrix_times_vector})


def _qr_thin(m):
    """(Q, R, k) of the thin QR decomposition of the r x c matrix `m`, with
    k = min(r, c), Q r x k, R k x c and R's diagonal made non-negative by
    flipping the sign of a row of R and the matching column of Q, as Stan
    Math's qr_thin_Q and qr_thin_R do after Eigen's Householder QR. A QR
    with a non-negative diagonal is unique when the leading k columns have
    full rank, so it does not depend on how the factorisation was computed.
    With a zero on the diagonal the factorisation is not unique, and Stan's
    answer depends on Eigen's Householder vectors; that case is refused."""
    r = len(m)
    c = mat_cols(m)
    k = min(r, c)
    A = to_mp(m)
    lead = A if c <= r else to_mp(Mat([list(row[:k]) for row in m]))
    Q, R = mp.qr(lead, mode="skinny")
    Q = [[Q[i, j] for j in range(k)] for i in range(r)]
    R = [[R[i, j] for j in range(k)] for i in range(k)]
    if c > k:
        # A = Q [R1 R2] with R2 = Q' A2 for the remaining columns.
        for i in range(k):
            R[i].extend(mp.fsum(Q[p][i] * m[p][j] for p in range(r)) for j in range(k, c))
    for i in range(k):
        # Numerically zero: a rank-deficient matrix leaves a diagonal entry of
        # a few eps times the column's norm, not an exact 0.
        colnorm = mp.sqrt(mp.fsum(lead[p, i] ** 2 for p in range(r)))
        if abs(R[i][i]) <= colnorm * mp.eps * 2 ** 30:
            raise Unsupported("qr of a matrix with a zero on R's diagonal")
        if R[i][i] < 0:
            R[i] = [-e for e in R[i]]
            for row in Q:
                row[i] = -row[i]
    for i in range(k):
        for j in range(min(i, c)):
            R[i][j] = mpf(0)
    return Q, R, k


def qr_thin_Q(m):
    if not len(m) or not mat_cols(m):
        return Mat()
    return Mat(_qr_thin(m)[0])


def qr_thin_R(m):
    if not len(m) or not mat_cols(m):
        return Mat()
    return Mat(_qr_thin(m)[1])


def qr_R(m):
    """The r x c upper trapezoidal R of the full QR: the thin R with zero rows
    below it."""
    if not len(m) or not mat_cols(m):
        return Mat()
    _, R, k = _qr_thin(m)
    return Mat(R + [[mpf(0)] * mat_cols(m) for _ in range(len(m) - k)])


def qr_Q(m):
    """The full r x r Q. Its columns past min(r, c) are any orthonormal
    completion, which is not unique, so only r <= c is supported."""
    if not len(m) or not mat_cols(m):
        return Mat()
    if len(m) > mat_cols(m):
        raise Unsupported("qr_Q of a matrix with more rows than columns")
    return Mat(_qr_thin(m)[0])


F.update({"qr_thin_Q": qr_thin_Q, "qr_thin_R": qr_thin_R, "qr_Q": qr_Q, "qr_R": qr_R})


def _rows(x):
    """The rows of a matrix, or the one row of a vector, as lists."""
    if isinstance(x, Mat):
        return [list(r) for r in x]
    return [list(x)]


def rows_dot_product(a, b):
    """Stan's rows_dot_product: for matrices, the vector of dot products of
    matching rows; for two (row) vectors, the elementwise products, since
    each row of a column vector holds one element."""
    if isinstance(a, Mat):
        return Vec([mp.fsum(p * q for p, q in zip(r, s)) for r, s in zip(_rows(a), _rows(b))])
    return Vec([p * q for p, q in zip(a, b)]) if isinstance(a, Vec) else Vec(
        [mp.fsum(p * q for p, q in zip(a, b))])


def columns_dot_product(a, b):
    if isinstance(a, Mat):
        return RVec([mp.fsum(p * q for p, q in zip(r, s))
                     for r, s in zip(transpose(a), transpose(b))])
    return RVec([p * q for p, q in zip(a, b)]) if isinstance(a, RVec) else RVec(
        [mp.fsum(p * q for p, q in zip(a, b))])


F.update({"rows_dot_product": rows_dot_product, "columns_dot_product": columns_dot_product,
          "rows_dot_self": lambda a: rows_dot_product(a, a),
          "columns_dot_self": lambda a: columns_dot_product(a, a)})

CDFS.update({
    "gumbel_cdf": multiplied(lambda y, m, b: mp.exp(-mp.exp(-(y - m) / b))),
    "gumbel_lcdf": summed(lambda y, m, b: -mp.exp(-(y - m) / b)),
    "gumbel_lccdf": summed(lambda y, m, b: mp.log(-mp.expm1(-mp.exp(-(y - m) / b)))),
})


def wiener_first_passage(x, w):
    """g(x, w) such that the first-passage density of a Wiener process with
    unit boundary separation, no drift and starting point w, at normalized
    time x, is g. Summed to the working precision with whichever of the
    two series (Navarro and Fuss 2009) converges faster: the small-time
    series sum_k (w + 2k) exp(-(w + 2k)^2 / (2x)) / sqrt(2 pi x^3) over all
    integers k, or the large-time series pi sum_{k>=1} k exp(-k^2 pi^2 x / 2)
    sin(k pi w). Both are exact; Stan Math truncates them at an error bound
    of 1e-6 (WIENER_ERR in wiener_lpdf.hpp)."""
    eps = mpf(2) ** (-mp.prec - 16)
    if x < 1:
        tot = mpf(0)
        k = 0
        while True:
            terms = [(w + 2 * k) * mp.exp(-(w + 2 * k) ** 2 / (2 * x))]
            if k:
                terms.append((w - 2 * k) * mp.exp(-(w - 2 * k) ** 2 / (2 * x)))
            tot += mp.fsum(terms)
            if k > 2 and max(abs(t) for t in terms) <= eps * abs(tot):
                break
            k += 1
        return tot / mp.sqrt(2 * mp.pi * x ** 3)
    tot = mpf(0)
    k = 1
    while True:
        # The bound of the term, without sin(k pi w): that factor is near 0
        # for some k (w = 1/2 at every even k) and must not end the sum.
        m = k * mp.exp(-(k * k) * mp.pi ** 2 * x / 2)
        tot += m * mp.sin(k * mp.pi * w)
        # m falls faster than any geometric series once k^2 x > 1, so the
        # rest of the sum is below m; the floor eps * eps ends the loop at w = 0.
        if k > 2 and k * k * x > 1 and m <= eps * max(abs(tot), eps):
            break
        k += 1
    return mp.pi * tot


def wiener(args, flags, propto):
    """wiener_lpdf(y | alpha, tau, beta, delta), Stan's four-parameter
    first-passage density of the upper boundary, without truncating its
    series. The five- and seven-parameter forms (sv, sw, st0) are not
    supported."""
    if len(args) != 5:
        raise Unsupported("wiener_lpdf with %d arguments" % len(args))
    if propto and not any(flags):
        return mpf(0)
    cols, n = bcast(args)
    if any(c is not None and len(c) == 0 for c in cols):
        return mpf(0)
    tot = []
    for i in range(n):
        y, a, tau, beta, delta = pick(cols, args, i, n)
        if not (y > 0 and a > 0 and mp.isfinite(a) and tau > 0 and mp.isfinite(tau)
                and 0 <= beta <= 1 and mp.isfinite(delta)):
            raise StanReject("wiener_lpdf argument out of its domain")
        if y <= tau:
            raise StanReject("wiener_lpdf: y must exceed the nondecision time")
        w = 1 - beta
        a2 = a * a
        x = (y - tau) / a2
        g = wiener_first_passage(x, w)
        tot.append(delta * a * w - delta ** 2 * x * a2 / 2 - mp.log(a2) + mp.log(g))
    return term_sum(tot)


EXTRA_DENS["wiener"] = wiener
