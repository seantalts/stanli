from mpmath import mp, mpf
from mpvals import StanReject, Unsupported, flat, is_scalar, term_sum


def lg(x):
    return mp.loggamma(x)


def log1m(x):
    return mp.log1p(-x)


def lchoose(n, k):
    return lg(n + 1) - lg(k + 1) - lg(n - k + 1)


def xlogy(x, y):
    if x == 0:
        return mpf(0)
    return x * mp.log(y)


def xlog1my(x, y):
    if x == 0:
        return mpf(0)
    return x * mp.log1p(-y)


def log_inv_logit(a):
    return -mp.log1p(mp.exp(-a)) if a >= 0 else a - mp.log1p(mp.exp(a))


def log1m_inv_logit(a):
    return -mp.log1p(mp.exp(a)) if a <= 0 else -a - mp.log1p(mp.exp(-a))


def nlsp():
    return -mp.log(mp.sqrt(2 * mp.pi))


def _terms():
    T = {}

    def d(name, *terms):
        T[name] = terms

    d("normal", ((), lambda y, m, s: nlsp()), ((2,), lambda y, m, s: -mp.log(s)),
      ((0, 1, 2), lambda y, m, s: -((y - m) / s) ** 2 / 2))
    d("std_normal", ((), lambda y: nlsp()), ((0,), lambda y: -y * y / 2))
    d("lognormal", ((2,), lambda y, m, s: -mp.log(s)),
      ((0,), lambda y, m, s: -mp.log(y)),
      ((0, 1, 2), lambda y, m, s: nlsp() - ((mp.log(y) - m) / s) ** 2 / 2))
    d("student_t", ((1,), lambda y, n, m, s: lg((n + 1) / 2) - lg(n / 2) - mp.log(n) / 2),
      ((), lambda y, n, m, s: -mp.log(mp.pi) / 2), ((3,), lambda y, n, m, s: -mp.log(s)),
      ((0, 1, 2, 3), lambda y, n, m, s: -(n / 2 + mpf(1) / 2) * mp.log1p(((y - m) / s) ** 2 / n)))
    d("cauchy", ((), lambda y, m, s: -mp.log(mp.pi)), ((2,), lambda y, m, s: -mp.log(s)),
      ((0, 1, 2), lambda y, m, s: -mp.log1p(((y - m) / s) ** 2)))
    d("exponential", ((1,), lambda y, b: mp.log(b)), ((0, 1), lambda y, b: -b * y))
    d("beta", ((1,), lambda y, a, b: -lg(a)), ((2,), lambda y, a, b: -lg(b)),
      ((1, 2), lambda y, a, b: lg(a + b)),
      ((0, 1), lambda y, a, b: (a - 1) * mp.log(y)),
      ((0, 2), lambda y, a, b: (b - 1) * log1m(y)))
    d("gamma", ((1,), lambda y, a, b: -lg(a)), ((1, 2), lambda y, a, b: a * mp.log(b)),
      ((0, 1), lambda y, a, b: (a - 1) * mp.log(y)), ((0, 2), lambda y, a, b: -b * y))
    d("inv_gamma", ((1,), lambda y, a, b: -lg(a)), ((1, 2), lambda y, a, b: a * mp.log(b)),
      ((0, 1), lambda y, a, b: -(a + 1) * mp.log(y)), ((0, 2), lambda y, a, b: -b / y))
    d("binomial", ((), lambda n, N, t: lchoose(N, n)),
      ((2,), lambda n, N, t: xlogy(n, t) + xlog1my(N - n, t)))
    d("binomial_logit", ((), lambda n, N, a: lchoose(N, n)),
      ((2,), lambda n, N, a: n * log_inv_logit(a) + (N - n) * log1m_inv_logit(a)))
    d("bernoulli", ((1,), lambda n, t: mp.log(t) if n else log1m(t)))
    d("bernoulli_logit", ((1,), lambda n, a: log_inv_logit(a) if n else log1m_inv_logit(a)))
    d("poisson", ((), lambda n, l: -lg(n + 1)), ((1,), lambda n, l: xlogy(n, l) - l))
    d("poisson_log", ((), lambda n, a: -lg(n + 1)), ((1,), lambda n, a: n * a - mp.exp(a)))
    d("uniform", ((0, 1, 2), lambda y, a, b: mpf(0) if a <= y <= b else mpf("-inf")),
      ((1, 2), lambda y, a, b: -mp.log(b - a)))
    d("double_exponential", ((), lambda y, m, s: -mp.log(2)), ((2,), lambda y, m, s: -mp.log(s)),
      ((0, 1, 2), lambda y, m, s: -abs(y - m) / s))
    d("logistic", ((2,), lambda y, m, s: -mp.log(s)),
      ((0, 1, 2), lambda y, m, s: -(y - m) / s),
      ((0, 1, 2), lambda y, m, s: -2 * mp.log1p(mp.exp(-(y - m) / s))))
    d("weibull", ((1,), lambda y, a, s: mp.log(a)), ((1, 2), lambda y, a, s: -a * mp.log(s)),
      ((0, 1), lambda y, a, s: (a - 1) * mp.log(y)), ((0, 1, 2), lambda y, a, s: -(y / s) ** a))
    d("chi_square", ((1,), lambda y, n: -(n / 2) * mp.log(2) - lg(n / 2)),
      ((0, 1), lambda y, n: (n / 2 - 1) * mp.log(y)), ((0,), lambda y, n: -y / 2))
    d("inv_chi_square", ((1,), lambda y, n: -(n / 2) * mp.log(2) - lg(n / 2)),
      ((0, 1), lambda y, n: -(n / 2 + 1) * mp.log(y)), ((0,), lambda y, n: -1 / (2 * y)))
    d("scaled_inv_chi_square",
      ((0, 1, 2), lambda y, nu, s: mpf(0) if y > 0 else mpf("-inf")),
      ((1,), lambda y, nu, s: (nu / 2) * mp.log(nu / 2) - lg(nu / 2)),
      ((1, 2), lambda y, nu, s: nu * mp.log(s)),
      ((0, 1), lambda y, nu, s: -(nu / 2 + 1) * mp.log(y)),
      ((0, 1, 2), lambda y, nu, s: -(nu / 2) * s * s / y))
    d("gumbel", ((2,), lambda y, m, b: -mp.log(b)),
      ((0, 1, 2), lambda y, m, b: -(y - m) / b),
      ((0, 1, 2), lambda y, m, b: -mp.exp(-((y - m) / b))))
    d("frechet", ((1,), lambda y, a, s: mp.log(a)),
      ((0, 1), lambda y, a, s: -(a + 1) * mp.log(y)),
      ((1, 2), lambda y, a, s: a * mp.log(s)),
      ((0, 1, 2), lambda y, a, s: -(s / y) ** a))
    d("skew_normal", ((), lambda y, m, s, a: -mp.log(2 * mp.pi) / 2),
      ((2,), lambda y, m, s, a: -mp.log(s)),
      ((0, 1, 2), lambda y, m, s, a: -((y - m) / s) ** 2 / 2),
      ((0, 1, 2, 3), lambda y, m, s, a: mp.log(mp.erfc(-a * ((y - m) / s) / mp.sqrt(2)))))
    d("exp_mod_normal", ((), lambda y, m, s, l: -mp.log(2)),
      ((3,), lambda y, m, s, l: mp.log(l)),
      ((0, 1, 2, 3), lambda y, m, s, l: l * (m - y + l * s * s / 2)),
      ((0, 1, 2, 3), lambda y, m, s, l: mp.log(mp.erfc((m - y + l * s * s) / (mp.sqrt(2) * s)))))
    d("skew_double_exponential", ((), lambda y, m, s, t: mp.log(2)),
      ((2,), lambda y, m, s, t: -mp.log(s)),
      ((3,), lambda y, m, s, t: mp.log(t)),
      ((3,), lambda y, m, s, t: log1m(t)),
      ((0, 1, 2, 3), lambda y, m, s, t: -2 * ((1 - t) * (m - y) / s if y < m else t * (y - m) / s)))
    d("beta_proportion", ((2,), lambda y, m, k: lg(k)),
      ((1, 2), lambda y, m, k: -lg(m * k) - lg(k - m * k)),
      ((0, 1, 2), lambda y, m, k: (m * k - 1) * mp.log(y) + (k - m * k - 1) * log1m(y)))
    d("loglogistic", ((1, 2), lambda y, a, b: mp.log(b)),
      ((1, 2), lambda y, a, b: -b * mp.log(a)),
      ((0, 1, 2), lambda y, a, b: (b - 1) * mp.log(y)),
      ((0, 1, 2), lambda y, a, b: -2 * mp.log1p((y / a) ** b)))
    d("pareto", ((0, 1, 2), lambda y, ym, a: mpf(0) if y >= ym else mpf("-inf")),
      ((2,), lambda y, ym, a: mp.log(a)),
      ((0, 2), lambda y, ym, a: -(a + 1) * mp.log(y)),
      ((1, 2), lambda y, ym, a: a * mp.log(ym)))
    d("pareto_type_2", ((3,), lambda y, m, l, a: mp.log(a)),
      ((2,), lambda y, m, l, a: -mp.log(l)),
      ((0, 1, 2, 3), lambda y, m, l, a: -(a + 1) * mp.log1p((y - m) / l)))
    d("rayleigh", ((0,), lambda y, s: mp.log(y)),
      ((1,), lambda y, s: -2 * mp.log(s)),
      ((0, 1), lambda y, s: -mpf("0.5") * (y / s) ** 2))
    d("neg_binomial_2",
      ((2,), lambda n, m, p: lchoose(n + p - 1, n)),
      ((1,), lambda n, m, p: xlogy(n, m)),
      ((1, 2), lambda n, m, p: -n * mp.log(m + p) + p * (mp.log(p) - mp.log(m + p))))
    d("neg_binomial_2_log",
      ((2,), lambda n, e, p: lchoose(n + p - 1, n)),
      ((1,), lambda n, e, p: n * e),
      ((1, 2), lambda n, e, p: -n * mp.log(mp.exp(e) + p)
                               + p * (mp.log(p) - mp.log(mp.exp(e) + p))))
    return T


TERMS = _terms()


def arity(name):
    return len(TERMS[name][0][1].__code__.co_varnames) if name in TERMS else None


def _check_domain(name, vals):
    if name == "pareto_type_2" and vals[0] < vals[1]:
        raise StanReject("pareto_type_2_lpdf: Random variable is less than location parameter")


def lpdf(name, args, ads, propto):
    if name not in TERMS:
        raise Unsupported("density " + name)
    terms = TERMS[name]
    n = None
    cols = []
    for a in args:
        if isinstance(a, list):
            f = flat(a)
            cols.append(f)
            if n is None or len(f) > n:
                n = len(f)
            if len(f) == 0:
                return mpf(0)
        else:
            cols.append(None)
    if n is None:
        n = 1
    if name == "pareto_type_2":
        for i in range(n):
            vals = [args[k] if c is None else (c[i] if len(c) == n else c[0])
                    for k, c in enumerate(cols)]
            _check_domain(name, vals)
    total = []
    for deps, fn in terms:
        if propto and not any(ads[i] for i in deps):
            continue
        for i in range(n):
            vals = [args[k] if c is None else (c[i] if len(c) == n else c[0])
                    for k, c in enumerate(cols)]
            val = fn(*vals)
            if val == mpf("-inf"):
                return mpf("-inf")
            total.append(val)
    return term_sum(total) if total else mpf(0)
