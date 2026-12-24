#!/usr/bin/env python3
"""Tests for stanli.laplace_whiten, the experimental whitening builder.

Needs numpy and scipy. Run against an installed wheel or a local build:

    PYTHONPATH=python python3 tests/test_laplace_whiten.py
"""
import pathlib
import sys
import warnings

try:
    import numpy as np
    import scipy.optimize
    import scipy.sparse
except ImportError as exc:
    # wheels.yml installs both before it runs this file.
    sys.exit(f"FAIL {pathlib.Path(__file__).name}: needs numpy and scipy ({exc})")

import stanli

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_whiten import radon_data  # noqa: E402

CENTRED = """
data {
  int<lower=0> J;
  int<lower=0> N;
  array[N] int<lower=1, upper=J> county_idx;
  vector[N] log_uppm;
  vector[N] floor_measure;
  vector[N] log_radon;
}
parameters {
  real mu_alpha;
  real<lower=0> sigma_alpha;
  vector[J] alpha;
  vector[2] beta;
  real<lower=0> sigma_y;
}
model {
  sigma_alpha ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  mu_alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  alpha ~ normal(mu_alpha, sigma_alpha);
  log_radon ~ normal(alpha[county_idx] + log_uppm * beta[1]
                     + floor_measure * beta[2], sigma_y);
}
"""

NONCENTRED = """
data {
  int<lower=0> J;
  int<lower=0> N;
  array[N] int<lower=1, upper=J> county_idx;
  vector[N] log_uppm;
  vector[N] floor_measure;
  vector[N] log_radon;
}
parameters {
  vector[J] alpha_raw;
  vector[2] beta;
  real mu_alpha;
  real<lower=0> sigma_alpha;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[J] alpha = mu_alpha + sigma_alpha * alpha_raw;
}
model {
  sigma_alpha ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  mu_alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  alpha_raw ~ normal(0, 1);
  log_radon ~ normal(alpha[county_idx] + log_uppm * beta[1]
                     + floor_measure * beta[2], sigma_y);
}
"""

STRUCTURED = """
parameters {
  real<lower=0> tau;
  simplex[4] s;
  cholesky_factor_corr[3] Lc;
  vector[2] v;
}
model {
  tau ~ exponential(1);
  Lc ~ lkj_corr_cholesky(2);
  v ~ normal(0, 1);
}
"""

SADDLE = """
parameters {
  real x;
  real y;
}
model {
  target += x^2 / 2 - x^4 / 4;
  y ~ normal(0.5 * x, 1);
}
"""

J = 12


def centred():
    return stanli.Model(stan_code=CENTRED, data=radon_data(J=J, N=120, seed=5))


def test_latent_selects_index_range():
    m = stanli.Model(stan_code=STRUCTURED)
    _, report = stanli.laplace_whiten(m, latent=["s", "v"],
                                      init=np.zeros(m.n_unconstrained))
    assert list(report.latent_index) == [1, 2, 3, 7, 8], report.latent_index
    assert report.n_latent == 5 and report.n_theta == 4


def test_theta_hat_matches_dense_reference():
    m = centred()
    n = m.n_unconstrained
    whitened, report = stanli.laplace_whiten(m, latent=["alpha"], seed=1)
    iu = np.arange(2, 2 + J)
    it = np.setdiff1d(np.arange(n), iu)
    assert list(report.latent_index) == list(iu)

    def best_u(theta, u0):
        q = np.empty(n)
        q[it] = theta

        def f(u):
            q[iu] = u
            lp, g = m.log_prob_grad(q)
            return -lp, -g[iu]
        r = scipy.optimize.minimize(f, u0, jac=True, method="L-BFGS-B",
                                    options=dict(maxiter=2000, gtol=1e-10,
                                                 ftol=1e-15, maxcor=20))
        q[iu] = r.x
        return q.copy()

    def neg_marginal(theta):
        q = best_u(theta, np.zeros(J))
        lp, _, h = m.log_prob_hessian(q)
        _, logdet = np.linalg.slogdet(-h[np.ix_(iu, iu)])
        return -(lp - 0.5 * logdet)

    start = np.asarray(report.theta_start)
    ref = scipy.optimize.minimize(neg_marginal, start, method="L-BFGS-B",
                                  options=dict(maxiter=200, ftol=1e-14,
                                               gtol=1e-8, eps=1e-6))
    gap = np.abs(np.asarray(report.theta_hat) - ref.x).max()
    value_gap = neg_marginal(np.asarray(report.theta_hat)) - ref.fun
    print(f"  theta_hat max gap {gap:.2e}, objective excess {value_gap:.2e}")
    assert gap <= 2e-3, (report.theta_hat, ref.x)
    assert value_gap <= 1e-5


def test_precision_is_spd_and_factor_reproduces_it():
    m = centred()
    n = m.n_unconstrained
    whitened, report = stanli.laplace_whiten(m, latent=["alpha"], seed=1,
                                             keep_precision=True)
    assert report.n_clipped == 0
    Q = report.precision
    assert np.linalg.eigvalsh(Q).min() > 0
    L = report.L.toarray()
    assert np.allclose(np.triu(L, 1), 0)
    P = Q[np.ix_(report.perm, report.perm)]
    assert np.abs(L @ L.T - P).max() <= 1e-9 * np.abs(Q).max()
    assert sorted(report.perm) == list(range(n))
    assert 0 < report.nnz_L / n ** 2 <= 1
    z = np.zeros(n)
    _, _, h = whitened.log_prob_hessian(z)
    assert np.abs(-h - np.eye(n)).max() <= 1e-3, np.abs(-h - np.eye(n)).max()


def test_report_counts_gradients():
    m = centred()
    n = m.n_unconstrained
    _, report = stanli.laplace_whiten(m, latent=["alpha"], seed=1,
                                      hessian="dense", pattern="dense")
    g = report.gradients
    assert g["pattern_hessian"] == 1 + 2 * n
    assert g["final_hessian"] == 1 + 2 * n
    assert g["marginal_mode"] > 0
    assert g["total"] == (g["pattern_hessian"] + g["marginal_mode"]
                          + g["final_hessian"])
    assert report.pathfinder_seconds > 0 and report.wall_seconds > 0
    assert len(report.theta_hat) == report.n_theta


def test_coloured_hessian_uses_fewer_gradients_than_dense():
    m = centred()
    n = m.n_unconstrained
    _, report = stanli.laplace_whiten(m, latent=["alpha"], seed=1)
    g = report.gradients
    assert g["final_hessian"] < 1 + 2 * n


def test_clipping_path_warns_and_counts():
    m = stanli.Model(stan_code=SADDLE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        whitened, report = stanli.laplace_whiten(
            m, latent=["y"], init=np.zeros(2), repair="clip",
            keep_precision=True)
    assert report.n_clipped >= 1
    assert any("clipped" in str(w.message) for w in caught), \
        [str(w.message) for w in caught]
    assert np.linalg.eigvalsh(report.precision).min() > 0
    assert whitened.n_unconstrained == 2
    lp, grad = whitened.log_prob_grad(np.array([0.1, -0.2]))
    assert np.isfinite(lp) and np.all(np.isfinite(grad))


def test_abs_repair_keeps_the_scale_of_a_negative_direction():
    m = stanli.Model(stan_code=SADDLE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, clipped = stanli.laplace_whiten(
            m, latent=["y"], init=np.zeros(2), repair="clip",
            keep_precision=True)
        _, absolute = stanli.laplace_whiten(
            m, latent=["y"], init=np.zeros(2), repair="abs",
            keep_precision=True)
    assert absolute.n_clipped >= 1
    assert any("absolute" in str(w.message) for w in caught)
    w_abs = np.linalg.eigvalsh(absolute.precision)
    w_clip = np.linalg.eigvalsh(clipped.precision)
    assert w_abs.min() > 0
    assert abs(w_abs.min() - abs(absolute.min_eigenvalue)) \
        <= 1e-9 * w_abs.max()
    assert w_clip.min() >= 1e-3 * w_clip.max() * (1 - 1e-9)


def test_unknown_repair_is_refused():
    m = stanli.Model(stan_code=SADDLE)
    refused("repair", m, latent=["y"], init=np.zeros(2), repair="soft")


def test_no_warning_when_precision_is_positive_definite():
    m = centred()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stanli.laplace_whiten(m, latent=["alpha"], seed=1)
    assert not [w for w in caught if "clipped" in str(w.message)]
    assert not [w for w in caught if "max_outer" in str(w.message)]
    assert not [w for w in caught if "inner_iter" in str(w.message)]


def test_iteration_limit_warns():
    m = centred()
    n = m.n_unconstrained
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stanli.laplace_whiten(m, latent=["alpha"], init=np.zeros(n),
                              max_outer=1)
    msgs = [str(w.message) for w in caught]
    assert any("max_outer" in s and "diag_e" in s for s in msgs), msgs
    assert not any("inner_iter" in s for s in msgs), msgs

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stanli.laplace_whiten(m, latent=["alpha"], init=np.zeros(n),
                              max_outer=0, inner_iter=1)
    msgs = [str(w.message) for w in caught]
    assert any("inner_iter" in s and "diag_e" in s for s in msgs), msgs
    assert not any("max_outer" in s for s in msgs), msgs


def refused(match, *args, **kwargs):
    try:
        stanli.laplace_whiten(*args, **kwargs)
    except (ValueError, TypeError) as e:
        assert match in str(e), str(e)
    else:
        raise AssertionError("expected laplace_whiten to refuse: " + match)


def test_bad_latent_names_are_refused():
    m = stanli.Model(stan_code=NONCENTRED, data=radon_data(J=J, N=120, seed=5))
    refused("nope", m, latent=["nope"])
    refused("transformed parameter", m, latent=["alpha"])
    refused("data", m, latent=["J"])
    refused("at least one", m, latent=[])
    refused("twice", m, latent=["alpha_raw", "alpha_raw"])
    refused("list of parameter names", m, latent="alpha_raw")
    refused("already whitened", m.whiten(np.zeros(m.n_unconstrained),
                                         np.arange(m.n_unconstrained),
                                         scipy.sparse.identity(
                                             m.n_unconstrained, format="csc")),
            latent=["alpha_raw"])
    tuple_tp = stanli.Model(
        stan_code=(
            "parameters { real x; }\n"
            "transformed parameters { tuple(real, real) tp = (x, x + 1); }\n"
            "model { x ~ std_normal(); }\n"))
    refused("transformed parameter", tuple_tp, latent=["tp"])


def test_noncentred_latent_block_works():
    m = stanli.Model(stan_code=NONCENTRED, data=radon_data(J=J, N=120, seed=5))
    whitened, report = stanli.laplace_whiten(m, latent=["alpha_raw"], seed=1)
    assert list(report.latent_index) == list(range(J))
    fit = whitened.sample(chains=2, warmup=200, samples=200, seed=1,
                          metric="unit_e", adapt_metric=False, refresh=0)
    assert fit.names == m.sample(chains=1, warmup=10, samples=10,
                                 refresh=0).names


def test_all_latent_has_no_hyperparameters():
    m = stanli.Model(stan_code=STRUCTURED)
    whitened, report = stanli.laplace_whiten(
        m, latent=["tau", "s", "Lc", "v"], init=np.zeros(m.n_unconstrained))
    assert report.n_theta == 0 and len(report.theta_hat) == 0
    assert whitened.n_unconstrained == m.n_unconstrained


def test_unaligned_init_reaches_the_runtime_aligned():
    import ctypes
    from unittest import mock
    from stanli import laplace as laplace_module
    m = stanli.Model(stan_code=STRUCTURED)
    n = m.n_unconstrained
    values = np.linspace(-0.2, 0.3, n)
    raw = np.zeros(1 + 8 * n, dtype=np.uint8)
    unaligned = raw[1:].view(np.float64)
    unaligned[:] = values
    assert not unaligned.flags.aligned
    lib = laplace_module._lib
    original = lib.stanli_laplace_whiten
    offsets = []

    def spy(model, q_start, *rest):
        offsets.append(ctypes.cast(q_start, ctypes.c_void_p).value % 8)
        return original(model, q_start, *rest)

    with mock.patch.object(lib, "stanli_laplace_whiten", spy):
        _, got = stanli.laplace_whiten(m, latent=["s", "v"], init=unaligned,
                                       seed=3)
    _, want = stanli.laplace_whiten(m, latent=["s", "v"], init=values, seed=3)
    assert offsets == [0], offsets
    assert _same(got.q_hat, want.q_hat)
    assert _same(got.theta_hat, want.theta_hat)
    np.testing.assert_array_equal(unaligned, values)

def main():
    failed = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            fn()
            print(f"ok   {name}")
        except Exception as e:  # noqa: BLE001 - report and count everything
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{'FAILED' if failed else 'all passed'}")
    return 1 if failed else 0


def test_default_seed_is_random_and_recorded():
    import random
    random.seed(12345)
    np.random.seed(12345)
    py_before = random.getstate()
    np_before = np.random.get_state()

    m = centred()
    _, r1 = stanli.laplace_whiten(m, latent=["alpha"])
    _, r2 = stanli.laplace_whiten(m, latent=["alpha"])
    assert isinstance(r1.seed, int) and 0 <= r1.seed < 2 ** 32
    assert isinstance(r2.seed, int) and 0 <= r2.seed < 2 ** 32
    assert r1.seed != r2.seed

    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert np_after[0] == np_before[0]
    assert np.array_equal(np_after[1], np_before[1])
    assert np_after[2:] == np_before[2:]


def test_transformed_data_resize_across_seeds():
    # Model whose parameter size changes with transformed-data RNG seed.
    m = stanli.Model(stan_code="""
        transformed data {
          int K = discrete_range_rng(2, 6);
        }
        parameters {
          real mu;
          vector[K] theta;
        }
        model {
          mu ~ std_normal();
          theta ~ normal(mu, 1);
        }
        """)
    orig_n = m.n_unconstrained
    seen_sizes = set()
    for seed in range(1, 15):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            whitened, rep = stanli.laplace_whiten(m, latent=["theta"], seed=seed)
        assert rep.n == whitened.n_unconstrained
        assert m.n_unconstrained == orig_n
        assert rep.n_latent == rep.n - 1 and rep.n_theta == 1
        assert rep.L.shape == (rep.n, rep.n)
        val, grad = whitened.log_prob_grad(np.zeros(rep.n))
        assert np.isfinite(val) and np.all(np.isfinite(grad))
        seen_sizes.add(rep.n)
        if len(seen_sizes) >= 2:
            break
    assert len(seen_sizes) >= 2, f"expected parameter resize across seeds, saw {seen_sizes}"


RESIZED = """
data {
  int<lower=1> J;
  int<lower=1> N;
  array[N] int<lower=1, upper=J> g;
  vector[N] y;
}
transformed data {
  int K = discrete_range_rng(2, 6);
}
parameters {
  vector[K] b;
  real mu;
  real<lower=0> tau;
  vector[J] a;
}
model {
  b ~ normal(0, 1);
  mu ~ normal(0, 1);
  tau ~ normal(0, 1);
  a ~ normal(mu, tau);
  y ~ normal(a[g], 1);
}
"""


def test_latent_block_follows_a_resize_before_it():
    # The run seed changes the size of b, which comes before the latent block,
    # so the latent index must come from the model rebuilt under that seed.
    data = {"J": 4, "N": 12, "g": [1, 2, 3, 4] * 3,
            "y": [0.3, -0.2, 1.1, 0.4, 0.5, -0.1, 0.9, 0.2, 0.1, 0.0, 1.3,
                  0.6]}
    built = stanli.Model(stan_code=RESIZED, data=data)
    n_built = built.n_unconstrained
    for seed in range(1, 41):
        m = stanli.Model(stan_code=RESIZED, data=data)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            whitened, rep = stanli.laplace_whiten(m, latent=["a"], seed=seed)
        if rep.n == n_built:
            continue
        assert list(rep.latent_index) == list(range(rep.n - 4, rep.n)), (
            seed, rep.n, rep.latent_index)
        assert rep.n_theta == rep.n - 4
        val, grad = whitened.log_prob_grad(np.zeros(rep.n))
        assert np.isfinite(val) and np.all(np.isfinite(grad))
        return
    raise AssertionError("no seed in 1..40 resized the parameters")


def _same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b))


def test_builder_arrays_go_straight_to_whiten():
    # The builder's CSC arrays need no scipy round trip: whitening with them
    # gives the model that whitening with report.L gives.
    from unittest import mock
    for model, kwargs in ((centred(), dict(latent=["alpha"], seed=1)),
                          (stanli.Model(stan_code=SADDLE),
                           dict(latent=["y"], init=np.zeros(2)))):
        captured = {}
        real_apply = stanli._model._apply_whitening

        def spy_apply(inner, q_hat, perm, col_ptr, row_idx, values, lowrank):
            captured["lowrank"] = lowrank
            return real_apply(inner, q_hat, perm, col_ptr, row_idx, values,
                              lowrank)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with mock.patch.object(stanli._model, "_apply_whitening",
                                   side_effect=spy_apply):
                whitened, rep = stanli.laplace_whiten(model, **kwargs)
        assert isinstance(rep.L, scipy.sparse.csc_matrix)
        assert whitened._is_whitened
        via = model.whiten(rep.q_hat, rep.perm, rep.L,
                           lowrank=captured["lowrank"])
        assert via._is_whitened
        rng = np.random.default_rng(2)
        for _ in range(3):
            z = 0.3 * rng.standard_normal(rep.n)
            a, b = whitened.log_prob_grad(z), via.log_prob_grad(z)
            assert a[0] == b[0] and _same(a[1], b[1])


def test_report_factor_is_a_tuple_without_scipy():
    from unittest import mock
    m = centred()
    want_model, want = stanli.laplace_whiten(m, latent=["alpha"], seed=1)
    with mock.patch.dict(sys.modules, {"scipy": None, "scipy.sparse": None}):
        whitened, rep = stanli.laplace_whiten(m, latent=["alpha"], seed=1)
    indptr, indices, data = rep.L
    assert _same(indptr, want.L.indptr) and _same(indices, want.L.indices)
    assert _same(data, want.L.data)
    z = np.linspace(-0.5, 0.5, rep.n)
    a, b = whitened.log_prob_grad(z), want_model.log_prob_grad(z)
    assert a[0] == b[0] and _same(a[1], b[1])
    via = m.whiten(rep.q_hat, rep.perm, rep.L)
    assert via.log_prob_grad(z)[0] == a[0]


def test_default_pathfinder_draws_come_from_the_runtime():
    import ctypes
    import stanli.laplace as lp

    def mean(m, num_draws):
        out = np.empty(m.n_unconstrained)
        err = ctypes.create_string_buffer(4096)
        interrupted = ctypes.c_int(0)
        cb = lp._abi.stanli_run_callbacks()
        lp._lib.stanli_run_callbacks_init(ctypes.byref(cb))
        cb.interrupted = ctypes.pointer(interrupted)
        rc = lp._lib.stanli_pathfinder_mean(
            m._handle, 3, 1, num_draws, lp._dptr(out), ctypes.byref(cb),
            err, len(err))
        assert rc == 0, err.value
        return out

    # max(1000, min(20 n, 20000, 25000000 // n)): 1000 for n = 17, 1300 for
    # n = 65.
    for j, count in ((J, 1000), (60, 1300)):
        m = stanli.Model(stan_code=CENTRED, data=radon_data(J=j, N=240, seed=5))
        assert m.n_unconstrained == j + 5
        assert _same(mean(m, 0), mean(m, count))
        assert _same(lp._pathfinder_mean(m, 3, m.n_unconstrained),
                     mean(m, count))


PRINTING = """
parameters {
  real mu;
  real<lower=0> tau;
  @latent vector[3] a;
}
model {
  print("lp");
  mu ~ normal(0, 1);
  tau ~ normal(0, 1);
  a ~ normal(mu, tau);
}
"""


def test_callbacks_cannot_close_or_reenter_the_model_during_the_build():
    # The model's print output reaches sys.stdout from the poll callback
    # while Pathfinder (no init) runs on the handle, and when the builder's
    # output is flushed. A stream that closes the model or calls into it there must get
    # an error, not free or change the handle under the running call.
    from unittest import mock
    from stanli import laplace as lp

    for init in (None, "zeros"):
        m = stanli.Model(stan_code=PRINTING)
        q = np.zeros(m.n_unconstrained)
        running = []
        seen = {}
        marked = []

        def track(name, real):
            def call(*args):
                marked.append((name, m._in_native_call))
                running.append(name)
                try:
                    return real(*args)
                finally:
                    running.pop()
            return call

        class HostileStdout:
            def write(self, text):
                where = running[-1] if running else "outside"
                if not m._in_native_call:
                    # Without the guard, close() here would free the handle
                    # under the running call; record instead.
                    seen.setdefault(where, []).append("unguarded")
                    return len(text)
                for attempt in (m.close, lambda: m.log_prob_grad(q)):
                    try:
                        attempt()
                    except RuntimeError as exc:
                        seen.setdefault(where, []).append(str(exc))
                    else:
                        seen.setdefault(where, []).append("ran")
                return len(text)

            def flush(self):
                pass

        old = sys.stdout
        sys.stdout = HostileStdout()
        try:
            with warnings.catch_warnings(), mock.patch.object(
                    lp._lib, "stanli_laplace_whiten",
                    track("builder", lp._lib.stanli_laplace_whiten)), \
                    mock.patch.object(
                        lp._lib, "stanli_pathfinder_mean",
                        track("pathfinder",
                              lp._lib.stanli_pathfinder_mean)):
                warnings.simplefilter("ignore")
                whitened, _ = stanli.laplace_whiten(
                    m, seed=1, init=None if init is None else q)
        finally:
            sys.stdout = old
        # Each C entry point starts with the Model marked as busy.
        assert {name for name, _ in marked} == (
            {"builder", "pathfinder"} if init is None else {"builder"}), marked
        assert all(flag for _, flag in marked), (init, marked)
        # Pathfinder flushes while it runs; the builder's output arrives
        # when its capture ends, still inside its guarded call.
        assert seen, (init, "no output reached sys.stdout")
        if init is None:
            assert "pathfinder" in seen, seen
        for where, results in seen.items():
            assert "unguarded" not in results, (init, where, results)
            assert "ran" not in results, (init, where, results)
            for text in results:
                assert ("native call is active" in text
                        or "re-entered" in text), (init, where, text)
        # Both the model and the whitened one still work.
        lp_value, grad = m.log_prob_grad(q)
        assert np.isfinite(lp_value) and np.all(np.isfinite(grad))
        lp_value, grad = whitened.log_prob_grad(np.zeros(m.n_unconstrained))
        assert np.isfinite(lp_value) and np.all(np.isfinite(grad))


if __name__ == "__main__":
    sys.exit(main())
