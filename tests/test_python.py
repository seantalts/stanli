#!/usr/bin/env python3
"""Tests for the Python package: the ctypes layer and its error paths.

Run against an installed wheel (CI does) or a local build:

    tools/build_wheel.sh && PYTHONPATH=python python3 tests/test_python.py
"""
import base64
import ctypes
import concurrent.futures
import contextlib
import copy
import inspect
import io
import math
import os
import pathlib
import pickle
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
from unittest import mock

import numpy as np

import stanli

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"

FUNCTION_SOURCE = """
functions {
  vector affine(vector x, real a, real b) { return a * x + b; }
  real real_identity(real x) { return x; }
  int int_identity(int x) { return x; }
  matrix scale_matrix(matrix x, real a) { return a * x; }
  matrix flip_matrix(matrix x) { return x'; }
  array[,] int int_matrix(array[,] int x) { return x; }
  array[] int second_row(array[,] int x) { return x[2]; }
  array[,,] real tensor(array[,,] real x) { return x; }
  real tensor_element(array[,,] real x) { return x[2, 1, 3]; }
  array[] vector vectors(array[] vector x) { return x; }
  vector second_vector(array[] vector x) { return x[2]; }
  real numeric(int x) { return x + 10.0; }
  real numeric(real x) { return x + 20.0; }
  real constant() { return 3.5; }
  real density(real sigma) { return normal_lpdf(0.0 | 0.0, sigma); }
}
model {}
"""


def test_function_source_file_and_cached_mir():
    f = stanli.Function("affine", stan_code=FUNCTION_SOURCE)
    assert "Function" in stanli.__all__
    assert repr(f) == "<stanli.Function affine>"
    np.testing.assert_array_equal(f(x=[1, 2, 4], a=2.5, b=-1), [1.5, 4, 9])
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "functions π.stan"
        path.write_text(FUNCTION_SOURCE, encoding="utf-8")
        from_file = stanli.Function("affine", stan_file=path)
        np.testing.assert_array_equal(
            from_file({"x": [1., 2., 4.], "a": 2.5, "b": -1.}), [1.5, 4, 9])
    mir = stanli.stan_to_mir(FUNCTION_SOURCE)
    # A cached function must never re-enter either compiler path.
    with mock.patch("stanli._compile._compile_stan", side_effect=AssertionError):
        cached = stanli.Function("constant", mir=mir)
        assert cached() == 3.5
    with mock.patch.object(
            stanli._runtime._lib, "stanli_has_embedded_stanc",
            return_value=0), \
            mock.patch.object(stanli._compile, "_subprocess_mir",
                              return_value=(mir, [])) as compiler:
        fallback = stanli.Function("constant", stan_code=FUNCTION_SOURCE)
        assert fallback() == fallback() == 3.5
        compiler.assert_called_once_with(FUNCTION_SOURCE)
    for duplicate in (copy.copy, copy.deepcopy, pickle.dumps):
        try:
            duplicate(cached)
        except TypeError:
            pass
        else:
            raise AssertionError("native function handles must not be duplicated")


def test_function_tuple_leaves():
    # A tuple argument is one argument per leaf; a tuple result comes back
    # as a Python tuple of its leaves.
    f = stanli.Function("scaled", stan_code="""
functions {
  tuple(real, vector) scaled(real x, tuple(real, int) p) {
    return (x * p.1, rep_vector(x, p.2));
  }
}
""")
    first, second = f({"x": 1.5, "p.1": 4.0, "p.2": 3})
    assert first == 6.0
    np.testing.assert_array_equal(second, [1.5, 1.5, 1.5])


def test_function_scalar_types_overloads_and_nonfinite():
    mir = stanli.stan_to_mir(FUNCTION_SOURCE)
    integer = stanli.Function("int_identity", mir=mir)
    real = stanli.Function("real_identity", mir=mir)
    assert integer(x=np.int64(41)) == 41
    assert type(integer(x=41)) is int
    assert type(real(x=41)) is float
    assert real(x=np.float32(1.25)) == 1.25
    for value in (-2**31, 2**31 - 1):
        assert integer(x=value) == value
    assert np.isnan(real(x=np.nan))
    assert real(x=np.inf) == np.inf
    assert real(x=-np.inf) == -np.inf
    assert np.signbit(real(x=-0.0))
    numeric = stanli.Function("numeric", mir=mir)
    assert numeric(x=2) == 12.0
    assert numeric(x=2.0) == 22.0
    resolved = stanli.Function("numeric(real)", mir=mir)
    assert resolved(x=2) == 22.0


def test_function_scalar_fast_path_and_array_fallback():
    mir = stanli.stan_to_mir(FUNCTION_SOURCE)
    real = stanli.Function("real_identity", mir=mir)
    integer = stanli.Function("int_identity", mir=mir)
    # Identity must preserve every bit, including signed zero, subnormals,
    # infinities, and a NaN payload, on both the scalar and generic paths.
    values = [0., -0., 1.25, -1e300, 5e-324, float("inf"), -float("inf"),
              struct.unpack("d", struct.pack("Q", 0x7ff8000000000042))[0]]
    for value in values:
        expected = struct.pack("d", real(x=np.asarray(value)))
        assert struct.pack("d", real(x=value)) == expected
    for value in (-2**31, -1, 0, 2**31 - 1):
        assert integer(x=value) == integer(x=np.asarray(value)) == value
        assert type(real(x=value)) is float
    with mock.patch("stanli._function.np.asarray", side_effect=AssertionError):
        assert real(x=1.25) == 1.25
        assert integer(x=17) == 17

    class RealSubclass(float):
        pass

    class IntSubclass(int):
        pass

    for value in (RealSubclass(1.25), IntSubclass(3), np.float32(1.25),
                  np.float64(1.25), np.int64(3), np.uint32(3)):
        with mock.patch("stanli._function.np.asarray", wraps=np.asarray) as convert:
            assert real(x=value) == float(value)
            convert.assert_called_once_with(value)
    for value, error in ((True, TypeError), (np.bool_(False), TypeError),
                         (2**31, OverflowError), (-2**31 - 1, OverflowError),
                         (np.uint64(2**63), OverflowError)):
        try:
            real(x=value)
        except error:
            pass
        else:
            raise AssertionError(f"{value!r} did not raise {error.__name__}")
    assert real(x=-0.0) == 0.0  # recovery after conversion failures


def test_function_concurrent_and_reentrant_calls():
    mir = stanli.stan_to_mir(FUNCTION_SOURCE)
    numeric = stanli.Function("numeric", mir=mir)
    barrier = threading.Barrier(4)

    def calls(worker):
        barrier.wait()
        for i in range(40):
            value = worker * 100 + i
            assert numeric(x=value) == value + 10.
            assert numeric(x=float(value)) == value + 20.

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(calls, range(4)))

    # Invoke the same handle from inside its result callback. Both the native
    # interpreter state and Python argument/result buffers must remain local.
    adapter = stanli._function
    original = adapter._write_result
    entered = False
    nested = []

    @adapter._ResultWriter
    def writer(*args):
        nonlocal entered
        if not entered:
            entered = True
            try:
                nested.append(numeric(x=3.0))
            except BaseException as exc:
                nested.append(exc)
        return original(*args)

    with mock.patch.object(adapter, "_write_result", writer):
        assert numeric(x=7) == 17.
    assert nested == [23.]


def test_function_container_layout_ownership_and_empty_dimensions():
    mir = stanli.stan_to_mir(FUNCTION_SOURCE)
    scale = stanli.Function("scale_matrix", mir=mir)
    # Non-square and strided, so row/column-major mistakes cannot hide.
    x = np.arange(24., dtype=np.float64).reshape(4, 6)[::2, ::-2]
    original = x.copy()
    result = scale(x=x, a=2.)
    np.testing.assert_array_equal(result, 2. * x)
    np.testing.assert_array_equal(stanli.Function("flip_matrix", mir=mir)(x=x), x.T)
    np.testing.assert_array_equal(stanli.Function("second_vector", mir=mir)(x=x), x[1])
    scale(x=x, a=-3.)
    del scale
    np.testing.assert_array_equal(result, 2. * x)
    result[:] = -99
    np.testing.assert_array_equal(x, original)
    ints = stanli.Function("int_matrix", mir=mir)
    ix = np.arange(6, dtype=np.int64).reshape(2, 3)
    np.testing.assert_array_equal(ints(x=ix), ix)
    np.testing.assert_array_equal(stanli.Function("second_row", mir=mir)(x=ix), ix[1])
    assert ints(x=ix).dtype == np.dtype(np.intc)
    tensor = stanli.Function("tensor", mir=mir)
    cube = np.arange(24.).reshape(2, 3, 4)
    np.testing.assert_array_equal(tensor(x=cube), cube)
    assert stanli.Function("tensor_element", mir=mir)(x=cube) == cube[1, 0, 2]
    vectors = stanli.Function("vectors", mir=mir)
    np.testing.assert_array_equal(vectors(x=x), x)
    for shape in ((0, 3), (2, 0)):
        assert ints(x=np.empty(shape, dtype=np.int32)).shape == shape
    assert tensor(x=np.empty((0, 2, 3))).shape == (0, 2, 3)
    assert tensor(x=np.empty((2, 0, 3))).shape == (2, 0, 3)
    assert stanli.Function("affine", mir=mir)(x=[], a=2., b=1.).shape == (0,)


def _unaligned(values, dtype):
    """An unaligned 1-D view that holds `values`, as from a packed buffer."""
    dtype = np.dtype(dtype)
    raw = np.zeros(1 + len(values) * dtype.itemsize, dtype=np.uint8)
    view = raw[1:].view(dtype)
    view[:] = values
    assert not view.flags.aligned
    return view


def test_function_passes_aligned_pointers_for_unaligned_views():
    mir = stanli.stan_to_mir(FUNCTION_SOURCE)
    lib = stanli._runtime._lib
    original = lib.stanli_function_call_values
    seen = []

    def spy(function, args, n, *rest):
        for i in range(n):
            arg = args[i]
            ptr = arg.ints if arg.is_int else arg.reals
            if arg.size:
                address = ctypes.cast(ptr, ctypes.c_void_p).value
                width = ctypes.sizeof(ctypes.c_int if arg.is_int
                                      else ctypes.c_double)
                seen.append((arg.name, address % width))
        return original(function, args, n, *rest)

    x = _unaligned([1., 2., 4.], np.float64)
    ints = _unaligned([3, -1, 7, 0, 5, 2], np.intc).reshape(2, 3, order="F")
    assert ints.flags.f_contiguous and not ints.flags.aligned
    reals = _unaligned(np.arange(6.), np.float64).reshape(2, 3, order="F")
    assert reals.flags.f_contiguous and not reals.flags.aligned
    scalar = _unaligned([2.5], np.float64).reshape(())
    assert scalar.ndim == 0 and not scalar.flags.aligned
    iscalar = _unaligned([4], np.intc).reshape(())
    with mock.patch.object(lib, "stanli_function_call_values", spy):
        np.testing.assert_array_equal(
            stanli.Function("affine", mir=mir)(x=x, a=scalar, b=-1),
            [1.5, 4, 9])
        np.testing.assert_array_equal(
            stanli.Function("int_matrix", mir=mir)(x=ints), np.asarray(ints))
        np.testing.assert_array_equal(
            stanli.Function("scale_matrix", mir=mir)(x=reals, a=2.),
            2. * np.asarray(reals))
        assert stanli.Function("real_identity", mir=mir)(x=scalar) == 2.5
        assert stanli.Function("numeric", mir=mir)(x=iscalar) == 14.
    names = {name for name, _ in seen}
    assert {b"x", b"a"} <= names, seen
    assert all(offset == 0 for _, offset in seen), seen
    # The caller's buffers are left as they were.
    np.testing.assert_array_equal(x, [1., 2., 4.])
    assert not x.flags.aligned


def test_function_errors_and_recovery():
    mir = stanli.stan_to_mir(FUNCTION_SOURCE)
    integer = stanli.Function("int_identity", mir=mir)
    for value, error in [(1.5, RuntimeError), ([1], RuntimeError),
                         (True, TypeError), (1j, TypeError), ("1", TypeError),
                         (2**31, OverflowError), (-2**31 - 1, OverflowError),
                         (2**100, OverflowError),
                         (np.array([2**32], dtype=np.uint64), OverflowError)]:
        try:
            integer(x=value)
        except error:
            pass
        else:
            raise AssertionError(f"{value!r} did not raise {error.__name__}")
    for call, error in [
        (lambda: integer(), RuntimeError),
        (lambda: integer({"x": 1}, x=2), TypeError),
        (lambda: integer(1), TypeError),
        (lambda: integer({"x\0ignored": 1}), ValueError),
        (lambda: stanli.Function("absent", mir=mir), RuntimeError),
        (lambda: stanli.Function("constant"), ValueError),
    ]:
        try:
            call()
        except error:
            pass
        else:
            raise AssertionError(f"call did not raise {error.__name__}")
    assert integer(x=4) == 4
    density = stanli.Function("density", mir=mir)
    try:
        density(sigma=-1.)
    except RuntimeError:
        pass
    else:
        raise AssertionError("a Stan domain error must reach Python")
    assert np.isfinite(density(sigma=1.))
    # Python exceptions during the borrowed-result callback must also be
    # propagated, not printed-and-ignored by ctypes.
    affine = stanli.Function("affine", mir=mir)
    with mock.patch("stanli._function.np.ctypeslib.as_array",
                    side_effect=MemoryError("result copy")):
        try:
            affine(x=[1.], a=1., b=0.)
        except MemoryError as exc:
            assert str(exc) == "result copy"
        else:
            raise AssertionError("callback exception was swallowed")


def _portable_payload(mir):
    assert mir.startswith("STANLI6:"), mir[:80]
    return base64.b64decode(mir[8:], validate=True)


def test_omitted_zero_size_data_matches_explicit_empty():
    src = ("data { int N; array[N] real y; int K; vector[K] x; "
           "matrix[K, 2] M; }\n"
           "parameters { real mu; }\n"
           "model { y ~ normal(mu, 1); target += sum(x) + sum(M); }\n")
    omitted = stanli.Model(stan_code=src, data={"N": 2, "y": [0.5, 1.5],
                                                "K": 0})
    explicit = stanli.Model(stan_code=src, data={"N": 2, "y": [0.5, 1.5],
                                                 "K": 0, "x": [],
                                                 "M": np.zeros((0, 2))})
    q = np.array([0.3])
    lp0, g0 = omitted.log_prob_grad(q)
    lp1, g1 = explicit.log_prob_grad(q)
    assert lp0 == lp1 and np.array_equal(g0, g1), (lp0, lp1, g0, g1)
    a = omitted.sample(chains=1, seed=3, warmup=50, samples=20, refresh=0)
    b = explicit.sample(chains=1, seed=3, warmup=50, samples=20, refresh=0)
    np.testing.assert_array_equal(a["mu"], b["mu"])


def test_omitted_scalar_data_is_still_an_error():
    src = ("data { int N; array[N] real y; int K; vector[K] x; }\n"
           "parameters { real mu; }\nmodel { y ~ normal(mu, 1); }\n")
    for data, names in (({"N": 2, "y": [0.5, 1.5]}, "K, x"),
                        ({"K": 0, "x": []}, "N, y")):
        try:
            stanli.Model(stan_code=src, data=data)
        except Exception as e:  # noqa: BLE001
            assert f"missing data for {names}" in str(e), e
        else:
            raise AssertionError("expected an error for " + names)


def test_model_seed_draws_transformed_data():
    # The construction seed owns transformed data's RNG draws, so the log
    # density at a fixed point repeats under the same seed and moves under
    # another. Sampling with a different run seed runs on an ephemeral handle
    # for that seed and leaves this Model unchanged.
    src = ("transformed data { real z = normal_rng(0, 1); }\n"
           "parameters { real mu; }\nmodel { mu ~ normal(z, 1); }\n")
    q = np.zeros(1)
    lp = [stanli.Model(stan_code=src, seed=s).log_prob_grad(q)[0]
          for s in (7, 7, 8)]
    assert lp[0] == lp[1], lp
    assert lp[0] != lp[2], lp
    m = stanli.Model(stan_code=src, seed=8)
    handle = m._m
    fresh7 = stanli.Model(stan_code=src, seed=7)
    fit = m.sample(chains=1, seed=7, warmup=10, samples=10, refresh=0)
    want = fresh7.sample(chains=1, seed=7, warmup=10, samples=10, refresh=0)
    np.testing.assert_array_equal(fit.draws(), want.draws())
    assert m._m == handle and m._seed == 8
    assert m.log_prob_grad(q)[0] == lp[2]
    # A model whose transformed data never draws reuses its own handle.
    plain = stanli.Model(stan_code="parameters { real mu; } model { mu ~ normal(0, 1); }")
    plain_handle = plain._m
    plain.sample(chains=1, seed=7, warmup=10, samples=10, refresh=0)
    assert plain._m == plain_handle


def test_rebuild_refreshes_sized_parameters():
    # Transformed data can size a parameter, so running under another seed can
    # change the free vector and the columns for that run while leaving the
    # Model object itself immutable at its construction seed.
    src = ("transformed data { int k = 1 + poisson_rng(2.0); }\n"
           "parameters { vector[k] mu; }\nmodel { mu ~ normal(0, 1); }\n")
    first = stanli.Model(stan_code=src, seed=1)
    orig_handle = first._m
    orig_n = first.n_unconstrained
    orig_names = list(first.constrained_names)
    orig_lp = first.log_prob_grad(np.zeros(orig_n))[0]
    other = next(s for s in range(2, 64)
                 if stanli.Model(stan_code=src, seed=s).n_unconstrained
                 != orig_n)
    fresh = stanli.Model(stan_code=src, seed=other)
    fit = first.sample(chains=1, seed=other, warmup=10, samples=10, refresh=0)
    want = fresh.sample(chains=1, seed=other, warmup=10, samples=10, refresh=0)
    assert all(name in fit.names for name in fresh.constrained_names)
    assert fit.variables["mu"] == (fresh.n_unconstrained,)
    np.testing.assert_array_equal(fit.draws(), want.draws())
    assert first._m == orig_handle and first._seed == 1
    assert first.n_unconstrained == orig_n
    assert first.constrained_names == orig_names
    assert first.log_prob_grad(np.zeros(orig_n))[0] == orig_lp


def test_log_prob_grad():
    m = stanli.Model(stan_file=FIXTURES / "es.stan",
                     data=FIXTURES / "eight_schools.json")
    lp, grad = m.log_prob_grad(np.zeros(m.n_unconstrained))
    assert np.isfinite(lp), lp
    assert grad.shape == (m.n_unconstrained,)
    assert np.isfinite(grad).all(), grad


def test_unconstrain_accepts_empty_zero_size_and_unit_extents():
    # numpy can only write [] for a matrix[0, 3], and a value that differs
    # from its declaration only by extents of 1 lands in its one element.
    m = stanli.Model(stan_code=(
        "parameters { real mu; matrix[0, 3] m0; array[0] vector[2] a0;"
        "  vector[1] b; real s; }"
        "model { mu ~ normal(0, 1); b ~ normal(0, 1); s ~ normal(0, 1); }"))
    back = m.unconstrain({"mu": 0.1, "m0": np.zeros((0, 3)),
                          "a0": np.zeros((0, 2)), "b": np.array([[0.2]]),
                          "s": [0.3]})
    assert np.array_equal(back, [0.1, 0.2, 0.3]), back
    back = m.unconstrain({"mu": 0.1, "b": 0.2, "s": 0.3})
    assert np.array_equal(back, [0.1, 0.2, 0.3]), back
    try:
        m.unconstrain({"mu": 0.1, "b": [0.2, 0.3], "s": 0.3})
    except ValueError as e:
        assert "variable name=b" in str(e), str(e)
    else:
        raise AssertionError("expected ValueError for two values for b")


def test_unconstrain_round_trip():
    # The forward direction is the oracle: constrain a free point into the
    # CSV row, hand the constrained parameters back by name, and require the
    # free point out. initrt carries an array of simplexes and an array of
    # matrices, whose serial order differs from the free vector's.
    m = stanli.Model(stan_file=FIXTURES / "initrt.stan",
                     data=FIXTURES / "initrt.json")
    q = np.ascontiguousarray(
        [0.1 + 0.05 * (i % 7) - 0.15 * (i % 3)
         for i in range(m.n_unconstrained)], dtype=np.float64)

    # The forward direction has no public wrapper yet, so drive the C entry
    # point the module already binds. The point of this test is unconstrain().
    names = m._column_names()
    row = np.empty(len(names))
    rc = stanli._runtime._lib.stanli_wa_row(
        m._m, stanli._runtime._dptr(q), stanli._runtime._dptr(row))
    assert rc == 0

    # Each variable in its declared shape, which CmdStan requires of a
    # starting value. The columns list it first index fastest.
    columns = {}
    for name, value in zip(names, row):
        base, _, index = name.rstrip("]").partition("[")
        columns.setdefault(base, []).append(
            ([int(i) for i in index.split(",")] if index else [], value))
    values = {}
    for base, entries in columns.items():
        dims = np.max([i for i, _ in entries], axis=0) if entries[0][0] else ()
        flat = np.array([v for _, v in entries])
        values[base] = flat.reshape(dims, order="F") if len(dims) else flat[0]

    back = m.unconstrain(values)
    assert np.allclose(back, q, atol=1e-9), (back, q)

    # A flat list for an array of matrices is refused, as in CmdStan, rather
    # than read in an order the caller did not mean.
    try:
        m.unconstrain({**values, "m": values["m"].ravel(order="F")})
    except ValueError as e:
        assert "variable name=m" in str(e), str(e)
    else:
        raise AssertionError("expected ValueError for a flat matrix value")

    values["not_a_parameter"] = 1.0
    try:
        m.unconstrain(values)
    except ValueError as e:
        assert "not_a_parameter" in str(e), str(e)
    else:
        raise AssertionError("expected ValueError for an unknown parameter")


def test_unconstrain_names_a_missing_parameter():
    m = stanli.Model(stan_file=FIXTURES / "initrt.stan",
                     data=FIXTURES / "initrt.json")
    try:
        m.unconstrain({"mu": 0.0})
    except ValueError as e:
        assert "sigma" in str(e), str(e)
        return
    raise AssertionError("expected ValueError for an incomplete document")


def test_failing_gradient_raises():
    # normal with sigma = -1 passes compilation but throws inside stan-math
    # at evaluation time; the wrapper must raise, not hand back an
    # uninitialized gradient buffer.
    m = stanli.Model(
        stan_code="parameters { real x; } model { x ~ normal(0, -1); }")
    try:
        m.log_prob_grad(np.zeros(1))
    except RuntimeError as e:
        assert "rejected" in str(e), str(e)
        assert "Scale parameter is -1" in str(e), str(e)
        return
    raise AssertionError("expected RuntimeError from a failing gradient")


def test_gradient_error_that_is_not_a_rejection_says_so():
    m = stanli.Model(
        stan_code="data { int k; } parameters { real x; } "
                  "model { vector[2] v = [x, x]'; target += v[k]; }",
        data={"k": 3})
    try:
        m.log_prob_grad(np.zeros(1))
    except RuntimeError as e:
        assert "rejected" not in str(e), str(e)
        assert "index" in str(e).lower(), str(e)
        return
    raise AssertionError("expected RuntimeError from an index out of range")


def test_sample_returns_transformed_parameters():
    # es.stan declares `vector[J] theta` in transformed parameters; the
    # write_array path must surface it alongside the declared parameters.
    m = stanli.Model(stan_file=FIXTURES / "es.stan",
                     data=FIXTURES / "eight_schools.json")
    d = m.sample(seed=1, warmup=200, samples=100, refresh=0)
    for col in ("mu", "tau", "theta.1", "theta.8"):
        assert col in d, sorted(d)[:12]
    assert abs(d["theta.1"].mean()) < 30.0


def test_sample_returns_generated_quantities():
    # This model's per-draw branch selects the interpreted write_array; its
    # columns and seeded RNG stream must both reach Python.
    code = (FIXTURES / "gqrng.stan").read_text()
    m = stanli.Model(stan_code=code, data={"N": 5})
    d = m.sample(seed=7, warmup=200, samples=50, refresh=0)
    for col in ("sigma", "yrep", "crep", "branchy", "p"):
        assert col in d, sorted(d)
    crep = d["crep"]
    assert ((crep == np.floor(crep)) & (crep >= 0) & (crep <= 5)).all()
    assert (d["p"] == 6.0).all()
    assert d["yrep"].std() > 0.0
    progress = io.StringIO()
    with contextlib.redirect_stdout(progress):
        d2 = stanli.Model(stan_code=code, data={"N": 5}).sample(
            seed=7, warmup=200, samples=50, refresh=1)
    assert "Iteration:" in progress.getvalue()
    assert np.array_equal(d.draws(), d2.draws()), \
        "progress changed parameter or generated-quantity draws"
    assert np.array_equal(d.sampler_stats, d2.sampler_stats), \
        "progress changed sampler statistics"


def _es():
    return stanli.Model(stan_file=FIXTURES / "es.stan",
                        data=FIXTURES / "eight_schools.json")


def _normal():
    return stanli.Model(
        stan_code="parameters { real x; } model { x ~ normal(0, 1); }")


def test_sample_progress_output_and_refresh_zero():
    # The formatter is Python-side so redirect_stdout works in notebooks and
    # test runners rather than only at the process file-descriptor level.
    exact = io.StringIO()
    with contextlib.redirect_stdout(exact):
        stanli._output._print_sample_progress(1, 1, 2000, True)
    assert exact.getvalue() == (
        "Chain [1] Iteration:    1 / 2000 [  0%]  (Warmup)\n")

    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        fit = _normal().sample(chains=1, warmup=4, samples=3,
                               parallel_chains=1, refresh=2)
    assert fit.n_draws == 3
    text = shown.getvalue()
    lines = [line for line in text.splitlines() if "Iteration:" in line]
    iterations = [int(re.search(r"Iteration:\s+(\d+)", line).group(1))
                  for line in lines]
    assert iterations == [1, 2, 4, 5, 6, 7], lines
    assert all("(Warmup)" in line for line in lines[:3])
    assert all("(Sampling)" in line for line in lines[3:])
    assert "Elapsed Time:" in text
    assert "seconds (Warm-up)" in text
    assert "seconds (Sampling)" in text
    assert "seconds (Total)" in text

    no_progress = io.StringIO()
    with contextlib.redirect_stdout(no_progress):
        _normal().sample(chains=1, warmup=4, samples=3,
                         parallel_chains=1, refresh=0)
    assert "Iteration:" not in no_progress.getvalue()
    assert "Elapsed Time" not in no_progress.getvalue()
    assert "Chain [1] WARNING" in no_progress.getvalue()

    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet):
        _normal().sample(chains=1, warmup=4, samples=3,
                         parallel_chains=1, refresh=0, show_messages=False)
    assert quiet.getvalue() == ""


def _progress_lines(text):
    return [line for line in text.splitlines() if "Iteration:" in line]


def test_sample_progress_shows_running_problem_counts():
    exact = io.StringIO()
    with contextlib.redirect_stdout(exact):
        stanli._output._print_sample_progress(1, 1100, 2000, False, 3, 0, 10)
        stanli._output._print_sample_progress(2, 1200, 2000, False, 0, 12, 10)
        stanli._output._print_sample_progress(3, 1300, 2000, False, 3, 12, 10)
        stanli._output._print_sample_progress(4, 1400, 2000, False, 0, 0, 10)
    assert exact.getvalue().splitlines() == [
        "Chain [1] Iteration: 1100 / 2000 [ 55%]  (Sampling)  3 divergent",
        "Chain [2] Iteration: 1200 / 2000 [ 60%]  (Sampling)  "
        "12 at max treedepth (10)",
        "Chain [3] Iteration: 1300 / 2000 [ 65%]  (Sampling)  "
        "3 divergent, 12 at max treedepth (10)",
        "Chain [4] Iteration: 1400 / 2000 [ 70%]  (Sampling)",
    ]

    # A fixed step size of 5 is unstable for a standard normal, so the
    # chains diverge in warmup and sampling alike.
    kwargs = dict(chains=2, warmup=20, samples=40, seed=552,
                  adapt_engaged=False, step_size=5.0)
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        fit = _normal().sample(refresh=1, **kwargs)
    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet):
        quiet_fit = _normal().sample(refresh=0, **kwargs)
    assert quiet.getvalue() == ""
    assert np.array_equal(fit.draws(), quiet_fit.draws())
    assert np.array_equal(fit.sampler_stats, quiet_fit.sampler_stats)
    lines = _progress_lines(shown.getvalue())
    assert all(line.endswith("(Warmup)") for line in lines
               if "(Warmup)" in line), lines
    for c, wanted in enumerate(fit.divergences, start=1):
        assert wanted > 0
        last = [line for line in lines
                if line.startswith(f"Chain [{c}]") and "(Sampling)" in line][-1]
        assert last.endswith(f"(Sampling)  {wanted} divergent"), last

    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        fit = _normal().sample(chains=1, warmup=30, samples=40, seed=553,
                               max_depth=1, refresh=1)
    lines = _progress_lines(shown.getvalue())
    hits = fit.max_treedepth_hits[0]
    assert hits > 0
    assert lines[-1].endswith(f"(Sampling)  {hits} at max treedepth (1)"), \
        lines[-1]


def test_sample_progress_callback_runs_on_the_calling_thread():
    owner = threading.get_ident()

    class SameThreadStream(io.StringIO):
        def write(self, text):
            assert threading.get_ident() == owner, \
                "Python progress callback ran on a sampler worker"
            return super().write(text)

    stream = SameThreadStream()
    with contextlib.redirect_stdout(stream):
        _normal().sample(chains=2, warmup=20, samples=10,
                         parallel_chains=2, refresh=7)

    seen = {1: [], 2: []}
    for line in stream.getvalue().splitlines():
        match = re.search(r"Chain \[(\d+)\] Iteration:\s+(\d+)", line)
        if match:
            seen[int(match.group(1))].append(int(match.group(2)))
    assert all(seen.values()), seen
    assert all(values == sorted(values) for values in seen.values()), seen


def test_sample_refresh_validation():
    m = _normal()
    for bad, error in [(-1, ValueError), (1.5, TypeError), ("2", TypeError),
                       (True, TypeError), (np.bool_(False), TypeError),
                       (None, TypeError), (2 ** 31, OverflowError)]:
        try:
            m.sample(chains=1, warmup=0, samples=1, refresh=bad,
                     adapt_engaged=False)
        except error:
            pass
        else:
            raise AssertionError(f"refresh={bad!r} did not raise {error.__name__}")

    # numpy integer scalars are useful in programmatic configurations and
    # satisfy Python's integer-index protocol.
    with contextlib.redirect_stdout(io.StringIO()):
        fit = m.sample(chains=1, warmup=0, samples=1, adapt_engaged=False,
                       refresh=np.int64(0))
    assert fit.n_draws == 1


def test_fit_uses_full_transition_report_counts():
    # Stored sampler rows can be thinned and can include saved warmup rows.
    # Fit's headline counts must therefore use the run report, not recount the
    # retained stats array.
    reports = (stanli._runtime._SampleReport * 2)()
    reports[0].warmup_seconds = 0.25
    reports[0].sampling_seconds = 0.50
    reports[0].n_divergent = 3
    reports[0].n_max_treedepth = 4
    reports[1].warmup_seconds = 0.75
    reports[1].sampling_seconds = 1.00
    reports[1].n_divergent = 5
    reports[1].n_max_treedepth = 6
    fit = stanli.Fit(["x"], np.zeros((2, 1, 1)), np.zeros((2, 1, 7)),
                     10, 1, reports)
    assert fit.divergences.tolist() == [3, 5]
    assert fit.max_treedepth_hits.tolist() == [4, 6]

    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        stanli._output._print_sample_reports(
            reports, first_chain=1, warnings="Warning: shared text.\n")
    text = output.getvalue()
    assert "Warning: shared text." in text
    assert text.count("Elapsed Time:") == 2


def _capture_fd1(run):
    # What reaches the process's own file descriptor 1, below sys.stdout.
    sys.stdout.flush()
    saved = os.dup(1)
    with tempfile.TemporaryFile() as sink:
        os.dup2(sink.fileno(), 1)
        try:
            result = run()
            sys.stdout.flush()
        finally:
            os.dup2(saved, 1)
            os.close(saved)
        sink.seek(0)
        # Windows writes the C stdout in text mode, with CRLF line ends.
        return result, sink.read().decode().replace("\r\n", "\n")


def _capture_stdout(run):
    # What a notebook, a test runner or contextlib.redirect_stdout sees.
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        result = run()
    return result, stream.getvalue()


REJECTING = """
parameters { real mu; }
model {
  if (mu < 0) reject("mu must be >= 0, found mu = ", mu);
  mu ~ normal(0, 1);
}
"""

FUNNEL = """
parameters { real x; real y; }
model { y ~ normal(0, 3); x ~ normal(0, exp(y / 2)); }
"""

SEE_WARNINGS = "See https://mc-stan.org/misc/warnings for details."


PRINTING = """
transformed data { print("td says hello"); }
parameters { real mu; }
model { print("model mu=", mu); mu ~ normal(0, 1); }
generated quantities { print("gq mu=", mu); }
"""


def _assert_no_leak_to_fd1(run):
    result, leaked = _capture_fd1(lambda: _capture_stdout(run))
    assert leaked == "", f"output leaked to the process stdout: {leaked!r}"
    return result


def test_model_print_goes_through_sys_stdout():
    def build():
        return stanli.Model(stan_code=PRINTING)

    m, text = _assert_no_leak_to_fd1(build)
    assert text == "td says hello\n", text

    def evaluate():
        return m.log_prob_grad(np.array([0.5]))

    _, text = _assert_no_leak_to_fd1(evaluate)
    assert text == "model mu=0.5\n", text

    _, text = _assert_no_leak_to_fd1(
        lambda: m.sample(chains=1, warmup=150, samples=2, refresh=0, seed=1))
    lines = text.splitlines()
    assert any(line.startswith("model mu=") for line in lines), text
    assert sum(line.startswith("gq mu=") for line in lines) == 2, text
    assert all(re.fullmatch(r"(model|gq) mu=\S+", line) for line in lines), text

    _, text = _assert_no_leak_to_fd1(lambda: m.optimize(seed=1))
    assert "model mu=" in text, text


def test_model_print_from_parallel_chains_arrives_whole():
    m = stanli.Model(stan_code=PRINTING)
    _, text = _assert_no_leak_to_fd1(
        lambda: m.sample(chains=4, warmup=150, samples=50, refresh=0, seed=3,
                         parallel_chains=4))
    lines = text.splitlines()
    assert len(lines) > 400, len(lines)
    assert all(re.fullmatch(r"(model|gq) mu=\S+", line) for line in lines), \
        [line for line in lines
         if not re.fullmatch(r"(model|gq) mu=\S+", line)][:5]
    assert sum(line.startswith("gq mu=") for line in lines) == 200


def test_print_and_progress_share_one_stream_in_order():
    m = stanli.Model(stan_code=PRINTING)
    _, text = _assert_no_leak_to_fd1(
        lambda: m.sample(chains=1, warmup=4, samples=3, refresh=1, seed=2,
                         parallel_chains=1))
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if "Iteration:" in line)
    last = max(i for i, line in enumerate(lines) if "Iteration:" in line)
    assert any(line.startswith("model mu=") for line in lines[:first + 1]), \
        text
    assert any(line.startswith("gq mu=") for line in lines[first:last]), text
    assert lines.index(next(line for line in lines if "Elapsed Time" in line)) \
        > last, text


def test_sampling_notices_and_warnings_go_through_sys_stdout():
    reject = stanli.Model(stan_code=REJECTING)
    _, text = _assert_no_leak_to_fd1(
        lambda: reject.sample(chains=2, warmup=100, samples=100, seed=3,
                              refresh=50))
    assert "Chain [1] Informational Message" in text, text
    assert "Chain [2] Informational Message" in text, text
    funnel = stanli.Model(stan_code=FUNNEL)
    _, text = _assert_no_leak_to_fd1(
        lambda: funnel.sample(chains=1, warmup=100, samples=500, seed=42,
                              refresh=1000))
    assert "transitions ended with a divergence." in text, text
    assert SEE_WARNINGS in text, text


def test_function_print_goes_through_sys_stdout():
    code = ("functions { real noisy(real x) { print(\"in noisy x=\", x); "
            "return x; } } model {}")
    f, _ = _assert_no_leak_to_fd1(
        lambda: stanli.Function("noisy", stan_code=code))
    _, text = _assert_no_leak_to_fd1(lambda: f(x=2.5))
    assert text == "in noisy x=2.5\n", text


def test_sampling_reports_rejected_proposals_with_the_chain():
    m = stanli.Model(stan_code=REJECTING)
    _, text = _capture_stdout(
        lambda: m.sample(chains=2, warmup=100, samples=100, seed=3,
                         refresh=50))
    assert "Chain [1] Informational Message" in text, text
    assert "Chain [2] Informational Message" in text, text
    _, no_progress = _capture_stdout(
        lambda: m.sample(chains=2, warmup=100, samples=100, seed=3,
                         refresh=0))
    assert "Chain [1] Informational Message" in no_progress, no_progress
    assert "Iteration:" not in no_progress, no_progress
    _, quiet = _capture_stdout(
        lambda: m.sample(chains=2, warmup=100, samples=100, seed=3,
                         refresh=50, show_messages=False))
    assert "Informational" not in quiet, quiet
    assert "Iteration:" in quiet, quiet


def test_show_messages_false_silences_notices_and_changes_no_draws():
    m = stanli.Model(stan_code=REJECTING)
    kw = dict(chains=2, warmup=100, samples=100, seed=3, refresh=0)
    loud_fit, loud = _capture_stdout(lambda: m.sample(**kw))
    quiet_fit, quiet = _capture_stdout(
        lambda: m.sample(show_messages=False, **kw))
    assert "Informational Message" in loud, loud
    assert quiet == "", quiet
    assert np.array_equal(loud_fit.draws(), quiet_fit.draws())
    for bad in ("no", 0, None):
        try:
            m.sample(show_messages=bad, **kw)
        except TypeError as e:
            assert str(e) == "show_messages must be a bool", str(e)
        else:
            raise AssertionError(f"no TypeError for show_messages={bad!r}")


def test_concurrent_threads_isolate_messages():
    if not stanli.thread_safe():
        return
    def make_model(tag):
        code = (
            "parameters { real mu; }\n"
            f"model {{ print(\"{tag}_MODEL mu=\", mu); mu ~ std_normal(); }}\n"
            f"generated quantities {{ print(\"{tag}_GQ mu=\", mu); }}\n"
        )
        return stanli.Model(stan_code=code)

    m_a = make_model("THREAD_A")
    m_b = make_model("THREAD_B")
    m_c = make_model("THREAD_C")

    class _ThreadLocalStdout:
        def __init__(self, fallback):
            self._fallback = fallback
            self._lock = threading.Lock()
            self._buffers = {}

        def register(self, tid, buf):
            with self._lock:
                self._buffers[tid] = buf

        def write(self, text):
            tid = threading.get_ident()
            with self._lock:
                buf = self._buffers.get(tid)
            if buf is not None:
                return buf.write(text)
            return self._fallback.write(text)

        def flush(self):
            tid = threading.get_ident()
            with self._lock:
                buf = self._buffers.get(tid)
            if buf is not None:
                buf.flush()
            else:
                self._fallback.flush()

    buf_a, buf_b, buf_c = io.StringIO(), io.StringIO(), io.StringIO()
    errors = []
    barrier = threading.Barrier(3)
    proxy = _ThreadLocalStdout(sys.stdout)

    def worker(model, buf, show, seed):
        try:
            proxy.register(threading.get_ident(), buf)
            barrier.wait()
            model.sample(chains=2, warmup=20, samples=10, refresh=0, seed=seed,
                         parallel_chains=2, show_messages=show)
        except BaseException as exc:
            errors.append(exc)

    old_stdout = sys.stdout
    sys.stdout = proxy
    try:
        threads = [
            threading.Thread(target=worker, args=(m_a, buf_a, True, 1)),
            threading.Thread(target=worker, args=(m_b, buf_b, True, 2)),
            threading.Thread(target=worker, args=(m_c, buf_c, False, 3)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.stdout = old_stdout

    assert not errors, errors
    text_a = buf_a.getvalue()
    text_b = buf_b.getvalue()
    text_c = buf_c.getvalue()
    assert "THREAD_A_MODEL" in text_a, text_a
    assert sum(line.startswith("THREAD_A_GQ ") for line in text_a.splitlines()) == 20
    assert "THREAD_B" not in text_a and "THREAD_C" not in text_a, text_a

    assert "THREAD_B_MODEL" in text_b, text_b
    assert sum(line.startswith("THREAD_B_GQ ") for line in text_b.splitlines()) == 20
    assert "THREAD_A" not in text_b and "THREAD_C" not in text_b, text_b

    assert text_c == "", text_c


def test_concurrent_reduce_sum_threads_isolate_messages():
    if not stanli.thread_safe():
        return
    tpc = 2
    pchains = 2

    def make_rs_model(tag):
        code = (
            "functions {\n"
            "  real psum(array[] real y, int start, int end, real mu) {\n"
            f"    print(\"{tag}_RS \", start);\n"
            "    return normal_lpdf(y | mu, 1);\n"
            "  }\n"
            "}\n"
            "data { int<lower=1> N; array[N] real y; }\n"
            "parameters { real mu; }\n"
            "model {\n"
            "  mu ~ std_normal();\n"
            "  target += reduce_sum(psum, y, 2, mu);\n"
            "}\n"
        )
        return stanli.Model(stan_code=code, data={"N": 8, "y": [0.1 * i for i in range(8)]}, threads_per_chain=tpc)

    m_a = make_rs_model("RS_A")
    m_b = make_rs_model("RS_B")
    buf_a, buf_b = io.StringIO(), io.StringIO()
    errors = []
    barrier = threading.Barrier(2)

    class _ThreadLocalStdout:
        def __init__(self, fallback):
            self._fallback = fallback
            self._lock = threading.Lock()
            self._buffers = {}

        def register(self, tid, buf):
            with self._lock:
                self._buffers[tid] = buf

        def write(self, text):
            with self._lock:
                buf = self._buffers.get(threading.get_ident())
            return buf.write(text) if buf is not None else self._fallback.write(text)

        def flush(self):
            with self._lock:
                buf = self._buffers.get(threading.get_ident())
            if buf is not None:
                buf.flush()
            else:
                self._fallback.flush()

    proxy = _ThreadLocalStdout(sys.stdout)

    def worker(model, buf, seed):
        try:
            proxy.register(threading.get_ident(), buf)
            barrier.wait()
            model.sample(chains=2, warmup=10, samples=10, refresh=0, seed=seed,
                         parallel_chains=pchains, show_messages=True)
        except BaseException as exc:
            errors.append(exc)

    old_stdout = sys.stdout
    sys.stdout = proxy
    try:
        t1 = threading.Thread(target=worker, args=(m_a, buf_a, 11))
        t2 = threading.Thread(target=worker, args=(m_b, buf_b, 22))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
    finally:
        sys.stdout = old_stdout

    assert not errors, errors
    text_a, text_b = buf_a.getvalue(), buf_b.getvalue()
    assert "RS_A_RS " in text_a and "RS_B_RS " not in text_a, text_a
    assert "RS_B_RS " in text_b and "RS_A_RS " not in text_b, text_b


def test_import_does_not_enable_global_capture_or_leak_bridgestan():
    # Importing stanli and running Python models must not leave process-global
    # message capture enabled, so BridgeStan or direct C API callers sharing
    # libstanli do not silently accumulate into an unbounded global buffer.
    m = stanli.Model(stan_code=PRINTING)
    _capture_stdout(lambda: m.log_prob_grad(np.array([0.25])))
    assert stanli._runtime._lib.stanli_take_messages() is None

    # Direct raw C API call without a thread queue (as BridgeStan does):
    # should write to stdout (redirected to devnull here), NOT accumulate in
    # stanli_take_messages(). Use stan_to_mir so external-stanc builds work too.
    mir = stanli.stan_to_mir(PRINTING)
    err = ctypes.create_string_buffer(4096)
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved_fd1 = os.dup(1)
    try:
        os.dup2(devnull, 1)
        raw = stanli._runtime._lib.stanli_model_new_with_opts(
            mir.encode(), b"{}", None, err, len(err))
        assert raw, err.value.decode()
        try:
            q = np.array([0.5], dtype=np.float64)
            grad = np.empty(1, dtype=np.float64)
            lp = ctypes.c_double(0.0)
            rc = stanli._runtime._lib.stanli_grad_err(
                raw, q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(lp),
                grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                err, len(err))
            assert rc == 0, err.value.decode()
        finally:
            stanli._runtime._lib.stanli_model_free(raw)
    finally:
        os.dup2(saved_fd1, 1)
        os.close(saved_fd1)
        os.close(devnull)
    assert stanli._runtime._lib.stanli_take_messages() is None


def test_native_output_interrupt_safety():
    # KeyboardInterrupt inside __enter__ or __exit__ must atomically restore
    # native TLS and free the queue (no dangling TLS pointer or leak).
    m = stanli.Model(stan_code=PRINTING)
    # 1. Interrupt during __exit__ before manual restore runs.
    ctx = stanli._output._native_output(show=True)
    ctx.__enter__()
    orig_set = stanli._runtime._lib.stanli_set_thread_message_queue
    try:
        def interrupt_on_restore(_prev):
            raise KeyboardInterrupt("injected during exit")
        stanli._runtime._lib.stanli_set_thread_message_queue = (
            interrupt_on_restore)
        try:
            ctx.__exit__(None, None, None)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("expected KeyboardInterrupt")
    finally:
        stanli._runtime._lib.stanli_set_thread_message_queue = orig_set

    # Native TLS must be cleanly restored (nullptr), not pointing to freed q.
    assert stanli._runtime._lib.stanli_set_thread_message_queue(None) is None
    assert getattr(stanli._output._thread_output, "queue", None) is None
    # Subsequent native print must succeed without crashing.
    _, out = _capture_stdout(lambda: m.log_prob_grad(np.array([0.25])))
    assert "model mu=0.25" in out, out

    # 2. Interrupt during __enter__ after native install.
    ctx2 = stanli._output._native_output(show=True)
    orig_thread_out = stanli._output._thread_output
    class _FailingLocal:
        def __setattr__(self, name, value):
            if name == "queue" and value is not None:
                raise KeyboardInterrupt("injected during enter")
            object.__setattr__(self, name, value)
    stanli._output._thread_output = _FailingLocal()
    try:
        try:
            ctx2.__enter__()
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("expected KeyboardInterrupt")
    finally:
        stanli._output._thread_output = orig_thread_out

    assert stanli._runtime._lib.stanli_set_thread_message_queue(None) is None
    _, out2 = _capture_stdout(lambda: m.log_prob_grad(np.array([0.5])))
    assert "model mu=0.5" in out2, out2

    assert stanli._runtime._lib.stanli_take_messages() is None


def test_sampling_warnings_are_automatic_and_shared():
    m = stanli.Model(stan_code=FUNNEL)
    fit, text = _capture_stdout(
        lambda: m.sample(chains=1, warmup=100, samples=500, seed=42,
                         refresh=1000))
    assert re.search(r"Warning: \d+ of 500 \(\d+\.\d%\) transitions ended "
                     r"with a divergence\.\n" + re.escape(SEE_WARNINGS),
                     text), text
    # The draws, and so the E-BFMI, differ across platforms' math libraries.
    low_ebfmi = ("Warning: 1 of 1 chains had an E-BFMI less than 0.3.\n"
                 + SEE_WARNINGS)
    assert (low_ebfmi in text) == bool(fit.ebfmi()[0] < 0.3), text
    _, treedepth = _capture_stdout(
        lambda: m.sample(chains=1, warmup=50, samples=100, seed=1,
                         max_depth=3, refresh=1000))
    assert re.search(r"Warning: \d+ of 100 \(\d+\.\d%\) transitions hit the "
                     r"maximum treedepth limit of 3\.\n"
                     + re.escape(SEE_WARNINGS), treedepth), treedepth
    _, no_progress = _capture_stdout(
        lambda: m.sample(chains=1, warmup=100, samples=500, seed=42,
                         refresh=0))
    assert "transitions ended with a divergence" not in no_progress, no_progress
    assert "Elapsed Time" not in no_progress, no_progress
    _, quiet = _capture_stdout(
        lambda: m.sample(chains=1, warmup=100, samples=500, seed=42,
                         refresh=0, show_messages=False))
    assert quiet == "", quiet
    _, healthy = _capture_stdout(
        lambda: _normal().sample(chains=2, warmup=200, samples=100, seed=1,
                                 refresh=1000))
    assert "Warning" not in healthy, healthy
    assert "Informational" not in healthy, healthy


def require_thread_safe():
    # Every wheel builds with STANLI_THREADS, CMake's default, so a library
    # that runs chains sequentially fails these tests instead of passing
    # them unrun.
    assert stanli.thread_safe(), \
        "this library runs chains sequentially; wheels build with STANLI_THREADS"


def test_unused_threads_per_chain_is_noted_once():
    require_thread_safe()
    note = ("Note: threads_per_chain = 2 has no effect on this model, "
            "which has no reduce_sum call to run in parallel.")
    m = stanli.Model(
        stan_code="parameters { real x; } model { x ~ normal(0, 1); }",
        threads_per_chain=2)
    _, text = _capture_stdout(
        lambda: m.sample(chains=2, warmup=50, samples=50, refresh=100))
    assert text.count(note) == 1, text
    _, text = _capture_stdout(
        lambda: m.sample(chains=2, warmup=50, samples=50, refresh=0))
    assert note not in text, text


def test_sample_opts_defaults_match_the_header():
    # The ctypes struct mirrors stanli_sample_opts field by field, and a
    # mismatch there is a silent misread: the run would sample happily
    # from a scrambled configuration. Asking the C side to fill in its own
    # defaults and checking what Python reads back is what catches a
    # field added on one side only.
    import ctypes
    o = stanli._runtime._SampleOpts()
    stanli._runtime._lib.stanli_sample_opts_init(ctypes.byref(o))
    assert (o.seed, o.chains, o.chain_id) == (1, 4, 1), (o.seed, o.chains)
    assert (o.warmup, o.samples, o.thin) == (1000, 1000, 1)
    assert o.delta == 0.8 and o.max_depth == 10
    assert o.save_warmup == 0 and o.init_radius == 2.0
    assert o.num_threads == 1 and not o.inits
    assert not o.resume_in and not o.resume_in_len and not o.resume_out


RESUME_SOURCE = """
data { int<lower=1> N; vector[N] y; }
parameters { real mu; real<lower=0> sigma; }
model {
  mu ~ normal(0, 5);
  sigma ~ lognormal(0, 1);
  y ~ normal(mu, sigma);
}
generated quantities {
  real y_rep = normal_rng(mu, sigma);
  int k = poisson_rng(3);
}
"""
RESUME_DATA = {"N": 5, "y": [0.3, -1.2, 2.1, 0.8, 1.5]}


def _resume_model(data=RESUME_DATA):
    return stanli.Model(stan_code=RESUME_SOURCE, data=data)


def _same_bits(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def test_continue_from_reproduces_one_long_run():
    m = _resume_model()
    threads = [1, 2] if stanli.thread_safe() else [1]
    for metric in ("diag_e", "dense_e"):
        for thin in (1, 3):
            for parallel in threads:
                for save_warmup in ((False, True) if thin == 3 else (False,)):
                    what = (metric, thin, parallel, save_warmup)
                    kw = dict(chains=2, seed=4, warmup=150, metric=metric,
                              thin=thin, save_warmup=save_warmup, refresh=0,
                              parallel_chains=parallel)
                    one = m.sample(samples=41, **kw)
                    first = m.sample(samples=20, **kw)
                    first_draws = first.draws().copy()
                    first_resume = list(first._resume)
                    more = m.sample(continue_from=first, samples=21,
                                    refresh=0, parallel_chains=parallel)
                    assert _same_bits(more.draws(), one.draws()), what
                    assert _same_bits(more.sampler_stats,
                                      one.sampler_stats), what
                    assert more._resume == one._resume, what
                    assert np.array_equal(more.divergences,
                                          one.divergences), what
                    assert np.array_equal(more.max_treedepth_hits,
                                          one.max_treedepth_hits), what
                    assert _same_bits(more.step_size, first.step_size), what
                    for a, b in zip(more.inv_metric, first.inv_metric):
                        assert _same_bits(a, b), what
                    assert more.seed == first.seed
                    assert more.metric == metric
                    assert np.array_equal(more.warmup_seconds,
                                          first.warmup_seconds)
                    assert np.all(more.sampling_seconds
                                  >= first.sampling_seconds)
                    # The input fit is not changed.
                    assert _same_bits(first.draws(), first_draws), what
                    assert first._resume == first_resume, what


def test_continue_from_chains_and_counts():
    m = _resume_model()
    first = m.sample(chains=2, seed=2, warmup=100, samples=10, refresh=0)
    second = m.sample(continue_from=first, samples=15, refresh=0)
    third = m.sample(continue_from=second, samples=5, refresh=0)
    assert third.n_chains == 2 and third.n_draws == 30
    one = m.sample(chains=2, seed=2, warmup=100, samples=30, refresh=0)
    assert _same_bits(third.draws(), one.draws())
    assert np.array_equal(third.divergences, one.divergences)


def test_continue_from_progress_continues_the_numbering():
    m = _resume_model()
    first = m.sample(chains=1, seed=3, warmup=50, samples=20, refresh=0)
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        m.sample(continue_from=first, samples=20, refresh=10,
                 parallel_chains=1)
    lines = _progress_lines(shown.getvalue())
    assert lines[0].startswith("Chain [1] Iteration: 21 / 40"), lines
    assert lines[-1].startswith("Chain [1] Iteration: 40 / 40"), lines
    assert all("(Sampling)" in line for line in lines)


def test_continue_from_refuses_other_settings():
    m = _resume_model()
    first = m.sample(chains=2, seed=2, warmup=100, samples=10, refresh=0)
    n = m.n_unconstrained
    for name, value in [("seed", 2), ("thin", 2), ("max_depth", 5),
                        ("delta", 0.9), ("warmup", 10), ("chains", 3),
                        ("inits", np.zeros(n)), ("init_radius", 0.5),
                        ("pathfinder_init", {}), ("metric", "dense_e"),
                        ("inv_metric", np.ones(n)), ("step_size", 0.1),
                        ("adapt_engaged", False), ("adapt_metric", False),
                        ("save_warmup", True)]:
        try:
            m.sample(continue_from=first, samples=10, refresh=0,
                     **{name: value})
        except ValueError as exc:
            assert name in str(exc), (name, exc)
        else:
            raise AssertionError(f"continue_from accepted {name}")


def test_continue_from_needs_a_record_and_the_same_posterior():
    m = _resume_model()
    first = m.sample(chains=2, seed=2, warmup=100, samples=10, refresh=0)
    old = copy.copy(first)
    del old._resume
    for fit in (old, "not a fit"):
        try:
            m.sample(continue_from=fit, samples=10, refresh=0)
        except (ValueError, TypeError) as exc:
            assert "resume record" in str(exc) or "Fit" in str(exc), exc
        else:
            raise AssertionError("continued without a resume record")
    future = copy.copy(first)
    future._resume = [r[:4] + bytes([r[4] ^ 0x7f]) + r[5:24] + b"\xff" * 8
                      + r[32:] for r in first._resume]
    try:
        m.sample(continue_from=future, samples=10, refresh=0)
    except RuntimeError as exc:
        assert "format version" in str(exc), exc
    else:
        raise AssertionError("continued from an unknown record format")
    other = _resume_model({"N": 5, "y": [0.3, -1.2, 2.1, 0.8, 9.5]})
    try:
        other.sample(continue_from=first, samples=10, refresh=0)
    except RuntimeError as exc:
        assert "different model or data" in str(exc), exc
    else:
        raise AssertionError("continued a fit of different data")


def test_multichain_shapes_and_dict_protocol():
    m = _es()
    fit = m.sample(chains=3, seed=2, warmup=300, samples=200, refresh=0)
    assert fit.n_chains == 3 and fit.n_draws == 200
    assert fit.draws().shape == (3, 200, len(fit.names))
    assert fit.draws("mu").shape == (3, 200)
    # Indexing by name concatenates the chains, which is what the
    # pre-chains API returned and what an estimate wants.
    assert fit["mu"].shape == (600,)
    assert set(fit.keys()) == set(fit.names)
    assert "mu" in fit and len(fit) == len(fit.names)
    assert dict(fit.items())["mu"].shape == (600,)
    # Sampler columns are reachable by name too.
    assert fit["lp__"].shape == (600,)
    assert fit.sampler_stats.shape == (3, 200, len(stanli.SAMPLER_COLUMNS))


def test_ctrl_c_stops_sampling():
    m = _es()
    timer = threading.Timer(0.5, lambda: signal.raise_signal(signal.SIGINT))
    timer.start()
    started = time.perf_counter()
    try:
        m.sample(chains=2, seed=1, warmup=500000, samples=500000, refresh=0)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("sampling ran to completion through a SIGINT")
    finally:
        timer.cancel()
    assert time.perf_counter() - started < 60, "the stop took too long"
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler, \
        "the SIGINT handler was not restored"


def test_ctrl_c_stops_optimize_pathfinder_inits_and_the_hessian():
    # A poll that always answers "stop" stands for a Ctrl-C that is already
    # pending: each call asks it once before its first gradient.
    m = _es()
    calls = (
        lambda: m.optimize(seed=1),
        lambda: m.sample(chains=1, seed=1, warmup=10, samples=10, refresh=0,
                         pathfinder_init={}),
        lambda: m.log_prob_hessian(np.zeros(m.n_unconstrained)),
    )
    with mock.patch.object(stanli._output._InterruptWatch, "_poll",
                           lambda self, user: 1):
        for call in calls:
            try:
                call()
            except KeyboardInterrupt:
                continue
            raise AssertionError("the call ran through a pending interrupt")
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler, \
        "the SIGINT handler was not restored"


def test_one_model_shared_by_threads_gives_the_serial_answers():
    # The C API allows one evaluating call per handle at a time; the Model
    # serializes them, so threads that share it get the serial results.
    m = _es()
    q = np.linspace(-1, 1, m.n_unconstrained)

    def run(seed):
        fit = m.sample(chains=1, seed=seed, warmup=150, samples=50,
                       refresh=0)
        return fit.draws(), m.log_prob_grad(q * seed)[1], \
            m.optimize(seed=seed).unconstrained

    serial = [run(seed) for seed in range(1, 7)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        threaded = list(pool.map(run, range(1, 7)))
    for want, got in zip(serial, threaded):
        for a, b in zip(want, got):
            np.testing.assert_array_equal(a, b)


# The child of a fork has only the thread that called fork(). These tests
# fork inside a fresh interpreter, so that the child can exit through normal
# interpreter shutdown (which runs Model.__del__) without running the rest of
# this file, and so that a hung child cannot hang the suite. BEFORE_IMPORT
# is replaced with code that runs before stanli is imported.
_FORK_PRELUDE = r"""
import gc, os, pathlib, sys, threading, time, traceback, warnings
import numpy as np
BEFORE_IMPORT
import stanli
# Python 3.12 warns about forking a process that has other threads.
warnings.simplefilter("ignore", DeprecationWarning)
FIXTURES = pathlib.Path(FIXTURES_DIR)
FORK_ERROR = "in use when the process forked"
NATIVE_IN_CHILD = sys.platform.startswith("linux")


def es():
    return stanli.Model(stan_file=FIXTURES / "es.stan",
                        data=FIXTURES / "eight_schools.json")


def expect_fork_error(call):
    try:
        call()
    except RuntimeError as exc:
        assert FORK_ERROR in str(exc), str(exc)
    else:
        raise AssertionError("a Model in use at the fork still ran")


def acquire_on_new_thread(lock):
    # A thread that the child starts did not exist at the fork, so only a
    # lock that the child reset lets it in. The forking thread would get
    # into the old reentrant lock even if it was still held.
    got = []

    def take():
        ok = lock._rlock.acquire(timeout=5)
        got.append(ok)
        if ok:
            lock._rlock.release()

    t = threading.Thread(target=take)
    t.start()
    t.join(10)
    assert got == [True], "a new thread could not take the Model lock"


def hold_lock(lock):
    # Hold a lock on another thread until release is set.
    held, release = threading.Event(), threading.Event()

    def hold():
        with lock:
            held.set()
            release.wait()

    t = threading.Thread(target=hold, daemon=True)
    t.start()
    assert held.wait(30), "the holding thread never took the lock"
    return t, release


def wait_until(event, thread, timeout=30):
    deadline = time.monotonic() + timeout
    while not event.wait(0.01):
        assert thread.is_alive(), "the worker thread ended early"
        assert time.monotonic() < deadline, f"no event in {timeout} s"


def wait_for_child(pid, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            code = os.waitstatus_to_exitcode(status)
            assert code == 0, f"the child exited with {code}"
            return
        time.sleep(0.02)
    os.kill(pid, 9)
    os.waitpid(pid, 0)
    raise AssertionError(f"the child did not finish in {timeout} s")
"""


def _run_fork_script(body, *, before_import="", timeout=120):
    """Run body after _FORK_PRELUDE in a new interpreter."""
    if not hasattr(os, "fork"):
        raise unittest.SkipTest("os.fork is not available on this platform")
    env = dict(os.environ)
    package_root = str(pathlib.Path(stanli.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(
        [package_root] + [p for p in [env.get("PYTHONPATH")] if p])
    script = (_FORK_PRELUDE.replace("BEFORE_IMPORT", before_import)
              .replace("FIXTURES_DIR", repr(str(FIXTURES))) + body)
    result = subprocess.run([sys.executable, "-c", script], env=env,
                            capture_output=True, text=True, timeout=timeout)
    output = result.stdout[-4000:] + result.stderr[-4000:]
    assert result.returncode == 0, output
    assert "parent ok" in result.stdout, output
    # The child shares stderr, so this also catches an error that a child
    # printed, or one that a fork hook or __del__ reported and ignored.
    for text in ("Exception ignored", "Traceback"):
        assert text not in result.stderr, output


def test_fork_while_another_thread_holds_the_model_lock():
    # Without the fork handlers the child waits forever for a lock that a
    # thread it does not have holds.
    _run_fork_script(r"""
m = es()
q = np.zeros(m.n_unconstrained)
want = m.log_prob_grad(q)
old_lock = m._lock
t, release = hold_lock(old_lock)
pid = os.fork()
if pid == 0:
    assert old_lock.depth == 1 and m._lock is not old_lock
    acquire_on_new_thread(m._lock)
    expect_fork_error(lambda: m.log_prob_grad(q))
    expect_fork_error(lambda: m.sample(chains=1, warmup=10, samples=10,
                                       refresh=0))
    expect_fork_error(lambda: m.reduce_sum_count)
    expect_fork_error(lambda: m._handle)
    expect_fork_error(lambda: m._column_names())
    expect_fork_error(lambda: m.parameter_annotations())
    # The child leaks the native model rather than freeing it.
    assert m._m is None
    del m
    gc.collect()
    sys.exit(0)
wait_for_child(pid)
release.set()
t.join(30)
assert not t.is_alive()
got = m.log_prob_grad(q)
assert got[0] == want[0]
np.testing.assert_array_equal(got[1], want[1])
print("parent ok")
""")


def test_fork_while_another_thread_holds_the_lock_without_the_count():
    # The depth count misses a thread that takes the underlying lock
    # directly, so the child also tries the old lock.
    _run_fork_script(r"""
m = es()
q = np.zeros(m.n_unconstrained)
old_lock = m._lock
t, release = hold_lock(old_lock._rlock)
pid = os.fork()
if pid == 0:
    assert old_lock.depth == 0 and not m._in_native_call
    assert m._lock is not old_lock
    acquire_on_new_thread(m._lock)
    expect_fork_error(lambda: m.log_prob_grad(q))
    assert m._m is None
    sys.exit(0)
wait_for_child(pid)
release.set()
t.join(30)
assert not t.is_alive()
m.log_prob_grad(q)
print("parent ok")
""")


def test_close_and_with_on_a_model_marked_at_fork():
    # In the child, close() and the end of a with block do nothing to a
    # marked Model: they neither raise nor free its native model.
    _run_fork_script(r"""
q = None
with es() as m:
    q = np.zeros(m.n_unconstrained)
    t, release = hold_lock(m._lock)
    pid = os.fork()
    if pid == 0:
        m.close()
        m.close()
        expect_fork_error(lambda: m.log_prob_grad(q))
    else:
        try:
            wait_for_child(pid)
        finally:
            # The end of the with block waits for this lock, so release it
            # even when the child failed.
            release.set()
            t.join(30)
        assert not t.is_alive()
        m.log_prob_grad(q)
if pid == 0:
    assert m._m is None and m._fork_error is not None
    del m
    gc.collect()
    sys.exit(0)
# In the parent, the end of the with block freed the native model.
assert m._m is None and m._fork_error is None
m.close()
try:
    m.log_prob_grad(q)
except RuntimeError as exc:
    assert "no longer valid" in str(exc), exc
else:
    raise AssertionError("a closed Model still ran")
print("parent ok")
""")


def test_fork_from_the_thread_that_holds_the_model_lock():
    # The forking thread owns the lock in the child too, and a reentrant
    # lock would let it in again, so a depth count tells the child that
    # the Model was in use.
    _run_fork_script(r"""
m = es()
q = np.zeros(m.n_unconstrained)
old_lock = m._lock
with old_lock:
    pid = os.fork()
    if pid == 0:
        assert old_lock.depth == 1 and m._lock is not old_lock
        acquire_on_new_thread(m._lock)
        expect_fork_error(lambda: m.log_prob_grad(q))
if pid == 0:
    # Leaving the with statement released the old lock without an error,
    # and the Model stays unusable in this process.
    assert old_lock.depth == 0
    expect_fork_error(lambda: m.log_prob_grad(q))
    acquire_on_new_thread(m._lock)
    sys.exit(0)
wait_for_child(pid)
m.log_prob_grad(q)
print("parent ok")
""")


def test_fork_from_a_progress_callback_during_sample():
    # Progress output runs on the thread that called sample(), in the
    # middle of the native run, so a fork there comes from inside the
    # call. The child cannot return into that run, so it reports through a
    # pipe and leaves with os._exit.
    _run_fork_script(r"""
import contextlib, io
m = es()
q = np.zeros(m.n_unconstrained)
read_end, write_end = os.pipe()
forked = []

class ForkingStream(io.StringIO):
    def write(self, text):
        if not forked and "Iteration" in text:
            old_lock = m._lock
            forked.append(os.fork())
            if forked[0] == 0:
                code = 1
                try:
                    assert old_lock.depth >= 1 and m._lock is not old_lock
                    assert m._lock.depth == 0 and m._fork_error is not None
                    expect_fork_error(lambda: m.log_prob_grad(q))
                    os.write(write_end, b"ok")
                    code = 0
                except BaseException:
                    traceback.print_exc()
                finally:
                    sys.stderr.flush()
                    os._exit(code)
        return super().write(text)

with contextlib.redirect_stdout(ForkingStream()):
    fit = m.sample(chains=2, seed=3, warmup=200, samples=100, refresh=50)
os.close(write_end)
wait_for_child(forked[0])
assert os.read(read_end, 16) == b"ok"
assert fit.n_draws == 100
m.log_prob_grad(q)
print("parent ok")
""")


def test_fork_during_sample_on_another_thread():
    # The worker thread stops inside its own progress output, so the fork
    # comes while it is certainly inside sample().
    _run_fork_script(r"""
busy, idle = es(), es()
q = np.zeros(busy.n_unconstrained)
run = dict(chains=2, seed=7, warmup=200, samples=100, refresh=50)
inside, resume = threading.Event(), threading.Event()
real_stdout = sys.stdout
worker = None


class GateStream:
    # Stops the worker thread at its first progress line.
    def write(self, text):
        if (threading.current_thread() is worker
                and "Iteration" in text and not inside.is_set()):
            inside.set()
            resume.wait()
        return len(text)

    def flush(self):
        pass


sys.stdout = GateStream()
pid = None
try:
    reference = busy.sample(**run)
    idle_reference = idle.sample(chains=2, seed=5, warmup=100, samples=50,
                                 refresh=0)
    fits = []
    worker = threading.Thread(target=lambda: fits.append(busy.sample(**run)))
    worker.start()
    wait_until(inside, worker)
    old_lock = busy._lock
    pid = os.fork()
    if pid == 0:
        sys.stdout = real_stdout
        assert old_lock.depth >= 1 and busy._lock is not old_lock
        acquire_on_new_thread(busy._lock)
        expect_fork_error(lambda: busy.log_prob_grad(q))
        expect_fork_error(lambda: busy.sample(chains=1, warmup=10,
                                              samples=10, refresh=0))
        if NATIVE_IN_CHILD:
            # A Model that no thread was using still works, and gives the
            # parent's answer.
            again = idle.sample(chains=2, seed=5, warmup=100, samples=50,
                                refresh=0)
            np.testing.assert_array_equal(again.draws(),
                                          idle_reference.draws())
            es().log_prob_grad(q)
        del busy
        gc.collect()
        sys.exit(0)
    wait_for_child(pid)
    resume.set()
    worker.join(60)
    assert not worker.is_alive()
finally:
    # The child has no worker thread to resume.
    if pid != 0:
        resume.set()
    sys.stdout = real_stdout
np.testing.assert_array_equal(fits[0].draws(), reference.draws())
busy.log_prob_grad(q)
print("parent ok")
""")


def test_fork_with_an_idle_model():
    # The fork handlers leave alone a Model that no thread was using, and
    # the registry lock works in the child.
    _run_fork_script(r"""
m = es()
q = np.linspace(-1, 1, m.n_unconstrained)
want = m.log_prob_grad(q)
fit = m.sample(chains=2, seed=11, warmup=100, samples=50, refresh=0)
pid = os.fork()
if pid == 0:
    assert m._fork_error is None and m._m is not None
    assert stanli._model._MODELS_LOCK.acquire(timeout=5)
    stanli._model._MODELS_LOCK.release()
    acquire_on_new_thread(m._lock)
    if NATIVE_IN_CHILD:
        got = m.log_prob_grad(q)
        assert got[0] == want[0]
        np.testing.assert_array_equal(got[1], want[1])
        again = m.sample(chains=2, seed=11, warmup=100, samples=50,
                         refresh=0)
        np.testing.assert_array_equal(again.draws(), fit.draws())
        assert es() in stanli._model._MODELS
    sys.exit(0)
wait_for_child(pid)
assert m in stanli._model._MODELS
assert m.log_prob_grad(q)[0] == want[0]
print("parent ok")
""")


def test_fork_seen_first_by_an_earlier_after_in_child_hook():
    # A hook registered before stanli was imported runs in the child before
    # stanli's own hook. Calling the busy Model there, on Linux after
    # building a new one, must reset the Models first rather than wait on
    # the old lock.
    _run_fork_script(r"""
m = es()
q = np.zeros(m.n_unconstrained)
EARLY["model"] = m
t, release = hold_lock(m._lock)
pid = os.fork()
if pid == 0:
    assert EARLY.get("result", "").find(FORK_ERROR) >= 0, EARLY
    assert EARLY.get("new_model_ok") or not NATIVE_IN_CHILD, EARLY
    acquire_on_new_thread(m._lock)
    expect_fork_error(lambda: m.log_prob_grad(q))
    sys.exit(0)
wait_for_child(pid)
release.set()
t.join(30)
assert not t.is_alive()
m.log_prob_grad(q)
print("parent ok")
""", before_import=r"""
EARLY = {}


def early_hook():
    # Records rather than raises: an exception here would only be printed.
    model = EARLY.get("model")
    if model is None:
        return
    try:
        if NATIVE_IN_CHILD:
            fresh = es()
            EARLY["new_model_ok"] = fresh._fork_error is None
        model.log_prob_grad(np.zeros(model.n_unconstrained))
        EARLY["result"] = "the busy Model ran"
    except BaseException as exc:
        EARLY["result"] = repr(exc)


os.register_at_fork(after_in_child=early_hook)
""")


def test_laplace_whiten_in_an_unreset_child_raises_instead_of_waiting():
    # As above, but the early hook calls laplace_whiten, which holds the
    # Model across several calls. It must check for the fork before it
    # takes the Model's lock, which a thread the child does not have holds.
    _run_fork_script(r"""
from stanli.laplace import laplace_whiten
warnings.simplefilter("ignore")
m = stanli.Model(stan_code=LATENT)
EARLY["model"] = m
t, release = hold_lock(m._lock)
pid = os.fork()
if pid == 0:
    assert EARLY.get("result", "").find(FORK_ERROR) >= 0, EARLY
    sys.exit(0)
wait_for_child(pid, timeout=30)
release.set()
t.join(30)
assert not t.is_alive()
whitened, report = laplace_whiten(m, init=np.zeros(m.n_unconstrained), seed=1)
assert whitened.n_unconstrained == m.n_unconstrained
print("parent ok")
""", before_import=r"""
EARLY = {}
LATENT = ("parameters { real mu; real<lower=0> tau; @latent vector[3] a; }"
          "model { mu ~ normal(0, 1); tau ~ normal(0, 1);"
          " a ~ normal(mu, tau); }")


def early_hook():
    model = EARLY.get("model")
    if model is None:
        return
    try:
        import stanli.laplace
        stanli.laplace.laplace_whiten(
            model, init=np.zeros(model.n_unconstrained), seed=1)
        EARLY["result"] = "laplace_whiten ran"
    except BaseException as exc:
        EARLY["result"] = repr(exc)


os.register_at_fork(after_in_child=early_hook)
""")

def test_fork_while_a_model_is_being_built():
    # A print in transformed data reaches sys.stdout while Model() still
    # holds the new Model's lock, so a fork there comes from inside the
    # build. The child must not keep the half-built Model: on Linux, Model()
    # raises there and a new Model works. Elsewhere the child checks the
    # state inside the callback and leaves with os._exit, so that it runs
    # no more native code.
    _run_fork_script(r"""
import contextlib, io
code = ('transformed data { print("td hello"); } '
        'parameters { real mu; } model { mu ~ normal(0, 1); }')
read_end, write_end = os.pipe()
forked = []


class ForkingStream(io.StringIO):
    def write(self, text):
        if not forked and "td hello" in text:
            # The Model has no name yet, so find it in the registry.
            busy = [x for x in list(stanli._model._MODELS)
                    if x._in_native_call]
            assert len(busy) == 1, busy
            old_lock = busy[0]._lock
            forked.append(os.fork())
            if forked[0] == 0:
                try:
                    assert old_lock.depth == 1
                    assert busy[0]._lock is not old_lock
                    assert busy[0]._fork_error == stanli._model._FORK_ERROR
                    try:
                        busy[0].log_prob_grad(np.zeros(1))
                    except RuntimeError as exc:
                        assert FORK_ERROR in str(exc), str(exc)
                    else:
                        raise AssertionError("a marked Model ran a call")
                    # close() returns quietly and leaves the Model marked.
                    assert busy[0].close() is None
                    assert busy[0]._fork_error == stanli._model._FORK_ERROR
                except BaseException:
                    traceback.print_exc()
                    sys.stderr.flush()
                    os._exit(1)
                if not NATIVE_IN_CHILD:
                    os.write(write_end, b"ok")
                    os._exit(0)
        return super().write(text)


m = None
with contextlib.redirect_stdout(ForkingStream()):
    try:
        m = stanli.Model(stan_code=code)
    except RuntimeError as exc:
        if forked[0] != 0:
            raise
        assert FORK_ERROR in str(exc), str(exc)
if forked[0] == 0:
    # Only a Linux child gets here.
    assert m is None, "the child kept a Model built across the fork"
    fresh = es()
    fresh.log_prob_grad(np.zeros(fresh.n_unconstrained))
    os.write(write_end, b"ok")
    sys.exit(0)
os.close(write_end)
wait_for_child(forked[0])
assert os.read(read_end, 16) == b"ok"
assert m._fork_error is None
m.log_prob_grad(np.zeros(m.n_unconstrained))
print("parent ok")
""")


def test_close_leaves_whitened_models_and_fits_usable():
    # A whitened Model owns its own native model, and a Fit holds copies,
    # so neither depends on the Model that made it once that is closed.
    import gc
    m = _es()
    n = m.n_unconstrained
    q = np.zeros(n)
    fit = m.sample(chains=1, seed=2, warmup=50, samples=20, refresh=0,
                   show_messages=False)
    want = fit.draws().copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", stanli.ExperimentalWarning)
        w = m.whiten(q, np.arange(n),
                     (np.arange(n + 1), np.arange(n), np.ones(n)))
    expected = w.log_prob_grad(q)
    m.close()
    m.close()
    gc.collect()
    for call in (lambda: m.log_prob_grad(q), lambda: m.reduce_sum_count,
                 m.bridgestan_data, m.parameter_annotations,
                 lambda: m.sample(chains=1, warmup=10, samples=10,
                                  refresh=0)):
        try:
            call()
        except RuntimeError as exc:
            assert "no longer valid" in str(exc), exc
        else:
            raise AssertionError("a closed Model still ran")
    got = w.log_prob_grad(q)
    assert got[0] == expected[0]
    np.testing.assert_array_equal(got[1], expected[1])
    assert w.sample(chains=1, seed=3, warmup=20, samples=10, refresh=0,
                    show_messages=False).n_draws == 10
    np.testing.assert_array_equal(fit.draws(), want)
    assert np.isfinite(fit["mu"].mean())
    assert fit.summary() is not None
    assert fit.diagnose()
    w.close()


def test_sampling_off_the_main_thread_still_works():
    m = _es()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fit = pool.submit(m.sample, chains=1, seed=1, warmup=50, samples=20,
                          refresh=0).result()
    assert fit.n_draws == 20


def test_sample_seed_reaches_the_sampler():
    m = _normal()
    a, b, c = (m.sample(chains=1, seed=s, warmup=20, samples=20, refresh=0)
               for s in (3, 3, 4))
    assert np.array_equal(a.draws(), b.draws())
    assert not np.array_equal(a.draws(), c.draws())


def test_default_seed_is_random_and_leaves_global_rngs_untouched():
    import random
    random.seed(12345)
    np.random.seed(12345)
    py_before = random.getstate()
    np_before = np.random.get_state()

    td_src = (
        "transformed data { real shift = normal_rng(0, 1); } "
        "parameters { real x; } "
        "model { x ~ normal(shift, 1); }"
    )
    m1 = stanli.Model(stan_code=td_src)
    m2 = stanli.Model(stan_code=td_src)
    assert isinstance(m1._seed, int) and 0 <= m1._seed < 2 ** 32
    assert isinstance(m2._seed, int) and 0 <= m2._seed < 2 ** 32
    assert m1._seed != m2._seed

    m = _normal()
    f1 = m.sample(chains=1, warmup=20, samples=20, refresh=0)
    f2 = m.sample(chains=1, warmup=20, samples=20, refresh=0)
    assert isinstance(f1.seed, int) and 0 <= f1.seed < 2 ** 32
    assert isinstance(f2.seed, int) and 0 <= f2.seed < 2 ** 32
    assert f1.seed != f2.seed
    assert not np.array_equal(f1.draws(), f2.draws())

    # Continuing a default-seeded fit preserves its resolved seed
    more = m.sample(continue_from=f1, samples=10, refresh=0)
    assert more.seed == f1.seed

    o1 = m.optimize()
    o2 = m.optimize()
    assert isinstance(o1.seed, int) and 0 <= o1.seed < 2 ** 32
    assert isinstance(o2.seed, int) and 0 <= o2.seed < 2 ** 32
    assert o1.seed != o2.seed

    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert np_after[0] == np_before[0]
    assert np.array_equal(np_after[1], np_before[1])
    assert np_after[2:] == np_before[2:]


def test_summary_and_diagnostics():
    m = _es()
    fit = m.sample(chains=4, seed=4, warmup=300, samples=300, refresh=0)
    s = fit.summary()
    assert len(s) == len(fit.names)
    mu = fit["mu"]
    assert abs(s["mu"]["mean"] - mu.mean()) <= 1e-12 * abs(mu.mean())
    assert abs(s["mu"]["q50"] - np.quantile(mu, 0.5)) <= 1e-12
    assert np.isfinite(s.r_hat).all() and np.isfinite(s.ess_bulk).all()
    assert "R_hat" in str(s) and "mu" in str(s)

    text = fit.diagnose()
    assert "R-hat" in text and "E-BFMI" in text, text
    assert any(f"{n})" in text for n in fit.names), text
    assert fit.divergences.shape == (4,)
    assert (fit.stepsize > 0).all()
    ebfmi = fit.ebfmi()
    assert ebfmi.shape == (4,) and (ebfmi > 0.3).all(), ebfmi

    # Long parameter name (> 64 KiB) exercises the buffer-overflow retry path
    # in Fit.diagnose() and must return the full untruncated name.
    orig_names = fit.names
    long_name = "param_" + ("x" * 70000)
    try:
        fit.names = [long_name for _ in orig_names]
        long_text = fit.diagnose()
        assert len(long_text) > 65536
        assert long_name in long_text
    finally:
        fit.names = orig_names

    # A single parameter's summary is the same numbers, not a re-fit.
    one = fit.summary(params=["mu"])
    assert len(one) == 1 and one.names == ["mu"]
    assert one["mu"]["mean"] == s["mu"]["mean"]


SHAPES_SOURCE = """
parameters {
  real s;
  vector[3] v;
  matrix[2,3] M;
  array[2] vector[3] a;
  array[2,2] real r;
  array[2] matrix[2,2] Q;
}
model {
  s ~ std_normal();
  v ~ std_normal();
  to_vector(M) ~ std_normal();
  for (i in 1:2) {
    a[i] ~ std_normal();
    to_vector(Q[i]) ~ std_normal();
  }
  for (i in 1:2) {
    for (j in 1:2) {
      r[i, j] ~ std_normal();
    }
  }
}
generated quantities {
  real g = s;
  array[2] vector[2] ag = a[:, 1:2];
}
"""


def test_tuple_variables_and_inits():
    # Inits take CmdStan's tuple JSON, or Python tuples as CmdStanPy writes
    # them.
    m = stanli.Model(stan_code="""
        parameters { tuple(real, array[2] real<lower=0>) tp; }
        model { tp.1 ~ normal(0, 1); tp.2 ~ exponential(1); }
        generated quantities { array[2] tuple(real, int) g;
          for (i in 1:2) g[i] = (tp.1 * i, i); }
        """)
    fit = m.sample(chains=1, seed=1, warmup=50, samples=20, refresh=0)
    assert fit.variables == {"tp": (), "g": (2,)}
    assert fit.names == ["tp.1", "tp.2[1]", "tp.2[2]", "g[1].1", "g[1].2",
                         "g[2].1", "g[2].2"]
    assert np.array_equal(fit["g[2].1"], 2 * fit["tp.1"])
    assert np.array_equal(fit["g.2:1"], fit["g[2].1"])
    assert m.constrained_names == ["tp.1", "tp.2[1]", "tp.2[2]"]
    free = m.unconstrain({"tp": {"1": 0.5, "2": [1.0, 2.0]}})
    assert np.allclose(free, [0.5, 0.0, np.log(2.0)]), free
    assert np.array_equal(m.unconstrain({"tp": (0.5, np.array([1.0, 2.0]))}),
                          free)
    draw = fit.stan_variable("tp")[3]
    assert np.array_equal(
        m.unconstrain({"tp": draw}),
        m.unconstrain({"tp": {"1": float(draw[0]), "2": draw[1].tolist()}}))


def _same_value(got, want):
    if isinstance(want, tuple):
        return (isinstance(got, tuple) and len(got) == len(want)
                and all(_same_value(a, b) for a, b in zip(got, want)))
    if isinstance(want, np.ndarray):
        return (isinstance(got, np.ndarray) and got.dtype == want.dtype
                and got.shape == want.shape
                and all(_same_value(a, b) for a, b in zip(got.flat, want.flat)))
    return type(got) is type(want) and got == want


def _objects(shape, values):
    out = np.empty(len(values), dtype=object)
    for i, v in enumerate(values):
        out[i] = v
    return out.reshape(shape)


def test_tuples_match_cmdstanpy():
    m = stanli.Model(stan_code="""
        parameters { real mu; }
        transformed parameters {
          tuple(real, tuple(real, vector[2])) tp = (1.5, (2.5, [3.5, 4.5]'));
        }
        model { mu ~ normal(0, 1); }
        generated quantities {
          tuple(real, tuple(int, real)) q = (5, (6, 7.5));
          tuple(real, vector[3]) c = (8, [9, 10, 11]');
          array[2] tuple(real, real) g;
          for (i in 1:2) g[i] = (10 * i + 0.5, 10 * i + 0.25);
          array[2, 2] tuple(real, matrix[2, 2]) h;
          for (i in 1:2) for (j in 1:2)
            h[i, j] = (10 * i + j, [[1, 2], [3, 4]] * (10 * i + j));
          tuple(real, array[2] tuple(int, vector[2])) w =
            (1, {(2, [3, 4]'), (5, [6, 7]')});
          matrix[2, 2] m = [[1, 2], [3, 4]];
        }
        """)
    # CmdStanPy 1.3.2 under CmdStan 2.40.0: column_names, then each
    # stan_variable's draw, and the dimensions of each variable.
    columns = [
        "mu", "tp.1", "tp.2.1", "tp.2.2[1]", "tp.2.2[2]", "q.1", "q.2.1",
        "q.2.2", "c.1", "c.2[1]", "c.2[2]", "c.2[3]", "g[1].1", "g[1].2",
        "g[2].1", "g[2].2", "h[1,1].1", "h[1,1].2[1,1]", "h[1,1].2[2,1]",
        "h[1,1].2[1,2]", "h[1,1].2[2,2]", "h[2,1].1", "h[2,1].2[1,1]",
        "h[2,1].2[2,1]", "h[2,1].2[1,2]", "h[2,1].2[2,2]", "h[1,2].1",
        "h[1,2].2[1,1]", "h[1,2].2[2,1]", "h[1,2].2[1,2]", "h[1,2].2[2,2]",
        "h[2,2].1", "h[2,2].2[1,1]", "h[2,2].2[2,1]", "h[2,2].2[1,2]",
        "h[2,2].2[2,2]", "w.1", "w.2[1].1", "w.2[1].2[1]", "w.2[1].2[2]",
        "w.2[2].1", "w.2[2].2[1]", "w.2[2].2[2]", "m[1,1]", "m[2,1]",
        "m[1,2]", "m[2,2]"]
    f, a = np.float64, np.array
    hm = a([[1.0, 2.0], [3.0, 4.0]])
    draw = {
        "tp": (f(1.5), (f(2.5), a([3.5, 4.5]))),
        "q": (f(5.0), (f(6.0), f(7.5))),
        "c": (f(8.0), a([9.0, 10.0, 11.0])),
        "g": _objects((2,), [(f(10.5), f(10.25)), (f(20.5), f(20.25))]),
        "h": _objects((2, 2), [(f(11.0), hm * 11), (f(12.0), hm * 12),
                               (f(21.0), hm * 21), (f(22.0), hm * 22)]),
        "w": (f(1.0), _objects((2,), [(f(2.0), a([3.0, 4.0])),
                                      (f(5.0), a([6.0, 7.0]))])),
        "m": hm,
    }
    dims = {"mu": (), "tp": (), "q": (), "c": (), "g": (2,), "h": (2, 2),
            "w": (), "m": (2, 2)}
    fit = m.sample(chains=2, seed=1, warmup=20, samples=3, refresh=0)
    assert fit.names == columns, fit.names
    assert fit.variables == dims
    assert list(fit.stan_variables()) == list(dims)
    for name, want in draw.items():
        got = fit.stan_variable(name)
        assert got.shape == (6,) + dims[name], (name, got.shape)
        assert got.dtype == (np.float64 if name == "m" else object), name
        for k in range(6):
            assert _same_value(got[k], want), (name, k, got[k])
        assert fit.draws(name).shape == (2, 3) + dims[name]
        assert _same_value(fit.draws(name)[1, 2], want)
        assert _same_value(fit[name][4], want)
    for slot in ["tp.1", "h[2,1].2"]:
        try:
            fit.stan_variable(slot)
            raise AssertionError(f"{slot} is not a variable")
        except ValueError:
            pass
    assert fit.summary().names == columns
    assert fit.summary(["h"]).names == columns[16:36]
    assert fit.summary(["g[2].1"]).names == ["g[2].1"]
    assert np.array_equal(fit["h.2.1:2.1.2"], fit["h[2,1].2[1,2]"])
    mode = m.optimize(seed=1)
    assert list(mode) == columns
    for name in ["tp", "g", "h", "w", "m"]:
        assert _same_value(mode[name], draw[name]), (name, mode[name])
    # CmdStanPy's write_stan_json of the same values.
    assert stanli._output._data_to_json(
        {"tp": (0.5, (1.0, np.array([2.0, 3.0]))), "g": [(1.0, 2), (3.0, 4)],
         "t3": (1, [2, 3]), "x": [1, 2]}) == (
        '{"tp": {"1": 0.5, "2": {"1": 1.0, "2": [2.0, 3.0]}}, '
        '"g": [{"1": 1.0, "2": 2}, {"1": 3.0, "2": 4}], '
        '"t3": {"1": 1, "2": [2, 3]}, "x": [1, 2]}')


def test_variables_are_shaped():
    m = stanli.Model(stan_code=SHAPES_SOURCE)
    fit = m.sample(chains=2, seed=1, warmup=100, samples=50, refresh=0)

    assert fit.names[:6] == ["s", "v[1]", "v[2]", "v[3]", "M[1,1]", "M[2,1]"]
    assert "Q[1,1,1]" in fit.names and "ag[1,1]" in fit.names
    assert fit.variables == {
        "s": (), "v": (3,), "M": (2, 3), "a": (2, 3), "r": (2, 2),
        "Q": (2, 2, 2), "g": (), "ag": (2, 2),
    }

    assert fit["M"].shape == (100, 2, 3)
    assert np.array_equal(fit["M"][:, 0, 1], fit["M[1,2]"])
    assert np.array_equal(fit["M[1,2]"], fit["M.1.2"])

    assert fit.draws("Q").shape == (2, 50, 2, 2, 2)
    assert np.array_equal(fit.draws("Q")[:, :, 1, 0, 1], fit.draws("Q[2,1,2]"))

    assert fit["s"].shape == (100,)
    assert "M" in fit and "M[1,2]" in fit and "M.1.2" in fit

    assert fit.summary(params=["M"]).names == [
        "M[1,1]", "M[2,1]", "M[1,2]", "M[2,2]", "M[1,3]", "M[2,3]"]
    assert fit.summary()["M.1.2"] == fit.summary()["M[1,2]"]


def test_to_arviz_keeps_dims():
    try:
        import arviz  # noqa: F401
    except ImportError:
        # arviz is optional and the wheel jobs do not install it.
        print("skip: arviz not installed, to_arviz not exercised")
        return
    m = stanli.Model(stan_code=SHAPES_SOURCE)
    fit = m.sample(chains=2, seed=1, warmup=100, samples=50, refresh=0)
    assert fit.to_arviz().posterior["M"].shape == (2, 50, 2, 3)


def test_thin_and_save_warmup_change_the_row_count():
    m = _es()
    assert m.sample(chains=1, seed=6, warmup=100, samples=100,
                    thin=4, refresh=0).n_draws == 25
    assert m.sample(chains=1, seed=6, warmup=100, samples=100,
                    save_warmup=True, refresh=0).n_draws == 200


def test_explicit_inits():
    m = _es()
    n = m.n_unconstrained
    # One vector is broadcast to every chain; a per-chain matrix is taken
    # as given. Both must sample.
    assert m.sample(chains=2, seed=8, warmup=50, samples=50,
                    inits=np.zeros(n), refresh=0).n_draws == 50
    assert m.sample(chains=2, seed=8, warmup=50, samples=50,
                    inits=np.zeros((2, n)), refresh=0).n_draws == 50
    # init_radius=0 is CmdStan's `init=0`.
    assert m.sample(chains=1, seed=8, warmup=50, samples=50,
                    init_radius=0.0, refresh=0).n_draws == 50
    try:
        m.sample(chains=2, seed=8, warmup=10, samples=10,
                 inits=np.zeros((3, n)))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for mismatched inits")


def test_pathfinder_initialization_starts_each_chain():
    options = {"num_iterations": 100, "num_elbo_draws": 10,
               "history_size": 5, "init_radius": 2.0}
    fit = _normal().sample(chains=2, seed=303, warmup=30, samples=20,
                           pathfinder_init=options, refresh=0)
    assert fit.draws("x").shape == (2, 20)
    assert not np.array_equal(fit.draws("x")[0], fit.draws("x")[1])


def test_pathfinder_initialization_options_and_explicit_init_exclusion():
    assert stanli._model._pathfinder_init_options({}) == {
        "num_iterations": 1000, "num_elbo_draws": 25,
        "history_size": 5, "init_radius": 2.0}
    assert stanli._model._pathfinder_init_options({
        "num_iterations": np.int64(7), "init_radius": np.float64(0.5)
    })["num_iterations"] == 7
    for value, error in [([], TypeError),
                         ({"not_an_option": 1}, ValueError),
                         ({"num_iterations": 0}, ValueError),
                         ({"num_elbo_draws": 1.5}, TypeError),
                         ({"history_size": True}, TypeError),
                         ({"init_radius": float("nan")}, ValueError),
                         ({"init_radius": -1}, ValueError)]:
        try:
            stanli._model._pathfinder_init_options(value)
        except error:
            pass
        else:
            raise AssertionError(
                f"pathfinder_init={value!r} did not raise {error.__name__}")

    try:
        _normal().sample(chains=1, warmup=1, samples=1, inits=[0.0],
                         pathfinder_init={}, refresh=0)
    except ValueError as exc:
        assert "mutually exclusive" in str(exc)
    else:
        raise AssertionError("explicit and Pathfinder inits were both accepted")


def test_generated_quantities_differ_across_chains():
    # Each chain must get its own RNG stream, or every chain reports the
    # same posterior-predictive draws and the predictive check is a lie.
    code = (FIXTURES / "gqrng.stan").read_text()
    fit = stanli.Model(stan_code=code, data={"N": 5}).sample(
        chains=2, seed=9, warmup=200, samples=50, refresh=0)
    assert not (fit.draws("yrep")[0] == fit.draws("yrep")[1]).all()


def test_optimize_finds_a_mode_and_feeds_sample():
    m = _es()
    r = m.optimize(seed=1, jacobian=True)
    # Every CSV column, the way one draw of sample() comes back.
    assert "mu" in r and "tau" in r and "theta[1]" in r
    assert r["theta"].shape == (8,)
    assert r["theta.1"] == r["theta[1]"]
    assert r.unconstrained.shape == (m.n_unconstrained,)
    # The reported lp must be the model's lp at that point, not the
    # objective the optimizer minimizes -- that sign slip is silent.
    lp, _ = m.log_prob_grad(r.unconstrained)
    assert abs(lp - r.lp) < 1e-8, (lp, r.lp)
    fit = m.sample(chains=1, seed=2, warmup=20, samples=20,
                   inits=r.unconstrained, refresh=0)
    assert fit.n_draws == 20


def test_optimize_with_and_without_the_jacobian():
    # Optima in closed form. Without the Jacobian (CmdStan's default),
    # sigma ~ gamma(3, 2) peaks at (3 - 1) / 2 = 1, where lp = -2, and the
    # ordered o at (-1, 1). With it, log(sigma) and log(o[2] - o[1]) join
    # the density: sigma = 3 / 2 and o = (-a, a), a = (1 + sqrt(3)) / 2.
    m = stanli.Model(stan_code="""
        parameters { real<lower=0> sigma; ordered[2] o; }
        model { sigma ~ gamma(3, 2); o[1] ~ normal(-1, 1);
                o[2] ~ normal(1, 1); }""")
    mle = m.optimize(seed=2)
    assert abs(mle["sigma"] - 1) < 1e-3, mle["sigma"]
    assert abs(mle["o[1]"] + 1) < 1e-3 and abs(mle["o[2]"] - 1) < 1e-3
    assert abs(mle.lp + 2) < 1e-6, mle.lp
    # The model's own log density keeps the Jacobian at that point.
    lp, _ = m.log_prob_grad(mle.unconstrained)
    want = math.log(mle["sigma"]) + math.log(mle["o[2]"] - mle["o[1]"])
    assert abs((lp - mle.lp) - want) < 1e-12, (lp, mle.lp, want)

    a = (1 + math.sqrt(3)) / 2
    mode = m.optimize(seed=2, jacobian=True)
    assert abs(mode["sigma"] - 1.5) < 1e-3, mode["sigma"]
    assert abs(mode["o[1]"] + a) < 1e-3 and abs(mode["o[2]"] - a) < 1e-3
    # The compiled program without the Jacobian is kept: a second run
    # gives the same point.
    again = m.optimize(seed=2, jacobian=False)
    assert (again.unconstrained == mle.unconstrained).all()

    # A model without Jacobian terms has one optimum for both settings.
    plain = stanli.Model(
        stan_code="parameters { real x; } model { x ~ normal(3, 1); }")
    assert (plain.optimize(seed=1, jacobian=False).unconstrained
            == plain.optimize(seed=1, jacobian=True).unconstrained).all()


def test_jacobian_statements_under_a_parameter_branch():
    # jacobian += through the shipped compiler, in a loop and under an if
    # whose condition is a parameter, so the lowerer has to keep both
    # branches. Each branch adds log(s) = u, so the optima are the ones of
    # the gamma(3, 2) test above: s = 1 without the Jacobian, 3 / 2 with it.
    m = stanli.Model(stan_code="""
        parameters { real u; }
        transformed parameters {
          real<lower=0> s = exp(u);
          for (k in 1:2) {
            if (u > 0) jacobian += 0.5 * u;
            else jacobian += 0.5 * log(s);
          }
        }
        model { s ~ gamma(3, 2); }""")
    mle = m.optimize(seed=4)
    assert abs(mle["s"] - 1) < 1e-3, mle["s"]
    assert abs(mle.lp + 2) < 1e-6, mle.lp
    lp, _ = m.log_prob_grad(mle.unconstrained)
    assert abs((lp - mle.lp) - mle.unconstrained[0]) < 1e-12, (lp, mle.lp)
    # Each branch on its own: lp - (2u - 2 exp(u)) is the Jacobian, u.
    for u in (-1.0, 1.0):
        lp, _ = m.log_prob_grad(np.array([u]))
        assert abs(lp - (2 * u - 2 * math.exp(u)) - u) < 1e-12, (u, lp)
    mode = m.optimize(seed=4, jacobian=True)
    assert abs(mode["s"] - 1.5) < 1e-3, mode["s"]
    assert abs(mode.lp - (3 * math.log(1.5) - 3)) < 1e-6, mode.lp


def test_target_without_the_jacobian():
    # target() reads the Jacobian terms only when they are in. With them,
    # target() = log(s) here, so lp = 4 log(s) - 2 s peaks at s = 2;
    # without them it is 0 and lp = 2 log(s) - 2 s peaks at s = 1.
    m = stanli.Model(stan_code="""
        parameters { real<lower=0> s; }
        model { real t = target(); s ~ gamma(3, 2); target += t; }""")
    mle = m.optimize(seed=5)
    assert abs(mle["s"] - 1) < 1e-3, mle["s"]
    assert abs(mle.lp + 2) < 1e-6, mle.lp
    mode = m.optimize(seed=5, jacobian=True)
    assert abs(mode["s"] - 2) < 1e-3, mode["s"]
    assert abs(mode.lp - (4 * math.log(2) - 4)) < 1e-6, mode.lp


def test_reduce_sum_without_the_jacobian():
    # y ~ normal(0, sigma) through reduce_sum, with N large enough that
    # threads_per_chain = 2 keeps the reduction (the static work estimate
    # is about 7 times the 60 us that two chunks need), so the program
    # without the Jacobian runs it on the model's team. The sum is scaled
    # by 1 / 10000, so the log(sigma) Jacobian term counts: sigma^2 peaks at
    # S / N without it and at S / (N - 10000) with it, S = sum(y^2).
    source = """
        functions {
          real part(array[] real y, int first, int last, real sigma) {
            return normal_lpdf(y | 0, sigma);
          }
        }
        data { int N; array[N] real y; }
        parameters { real<lower=0> sigma; }
        model { target += reduce_sum(part, y, 1000, sigma) / 10000; }"""
    y = np.linspace(-1, 2, 100000)
    data = {"N": len(y), "y": y.tolist()}
    s = float(np.sum(y * y))
    models = [stanli.Model(stan_code=source, data=data)]
    if stanli.thread_safe():
        models.append(stanli.Model(stan_code=source, data=data,
                                   threads_per_chain=2))
        assert models[1].reduce_sum_count == 1, models[1].reduce_sum_fallbacks
    results = []
    for m in models:
        mle = m.optimize(seed=6)
        mode = m.optimize(seed=6, jacobian=True)
        want = math.sqrt(s / len(y))
        assert abs(mle["sigma"] - want) < 1e-3, (mle["sigma"], want)
        want = math.sqrt(s / (len(y) - 10000))
        assert abs(mode["sigma"] - want) < 1e-3, (mode["sigma"], want)
        results.append((mle.unconstrained, mode.unconstrained))
    # The partition does not depend on the thread count, so the threaded
    # model reaches the same points.
    for a, b in zip(results[0], results[-1]):
        np.testing.assert_array_equal(a, b)


def test_wrong_size_raises():
    m = stanli.Model(
        stan_code="parameters { real x; } model { x ~ normal(0, 1); }")
    try:
        m.log_prob_grad(np.zeros(3))
    except ValueError:
        return
    raise AssertionError("expected ValueError for a wrong-sized point")


def test_stan_to_mir_round_trips():
    # Compiling a model is two steps -- source to transformed MIR, MIR to
    # an executable graph -- and only the second was reachable without
    # also building a model. A caller that wants to keep the MIR (to cache
    # it, ship it, or hand it to a second process) needs the first step on
    # its own, and what it gets back has to be the same text the in-process
    # path uses: the model built from it must be the same model.
    code = "parameters { real x; } model { x ~ normal(0, 1); }"
    mir = stanli.stan_to_mir(code)
    _portable_payload(mir)
    assert not mir.endswith(("\n", "\r")), "portable MIR has final newline"

    from_source = stanli.Model(stan_code=code)
    from_mir = stanli.Model(mir=mir)
    q = np.array([0.375])
    lp_a, g_a = from_source.log_prob_grad(q)
    lp_b, g_b = from_mir.log_prob_grad(q)
    assert lp_a == lp_b, f"log density differs: {lp_a} vs {lp_b}"
    assert (g_a == g_b).all(), f"gradient differs: {g_a} vs {g_b}"


def test_full_span_assignment_from_source():
    code = """
    data { int<lower=0> N; vector[N] x; }
    transformed data { vector[N] y; y[:] = x; }
    parameters { real z; }
    model { z ~ normal(sum(y), 1); }
    """
    model = stanli.Model(stan_code=code, data={"N": 3, "x": [1, 2, 3]})
    lp, gradient = model.log_prob_grad(np.array([0.0]))
    assert np.isfinite(lp)
    assert gradient.tolist() == [6.0]


def test_stan_to_mir_is_optimized():
    # The shared policy keeps O1 dataflow optimizations and preserves source
    # arithmetic. Dead-branch removal is observable in both the embedded
    # compiler and subprocess output.
    code = ("parameters { real x; } model { "
            "if (1) target += normal_lpdf(x | 0, 1); "
            "else target += student_t_lpdf(x | 3, 0, 1); }")
    mir = stanli.stan_to_mir(code)
    optimized = _portable_payload(mir)
    assert b"normal_lpdf" in optimized, "MIR lost the live branch"
    assert b"student_t_lpdf" not in optimized, "MIR retained the dead branch"


def test_stan_to_mir_reports_syntax_errors():
    try:
        stanli.stan_to_mir("parameters { real x } model { }")
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError for a syntax error")


@contextlib.contextmanager
def include_fixture():
    with tempfile.TemporaryDirectory(prefix="stanli includes π ") as tmp:
        root = pathlib.Path(tmp)
        (root / "nested").mkdir()
        (root / "helpers.stanfunctions").write_text(
            '#include <nested/center.stanfunctions>\n', encoding="utf-8")
        (root / "nested/center.stanfunctions").write_text(
            'real center() { return 2.0; }\n', encoding="utf-8")
        prior = "theta ~ normal(shift + center(), 1);\n"
        (root / "prior.stan").write_text(prior, encoding="utf-8")
        prefix = ('functions {\n#include "helpers.stanfunctions"\n'
                  '#include helpers.stanfunctions\n}\n'
                  'transformed data { real shift = normal_rng(0, 1); }\n'
                  'parameters { real theta; }\nmodel {\n')
        code = prefix + '#include prior.stan\n}\n'
        expanded = ('functions { real center() { return 2.0; } }\n'
                    'transformed data { real shift = normal_rng(0, 1); }\n'
                    'parameters { real theta; }\nmodel {\n' + prior + '}\n')
        source = root / "model.stan"
        source.write_text(code, encoding="utf-8")
        yield root, source, code, expanded


def test_stan_includes_files_inline_functions_and_search_order():
    with include_fixture() as (root, source, code, expanded):
        expected = stanli.Model(stan_code=expanded, seed=41).log_prob_grad([0.3])
        # The input directory is found even though cwd is elsewhere.
        assert pathlib.Path.cwd() != root
        for model in (stanli.Model(stan_file=source, seed=41),
                      stanli.Model(stan_code=code, include_paths=root, seed=41),
                      stanli.Model(mir=stanli.stan_to_mir(
                          code, include_paths=[root]), seed=41)):
            got = model.log_prob_grad([0.3])
            assert got[0] == expected[0]
            np.testing.assert_array_equal(got[1], expected[1])
        assert stanli.Function("center", stan_file=source)() == 2.
        assert stanli.Function("center", stan_code=code, include_paths=root)() == 2.

        first, second = root / "first", root / "second"
        first.mkdir()
        second.mkdir()
        (first / "prior.stan").write_text("theta ~ normal(shift + center(), 2);\n")
        (second / "prior.stan").write_text("theta ~ normal(shift + center(), 3);\n")
        for paths, scale in (([first, second], 2), ([second, first], 3)):
            got = stanli.Model(stan_file=source, include_paths=paths, seed=41)
            ref = stanli.Model(stan_code=expanded.replace(
                "shift + center(), 1", f"shift + center(), {scale}"), seed=41)
            assert got.log_prob_grad([0.3])[0] == ref.log_prob_grad([0.3])[0]
            np.testing.assert_array_equal(got.log_prob_grad([0.3])[1],
                                          ref.log_prob_grad([0.3])[1])


def test_stan_includes_are_retained_for_seed_rebuilds():
    with include_fixture() as (root, source, code, expanded):
        model = stanli.Model(stan_file=source, seed=1)
    # Includes have now been deleted. A changed run seed rebuilds transformed
    # data from the retained MIR, with identical draws and diagnostics.
    ref = stanli.Model(stan_code=expanded, seed=1)
    opts = dict(seed=7, chains=1, warmup=20, samples=21, refresh=0, init_radius=0)
    got, want = model.sample(**opts), ref.sample(**opts)
    np.testing.assert_array_equal(got.draws(), want.draws())
    np.testing.assert_array_equal(got.sampler_stats, want.sampler_stats)


def test_include_paths_are_isolated_across_threads():
    ready = threading.Barrier(4)

    def compile_worker(worker):
        with include_fixture() as (root, source, code, expanded):
            (root / "nested/center.stanfunctions").write_text(
                f"real center() {{ return {worker}.0; }}\n", encoding="utf-8")
            ready.wait()
            for _ in range(3):
                assert stanli.Function("center", stan_file=source)() == worker

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(compile_worker, range(4)))


def test_stan_include_errors_comments_and_compiler_state():
    with include_fixture() as (root, source, code, expanded):
        cases = [('#include missing.stan\n', "missing.stan"),
                 ('#include cycle.stan\n', "recursively included"),
                 ('#include bad.stan\n', "bad.stan")]
        (root / "cycle.stan").write_text('#include cycle.stan\n')
        (root / "bad.stan").write_text('parameters { real theta }\nmodel {}\n')
        for invalid, message in cases:
            try:
                stanli.stan_to_mir(invalid, include_paths=root)
            except RuntimeError as exc:
                assert message in str(exc), str(exc)
            else:
                raise AssertionError("invalid include was accepted")
        harmless = ('/* #include missing.stan */\n// #include missing.stan\n'
                    'model { print("#include missing.stan"); }')
        assert stanli.stan_to_mir(harmless, include_paths=root)
        # Search paths are per invocation, including following a compiler error.
        try:
            stanli.stan_to_mir(code)
        except RuntimeError as exc:
            assert "helpers.stanfunctions" in str(exc)
        else:
            raise AssertionError("include search path leaked into the next compile")
        assert stanli.stan_to_mir(code, include_paths=root)
        for paths in ([root / "absent"], [""], [None], [source]):
            try:
                stanli.Model(stan_code="model {}", include_paths=paths)
            except (ValueError, TypeError):
                pass
            else:
                raise AssertionError("invalid include_paths was accepted")


def test_packaged_subprocess_includes():
    suffix = ".exe" if sys.platform == "win32" else ""
    # Installed Windows wheels provide this; local builds can stage it too.
    for compiler in [stanli._runtime._BIN / ("stanli-compile" + suffix)]:
        if not compiler.is_file():
            continue
        with tempfile.TemporaryDirectory() as tmp, include_fixture() as fixture:
            root, source, code, expanded = fixture
            shutil.copy2(compiler, pathlib.Path(tmp) / compiler.name)
            expected = stanli.Model(stan_code=expanded, seed=41).log_prob_grad([0.3])
            with mock.patch.object(stanli._compile, "_BIN", pathlib.Path(tmp)), \
                    mock.patch.object(
                        stanli._runtime._lib, "stanli_has_embedded_stanc",
                        return_value=0):
                got = stanli.Model(stan_file=source, seed=41).log_prob_grad([0.3])
                assert got[0] == expected[0]
                np.testing.assert_array_equal(got[1], expected[1])
                assert stanli.Function("center", stan_code=code, include_paths=root)() == 2.
                try:
                    stanli.stan_to_mir("#include absent.stan\n", include_paths=root)
                except RuntimeError as exc:
                    assert "absent.stan" in str(exc)
                else:
                    raise AssertionError("subprocess accepted a missing include")


def _fake_compiler_run(calls, warnings=(), stderr="text for people"):
    """A subprocess.run stand-in for stanli-compile that writes its
    --messages-json file."""
    import json

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        path = argv[argv.index("--messages-json") + 1]
        pathlib.Path(path).write_text(json.dumps(
            {"warnings": list(warnings)}),
            encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "STANLI6:ZmFrZQ==",
                                           stderr)
    return run


def test_subprocess_compiler_contract():
    # The packaged stanli-compile is the only subprocess compiler. Its
    # warnings come from the --messages-json file, and a
    # non-zero exit is an error carrying its stderr.
    suffix = ".exe" if sys.platform == "win32" else ""
    with tempfile.TemporaryDirectory() as tmpdir:
        compiler_dir = pathlib.Path(tmpdir)
        portable = compiler_dir / ("stanli-compile" + suffix)
        source = compiler_dir / "source with spaces.stan"
        portable.touch()
        (compiler_dir / ("stanc" + suffix)).touch()
        source.write_text("model {}", encoding="utf-8")
        calls = []

        run = _fake_compiler_run(calls, ["a successful frontend warning"])
        with mock.patch.object(stanli._compile, "_BIN", compiler_dir), \
                mock.patch.object(subprocess, "run", run):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                got = stanli._compile._stanc_mir(source)
        assert got == ("STANLI6:ZmFrZQ==", [
            (stanli._runtime._COMPILER_WARNING,
             "a successful frontend warning")])
        # _stanc_mir returns its warnings; _compile_stan emits them.
        assert caught == []
        argv = calls[0][0]
        assert argv[0] == str(portable) and argv[-1] == str(source)
        assert argv[1] == "--messages-json" and len(argv) == 4
        assert not pathlib.Path(argv[2]).exists()
        assert calls[0][1]["encoding"] == "utf-8"
        assert calls[0][1]["capture_output"] is True

        # _compile_stan forwards model_only as --model-only and warns once.
        for model_only in (False, True):
            calls.clear()
            with mock.patch.object(stanli._compile, "_BIN", compiler_dir), \
                    mock.patch.object(subprocess, "run", run), \
                    mock.patch.object(
                        stanli._runtime._lib, "stanli_has_embedded_stanc",
                        return_value=0):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    got = stanli._compile._compile_stan(
                        "model {}", [], model_only=model_only)
            assert got == "STANLI6:ZmFrZQ=="
            assert [(w.category, str(w.message)) for w in caught] == [
                (RuntimeWarning, "a successful frontend warning")]
            assert ("--model-only" in calls[0][0]) is model_only, calls[0][0]

        calls.clear()

        def failing_run(argv, **kwargs):
            calls.append(argv)
            return subprocess.CompletedProcess(argv, 1, "partial", "bad Stan")

        with mock.patch.object(stanli._compile, "_BIN", compiler_dir), \
                mock.patch.object(subprocess, "run", failing_run):
            try:
                stanli._compile._stanc_mir(source)
            except RuntimeError as exc:
                assert "bad Stan" in str(exc)
            else:
                raise AssertionError("compiler failure was ignored")
        assert len(calls) == 1, calls

        # A compiler that is stopped before it prints anything leaves only
        # its path and exit status to report.
        def silent_run(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 3221225781, "", "")

        with mock.patch.object(stanli._compile, "_BIN", compiler_dir), \
                mock.patch.object(subprocess, "run", silent_run):
            try:
                stanli._compile._stanc_mir(source)
            except RuntimeError as exc:
                message = str(exc)
                assert str(portable) in message, message
                assert "3221225781" in message, message
                assert "--force-reinstall stanli" in message, message
            else:
                raise AssertionError("a silent compiler failure was ignored")

        # A stock stanc beside the runtime is not a compiler stanli uses.
        portable.unlink()
        with mock.patch.object(stanli._compile, "_BIN", compiler_dir):
            try:
                stanli._compile._compiler_command(source)
            except RuntimeError as exc:
                assert "stanli-compile" in str(exc)
            else:
                raise AssertionError("a missing stanli-compile was accepted")


def test_subprocess_source_is_exact_utf8_and_fully_cleaned_up():
    code = ("parameters { real theta; }\r\n"
            "model { // θ\r\n theta ~ normal(0, 1); }\r\n")
    seen = {}

    def fake_compile(source):
        seen["source"] = source
        seen["bytes"] = source.read_bytes()
        # A compiler that writes beside its input must not leave files
        # behind: the whole private directory is reclaimed.
        source.with_suffix(".hpp").write_text("generated", encoding="utf-8")
        return "(fake MIR)"

    with mock.patch.object(stanli._compile, "_stanc_mir", fake_compile):
        assert stanli._compile._subprocess_mir(code) == "(fake MIR)"
    assert seen["bytes"] == code.encode("utf-8")
    assert not seen["source"].parent.exists()

    with tempfile.TemporaryDirectory() as tmpdir:
        source_file = pathlib.Path(tmpdir) / "source π.stan"
        source_file.write_bytes(code.encode("utf-8"))
        assert stanli._compile._read_utf8_file(source_file) == code


def test_windows_wheel_compiler_executes():
    # The x64 Windows wheel links the compiler into stanli.dll, so no separate
    # program is started; endpoint security can block one (issue #669). A
    # source build without the embedded compiler still uses stanli-compile.exe.
    if sys.platform != "win32":
        return

    unicode_text = "π ☃ é 👋"
    code = ("transformed data {\r\n"
            f'  print("{unicode_text}");\r\n'
            "}\r\n"
            "parameters { real x; }\r\n"
            "model { x ~ normal(0, 1); }\r\n")
    packaged_portable = stanli._runtime._BIN / "stanli-compile.exe"
    if stanli._runtime._lib.stanli_has_embedded_stanc():
        assert not packaged_portable.exists(), \
            "an embedded-compiler wheel must not ship stanli-compile.exe"
        mir = stanli.stan_to_mir(code)
        assert unicode_text.encode("utf-8") in _portable_payload(mir)
    else:
        assert packaged_portable.is_file(), "Windows wheel lacks stanli-compile.exe"
        with tempfile.TemporaryDirectory(
                prefix="stanli compiler π ") as tmp:
            compiler_dir = pathlib.Path(tmp)
            portable = compiler_dir / packaged_portable.name
            shutil.copy2(packaged_portable, portable)

            with mock.patch.object(stanli._compile, "_BIN", compiler_dir):
                mir, _messages = stanli._compile._subprocess_mir(code)
                payload = _portable_payload(mir)
                assert not mir.endswith(("\n", "\r"))
                assert unicode_text.encode("utf-8") in payload

    model = stanli.Model(mir=mir)
    lp, grad = model.log_prob_grad(np.array([0.25]))
    assert np.isfinite(lp)
    assert np.isfinite(grad).all()


def test_embedded_stanc_from_concurrent_python_threads():
    # ctypes releases the GIL around C calls.  Initialize the embedded OCaml
    # runtime here, then make several foreign Python threads enter it at once.
    # Each worker compiles twice so it also exercises unregistering and
    # re-registering the same C thread with OCaml's main domain.
    if not stanli._runtime._lib.stanli_has_embedded_stanc():
        return

    code = "parameters { real x; } model { x ~ normal(0, 1); }"
    expected = stanli.stan_to_mir(code)
    _portable_payload(expected)

    n_workers = 4
    ready = threading.Barrier(n_workers)

    def compile_twice(worker):
        ready.wait()
        first = stanli.stan_to_mir(code)
        second = stanli.stan_to_mir(code)
        error = None
        if worker == 0:
            try:
                stanli.stan_to_mir("parameters { real x } model { }")
            except RuntimeError as exc:
                error = str(exc)
            else:
                raise AssertionError("foreign-thread syntax error succeeded")
        return first, second, error

    with concurrent.futures.ThreadPoolExecutor(
            max_workers=n_workers) as executor:
        results = list(executor.map(compile_twice, range(n_workers)))

    for worker, (first, second, error) in enumerate(results):
        assert first == expected
        assert second == expected
        assert bool(error) == (worker == 0)


def test_rejected_generated_quantities_preserve_the_chain():
    m = stanli.Model(stan_code="""
        parameters { real mu; }
        model { mu ~ normal(0, 1); }
        generated quantities { int k = categorical_rng([mu, 1 - mu]'); }
    """)
    fit = m.sample(chains=1, warmup=20, samples=20, refresh=0)
    assert fit.n_draws == 20
    assert np.isfinite(fit.sampler_stats).all()
    rejected = np.isnan(fit.draws()).any(axis=2)
    assert rejected.any()
    assert np.isnan(fit.draws()[rejected]).all()


def test_build_id_is_stable_and_specific():
    # Identifies the runtime binary. Anything caching artifacts keyed to a
    # build (a compiled MIR next to the library that produced it) needs a
    # value that changes when the library does and not otherwise.
    a = stanli.build_id()
    assert isinstance(a, str) and a, "build id is empty"
    assert a == stanli.build_id(), "build id is not stable within a process"


REDUCE_SUM_SOURCE = (FIXTURES / "reduce_sum_bindings.stan").read_text()


def test_reduce_sum_threads_per_chain():
    data = {"N": 100000, "y": np.linspace(-1, 2, 100000).tolist()}
    m = stanli.Model(stan_code=REDUCE_SUM_SOURCE, data=data)
    # The partition does not depend on threads_per_chain, so a thread-safe
    # build keeps the reduction with one thread and runs its chunks in order.
    one_thread_count = 1 if stanli.thread_safe() else 0
    assert m.threads_per_chain == 1 and m.reduce_sum_count == one_thread_count
    args = dict(chains=2, warmup=25, samples=10, refresh=0, seed=123,
                max_depth=6)
    serial = m.sample(**args)
    for invalid in (-1, 1.5, True, "2", "Auto", 2**40):
        try:
            stanli.Model(stan_code=REDUCE_SUM_SOURCE, data=data,
                         threads_per_chain=invalid)
        except (ValueError, TypeError, OverflowError) as e:
            assert "threads_per_chain" in str(e)
        else:
            raise AssertionError(f"accepted invalid thread count {invalid!r}")
    try:
        m.sample(**args, threads_per_chain=2)
    except TypeError as e:
        assert "threads_per_chain" in str(e)
    else:
        raise AssertionError("sample() still accepted threads_per_chain")
    if not stanli.thread_safe():
        try:
            stanli.Model(stan_code=REDUCE_SUM_SOURCE, data=data,
                         threads_per_chain=2)
        except RuntimeError as e:
            assert "thread-safe" in str(e)
        else:
            raise AssertionError("unsafe build accepted within-chain threads")
        return
    threaded = stanli.Model(stan_code=REDUCE_SUM_SOURCE, data=data,
                            threads_per_chain=4)
    first = threaded.sample(**args, parallel_chains=2)
    assert threaded.threads_per_chain == 4 and threaded.reduce_sum_count == 1
    assert threaded.reduce_sum_fallbacks == []
    assert first.draws().shape == (2, 10, 2)
    again = m.sample(**args)
    assert m.threads_per_chain == 1 and m.reduce_sum_count == 1
    np.testing.assert_array_equal(serial.draws(), again.draws())
    np.testing.assert_array_equal(first.draws(), serial.draws())
    # Both source and portable MIR constructors must retain the native op.
    mir = stanli.stan_to_mir(REDUCE_SUM_SOURCE)
    cached = stanli.Model(mir=mir, data=data, threads_per_chain=2)
    assert cached.reduce_sum_count == 1
    static_source = REDUCE_SUM_SOURCE.replace("reduce_sum(", "reduce_sum_static(")
    # Two chunks of 50000 elements: each holds more than the 30 us minimum.
    static = stanli.Model(stan_code=static_source.replace(", 1000,", ", 50000,"),
                          data=data, threads_per_chain=4)
    assert static.reduce_sum_count == 1
    small = stanli.Model(stan_code=REDUCE_SUM_SOURCE,
                         data={"N": 3, "y": [0, 1, 2]}, threads_per_chain=4)
    assert small.reduce_sum_count == 0 and small.reduce_sum_fallbacks


REDUCE_SUM_ARGS = dict(chains=2, warmup=25, refresh=0, seed=123, max_depth=6)


def _reduce_sum_model(threads_per_chain):
    data = {"N": 100000, "y": np.linspace(-1, 2, 100000).tolist()}
    return stanli.Model(stan_code=REDUCE_SUM_SOURCE, data=data,
                        threads_per_chain=threads_per_chain)


def test_continue_from_keeps_the_models_threads_per_chain():
    threads = 2 if stanli.thread_safe() else 1
    m = _reduce_sum_model(threads)
    one = m.sample(samples=15, **REDUCE_SUM_ARGS)
    first = m.sample(samples=10, **REDUCE_SUM_ARGS)
    assert first.threads_per_chain == threads
    more = m.sample(continue_from=first, samples=5, refresh=0)
    assert m.threads_per_chain == threads and more.threads_per_chain == threads
    assert _same_bits(more.draws(), one.draws())
    assert _same_bits(more.sampler_stats, one.sampler_stats)


def _sample_and_deprecations(m, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = m.sample(**kw)
    return fit, [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_sample_keeps_the_models_threads_per_chain():
    require_thread_safe()
    m = _reduce_sum_model(2)
    handle = m._m
    fit = m.sample(samples=10, **REDUCE_SUM_ARGS)
    assert m._m == handle, "sample() rebuilt the model"
    assert m.threads_per_chain == 2 and m.reduce_sum_count == 1
    assert fit.threads_per_chain == 2


def test_sample_rejects_threads_per_chain():
    require_thread_safe()
    m = _reduce_sum_model(2)
    handle = m._m
    for extra in (dict(samples=10, **REDUCE_SUM_ARGS),
                  dict(fixed_param=True, chains=1, samples=2, seed=1,
                       refresh=0)):
        try:
            m.sample(**extra, threads_per_chain=1)
        except TypeError as exc:
            assert "threads_per_chain" in str(exc)
        else:
            raise AssertionError(f"sample({extra}) accepted threads_per_chain")
    first = m.sample(samples=10, **REDUCE_SUM_ARGS)
    try:
        m.sample(continue_from=first, samples=5, refresh=0, threads_per_chain=1)
    except TypeError as exc:
        assert "threads_per_chain" in str(exc)
    else:
        raise AssertionError("sample(continue_from=...) accepted threads_per_chain")
    assert m._m == handle and m.threads_per_chain == 2


def test_reduce_sum_threads_preserve_transformed_data_seed():
    require_thread_safe()
    code = REDUCE_SUM_SOURCE.replace(
        "parameters {", "transformed data { real shift = normal_rng(0, 1); } parameters {")
    code = code.replace("mu ~ normal(0, 1)", "mu ~ normal(shift, 1)")
    data = {"N": 100000, "y": [0.5] * 100000}
    m = stanli.Model(stan_code=code, data=data, seed=2, threads_per_chain=2)
    orig = stanli.Model(stan_code=code, data=data, seed=2, threads_per_chain=2)
    handle = m._m
    args = dict(chains=1, warmup=10, samples=5, seed=17, refresh=0,
                max_depth=5)
    first = m.sample(**args)
    fresh = stanli.Model(stan_code=code, data=data, seed=17, threads_per_chain=2)
    second = fresh.sample(**args)
    assert m._m == handle and m._seed == 2
    assert m.reduce_sum_count == fresh.reduce_sum_count == 1
    np.testing.assert_array_equal(first.draws(), second.draws())
    np.testing.assert_array_equal(m.log_prob_grad([0.2])[1],
                                  orig.log_prob_grad([0.2])[1])


FAST_MATH_SOURCE = """
data { int<lower=0> N; vector[N] x; vector[N] y; }
parameters { real a; real b; real<lower=0> sigma; }
model { y ~ normal(a + b * x, sigma); }
"""
FAST_MATH_DATA = {"N": 4, "x": [1, 2, 3, 4], "y": [1.1, 1.9, 3.2, 3.9]}


def test_parallel_blas_is_off_by_default_and_opt_in():
    q = np.array([0.3, 0.7, -0.2])
    default = stanli.Model(stan_code=FAST_MATH_SOURCE, data=FAST_MATH_DATA)
    assert default.parallel_blas is False
    threaded = stanli.Model(stan_code=FAST_MATH_SOURCE, data=FAST_MATH_DATA,
                            parallel_blas=True)
    assert threaded.parallel_blas is True
    lp, grad = default.log_prob_grad(q)
    threaded_lp, threaded_grad = threaded.log_prob_grad(q)
    assert threaded_lp == lp
    np.testing.assert_array_equal(threaded_grad, grad)
    assert threaded.parallel_blas is True
    for bad in (1, "yes", None):
        try:
            stanli.Model(stan_code=FAST_MATH_SOURCE, data=FAST_MATH_DATA,
                         parallel_blas=bad)
        except TypeError as exc:
            assert "parallel_blas" in str(exc)
        else:
            raise AssertionError(f"parallel_blas={bad!r} was accepted")


METRIC_SOURCE = """
parameters { vector[3] x; }
model { x ~ normal(0, [1, 2, 3]'); }
"""


def _metric_model():
    return stanli.Model(stan_code=METRIC_SOURCE)


def _metric_fit(model=None, **kw):
    kw.setdefault("chains", 3)
    kw.setdefault("seed", 5)
    kw.setdefault("warmup", 200)
    kw.setdefault("samples", 50)
    return (model or _metric_model()).sample(refresh=0, **kw)


def test_metric_opts_defaults_match_the_header():
    import ctypes
    o = stanli._runtime._MetricOpts()
    stanli._runtime._lib.stanli_metric_opts_init(ctypes.byref(o))
    assert o.metric == 1 and not o.inv_metric
    assert o.step_size == 1.0 and o.adapt_engaged == 1
    assert o.adapt_metric == 1
    assert not o.adapted_step_size and not o.adapted_inv_metric


def test_fits_report_metric_and_step_size_per_chain():
    fit = _metric_fit()
    assert fit.metric == "diag_e"
    assert fit.step_size.shape == (3,) and np.all(fit.step_size > 0)
    assert len(fit.inv_metric) == 3
    for v in fit.inv_metric:
        assert v.shape == (3,) and np.all(v > 0)
    fit = _metric_fit(metric="dense_e")
    assert fit.metric == "dense_e" and len(fit.inv_metric) == 3
    for mat in fit.inv_metric:
        assert mat.shape == (3, 3) and np.all(np.diag(mat) > 0)
    fit = _metric_fit(metric="unit_e")
    assert fit.metric == "unit_e"
    assert fit.inv_metric == [None, None, None]
    assert fit.step_size.shape == (3,)


def test_adapted_metric_and_step_size_start_the_next_fit():
    m = _metric_model()
    pilot = _metric_fit(m, warmup=300)
    step = float(pilot.step_size.mean())
    fit = _metric_fit(m, warmup=0, inv_metric=pilot.inv_metric,
                      step_size=step, adapt_engaged=False)
    assert np.all(fit.sampler_stats[:, :, 2] == step)
    np.testing.assert_array_equal(fit.step_size, [step] * 3)
    for got, want in zip(fit.inv_metric, pilot.inv_metric):
        np.testing.assert_array_equal(got, want)


def test_inv_metric_forms_for_diag_and_dense():
    m = _metric_model()
    one = np.array([1.0, 4.0, 9.0])
    per_chain = np.array([one, 2 * one, 3 * one])
    kw = dict(warmup=0, adapt_engaged=False)
    fit = _metric_fit(m, inv_metric=one, **kw)
    assert all(np.array_equal(v, one) for v in fit.inv_metric)
    fit = _metric_fit(m, inv_metric=per_chain, **kw)
    for v, want in zip(fit.inv_metric, per_chain):
        np.testing.assert_array_equal(v, want)
    fit = _metric_fit(m, inv_metric=list(per_chain), **kw)
    for v, want in zip(fit.inv_metric, per_chain):
        np.testing.assert_array_equal(v, want)
    dense = np.diag(one) + 0.1
    fit = _metric_fit(m, metric="dense_e", inv_metric=dense, **kw)
    assert all(np.array_equal(v, dense) for v in fit.inv_metric)
    stacked = np.stack([dense, 2 * dense, 3 * dense])
    fit = _metric_fit(m, metric="dense_e", inv_metric=stacked, **kw)
    for v, want in zip(fit.inv_metric, stacked):
        np.testing.assert_array_equal(v, want)


def _expect(exc, text, **kw):
    try:
        _metric_fit(**kw)
    except exc as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError(f"no {exc.__name__} for {kw}")


def test_metric_argument_errors():
    _expect(ValueError, "metric", metric="euclidean")
    _expect(ValueError, "(3,)", inv_metric=np.ones(4))
    _expect(ValueError, "(3, 3)", inv_metric=np.ones((2, 3)))
    _expect(ValueError, "(3, 3)", inv_metric=np.ones((3, 3, 3)))
    _expect(ValueError, "(3, 3)", metric="dense_e", inv_metric=np.ones(3))
    _expect(ValueError, "(3, 3, 3)", metric="dense_e",
            inv_metric=np.ones((2, 3, 3)))
    _expect(ValueError, "unit_e", metric="unit_e", inv_metric=np.ones(3))
    _expect(ValueError, "inv_metric", inv_metric=[[1.0, 2.0, 3.0], [1.0]])
    _expect(ValueError, "inv_metric", inv_metric=[None, None, None])
    for bad in (0, -1.0, float("nan"), float("inf"), [1.0, 2.0], "1", True):
        _expect(ValueError, "step_size", step_size=bad)


def test_invalid_metric_values_raise_stans_message_before_sampling():
    bad = np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    try:
        _metric_fit(metric="dense_e", inv_metric=bad)
    except RuntimeError as e:
        assert "positive definite" in str(e), str(e)
        assert "chains failed" not in str(e), str(e)
    else:
        raise AssertionError("indefinite inv_metric accepted")
    try:
        _metric_fit(inv_metric=np.array([1.0, -1.0, 1.0]))
    except RuntimeError as e:
        assert "chains failed" not in str(e), str(e)
    else:
        raise AssertionError("negative diag inv_metric accepted")


def test_adapt_metric_false_keeps_the_supplied_dense_metric():
    m = _metric_model()
    start = np.array([[2.0, 0.5, 0.0], [0.5, 3.0, 0.2], [0.0, 0.2, 1.5]])
    fit = _metric_fit(m, metric="dense_e", inv_metric=start, adapt_metric=False,
                      warmup=300)
    for got in fit.inv_metric:
        np.testing.assert_array_equal(got, start)


def test_adapt_metric_must_be_a_bool():
    for bad in (0, 1, None, "no", 1.0):
        _expect(TypeError, "adapt_metric must be a bool", adapt_metric=bad)


MVN_SOURCE = """
parameters { vector[2] x; real<lower=0> s; }
model {
  x ~ multi_normal([1, -2]', [[1, 0.8], [0.8, 1]]);
  s ~ lognormal(0, 0.5);
}
"""


def test_log_prob_hessian_returns_lp_grad_and_matrix():
    m = stanli.Model(stan_code=MVN_SOURCE)
    q = [1.7, -2.3, 0.6]
    lp, grad, hess = m.log_prob_hessian(q)
    lp0, grad0 = m.log_prob_grad(q)
    assert lp == lp0
    np.testing.assert_array_equal(grad, grad0)
    assert hess.shape == (3, 3)
    assert abs(hess[2, 2] + 4.0) < 1e-8 and abs(hess[0, 2]) < 1e-8, hess
    np.testing.assert_array_equal(hess, hess.T)


def test_log_prob_hessian_rejects_bad_points():
    m = stanli.Model(stan_code=MVN_SOURCE)
    try:
        m.log_prob_hessian([0.0, 0.0])
    except ValueError as e:
        assert "unconstrained" in str(e), str(e)
    else:
        raise AssertionError("wrong-length q accepted")
    bad = stanli.Model(stan_code="parameters { real<lower=0> s; real t; } "
                       "model { t ~ normal(0, s); s ~ lognormal(0, 1); }")
    try:
        bad.log_prob_hessian([-800.0, 0.0])
    except RuntimeError as e:
        assert "Hessian" in str(e), str(e)
    else:
        raise AssertionError("domain error not raised")


def _bad_sample_argument(exc, text, **kw):
    try:
        _metric_fit(**kw)
    except exc as e:
        assert str(e) == text, str(e)
    else:
        raise AssertionError(f"no {exc.__name__} for {kw}")


def test_sample_rejects_bad_counts_with_clear_messages():
    _bad_sample_argument(ValueError, "chains must be an integer >= 1",
                         chains=0)


def test_sample_rejects_bad_seed_and_wrong_types():
    for seed in ("a", 1.5, -1, True, [1]):
        _bad_sample_argument(ValueError, "seed must be an integer >= 0",
                             seed=seed)
    _bad_sample_argument(ValueError, "seed must be at most 4294967295",
                         seed=2 ** 32)
    for name in ("chains", "warmup", "samples", "thin", "max_depth"):
        for bad in ("a", None, 2.5, True):
            _bad_sample_argument(ValueError, f"{name} must be an integer",
                                 **{name: bad})
        _bad_sample_argument(
            ValueError, f"{name} must be an integer no larger than 2147483647",
            **{name: 2 ** 40})
    for name in ("delta", "init_radius"):
        for bad in ("a", None, True):
            _bad_sample_argument(ValueError, f"{name} must be a number",
                                 **{name: bad})
    _bad_sample_argument(ValueError, "parallel_chains must be an integer >= 1",
                         parallel_chains=0)


def test_sample_still_accepts_zero_warmup_and_integral_floats():
    fit = _metric_fit(chains=2, warmup=0, samples=0 + 10, thin=1.0)
    assert fit.n_chains == 2 and fit.n_draws == 10


def test_zero_warmup_runs_at_the_given_step_size_unless_adaptation_is_asked_for():
    fit = _metric_fit(chains=2, warmup=0, samples=10, step_size=0.25)
    assert np.all(fit.sampler_stats[:, :, 2] == 0.25)
    for engaged in (True, np.True_):
        try:
            _metric_fit(chains=2, warmup=0, samples=10, adapt_engaged=engaged)
        except RuntimeError as e:
            assert "warmup must be an integer >= 1 when adaptation is " \
                   "engaged" in str(e), str(e)
        else:
            raise AssertionError("adapt_engaged=True with warmup=0 must fail")
    _bad_sample_argument(TypeError, "adapt_engaged must be a bool or None",
                         adapt_engaged="yes")


def test_optimize_rejects_bad_arguments():
    model = _metric_model()
    for kw, text in [
        ({"seed": "a"}, "seed must be an integer >= 0"),
        ({"iter": 0}, "iter must be an integer >= 1"),
        ({"iter": -5}, "iter must be an integer >= 1"),
        ({"iter": "a"}, "iter must be an integer"),
        ({"init_radius": -1}, "init_radius must be a finite number >= 0"),
    ]:
        try:
            model.optimize(**kw)
        except ValueError as e:
            assert str(e) == text, str(e)
        else:
            raise AssertionError(f"no ValueError for {kw}")


def test_dict_inits_explain_the_unconstrained_scale():
    model = _metric_model()
    for call in (
        lambda: model.sample(inits={"x": [0.1, 0.2, 0.3]}, refresh=0),
        lambda: model.sample(inits=[{"x": [0.1, 0.2, 0.3]}] * 4, refresh=0),
        lambda: model.optimize(init={"x": [0.1, 0.2, 0.3]}),
    ):
        try:
            call()
        except TypeError as e:
            assert "unconstrained" in str(e) and "unconstrain(" in str(e), str(e)
        else:
            raise AssertionError("dict inits accepted")
    start = model.unconstrain({"x": [0.1, 0.2, 0.3]})
    assert model.sample(inits=start, chains=2, warmup=20, samples=5,
                        refresh=0).n_chains == 2


def _freed_model():
    model = _metric_model()
    model.__del__()
    return model


def test_freed_model_raises_instead_of_crashing():
    message = "stanli model handle is no longer valid"
    uses = [
        lambda m: m.log_prob_grad(np.zeros(3)),
        lambda m: m.unconstrain({"x": [0.1, 0.2, 0.3]}),
        lambda m: m.sample(chains=1, warmup=5, samples=5, refresh=0),
        lambda m: m.optimize(),
        lambda m: m.reduce_sum_count,
        lambda m: m.reduce_sum_fallbacks,
    ]
    for use in uses:
        model = _freed_model()
        try:
            use(model)
        except RuntimeError as e:
            assert str(e) == message, str(e)
        else:
            raise AssertionError("freed model was used")


def test_models_cannot_be_copied_or_pickled():
    model = _metric_model()
    for duplicate in (copy.copy, copy.deepcopy, pickle.dumps):
        try:
            duplicate(model)
        except TypeError as e:
            assert "cannot be copied or pickled" in str(e), str(e)
        else:
            raise AssertionError("a Model handle was duplicated")
    model.log_prob_grad(np.zeros(3))
@contextlib.contextmanager
def ignored_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _compiler_paths():
    """Each compile path available here, as a context manager factory."""
    paths = []
    if stanli._runtime._lib.stanli_has_embedded_stanc():
        paths.append(contextlib.nullcontext)
    suffix = ".exe" if sys.platform == "win32" else ""
    if (stanli._runtime._BIN / ("stanli-compile" + suffix)).is_file():
        paths.append(lambda: mock.patch.object(
            stanli._runtime._lib, "stanli_has_embedded_stanc", return_value=0))
    return paths


def _recorded(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            fn()
        finally:
            pass
    return [str(w.message) for w in caught
            if issubclass(w.category, RuntimeWarning)]


def test_compiler_warnings_reach_python_once():
    for path in _compiler_paths():
        with path():
            for build in (lambda: stanli.Model(stan_code=""),
                          lambda: stanli.stan_to_mir("")):
                seen = [m for m in _recorded(build) if "Empty model" in m]
                assert len(seen) == 1, seen
                assert "string" in seen[0] or "model" in seen[0], seen
            with tempfile.TemporaryDirectory() as tmp:
                named = pathlib.Path(tmp) / "empty.stan"
                named.write_text("", encoding="utf-8")
                seen = [m for m in _recorded(
                    lambda: stanli.Model(stan_file=named)) if "Empty model" in m]
                assert len(seen) == 1 and str(named) in seen[0], seen
            clean = "parameters { real x; } model { x ~ normal(0, 1); }"
            assert not _recorded(lambda: stanli.Model(stan_code=clean))


ANNOTATED_HIERARCHY = """
data { int<lower=1> J; vector[J] y; }
parameters {
  @latent vector[J] a;
  real mu;
  real<lower=0> sigma;
}
model { a ~ normal(mu, sigma); y ~ normal(a, 1); }
"""


def test_declaration_annotations():
    data = {"J": 3, "y": [0.4, -1.2, 2.5]}
    plain = ANNOTATED_HIERARCHY.replace("@latent ", "")
    unknown = ANNOTATED_HIERARCHY.replace("  real mu;", "  @foo real mu;")
    q = np.array([0.3, -0.7, 1.1, 0.2, -0.4])
    for path in _compiler_paths():
        with path():
            built = []
            seen = _recorded(lambda: built.append(
                stanli.Model(stan_code=ANNOTATED_HIERARCHY, data=data)))
            assert not seen, seen
            seen = _recorded(lambda: stanli.Model(stan_code=unknown, data=data))
            assert len(seen) == 1 and "Unknown annotation '@foo'" in seen[0], seen
            reference = stanli.Model(stan_code=plain, data=data)
            got, want = built[0].log_prob_grad(q), reference.log_prob_grad(q)
            assert got[0] == want[0] and (got[1] == want[1]).all()


def test_compile_errors_name_the_model_file():
    broken = "parameters { real x }\nmodel { x ~ normal(0, 1); }\n"
    for path in _compiler_paths():
        with path(), tempfile.TemporaryDirectory() as tmp:
            named = pathlib.Path(tmp) / "broken.stan"
            named.write_text(broken, encoding="utf-8")
            for build in (lambda: stanli.Model(stan_file=named),
                          lambda: stanli.Function("f", stan_file=named)):
                try:
                    build()
                except RuntimeError as exc:
                    assert str(named) in str(exc), str(exc)
                    assert "'string'" not in str(exc), str(exc)
                else:
                    raise AssertionError("syntax error was accepted")


WA_FALLBACK_DATA = {"counts": [1, 2]}


def _build_and_warn(source, data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = stanli.Model(stan_code=source, data=data)
        except RuntimeError as e:
            return None, str(e), []
    notes = [str(w.message) for w in caught
             if issubclass(w.category, RuntimeWarning)]
    return model, None, notes


def _neg_binomial_2_lpmf(n, mu, phi):
    return (math.lgamma(n + phi) - math.lgamma(n + 1) - math.lgamma(phi)
            + phi * math.log(phi / (mu + phi)) + n * math.log(mu / (mu + phi)))


def test_write_array_with_a_draw_dependent_loop_needs_no_interpreter():
    # write_array has no interpreter fallback: the draw-dependent while loop
    # lowers to StanLIR, so construction warns about nothing and the
    # generated quantity has the value of the sum.
    source = (FIXTURES / "wapar_wa_fallback.stan").read_text()
    model, error, notes = _build_and_warn(source, WA_FALLBACK_DATA)
    assert error is None and model is not None, error
    assert notes == [], notes
    fit = model.sample(chains=1, warmup=10, samples=5)
    want = sum(_neg_binomial_2_lpmf(n, 2.0, 1.5)
               for n in WA_FALLBACK_DATA["counts"])
    got = fit.draws("nb")
    assert np.allclose(got, want, rtol=1e-13, atol=0), (got, want)


def test_construction_errors_raise_runtime_error():
    lp_error = (FIXTURES / "wapar_lp_error.stan").read_text()
    _, error, notes = _build_and_warn(lp_error, None)
    assert error is not None and "log_prob cannot be compiled: an extent or index is not an integer known at compile time" in error, error
    assert notes == []
    with mock.patch.dict(os.environ, {"STANLI_NO_INTERPRETER": "1"}):
        _, strict_error, _ = _build_and_warn(lp_error, None)
    assert strict_error == error, (strict_error, error)


def test_interpreter_switches_construct_the_same_model():
    # No part of log_prob or write_array runs in the MIR interpreter, so
    # allow_interpreter=False and STANLI_NO_INTERPRETER=1 refuse nothing and
    # change nothing.
    source = (FIXTURES / "wapar_wa_fallback.stan").read_text()
    q = np.array([0.3, -0.2])
    reference = stanli.Model(stan_code=source, data=WA_FALLBACK_DATA)
    want = reference.log_prob_grad(q)
    strict = stanli.Model(stan_code=source, data=WA_FALLBACK_DATA,
                          allow_interpreter=False)
    with mock.patch.dict(os.environ, {"STANLI_NO_INTERPRETER": "1"}):
        model, error, notes = _build_and_warn(source, WA_FALLBACK_DATA)
    assert error is None and notes == [], (error, notes)
    for built in (strict, model):
        got = built.log_prob_grad(q)
        assert built.constrained_names == reference.constrained_names
        assert got[0] == want[0] and (got[1] == want[1]).all()
    try:
        stanli.Model(stan_code=source, data=WA_FALLBACK_DATA,
                     allow_interpreter=None)
    except TypeError as e:
        assert "allow_interpreter" in str(e), str(e)
    else:
        raise AssertionError("allow_interpreter=None was accepted")


def test_mir_that_is_not_portable_is_refused():
    try:
        stanli.Model(mir="((functions_block ()) (input_vars ()) (log_prob ()))",
                     data={})
    except Exception as e:  # noqa: BLE001 - the runtime's message is the test
        assert "not portable MIR" in str(e) and "stan_to_mir" in str(e), e
    else:
        raise AssertionError("stock stanc MIR was accepted")


def test_struct_mirrors_are_checked_against_the_runtime():
    stanli._runtime._check_layouts(stanli._runtime._lib)

    class Wrong(ctypes.Structure):
        _fields_ = [("seed", ctypes.c_uint32), ("allow_interpreter", ctypes.c_int)]

    try:
        stanli._runtime._check_layouts(
            stanli._runtime._lib, {"stanli_model_opts": Wrong})
    except ImportError as e:
        assert "stanli_model_opts" in str(e), str(e)
    else:
        raise AssertionError("a wrong struct mirror was accepted")


def test_the_runtime_exports_every_generated_prototype():
    # stanli/_abi.py is generated from the C headers (tests/test_python_abi.py
    # checks it against them). Here: the library exports each function, and
    # loading it set the generated restype and argtypes.
    for name, (restype, argtypes) in stanli._abi.PROTOTYPES.items():
        fn = getattr(stanli._runtime._lib, name)
        assert fn.restype is restype, name
        assert fn.argtypes == argtypes, name
    assert set(stanli._runtime._MIRRORS) == (
        set(stanli._abi.STRUCTS) - {"stanli_field_layout"})
    assert (stanli._runtime._lib.stanli_abi_version()
            == stanli._abi.STANLI_ABI_VERSION)
    assert (stanli._runtime._lib.stanli_n_sampler_columns()
            == stanli._abi.STANLI_N_SAMPLER_COLS)
    assert (stanli._runtime._lib.stanli_n_summary_stats()
            == stanli._abi.STANLI_N_SUMMARY_STATS)


def test_variables_come_from_the_runtime():
    code = """
    parameters { real mu; vector[2] v; }
    transformed parameters {
      array[2] vector[3] tp;
      for (i in 1:2) tp[i] = rep_vector(mu, 3);
    }
    model { mu ~ normal(0, 1); v ~ normal(0, 1); }
    generated quantities { matrix[2, 3] m = rep_matrix(mu, 2, 3); real s = 1; }
    """
    fit = stanli.Model(stan_code=code).sample(chains=1, warmup=20, samples=5)
    assert fit.variables == {"mu": (), "v": (2,), "tp": (2, 3),
                             "m": (2, 3), "s": ()}, fit.variables
    assert np.array_equal(fit.draws("tp")[:, :, 1, 2], fit.draws("tp[2,3]"))


def test_models_construct_concurrently_from_python_threads():
    source = (FIXTURES / "wapar_wa_fallback.stan").read_text()
    reference = stanli.Model(stan_code=source, data=WA_FALLBACK_DATA,
                             _parallel_write_array="off")
    names = reference.constrained_names
    q = np.array([0.3, -0.2])
    want = reference.log_prob_grad(q)
    barrier = threading.Barrier(6)

    def build(_):
        barrier.wait()
        model = stanli.Model(stan_code=source, data=WA_FALLBACK_DATA,
                             _parallel_write_array="force")
        got = model.log_prob_grad(q)
        assert model.constrained_names == names
        assert got[0] == want[0] and (got[1] == want[1]).all()

    # warnings.catch_warnings is process-wide, so it wraps the whole pool
    # instead of each thread.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(build, range(6)))
    notes = [str(w.message) for w in caught
             if issubclass(w.category, RuntimeWarning)]
    assert notes == [], notes


def test_optimize_2d_3d_and_empty_variables():
    m = stanli.Model(stan_code="""
        parameters {
          matrix[2, 3] M;
        }
        transformed parameters {
          matrix[0, 3] Z;
        }
        model {
          for (i in 1:2)
            for (j in 1:3)
              M[i, j] ~ normal(10 * i + j, 1);
        }
        generated quantities {
          array[2, 3, 2] real A;
          for (i in 1:2)
            for (j in 1:3)
              for (k in 1:2)
                A[i, j, k] = 100 * i + 10 * j + k;
        }
        """)
    mode = m.optimize(seed=1)
    M = mode["M"]
    assert M.shape == (2, 3), M.shape
    for i in range(2):
        for j in range(3):
            assert M[i, j] == mode[f"M[{i + 1},{j + 1}]"], (i, j, M[i, j])
            assert abs(M[i, j] - (10 * (i + 1) + (j + 1))) < 1e-3, (i, j, M[i, j])
    A = mode["A"]
    assert A.shape == (2, 3, 2), A.shape
    for i in range(2):
        for j in range(3):
            for k in range(2):
                want = 100 * (i + 1) + 10 * (j + 1) + (k + 1)
                assert A[i, j, k] == mode[f"A[{i + 1},{j + 1},{k + 1}]"] == want
    Z = mode["Z"]
    assert Z.size == 0 and Z.dtype == np.float64, (Z.shape, Z.dtype)
    empty_res = stanli.OptimizeResult(
        {"a": 1.0},
        {"a": ((), np.int64(0)), "Z": ((0, 3), np.empty((0, 3), dtype=np.int64))},
    )
    assert empty_res["Z"].shape == (0, 3) and empty_res["Z"].dtype == np.float64


def test_laplace_whiten_edge_cases_without_scipy():
    import stanli.laplace as lp

    m = stanli.Model(stan_code="""
        parameters {
          real mu;
          vector[3] theta;
        }
        model {
          mu ~ std_normal();
          theta ~ normal(mu, 1);
        }
        """)

    # n == 0 guard in _pathfinder_mean must not raise ZeroDivisionError.
    empty = lp._pathfinder_mean(m, 1, 0)
    assert empty.shape == (0,) and empty.dtype == np.float64

    # Handle returned by stanli_laplace_whiten must be freed if Ctrl-C is
    # seen only after the native call returned it.
    freed = []
    real_free = lp._lib.stanli_whitening_free

    def fake_free(h):
        freed.append(h)
        real_free(h)

    class InterruptAfterCall(stanli._output._InterruptWatch):
        def __exit__(self, *exc):
            self.tripped = True
            return super().__exit__(*exc)

    n = m.n_unconstrained
    iu = np.arange(1, n, dtype=np.int64)
    opts = lp._Opts(seed=1, max_outer=10, inner_iter=100,
                    pattern_tolerance=1e-6, threshold=1e-6, repair=0,
                    clip=1e-8, dense_pattern=0, dense_hessian=0,
                    keep_precision=0)
    with mock.patch.object(lp._lib, "stanli_whitening_free", side_effect=fake_free), \
         mock.patch.object(stanli._output, "_InterruptWatch", InterruptAfterCall):
        try:
            lp._run(m, np.zeros(n), iu, opts)
            raise AssertionError("expected KeyboardInterrupt")
        except KeyboardInterrupt:
            pass
    assert len(freed) == 1 and freed[0], f"expected handle to be freed, got {freed}"


def test_whiten_frees_the_new_model_when_interrupted_after_the_call():
    # Ctrl-C seen only when the native call ends must not leak the model
    # that stanli_model_whiten_lowrank already returned.
    m = _es()
    n = m.n_unconstrained
    made, freed = [], []
    real_whiten = stanli._runtime._lib.stanli_model_whiten_lowrank
    real_free = stanli._runtime._lib.stanli_model_free

    def fake_whiten(*args):
        h = real_whiten(*args)
        made.append(h)
        return h

    def fake_free(h):
        freed.append(h)
        real_free(h)

    class InterruptAfterCall(stanli._output._InterruptWatch):
        def __exit__(self, *exc):
            self.tripped = True
            return super().__exit__(*exc)

    with warnings.catch_warnings(), \
         mock.patch.object(stanli._runtime._lib, "stanli_model_whiten_lowrank",
                           side_effect=fake_whiten), \
         mock.patch.object(stanli._runtime._lib, "stanli_model_free",
                           side_effect=fake_free), \
         mock.patch.object(stanli._output, "_InterruptWatch", InterruptAfterCall):
        warnings.simplefilter("ignore", stanli.ExperimentalWarning)
        try:
            m.whiten(np.zeros(n), np.arange(n),
                     (np.arange(n + 1), np.arange(n), np.ones(n)))
            raise AssertionError("expected KeyboardInterrupt")
        except KeyboardInterrupt:
            pass
    assert len(made) == 1 and made[0], made
    leaked = [h for h in made if h not in freed]
    assert leaked == [], f"whitened handles leaked: {leaked}"
    # The source model is untouched and still usable.
    m.log_prob_grad(np.zeros(n))


def test_fit_getitem_and_stan_variables_on_zero_sized_variables():
    m = stanli.Model(stan_code="""
        parameters {
          real mu;
          vector[0] v0;
        }
        transformed parameters {
          matrix[0, 3] m0;
        }
        model {
          mu ~ std_normal();
        }
        generated quantities {
          vector[0] g0;
        }
        """)
    fit = m.sample(chains=2, warmup=20, samples=5, seed=1)
    assert fit["v0"].shape == (10, *fit.variables["v0"])
    assert fit["m0"].shape == (10, *fit.variables["m0"])
    assert fit["g0"].shape == (10, *fit.variables["g0"])
    for k in ("v0", "m0", "g0"):
        assert fit[k].size == 0 and fit[k].dtype == np.float64
    m0 = fit.stan_variable("m0")
    assert m0.shape == (10, *fit.variables["m0"]) and m0.dtype == np.float64
    sv = fit.stan_variables()
    assert set(sv) == {"mu", "v0", "m0", "g0"}
    assert sv["mu"].shape == (10,) and sv["mu"].dtype == np.float64
    for k in ("v0", "m0", "g0"):
        assert sv[k].shape == (10, *fit.variables[k])
        assert sv[k].dtype == np.float64

    # Explicit multi-dimensional zero-sized variable (0, 3) keeps trailing dims.
    fit._variables["m0_2d"] = ((0, 3), np.empty((0, 3), dtype=np.int64))
    assert fit["m0_2d"].shape == (10, 0, 3) and fit["m0_2d"].dtype == np.float64
    assert fit.stan_variable("m0_2d").shape == (10, 0, 3)

    empty = m.sample(chains=2, warmup=20, samples=0, save_warmup=False, seed=1)
    assert empty.n_draws == 0
    assert empty["mu"].shape == (0,) and empty["mu"].dtype == np.float64
    for k in ("v0", "m0", "g0"):
        assert empty[k].shape == (0, *empty.variables[k])
        assert empty[k].dtype == np.float64
    em0 = empty.stan_variable("m0")
    assert em0.shape == (0, *empty.variables["m0"]) and em0.dtype == np.float64
    esv = empty.stan_variables()
    assert set(esv) == {"mu", "v0", "m0", "g0"}
    assert esv["mu"].shape == (0,)
    for k in ("v0", "m0", "g0"):
        assert esv[k].shape == (0, *empty.variables[k])
        assert esv[k].dtype == np.float64
    empty._variables["m0_2d"] = ((0, 3), np.empty((0, 3), dtype=np.int64))
    assert empty["m0_2d"].shape == (0, 0, 3) and empty["m0_2d"].dtype == np.float64


def test_all_stanli_ctypes_structures_are_verified_against_runtime():
    import stanli._function as fn_mod
    import stanli.laplace as lp_mod

    stanli_structs = {
        cls for cls in ctypes.Structure.__subclasses__()
        if (cls.__module__ == "stanli"
            or cls.__module__.startswith("stanli."))
        and cls is not stanli._runtime._FieldLayout
    }
    registered = set(stanli._runtime._MIRRORS.values())
    assert stanli_structs == registered, (
        f"unregistered or extra mirrors: "
        f"missing={stanli_structs - registered}, "
        f"extra={registered - stanli_structs}"
    )
    assert {fn_mod._Argument, lp_mod._Opts, lp_mod._Report} <= registered
    stanli._runtime._check_layouts(stanli._runtime._lib)

    for c_name, cls in [
        ("stanli_function_argument", fn_mod._Argument),
        ("stanli_laplace_whiten_opts", lp_mod._Opts),
        ("stanli_whitening_report", lp_mod._Report),
        ("stanli_fixed_param_opts", stanli._runtime._FixedParamOpts),
        ("stanli_laplace_opts", stanli._runtime._LaplaceOpts),
        ("stanli_pathfinder_opts", stanli._runtime._PathfinderOpts),
        ("stanli_variational_opts", stanli._runtime._VariationalOpts),
    ]:
        fields = list(cls._fields_)
        for idx, (fname, ftype) in enumerate(fields):
            bad_type = (ctypes.c_uint8 if ftype is not ctypes.c_uint8
                        else ctypes.c_uint64)
            mutated_fields = fields[:idx] + [(fname, bad_type)] + fields[idx + 1:]
            mutated = type(
                f"_Mutated_{c_name}_{fname}",
                (ctypes.Structure,),
                {"_fields_": mutated_fields},
            )
            try:
                stanli._runtime._check_layouts(
                    stanli._runtime._lib, {c_name: mutated})
            except ImportError as e:
                assert c_name in str(e), str(e)
            else:
                raise AssertionError(
                    f"mutated {c_name}.{fname} was accepted by _check_layouts"
                )



def _conjugate_normal_model():
    """y ~ normal(mu, 1), mu ~ normal(0, 10) with analytic posterior."""
    y = np.array([2.5, 3.1, 2.9, 3.4, 2.8, 3.3, 3.0, 2.6, 3.2, 3.2])
    code = """
    data {
      int<lower=1> N;
      vector[N] y;
    }
    parameters {
      real mu;
    }
    model {
      target += normal_lpdf(mu | 0, 10);
      target += normal_lpdf(y | mu, 1);
    }
    """
    n = len(y)
    prior_var = 100.0
    post_var = 1.0 / (1.0 / prior_var + n)
    post_mean = post_var * float(y.sum())
    post_sd = math.sqrt(post_var)
    model = stanli.Model(stan_code=code, data={"N": n, "y": y})
    return model, post_mean, post_sd


def test_fixed_param_parameter_free_and_parameterized():
    # Parameter-free model: 0 parameters, only generated quantities.
    gq_only = """
    generated quantities {
      real y = normal_rng(3.0, 2.0);
    }
    """
    m0 = stanli.Model(stan_code=gq_only)
    assert m0.n_unconstrained == 0
    f1 = m0.fixed_param(chains=3, samples=250, seed=11)
    f2 = m0.fixed_param(chains=3, samples=250, seed=11)
    f3 = m0.sample(fixed_param=True, chains=3, samples=250, seed=11, refresh=0)
    f_diff = m0.fixed_param(chains=3, samples=250, seed=12)

    assert f1.algorithm == "fixed_param"
    assert f1.sampler_columns == ("lp__", "accept_stat__")
    assert f1.n_chains == 3
    assert f1.n_draws == 250
    assert f1.draws("y").shape == (3, 250)
    assert f1["y"].shape == (750,)
    assert np.array_equal(f1.draws(), f2.draws())
    assert np.array_equal(f1.draws(), f3.draws())
    assert not np.array_equal(f1.draws(), f_diff.draws())
    assert np.all(f1["lp__"] == 0.0)
    assert np.all(f1["accept_stat__"] == 0.0)
    assert abs(f1["y"].mean() - 3.0) < 0.35
    assert abs(f1["y"].std() - 2.0) < 0.35
    s = f1.summary()
    assert abs(s["y"]["mean"] - f1["y"].mean()) < 1e-12

    # Thinning.
    f_thin = m0.fixed_param(chains=2, samples=100, thin=4, seed=11)
    assert f_thin.draws("y").shape == (2, 25)
    assert f_thin.thin == 4

    # Parameterized model with fixed inits (shared 1-D and per-chain 2-D).
    param_gq = """
    parameters {
      real mu;
      real<lower=0> sigma;
    }
    model {
      mu ~ normal(0, 1);
      sigma ~ exponential(1);
    }
    generated quantities {
      real y_rep = normal_rng(mu, sigma);
    }
    """
    m1 = stanli.Model(stan_code=param_gq)
    q_shared = m1.unconstrain({"mu": 5.0, "sigma": 0.5})
    fp_shared = m1.fixed_param(chains=2, samples=40, inits=q_shared, seed=5)
    assert np.allclose(fp_shared.draws("mu"), 5.0)
    assert np.allclose(fp_shared.draws("sigma"), 0.5)
    assert fp_shared["y_rep"].std() > 0.1

    q_chain0 = m1.unconstrain({"mu": -2.0, "sigma": 1.0})
    q_chain1 = m1.unconstrain({"mu": 4.0, "sigma": 2.0})
    fp_per_chain = m1.fixed_param(
        chains=2, samples=30, inits=np.vstack([q_chain0, q_chain1]), seed=5)
    assert np.allclose(fp_per_chain.draws("mu")[0], -2.0)
    assert np.allclose(fp_per_chain.draws("mu")[1], 4.0)
    assert np.allclose(fp_per_chain.draws("sigma")[0], 1.0)
    assert np.allclose(fp_per_chain.draws("sigma")[1], 2.0)

    # sample(fixed_param=True) rejects NUTS-only options.
    for bad_kw in (
        {"metric": "dense_e"},
        {"pathfinder_init": {}},
        {"save_warmup": True},
        {"step_size": 0.5},
        {"adapt_engaged": False},
    ):
        try:
            m1.sample(fixed_param=True, chains=1, samples=5, refresh=0, **bad_kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"sample(fixed_param=True, {bad_kw}) accepted")


def test_laplace_normal_and_options():
    model, true_mean, true_sd = _conjugate_normal_model()
    fit_auto = model.laplace(seed=101, draws=2000)
    assert fit_auto.algorithm == "laplace"
    assert fit_auto.n_chains == 1
    assert fit_auto.n_draws == 2000
    assert fit_auto.sampler_columns == ("lp__", "lp_approx__")
    assert fit_auto.mode.shape == (1,)
    assert abs(fit_auto["mu"].mean() - true_mean) < 0.05
    assert abs(fit_auto["mu"].std() - true_sd) < 0.05
    assert np.all(np.isfinite(fit_auto["lp__"]))
    assert np.all(np.isfinite(fit_auto["lp_approx__"]))
    assert abs(fit_auto.summary()["mu"]["mean"] - fit_auto["mu"].mean()) < 1e-12

    # Explicit OptimizeResult mode and raw unconstrained mode give identical draws.
    opt = model.optimize(seed=101, jacobian=True)
    assert opt.jacobian is True
    fit_opt = model.laplace(seed=101, draws=2000, mode=opt, jacobian=True)
    fit_vec = model.laplace(seed=101, draws=2000, mode=opt.unconstrained,
                            jacobian=True)
    assert np.array_equal(fit_auto.draws(), fit_opt.draws())
    assert np.array_equal(fit_opt.draws(), fit_vec.draws())

    # Mismatched jacobian between OptimizeResult and laplace() raises ValueError.
    opt_no_jac = model.optimize(seed=101, jacobian=False)
    assert opt_no_jac.jacobian is False
    try:
        model.laplace(seed=101, draws=50, mode=opt_no_jac, jacobian=True)
    except ValueError as e:
        assert "jacobian" in str(e)
    else:
        raise AssertionError("mismatched jacobian was accepted")

    # jacobian=False with matching OptimizeResult succeeds.
    fit_no_jac = model.laplace(seed=101, draws=200, mode=opt_no_jac,
                               jacobian=False)
    assert fit_no_jac.n_draws == 200

    # calculate_lp=False leaves lp__ as NaN while lp_approx__ stays finite.
    fit_nolp = model.laplace(seed=101, draws=100, mode=opt, calculate_lp=False)
    assert np.all(np.isnan(fit_nolp["lp__"]))
    assert np.all(np.isfinite(fit_nolp["lp_approx__"]))


def test_pathfinder_single_path_and_options():
    model, true_mean, true_sd = _conjugate_normal_model()
    fit1 = model.pathfinder(seed=202, draws=1000)
    fit2 = model.pathfinder(seed=202, draws=1000)
    assert fit1.algorithm == "pathfinder"
    assert fit1.n_chains == 1
    assert fit1.n_draws == 1000
    assert fit1.sampler_columns == ("lp__", "lp_approx__", "path__")
    assert np.array_equal(fit1.draws(), fit2.draws())
    assert abs(fit1["mu"].mean() - true_mean) < 0.08
    assert abs(fit1["mu"].std() - true_sd) < 0.08
    assert np.all(np.isfinite(fit1["lp__"]))
    assert np.all(np.isfinite(fit1["lp_approx__"]))
    assert np.all(fit1["path__"] == 1.0)

    # Custom chain_id reflected in path__, and explicit init works.
    fit_cid = model.pathfinder(seed=202, draws=100, chain_id=3,
                               init=np.array([2.0]))
    assert np.all(fit_cid["path__"] == 3.0)

    # calculate_lp=False leaves lp__ as NaN beyond the first num_elbo_draws.
    fit_nolp = model.pathfinder(seed=202, draws=100, num_elbo_draws=10,
                                calculate_lp=False)
    assert np.all(np.isnan(fit_nolp["lp__"][10:]))
    assert np.all(np.isfinite(fit_nolp["lp_approx__"]))

    # Multi-path Pathfinder is refused cleanly with ValueError.
    try:
        model.pathfinder(seed=202, num_paths=4, draws=100)
    except ValueError as e:
        assert "multi-path" in str(e).lower()
    else:
        raise AssertionError("num_paths=4 was accepted")


def test_variational_meanfield_and_fullrank():
    model, true_mean, true_sd = _conjugate_normal_model()
    # Default adapt_engaged=True with meanfield.
    fit_adapt = model.variational(algorithm="meanfield", seed=1, draws=1000,
                                  tol_rel_obj=1e-4, show_messages=False)
    assert fit_adapt.algorithm == "meanfield"
    assert abs(fit_adapt.mean["mu"] - true_mean) < 0.15
    assert abs(fit_adapt["mu"].mean() - true_mean) < 0.15
    assert abs(fit_adapt["mu"].std() - true_sd) < 0.15

    # Both meanfield and fullrank with fixed eta / adapt_engaged=False.
    for alg in ("meanfield", "fullrank"):
        fit1 = model.variational(algorithm=alg, seed=1, draws=1000, eta=0.2,
                                 adapt_engaged=False, tol_rel_obj=1e-4,
                                 show_messages=False)
        fit2 = model.variational(algorithm=alg, seed=1, draws=1000, eta=0.2,
                                 adapt_engaged=False, tol_rel_obj=1e-4,
                                 show_messages=False)
        assert fit1.algorithm == alg
        assert fit1.n_chains == 1
        assert fit1.n_draws == 1000
        assert fit1.sampler_columns == ("lp__", "lp_approx__")
        assert np.array_equal(fit1.draws(), fit2.draws())
        assert fit1.mean == fit2.mean
        assert abs(fit1.mean["mu"] - true_mean) < 0.15
        assert abs(fit1["mu"].mean() - true_mean) < 0.15
        assert abs(fit1["mu"].std() - true_sd) < 0.15
        assert np.all(np.isfinite(fit1["lp__"]))
        assert np.all(np.isfinite(fit1["lp_approx__"]))

    # Unknown algorithm raises ValueError.
    try:
        model.variational(algorithm="unknown", seed=303, draws=50)
    except ValueError as e:
        assert "meanfield" in str(e) and "fullrank" in str(e)
    else:
        raise AssertionError("unknown variational algorithm was accepted")


def test_non_nuts_fit_errors_and_validation():
    model, _, _ = _conjugate_normal_model()
    fits = [
        model.fixed_param(chains=2, samples=20, seed=1),
        model.laplace(seed=1, draws=50),
        model.pathfinder(seed=1, draws=50),
        model.variational(seed=1, draws=50, show_messages=False),
    ]
    for fit in fits:
        assert fit.algorithm in repr(fit)
        # Summary works cleanly on all non-NUTS fits.
        s = fit.summary()
        assert "mu" in s.names
        # Pickle round-trip works.
        rt = pickle.loads(pickle.dumps(fit))
        assert rt.algorithm == fit.algorithm
        assert rt.sampler_columns == fit.sampler_columns
        assert np.array_equal(rt.draws(), fit.draws())
        # NUTS-only properties and methods fail clearly.
        for accessor in (
            lambda f: f.diagnose(),
            lambda f: f.divergences,
            lambda f: f.max_treedepth_hits,
            lambda f: f.stepsize,
            lambda f: f.ebfmi(),
        ):
            try:
                accessor(fit)
            except ValueError as e:
                assert fit.algorithm in str(e)
            else:
                raise AssertionError(
                    f"NUTS-only accessor succeeded on {fit.algorithm} fit")
        # continue_from refuses non-NUTS fits.
        try:
            model.sample(continue_from=fit, samples=10, refresh=0)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"continue_from accepted {fit.algorithm} fit")
        # Non-existent NUTS sampler column raises ValueError.
        try:
            _ = fit["divergent__"]
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"fit['divergent__'] succeeded on {fit.algorithm} fit")

    # Input validation error paths.
    try:
        model.fixed_param(chains=1, samples=5, inits={"mu": 0.0})
    except TypeError:
        pass
    else:
        raise AssertionError("named dict inits accepted by fixed_param")

    try:
        model.laplace(draws=0, seed=1)
    except ValueError:
        pass
    else:
        raise AssertionError("draws=0 accepted by laplace")

    try:
        model.laplace(draws=10, mode=np.array([float("nan")]), seed=1)
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite mode accepted by laplace")

    try:
        model.pathfinder(draws=10, init=np.array([1.0, 2.0]), seed=1)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong-shape init accepted by pathfinder")

    try:
        model.variational(draws=10, iter=0, seed=1)
    except ValueError:
        pass
    else:
        raise AssertionError("iter=0 accepted by variational")

    try:
        model.variational(draws=10, refresh=-1, seed=1)
    except ValueError:
        pass
    else:
        raise AssertionError("refresh=-1 accepted by variational")



def test_laplace_constrained_jacobian_difference():
    code = """
    parameters {
      real<lower=0> sigma;
    }
    model {
      sigma ~ gamma(2, 1);
    }
    """
    model = stanli.Model(stan_code=code)
    fit_jac = model.laplace(seed=11, draws=400, jacobian=True)
    fit_nojac = model.laplace(seed=11, draws=400, jacobian=False)
    # Without Jacobian: mode of gamma(2, 1) is sigma = 1 -> log(sigma) = 0.
    # With Jacobian (+log(sigma)): mode is sigma = 2 -> log(sigma) = log(2).
    assert abs(fit_nojac.mode[0] - 0.0) < 1e-3, fit_nojac.mode
    assert abs(fit_jac.mode[0] - np.log(2.0)) < 1e-3, fit_jac.mode
    assert abs(fit_jac.mode[0] - fit_nojac.mode[0]) > 0.5
    assert fit_jac["sigma"].mean() > fit_nojac["sigma"].mean() + 0.5


def test_variational_correlated_meanfield_vs_fullrank():
    code = """
    parameters {
      vector[2] x;
    }
    model {
      matrix[2, 2] Sigma = [[1.0, 0.9], [0.9, 1.0]];
      x ~ multi_normal([0.0, 0.0]', Sigma);
    }
    """
    model = stanli.Model(stan_code=code)
    mf = model.variational(algorithm="meanfield", seed=21, draws=2000,
                           show_messages=False)
    fr = model.variational(algorithm="fullrank", seed=21, draws=2000,
                           show_messages=False)
    corr_mf = np.corrcoef(mf["x[1]"], mf["x[2]"])[0, 1]
    corr_fr = np.corrcoef(fr["x[1]"], fr["x[2]"])[0, 1]
    assert abs(corr_mf) < 0.15, f"expected ~0 meanfield corr, got {corr_mf}"
    assert corr_fr > 0.6, f"expected strong fullrank corr, got {corr_fr}"


def test_calculate_lp_false_column_order_and_values():
    model, _, _ = _conjugate_normal_model()
    lp_with = model.laplace(seed=31, draws=40, calculate_lp=True)
    lp_without = model.laplace(seed=31, draws=40, calculate_lp=False)
    assert lp_without.sampler_columns == ("lp__", "lp_approx__")
    assert np.all(np.isnan(lp_without["lp__"]))
    assert np.all(np.isfinite(lp_without["lp_approx__"]))
    assert np.allclose(lp_without["lp_approx__"], lp_with["lp_approx__"])

    # In single-path Pathfinder, the first num_elbo_draws already have lp__
    # evaluated for the ELBO; calculate_lp=False skips lp__ for the rest.
    pf_with = model.pathfinder(seed=31, draws=40, num_elbo_draws=10,
                               calculate_lp=True)
    pf_without = model.pathfinder(seed=31, draws=40, num_elbo_draws=10,
                                  calculate_lp=False)
    assert pf_without.sampler_columns == ("lp__", "lp_approx__", "path__")
    assert np.all(np.isfinite(pf_without["lp__"][:10]))
    assert np.all(np.isnan(pf_without["lp__"][10:]))
    assert np.all(np.isfinite(pf_without["lp_approx__"]))
    assert np.allclose(pf_without["lp__"][:10], pf_with["lp__"][:10])
    assert np.allclose(pf_without["lp_approx__"], pf_with["lp_approx__"])
    assert np.all(pf_without["path__"] == 1.0)


def test_fixed_param_edge_cases_and_summary():
    # 1. samples=0 + summary() does not segfault and returns NaN stats.
    model, _, _ = _conjugate_normal_model()
    zero = model.fixed_param(chains=2, samples=0, seed=1)
    assert zero.draws().shape == (2, 0, len(zero.names))
    s_zero = zero.summary()
    assert s_zero.names == zero.names
    assert np.all(np.isnan(s_zero.stats))
    assert "mu" in str(s_zero)

    # 2. Rejected GQ rows produce NaNs; summary() handles them cleanly.
    rej_code = """
    generated quantities {
      real y = normal_rng(0, 1);
      real ok = 1.0;
      if (y < 0) reject("negative y");
    }
    """
    rej_model = stanli.Model(stan_code=rej_code)
    rej_fit = rej_model.fixed_param(chains=1, samples=40, seed=1,
                                    show_messages=False)
    assert np.any(np.isnan(rej_fit["y"]))
    s_rej = rej_fit.summary()
    assert np.all(np.isnan(s_rej.stats[s_rej.names.index("y")]))
    assert "y" in str(s_rej)

    # 3. chain_id matches corresponding chain in multi-chain fixed_param and sample.
    gq_model = stanli.Model(
        stan_code="generated quantities { real y = normal_rng(0, 1); }"
    )
    two = gq_model.fixed_param(chains=2, samples=8, seed=7, chain_id=1)
    second = gq_model.fixed_param(chains=1, samples=8, seed=7, chain_id=2)
    assert np.array_equal(two.draws("y")[1], second.draws("y")[0])

    s_two = model.sample(chains=2, warmup=20, samples=10, seed=7, chain_id=1,
                         refresh=0)
    s_second = model.sample(chains=1, warmup=20, samples=10, seed=7, chain_id=2,
                            refresh=0)
    assert np.array_equal(s_two.draws("mu")[1], s_second.draws("mu")[0])

    # 4. Non-divisible thin count: ceil(10 / 3) == 4.
    thinned = gq_model.fixed_param(chains=1, samples=10, thin=3, seed=5)
    assert thinned.n_draws == 4

    # 5. Zero-column model `model {}` preserves draw count across algorithms.
    empty = stanli.Model(stan_code="model {}")
    fp0 = empty.fixed_param(chains=2, samples=6, seed=1)
    assert fp0.draws().shape == (2, 6, 0)
    assert len(fp0.summary()) == 0
    lp0 = empty.laplace(draws=6, seed=1)
    assert lp0.draws().shape == (1, 6, 0)
    pf0 = empty.pathfinder(draws=6, seed=1)
    assert pf0.draws().shape == (1, 6, 0)
    vi0 = empty.variational(draws=6, seed=1, adapt_engaged=False,
                            show_messages=False)
    assert vi0.draws().shape == (1, 6, 0)
    # Default ADVI adaptation on a 0-parameter model fails in Stan's adapt_eta.
    try:
        empty.variational(draws=6, seed=1, show_messages=False)
    except RuntimeError:
        pass
    else:
        raise AssertionError("default ADVI unexpectedly succeeded on model {}")


def test_sample_fixed_param_validation_and_threads():
    gq = stanli.Model(
        stan_code="generated quantities { real y = normal_rng(0, 1); }"
    )
    # Invalid / NUTS-only options must be rejected even with fixed_param=True.
    for bad_kw in (
        {"warmup": -1},
        {"warmup": 500},
        {"delta": -0.1},
        {"delta": 0.9},
        {"max_depth": 0},
        {"max_depth": 12},
        {"parallel_chains": 0},
        {"save_warmup": True},
        {"metric": "dense_e"},
        {"warmup": 1000 + 0j},
        {"delta": 0.8 + 0j},
        {"max_depth": 10 + 0j},
    ):
        try:
            gq.sample(fixed_param=True, chains=1, samples=5, seed=1, **bad_kw)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(
                f"sample(fixed_param=True, {bad_kw}) was accepted")

    # warmup=0 is allowed as a CmdStan idiom, and chain_id is forwarded.
    f1 = gq.sample(fixed_param=True, warmup=0, chains=1, samples=6, seed=9,
                   chain_id=3, refresh=0)
    f2 = gq.fixed_param(chains=1, samples=6, seed=9, chain_id=3, refresh=0)
    assert np.array_equal(f1.draws(), f2.draws())

    # threads_per_chain was retired from sample(); configure it on Model.
    assert gq.threads_per_chain == 1
    try:
        gq.sample(fixed_param=True, chains=1, samples=4, seed=9,
                  threads_per_chain=2, refresh=0)
    except TypeError as exc:
        assert "threads_per_chain" in str(exc)
    else:
        raise AssertionError("sample(fixed_param=True, threads_per_chain=...) was accepted")
    assert gq.threads_per_chain == 1


def test_boolean_int_args_and_laplace_mode_validation():
    model, _, _ = _conjugate_normal_model()
    bool_calls = [
        lambda: model.fixed_param(chains=True, samples=5, seed=1),
        lambda: model.fixed_param(chains=1, samples=True, seed=1),
        lambda: model.fixed_param(chains=1, samples=5, thin=True, seed=1),
        lambda: model.fixed_param(chains=1, samples=5, chain_id=True, seed=1),
        lambda: model.laplace(draws=True, seed=1),
        lambda: model.pathfinder(draws=True, seed=1),
        lambda: model.pathfinder(num_paths=True, draws=5, seed=1),
        lambda: model.pathfinder(chain_id=True, draws=5, seed=1),
        lambda: model.variational(draws=True, seed=1),
        lambda: model.variational(iter=True, draws=5, seed=1),
        lambda: model.variational(chain_id=True, draws=5, seed=1),
        lambda: model.sample(chains=True, warmup=10, samples=5, seed=1,
                             refresh=0),
        lambda: model.sample(chain_id=True, chains=1, warmup=10, samples=5,
                             seed=1, refresh=0),
    ]
    for fn in bool_calls:
        try:
            fn()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("boolean accepted for integer argument")

    # Laplace mode validation: reject scalar, 2-D, bool, complex.
    for bad_mode, expected in (
        (0.5, ValueError),
        (np.array([[0.5]]), ValueError),
        (np.array([True]), TypeError),
        (np.array([1.0 + 0.0j]), TypeError),
    ):
        try:
            model.laplace(draws=5, mode=bad_mode, seed=1)
        except expected:
            pass
        else:
            raise AssertionError(
                f"laplace accepted invalid mode {bad_mode!r}")


def test_model_reentrancy_guard_via_stdout():
    model, _, _ = _conjugate_normal_model()
    reenter_attempted = []

    class ReenteringStdout:
        def write(self, text):
            if not reenter_attempted:
                reenter_attempted.append(text)
                model.log_prob_grad(np.array([0.0]))
            return len(text)

        def flush(self):
            pass

    old_stdout = sys.stdout
    sys.stdout = ReenteringStdout()
    try:
        try:
            model.fixed_param(chains=1, samples=5, seed=1, refresh=1,
                              show_messages=True)
        except RuntimeError as e:
            assert "re-entered" in str(e)
        else:
            raise AssertionError("re-entrant Model call was not blocked")
    finally:
        sys.stdout = old_stdout
    assert reenter_attempted
    # Model remains healthy and usable afterwards.
    lp, grad = model.log_prob_grad(np.array([0.0]))
    assert np.isfinite(lp) and np.all(np.isfinite(grad))


def test_close_from_a_callback_during_a_run_raises():
    # Progress output reaches sys.stdout while sample() is in native code.
    # close() from there must raise rather than free the model under the run.
    model, _, _ = _conjugate_normal_model()
    errors = []

    class ClosingStdout:
        def write(self, text):
            if not errors:
                try:
                    model.close()
                except RuntimeError as exc:
                    errors.append(exc)
                else:
                    errors.append(None)
            return len(text)

        def flush(self):
            pass

    old_stdout = sys.stdout
    sys.stdout = ClosingStdout()
    try:
        fit = model.sample(chains=1, seed=1, warmup=20, samples=20,
                           refresh=1)
    finally:
        sys.stdout = old_stdout
    assert errors, "no output reached sys.stdout during the run"
    assert errors[0] is not None, "close() succeeded during a native call"
    assert "native call is active" in str(errors[0]), str(errors[0])
    assert fit.draws("mu").shape == (1, 20)
    # The run left the model open, and close() now works.
    lp, grad = model.log_prob_grad(np.array([0.0]))
    assert np.isfinite(lp) and np.all(np.isfinite(grad))
    model.close()
    try:
        model.log_prob_grad(np.array([0.0]))
    except RuntimeError:
        pass
    else:
        raise AssertionError("a closed Model ran a call")


def test_interrupt_watch_tripped_after_native_return():
    orig_cls = stanli._output._InterruptWatch

    class TrippingWatch(orig_cls):
        pass

    created = []
    def make_watch(show_messages=True):
        w = TrippingWatch(show_messages)
        created.append(w)
        return w

    stanli._output._InterruptWatch = make_watch
    try:
        # _NativeRun raises KeyboardInterrupt when watch.tripped is True
        # even if native interrupted flag remained 0.
        try:
            with stanli._output._NativeRun(show_messages=False):
                created[-1].tripped = True
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("_NativeRun swallowed watch.tripped")
    finally:
        stanli._output._InterruptWatch = orig_cls


def test_show_messages_false_suppresses_rebuild_and_laplace_optimize():
    code = """
    transformed data {
      real u = normal_rng(0, 1);
      print("TD_REBUILD_MSG");
    }
    parameters {
      real mu;
    }
    model {
      print("MODEL_EVAL_MSG");
      mu ~ normal(u, 1);
    }
    """
    buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        model = stanli.Model(stan_code=code, seed=1)
        sys.stdout = buf
        # Different seed triggers transformed_data_rng rebuild.
        model.fixed_param(chains=1, samples=2, seed=2, show_messages=False)
        # Different seed + mode=None triggers rebuild AND auto-optimize.
        model.laplace(seed=3, draws=5, mode=None, show_messages=False)
    finally:
        sys.stdout = old_stdout
    output = buf.getvalue()
    assert "TD_REBUILD_MSG" not in output, f"leaked rebuild output: {output!r}"
    assert "MODEL_EVAL_MSG" not in output, f"leaked optimize output: {output!r}"


def test_unaligned_numpy_inputs():
    model, _, _ = _conjugate_normal_model()
    raw = np.zeros(1 + 8, dtype=np.uint8)
    unaligned = raw[1:].view(np.float64)
    unaligned[0] = 0.25
    assert not unaligned.flags.aligned
    aligned = np.array([0.25], dtype=np.float64)

    fp_u = model.fixed_param(chains=1, samples=5, seed=1, inits=unaligned)
    fp_a = model.fixed_param(chains=1, samples=5, seed=1, inits=aligned)
    assert np.array_equal(fp_u.draws(), fp_a.draws())

    opt_u = model.optimize(seed=1, init=unaligned, jacobian=True)
    opt_a = model.optimize(seed=1, init=aligned, jacobian=True)
    assert np.array_equal(opt_u.unconstrained, opt_a.unconstrained)

    lp_u = model.laplace(seed=1, draws=10, mode=unaligned)
    lp_a = model.laplace(seed=1, draws=10, mode=aligned)
    assert np.array_equal(lp_u.draws(), lp_a.draws())

    pf_u = model.pathfinder(seed=1, draws=10, init=unaligned)
    pf_a = model.pathfinder(seed=1, draws=10, init=aligned)
    assert np.array_equal(pf_u.draws(), pf_a.draws())

    vi_u = model.variational(seed=1, draws=10, init=unaligned,
                             show_messages=False)
    vi_a = model.variational(seed=1, draws=10, init=aligned,
                             show_messages=False)
    assert np.array_equal(vi_u.draws(), vi_a.draws())

    s_u = model.sample(chains=1, warmup=10, samples=5, seed=1, inits=unaligned,
                       refresh=0)
    s_a = model.sample(chains=1, warmup=10, samples=5, seed=1, inits=aligned,
                       refresh=0)
    assert np.array_equal(s_u.draws(), s_a.draws())


def test_legacy_nuts_fit_unpickle_compat():
    model, _, _ = _conjugate_normal_model()
    fit = model.sample(chains=2, warmup=20, samples=20, seed=1, refresh=0)
    # Strip post-branch attributes to simulate a pre-branch pickled NUTS Fit.
    legacy = pickle.loads(pickle.dumps(fit))
    for attr in ("algorithm", "sampler_columns", "mode", "mean"):
        del legacy.__dict__[attr]
    restored = pickle.loads(pickle.dumps(legacy))
    assert restored.algorithm == "sampling"
    assert restored.sampler_columns == stanli.SAMPLER_COLUMNS
    assert restored.mode is None
    assert restored.mean is None
    assert restored["lp__"].shape == (40,)
    assert "stanli.Fit" in repr(restored)
    assert isinstance(restored.diagnose(), str)
    assert "mu" in restored.summary().names


def test_to_arviz_mocked_0x_and_1x():
    import types

    model, _, _ = _conjugate_normal_model()
    fits = [
        model.sample(chains=2, warmup=15, samples=10, seed=1, refresh=0),
        model.fixed_param(chains=2, samples=10, seed=1),
        model.laplace(seed=1, draws=10),
        model.pathfinder(seed=1, draws=10),
        model.variational(seed=1, draws=10, show_messages=False),
    ]

    # Mock ArviZ 0.x: from_dict(posterior=..., sample_stats=...)
    az0 = types.ModuleType("arviz")
    az0.from_dict = lambda posterior=None, sample_stats=None: (
        "0.x", posterior, sample_stats)

    # Mock ArviZ 1.x: from_dict(data, *, coords=None)
    az1 = types.ModuleType("arviz")
    def from_dict_1x(data, *, coords=None):
        return ("1.x", data["posterior"], data.get("sample_stats"))
    az1.from_dict = from_dict_1x

    orig_az = sys.modules.get("arviz")
    try:
        for tag, mod in (("0.x", az0), ("1.x", az1)):
            sys.modules["arviz"] = mod
            for fit in fits:
                got_tag, posterior, sample_stats = fit.to_arviz()
                assert got_tag == tag
                assert "mu" in posterior
                assert posterior["mu"].shape == (fit.n_chains, fit.n_draws)
                expected_stats = {c.rstrip("_") for c in fit.sampler_columns}
                assert set(sample_stats) == expected_stats
                for arr in sample_stats.values():
                    assert arr.shape == (fit.n_chains, fit.n_draws)
    finally:
        if orig_az is None:
            sys.modules.pop("arviz", None)
        else:
            sys.modules["arviz"] = orig_az


def test_model_compiles_stan_once_for_rebuilds_and_bridgestan_data():
    rng_code = (
        "transformed data { real x = normal_rng(0, 1); }\n"
        "parameters { real mu; }\n"
        "model { mu ~ normal(x, 1); }\n"
    )
    compile_calls = []
    real_compile = stanli._compile._compile_stan

    def counting_compile(*args, **kwargs):
        compile_calls.append(kwargs.get("model_only", False))
        return real_compile(*args, **kwargs)

    with mock.patch("stanli._model._compile_stan", side_effect=counting_compile):
        model = stanli.Model(stan_code=rng_code, seed=1)
        old_handle = model._m
        # transformed data draws from the RNG, so another seed uses an
        # ephemeral handle while leaving model unchanged and compiling once.
        fit = model.sample(chains=1, warmup=5, samples=5, seed=2, refresh=0)
        new_handle = model._m
    fresh = stanli.Model(stan_code=rng_code, seed=2)
    want = fresh.sample(chains=1, warmup=5, samples=5, seed=2, refresh=0)
    assert fit.draws().shape[:2] == (1, 5)
    np.testing.assert_array_equal(fit.draws(), want.draws())
    assert old_handle == new_handle, "the seed change mutated the model handle"
    assert compile_calls == [True], compile_calls

    warn_code = "parameters { @foo real x; }\nmodel { x ~ normal(0, 1); }\n"
    built = []
    seen = _recorded(lambda: built.append(stanli.Model(stan_code=warn_code)))
    assert len(seen) == 1 and "Unknown annotation '@foo'" in seen[0], seen
    warn_model = built[0]
    with mock.patch("stanli._compile._compile_stan",
                    side_effect=AssertionError("unexpected recompile")):
        payloads = []
        re_emitted = _recorded(lambda: payloads.extend((
            warn_model.bridgestan_data(),
            warn_model.bridgestan_data(),
        )))
    assert re_emitted == [], re_emitted
    assert payloads[0] == payloads[1]


def test_model_only_compilation_prunes_unreachable_udfs_including_includes():
    import json

    udf_body = (
        "real never_called_from_the_model(real x) { return 2.0 * x + 1.0; }\n"
    )
    direct_code = (
        "functions {\n" + udf_body + "}\n"
        "parameters { real mu; }\n"
        "model { mu ~ normal(0, 1); }\n"
    )

    # stan_to_mir and Function must keep standalone UDFs (model_only=False).
    full_mir = stanli.stan_to_mir(direct_code)
    assert stanli.Function("never_called_from_the_model",
                           stan_code=direct_code)(x=3.0) == 7.0
    assert stanli.Function("never_called_from_the_model",
                           mir=full_mir)(x=3.0) == 7.0

    # Model and module-level bridgestan_data compile with model_only=True,
    # including when the program uses #include.
    calls = []
    real_compile = stanli._compile._compile_stan

    def spy_compile(*args, **kwargs):
        calls.append(kwargs.get("model_only", False))
        return real_compile(*args, **kwargs)

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "unused.stanfunctions").write_text(udf_body, encoding="utf-8")
        inc_code = (
            "functions {\n#include unused.stanfunctions\n}\n"
            "parameters { real mu; }\n"
            "model { mu ~ normal(0, 1); }\n"
        )
        inc_file = root / "model.stan"
        inc_file.write_text(inc_code, encoding="utf-8")

        inc_full_mir = stanli.stan_to_mir(inc_code, include_paths=root)
        assert stanli.Function("never_called_from_the_model",
                               stan_file=inc_file)(x=4.0) == 9.0

        with mock.patch("stanli._model._compile_stan", side_effect=spy_compile), \
                mock.patch("stanli._compile._compile_stan", side_effect=spy_compile):
            direct_model = stanli.Model(stan_code=direct_code)
            inc_model = stanli.Model(stan_file=inc_file)
            bs_direct = stanli.bridgestan_data(stan_code=direct_code)
            bs_inc = stanli.bridgestan_data(stan_file=inc_file)

        assert calls == [True, True, True, True], calls

        def assert_pruned(pairs):
            for pruned_mir, reference_mir in pairs:
                assert len(pruned_mir) < len(reference_mir)
                try:
                    stanli.Function("never_called_from_the_model",
                                    mir=pruned_mir)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("unreachable UDF was not pruned")

        if stanli._runtime._lib.stanli_has_embedded_stanc():
            assert_pruned((
                (json.loads(direct_model.bridgestan_data())["__stanli"]["mir"],
                 full_mir),
                (json.loads(bs_direct)["__stanli"]["mir"], full_mir),
                (json.loads(inc_model.bridgestan_data())["__stanli"]["mir"],
                 inc_full_mir),
                (json.loads(bs_inc)["__stanli"]["mir"], inc_full_mir),
            ))

        # The subprocess compiler gets --model-only exactly when the
        # embedded one would compile for a model. Use the real stanli-compile
        # when it is here, and a stand-in that writes fake MIR otherwise.
        argvs = []
        real_run = subprocess.run
        portable = stanli._runtime._BIN / (
            "stanli-compile" + (".exe" if sys.platform == "win32" else ""))
        compiler_dir = stanli._runtime._BIN
        if not portable.is_file():
            compiler_dir = root / "bin"
            compiler_dir.mkdir()
            (compiler_dir / portable.name).touch()

        def recording_run(argv, **kwargs):
            argvs.append(list(argv))
            if portable.is_file():
                return real_run(argv, **kwargs)
            return _fake_compiler_run([])(argv, **kwargs)

        with mock.patch.object(
                stanli._runtime._lib, "stanli_has_embedded_stanc",
                return_value=0), \
                mock.patch.object(stanli._compile, "_BIN", compiler_dir), \
                mock.patch.object(subprocess, "run", recording_run):
            sub_full = stanli.stan_to_mir(direct_code)
            sub_bs = stanli.bridgestan_data(stan_code=direct_code)
            sub_inc_full = stanli.stan_to_mir(inc_code, include_paths=root)
            sub_bs_inc = stanli.bridgestan_data(stan_file=inc_file)
        assert ["--model-only" in argv for argv in argvs] == [
            False, True, False, True], argvs
        if portable.is_file():
            assert_pruned((
                (json.loads(sub_bs)["__stanli"]["mir"], sub_full),
                (json.loads(sub_bs_inc)["__stanli"]["mir"], sub_inc_full),
            ))


def _fake_embedded_compilation(mir, error=b"", messages=()):
    """Patches that make the embedded compiler return one fake compilation."""
    handle = 0x5EED
    freed = []
    messages = [text.encode() for text in messages]
    patches = [
        mock.patch.object(stanli._runtime._lib, "stanli_has_embedded_stanc",
                          return_value=1),
        mock.patch.object(stanli._runtime._lib, "stanli_compile_stan",
                          return_value=handle),
        mock.patch.object(
            stanli._runtime._lib, "stanli_compile_stan_for_model",
            return_value=handle),
        mock.patch.object(stanli._runtime._lib, "stanli_compilation_mir",
                          return_value=mir),
        mock.patch.object(stanli._runtime._lib, "stanli_compilation_error",
                          return_value=error),
        mock.patch.object(
            stanli._runtime._lib, "stanli_compilation_n_messages",
            return_value=len(messages)),
        mock.patch.object(
            stanli._runtime._lib, "stanli_compilation_message_kind",
            return_value=stanli._runtime._COMPILER_WARNING),
        mock.patch.object(stanli._runtime._lib, "stanli_compilation_message",
                          side_effect=lambda _c, i: messages[i]),
        mock.patch.object(stanli._runtime._lib, "stanli_compilation_free",
                          side_effect=freed.append),
    ]
    stack = contextlib.ExitStack()
    for patch in patches:
        stack.enter_context(patch)
    return stack, handle, freed


def test_compiler_warnings_as_errors_do_not_hide_build_errors():
    # With RuntimeWarning turned into an error, a compile error or a
    # construction error must still raise as itself, not as the compiler's
    # warning.
    stack, handle, freed = _fake_embedded_compilation(
        None, error=b"the real compile error", messages=["a warning"])
    with stack, warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for build in (lambda: stanli.Model(stan_code="model {}"),
                      lambda: stanli.stan_to_mir("model {}")):
            try:
                build()
            except RuntimeError as exc:
                assert not isinstance(exc, RuntimeWarning), exc
                assert "the real compile error" in str(exc), exc
            else:
                raise AssertionError("the compile error was not raised")
    assert freed == [handle, handle], freed

    needs_data = ("data { int N; }\n"
                  "parameters { @foo real x; }\n"
                  "model { x ~ normal(0, 1); }\n")
    for path in _compiler_paths():
        with path(), warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            try:
                stanli.Model(stan_code=needs_data)
            except RuntimeWarning as exc:
                raise AssertionError(
                    f"a compiler warning hid the missing data: {exc}")
            except RuntimeError as exc:
                assert "N" in str(exc), exc
            else:
                raise AssertionError("missing data was not reported")
        # With the data present, the compiler warning still reaches the
        # caller's line.
        with path(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stanli.Model(stan_code=needs_data, data={"N": 1})
        compiler = [w for w in caught if "Unknown annotation" in str(w.message)]
        assert len(compiler) == 1, [str(w.message) for w in caught]
        assert compiler[0].filename == __file__, compiler[0].filename


def test_embedded_compilation_is_freed_when_output_delivery_fails():
    stack, handle, freed = _fake_embedded_compilation(b"(fake MIR)")
    with stack, mock.patch.object(
            stanli._output, "_flush_messages",
            side_effect=OSError("stdout is closed")):
        try:
            stanli.stan_to_mir("model {}")
        except OSError as exc:
            assert "stdout is closed" in str(exc), exc
        else:
            raise AssertionError("the flush error was not raised")
    assert freed == [handle], freed



# No RNG in generated quantities: those draw from the sampler's stream for
# every saved row, warmup rows included, which would shift the later draws.
WARMUP_SOURCE = """
data { int<lower=1> N; vector[N] y; }
parameters { real mu; real<lower=0> sigma; }
model {
  mu ~ normal(0, 5);
  sigma ~ lognormal(0, 1);
  y ~ normal(mu, sigma);
}
generated quantities { real twice = 2 * mu; }
"""


def _warmup_model():
    return stanli.Model(stan_code=WARMUP_SOURCE, data=RESUME_DATA)


def _warmup_pair(m, **kw):
    """The same run with and without save_warmup."""
    no_w = m.sample(save_warmup=False, refresh=0, **kw)
    with_w = m.sample(save_warmup=True, refresh=0, **kw)
    return no_w, with_w


def _assert_post_warmup_views_match(with_w, no_w, what):
    assert _same_bits(with_w.summary().stats, no_w.summary().stats), what
    assert with_w.summary().names == no_w.summary().names, what
    assert with_w.diagnose() == no_w.diagnose(), what
    assert np.array_equal(with_w.ebfmi(), no_w.ebfmi(), equal_nan=True), what
    assert np.array_equal(with_w.divergences, no_w.divergences), what
    assert np.array_equal(with_w.max_treedepth_hits,
                          no_w.max_treedepth_hits), what


def test_saved_warmup_is_left_out_of_summary_diagnose_and_ebfmi():
    m = _warmup_model()
    for thin in (1, 3):
        kw = dict(chains=2, seed=4, warmup=150, samples=60, thin=thin)
        no_w, with_w = _warmup_pair(m, **kw)
        kept = (150 + thin - 1) // thin
        assert no_w.warmup_draws == 0 and with_w.warmup_draws == kept
        # The saved rows stay in the draws, ahead of the sampling rows.
        assert with_w.n_draws == kept + no_w.n_draws, thin
        assert _same_bits(with_w.draws()[:, kept:], no_w.draws()), thin
        assert _same_bits(with_w.sampler_stats[:, kept:],
                          no_w.sampler_stats), thin
        _assert_post_warmup_views_match(with_w, no_w, thin)
        assert with_w.summary(params=["mu"]).names == ["mu"]
        assert _same_bits(with_w.summary(params=["mu"]).stats,
                          no_w.summary(params=["mu"]).stats), thin


def test_saved_warmup_divergences_without_reports():
    # The funnel diverges in warmup, so counting from the sampler columns
    # (the path a fit without per-chain reports takes) must skip those rows.
    m = stanli.Model(stan_code=FUNNEL)
    no_w, with_w = _warmup_pair(m, chains=2, seed=3, warmup=100, samples=100)
    col = stanli.SAMPLER_COLUMNS.index("divergent__")
    w = with_w.warmup_draws
    assert with_w.sampler_stats[:, :w, col].sum() > 0, \
        "the funnel no longer diverges in warmup; this test checks nothing"
    for fit in (no_w, with_w):
        fit._divergence_counts = None
        fit._max_treedepth_counts = None
    assert np.array_equal(with_w.divergences, no_w.divergences)
    assert np.array_equal(with_w.max_treedepth_hits, no_w.max_treedepth_hits)


def test_continue_from_keeps_saved_warmup_out_of_the_summary():
    m = _warmup_model()
    kw = dict(chains=2, seed=4, warmup=150, thin=3)
    one = m.sample(samples=41, save_warmup=False, refresh=0, **kw)
    first = m.sample(samples=20, save_warmup=True, refresh=0, **kw)
    more = m.sample(continue_from=first, samples=21, refresh=0)
    assert more.warmup_draws == first.warmup_draws == 50
    assert _same_bits(more.draws()[:, 50:], one.draws())
    _assert_post_warmup_views_match(more, one, "continue_from")
    # A pickled continued fit keeps the count.
    again = pickle.loads(pickle.dumps(more))
    assert again.warmup_draws == 50
    _assert_post_warmup_views_match(again, one, "pickled")


def test_saved_warmup_with_no_sampling_draws():
    m = _warmup_model()
    fit = m.sample(chains=2, seed=1, warmup=20, samples=0, save_warmup=True,
                   refresh=0)
    assert fit.warmup_draws == 20 and fit.n_draws == 20
    s = fit.summary()
    assert np.isnan(s.stats).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        e = fit.ebfmi()
    assert e.shape == (2,) and np.isnan(e).all()
    assert isinstance(fit.diagnose(), str)
    assert np.array_equal(fit.divergences, [0, 0])


def test_legacy_fit_unpickles_without_warmup_count():
    m = _warmup_model()
    fit = m.sample(chains=2, seed=1, warmup=20, samples=20, refresh=0)
    legacy = pickle.loads(pickle.dumps(fit))
    del legacy.__dict__["_warmup_draws"]
    restored = pickle.loads(pickle.dumps(legacy))
    assert restored.warmup_draws == 0
    assert _same_bits(restored.summary().stats, fit.summary().stats)


def test_legacy_tuple_array_unpickles():
    # Pre-refactor pickles reference stanli._TupleArray rather than
    # stanli._variables._TupleArray.
    assert stanli._TupleArray is stanli._variables._TupleArray
    m = stanli.Model(stan_code="""
        parameters { real x; }
        model { x ~ normal(0, 1); }
        generated quantities {
            array[2] tuple(real, int) g;
            for (i in 1:2) g[i] = (x * i, i);
        }
        """)
    fit = m.sample(chains=1, seed=1, warmup=10, samples=5, refresh=0)
    payload = pickle.dumps(fit, protocol=0)
    new_ref = b"cstanli._variables\n_TupleArray\n"
    old_ref = b"cstanli\n_TupleArray\n"
    assert new_ref in payload
    legacy = payload.replace(new_ref, old_ref)
    assert new_ref not in legacy
    restored = pickle.loads(legacy)
    assert np.array_equal(restored.draws(), fit.draws())
    got = restored.stan_variable("g")
    want = fit.stan_variable("g")
    assert got.shape == want.shape
    assert _same_value(got, want)


def test_models_lock_follows_post_fork_rebind():
    import threading

    assert not hasattr(stanli, "_MODELS_LOCK")
    original = stanli._model._MODELS_LOCK
    replacement = threading.RLock()
    try:
        stanli._model._MODELS_LOCK = replacement
        assert stanli._model._MODELS_LOCK is replacement
        assert stanli._model._MODELS_LOCK is not original
    finally:
        stanli._model._MODELS_LOCK = original
    assert stanli._model._MODELS_LOCK is original
    try:
        getattr(stanli, "_definitely_not_a_stanli_attr")
    except AttributeError:
        pass
    else:
        raise AssertionError("expected AttributeError for unknown attribute")


def test_to_arviz_separates_saved_warmup():
    import inspect
    import types

    m = _warmup_model()
    no_w, with_w = _warmup_pair(m, chains=2, seed=4, warmup=30, samples=10,
                                thin=3)
    w = with_w.warmup_draws
    assert w == 10

    # ArviZ 0.x: keyword groups plus save_warmup.
    az0 = types.ModuleType("arviz")

    def from_dict_0x(posterior=None, *, sample_stats=None,
                     warmup_posterior=None, warmup_sample_stats=None,
                     save_warmup=None):
        return dict(posterior=posterior, sample_stats=sample_stats,
                    warmup_posterior=warmup_posterior,
                    warmup_sample_stats=warmup_sample_stats,
                    save_warmup=save_warmup)
    az0.from_dict = from_dict_0x

    # ArviZ 1.x: one dict of groups plus save_warmup.
    az1 = types.ModuleType("arviz")

    def from_dict_1x(data, *, save_warmup=None, coords=None):
        return dict(data, save_warmup=save_warmup)
    az1.from_dict = from_dict_1x

    # A from_dict that knows no warmup groups still gets only sampling rows.
    az_old = types.ModuleType("arviz")
    az_old.from_dict = lambda posterior=None, sample_stats=None: dict(
        posterior=posterior, sample_stats=sample_stats)

    orig_az = sys.modules.get("arviz")
    try:
        for mod in (az0, az1, az_old):
            sys.modules["arviz"] = mod
            got = with_w.to_arviz()
            ref = no_w.to_arviz()
            assert _same_bits(got["posterior"]["mu"], ref["posterior"]["mu"])
            for k, v in ref["sample_stats"].items():
                assert _same_bits(got["sample_stats"][k], v), k
            assert got["posterior"]["mu"].shape == (2, no_w.n_draws)
            if "save_warmup" in inspect.signature(mod.from_dict).parameters:
                assert got["save_warmup"] is True
                assert _same_bits(got["warmup_posterior"]["mu"],
                                  with_w.draws("mu")[:, :w])
                assert got["warmup_sample_stats"]["lp"].shape == (2, w)
                assert ref["save_warmup"] is None
            else:
                assert set(got) == {"posterior", "sample_stats"}
    finally:
        if orig_az is None:
            sys.modules.pop("arviz", None)
        else:
            sys.modules["arviz"] = orig_az

    try:
        import arviz  # noqa: F401
    except ImportError:
        return
    idata = with_w.to_arviz()
    assert idata.posterior["mu"].shape == (2, no_w.n_draws)
    assert np.array_equal(idata.posterior["mu"].values, no_w.draws("mu"))
    if hasattr(idata, "warmup_posterior"):
        assert idata.warmup_posterior["mu"].shape == (2, w)



def test_sample_raises_a_callback_error_before_a_chain_failure():
    # A progress callback error is raised ahead of the sampler's own
    # failure, as in every other native run, since the failure may come
    # from it.
    model, _, _ = _conjugate_normal_model()

    def fake_sampler(m, opts, metric_opts, refresh, _a, stats, out,
                     progress_cb, *rest):
        progress_cb(1, 1, 10, 1, 0, 0, None)
        return 1

    class BrokenStdout:
        def write(self, text):
            raise OSError("stdout is gone")

        def flush(self):
            pass

    old_stdout = sys.stdout
    sys.stdout = BrokenStdout()
    try:
        with mock.patch.object(
                stanli._runtime._lib, "stanli_sample_multi_metric",
                fake_sampler):
            try:
                model.sample(chains=1, seed=1, warmup=10, samples=10,
                             refresh=1)
            except OSError as exc:
                assert "stdout is gone" in str(exc), exc
            else:
                raise AssertionError("the callback error was not raised")
    finally:
        sys.stdout = old_stdout
    assert not model._in_native_call
    lp, _ = model.log_prob_grad(np.array([0.0]))
    assert np.isfinite(lp)


# ---------------------------------------------------------------------------
# Output schema: read once per native handle, handed out as fresh objects.


def _count_output_scans(model):
    """Patch model._column_shapes to count scans of the output columns."""
    calls = []
    real = stanli.Model._column_shapes

    def counting(self, which):
        if which == stanli._runtime._OUTPUT_COLUMNS:
            calls.append(self._m)
        return real(self, which)

    return calls, mock.patch.object(stanli.Model, "_column_shapes", counting)


def test_output_schema_is_scanned_once_per_handle():
    model, _, _ = _conjugate_normal_model()
    calls, patch = _count_output_scans(model)
    with patch:
        names = model._column_names()
        model.optimize(seed=1)
        model.sample(chains=1, seed=1, warmup=20, samples=5, refresh=0)
        model.sample(fixed_param=True, chains=1, seed=1, samples=3,
                     refresh=0)
        model.fixed_param(chains=1, seed=1, samples=3)
        model.laplace(seed=1, draws=5)
        model.pathfinder(seed=1, draws=5)
        model.variational(seed=1, draws=5, iter=200)
        assert model._column_names() == names
    assert calls == [model._m], calls


def test_output_schema_is_read_again_after_a_rebuild():
    # A run under another seed can change the columns for that run, so the
    # ephemeral handle reads its own schema without disturbing the original.
    src = ("transformed data { int k = 1 + poisson_rng(2.0); }\n"
           "parameters { vector[k] mu; }\nmodel { mu ~ normal(0, 1); }\n")
    first = stanli.Model(stan_code=src, seed=1)
    other = next(s for s in range(2, 64)
                 if stanli.Model(stan_code=src, seed=s).n_unconstrained
                 != first.n_unconstrained)
    before = first._column_names()
    old_handle = first._m
    calls, patch = _count_output_scans(first)
    with patch:
        fit = first.sample(chains=1, seed=other, warmup=10, samples=5,
                           refresh=0)
        again = first.sample(chains=1, seed=other, warmup=10, samples=5,
                             refresh=0)
    assert first._m == old_handle
    assert first._column_names() == before
    assert len(calls) == 2 and all(h != old_handle for h in calls), calls
    fresh = stanli.Model(stan_code=src, seed=other)
    assert fit.names == again.names == fresh._column_names() != before
    assert list(fit.variables) == ["mu"]
    assert fit.variables["mu"] == (fresh.n_unconstrained,)


def test_interrupted_ephemeral_build_leaves_model_unchanged():
    # Ctrl-C while _from_handle reads an ephemeral handle's metadata must
    # free the ephemeral handle and leave the original Model untouched.
    src = ("transformed data { int k = 1 + poisson_rng(2.0); }\n"
           "parameters { vector[k] mu; }\nmodel { mu ~ normal(0, 1); }\n")
    first = stanli.Model(stan_code=src, seed=1)
    other = next(s for s in range(2, 64)
                 if stanli.Model(stan_code=src, seed=s).n_unconstrained
                 != first.n_unconstrained)
    before = first._column_names()  # Cache the seed-1 columns.
    old_handle = first._m
    freed = []
    real_free = stanli._runtime._lib.stanli_model_free

    def spy_free(ptr):
        freed.append(ptr)
        return real_free(ptr)

    with mock.patch.object(stanli._model, "_variable_columns",
                           side_effect=KeyboardInterrupt), \
            mock.patch.object(stanli._runtime._lib, "stanli_model_free",
                              spy_free):
        try:
            first.sample(chains=1, seed=other, warmup=10, samples=5,
                         refresh=0)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("the ephemeral build was not interrupted")
    assert first._m == old_handle and not first._in_native_call
    assert first._column_names() == before
    assert len(freed) == 1 and freed[0] != old_handle, freed
    fresh = stanli.Model(stan_code=src, seed=other)
    fit = first.sample(chains=1, seed=other, warmup=10, samples=5, refresh=0)
    assert fit.names == fresh._column_names()
    assert fit.variables["mu"] == (fresh.n_unconstrained,)


def test_interrupt_inside_native_call_guard_entry_leaves_model_usable():
    # An interrupt after __enter__ marks the Model busy but before it
    # returns skips __exit__, so __enter__ must clear the mark itself.
    m = stanli.Model(stan_code=PRINTING)
    q = np.array([0.25])
    want = m.log_prob_grad(q)
    enter = stanli._model._NativeCallGuard.__enter__.__code__
    lines, start = inspect.getsourcelines(
        stanli._model._NativeCallGuard.__enter__)
    target = start + next(i for i, line in enumerate(lines)
                          if line.strip() == "return self")

    def tracer(frame, event, _arg):
        if frame.f_code is not enter:
            return None
        def local(frame, event, _arg):
            if event == "line" and frame.f_lineno == target:
                raise KeyboardInterrupt
            return local
        return local

    sys.settrace(tracer)
    try:
        m.log_prob_grad(q)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("the guard's entry was not interrupted")
    finally:
        sys.settrace(None)
    assert not m._in_native_call
    lp, grad = m.log_prob_grad(q)
    assert lp == want[0] and np.array_equal(grad, want[1])


def test_output_schema_cache_cannot_be_changed_through_results():
    model, _, _ = _conjugate_normal_model()
    names, variables = model._output_schema()
    want_names = list(names)
    want_vars = {k: (dims, np.array(idx, copy=True))
                 for k, (dims, idx) in variables.items()}
    # Change everything a caller can reach.
    names.append("bogus")
    variables["bogus"] = ((), np.array(0))
    variables["mu"][1][...] = 99
    fit = model.fixed_param(chains=1, seed=1, samples=2)
    fit.names.append("also bogus")
    fit._variables.pop("mu")
    opt = model.optimize(seed=1)
    opt._variables["mu"][1][...] = 77
    got_names, got_vars = model._output_schema()
    assert got_names == want_names and model._column_names() == want_names
    assert got_names is not names and got_vars is not variables
    assert set(got_vars) == set(want_vars)
    for k, (dims, idx) in want_vars.items():
        assert got_vars[k][0] == dims
        np.testing.assert_array_equal(got_vars[k][1], idx)
    # The cache holds only tuples.
    shapes, cached_names = model._output_columns
    assert isinstance(shapes, tuple) and isinstance(cached_names, tuple)
    assert all(isinstance(s, tuple) and isinstance(s[1], tuple)
               for s in shapes)


def test_output_schema_of_a_closed_model_raises():
    model, _, _ = _conjugate_normal_model()
    model._column_names()  # cached
    model.close()
    try:
        model._column_names()
    except RuntimeError as exc:
        assert "no longer valid" in str(exc)
    else:
        raise AssertionError("a closed model returned its cached columns")


# ---------------------------------------------------------------------------
# Shared inference plumbing in Model.


def test_service_fits_share_one_shape():
    model, _, _ = _conjugate_normal_model()
    fits = {
        "fixed_param": model.fixed_param(chains=3, seed=1, samples=4, thin=2),
        "laplace": model.laplace(seed=1, draws=5),
        "pathfinder": model.pathfinder(seed=1, draws=5),
        "meanfield": model.variational(seed=1, draws=5, iter=200),
    }
    for algorithm, fit in fits.items():
        assert fit.algorithm == algorithm
        assert fit.metric is None and fit.delta is None and fit.max_depth == 0
        assert fit.threads_per_chain == model.threads_per_chain
        assert fit.names == model._column_names()
        assert fit.warmup_seconds.dtype == np.float64
        assert fit.sampling_seconds.dtype == np.float64
        assert fit.warmup_seconds.shape == (fit.n_chains,)
        assert fit.sampling_seconds.shape == (fit.n_chains,)
        assert np.all(fit.warmup_seconds == 0)
        assert np.all(fit.sampling_seconds >= 0)
    assert fits["fixed_param"].thin == 2 and fits["laplace"].thin == 1
    assert fits["laplace"].mode is not None and fits["laplace"].mean is None
    assert fits["meanfield"].mean is not None
    assert fits["pathfinder"].mode is None and fits["pathfinder"].mean is None


def test_refresh_is_validated_the_same_way_everywhere():
    model, _, _ = _conjugate_normal_model()
    calls = {
        "sample": lambda r: model.sample(chains=1, warmup=10, samples=5,
                                         seed=1, refresh=r),
        "fixed_param": lambda r: model.fixed_param(chains=1, samples=2,
                                                   seed=1, refresh=r),
        "sample(fixed_param=True)": lambda r: model.sample(
            fixed_param=True, chains=1, samples=2, seed=1, refresh=r),
        "laplace": lambda r: model.laplace(seed=1, draws=5, refresh=r),
        "pathfinder": lambda r: model.pathfinder(seed=1, draws=5, refresh=r),
        "variational": lambda r: model.variational(seed=1, draws=5,
                                                   iter=200, refresh=r),
    }
    for where, call in calls.items():
        for bad, kind, text in ((-1, ValueError, "refresh must be nonnegative"),
                                (True, TypeError,
                                 "refresh must be a nonnegative integer"),
                                (1.5, TypeError,
                                 "refresh must be a nonnegative integer"),
                                (2**40, OverflowError,
                                 "refresh does not fit in a C int")):
            try:
                call(bad)
            except kind as exc:
                assert str(exc) == text, (where, bad, exc)
            else:
                raise AssertionError(f"{where} accepted refresh={bad!r}")


def test_sample_fixed_param_refuses_every_nuts_only_setting():
    # The settings that fixed_param=True refuses are compared with
    # Model.sample's own defaults, so changing a default cannot leave this
    # check behind.
    defaults = {name: p.default for name, p in
                inspect.signature(stanli.Model.sample).parameters.items()}
    assert stanli._model._SAMPLE_DEFAULTS == defaults
    for name in stanli._model._NUTS_ONLY:
        assert name in defaults, name
    gq = stanli.Model(
        stan_code="generated quantities { real y = normal_rng(0, 1); }")
    for name, value in (("warmup", 10), ("delta", 0.9), ("max_depth", 5),
                        ("metric", "unit_e"), ("inv_metric", np.ones(0)),
                        ("step_size", 0.5), ("adapt_engaged", False),
                        ("adapt_engaged", True), ("adapt_metric", False),
                        ("save_warmup", True)):
        try:
            gq.sample(fixed_param=True, chains=1, samples=2, seed=1,
                      **{name: value})
        except ValueError as exc:
            assert "do not apply with fixed_param=True" in str(exc), exc
        else:
            raise AssertionError(f"fixed_param=True accepted {name}={value!r}")
    # Each default, given explicitly, and warmup=0 are accepted.
    explicit = {name: defaults[name] for name in stanli._model._NUTS_ONLY}
    want = gq.fixed_param(chains=1, samples=3, seed=4, refresh=0).draws()
    for extra in (explicit, {"warmup": 0}, {"adapt_metric": np.bool_(True)}):
        got = gq.sample(fixed_param=True, chains=1, samples=3, seed=4,
                        refresh=0, **extra).draws()
        np.testing.assert_array_equal(got, want)
    # The checks that both branches share raise the same errors in each.
    for kwargs, kind in (({"show_messages": 1}, TypeError),
                         ({"adapt_metric": "yes"}, TypeError),
                         ({"adapt_engaged": 0}, TypeError),
                         ({"metric": "nope"}, ValueError),
                         ({"step_size": -1.0}, ValueError)):
        for fixed in (False, True):
            try:
                gq.sample(fixed_param=fixed, chains=1, samples=2, seed=1,
                          **kwargs)
            except kind:
                pass
            else:
                raise AssertionError(
                    f"sample(fixed_param={fixed}, {kwargs}) was accepted")


def test_sample_inits_on_a_parameter_free_model_match_fixed_param():
    gq = stanli.Model(
        stan_code="generated quantities { real y = normal_rng(0, 1); }")
    assert gq.n_unconstrained == 0
    want = gq.fixed_param(chains=2, samples=4, seed=3, inits=np.zeros(0))
    for inits in (np.zeros(0), np.zeros((2, 0)), []):
        got = gq.sample(fixed_param=True, chains=2, samples=4, seed=3,
                        refresh=0, inits=inits)
        np.testing.assert_array_equal(got.draws(), want.draws())
    # NUTS takes the same inits through the same packing: empty starts on a
    # model without parameters change nothing. (Its warmup advances the
    # stream, so its draws differ from fixed_param's.)
    nuts = gq.sample(chains=2, samples=4, seed=3, refresh=0)
    for inits in (np.zeros(0), np.zeros((2, 0)), []):
        got = gq.sample(chains=2, samples=4, seed=3, refresh=0, inits=inits)
        assert _same_bits(got.draws(), nuts.draws())
    for fixed in (True, False):
        for bad in (np.zeros(1), np.zeros((3, 0))):
            try:
                gq.sample(fixed_param=fixed, chains=2, samples=4, seed=3,
                          refresh=0, inits=bad)
            except ValueError as exc:
                assert "inits must be (2, 0) or (0,)" in str(exc), exc
            else:
                raise AssertionError(
                    f"inits of shape {bad.shape} were accepted")


def test_sample_threads_per_chain_auto_on_an_auto_model_does_not_rebuild():
    m = stanli.Model(stan_code="parameters { real x; } model { x ~ normal(0, 1); }",
                     threads_per_chain="auto")
    handle = m._m
    fit = m.sample(chains=1, warmup=10, samples=5, refresh=0, seed=1)
    assert m._m == handle and m.threads_per_chain == "auto"
    assert fit.threads_per_chain == "auto"
    try:
        m.sample(chains=1, warmup=10, samples=5, refresh=0, seed=1,
                 threads_per_chain=1)
    except TypeError as exc:
        assert "threads_per_chain" in str(exc)
    else:
        raise AssertionError("sample() accepted threads_per_chain=1")
    assert m._m == handle and m.threads_per_chain == "auto"


def test_non_td_rng_model_drops_in_memory_data_json():
    import gc
    import tracemalloc

    code = "data { int<lower=0> N; vector[N] y; } parameters { real mu; } model { y ~ normal(mu, 1); }"
    n = 150000
    payload = '{"N": ' + str(n) + ', "y": [' + ",".join(["0.5"] * n) + "]}"
    assert len(payload) > 500_000
    big_dict = {"N": n, "y": [0.5] * n}
    gc.collect()
    tracemalloc.start()
    try:
        snap_before = tracemalloc.take_snapshot()
        m_dict = stanli.Model(stan_code=code, data=big_dict)
        del big_dict
        gc.collect()
        snap_after = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()
    assert m_dict._data_json is None
    assert m_dict._data_path is None
    assert not hasattr(m_dict, "_source")
    # Retained Python allocations must be far smaller than the serialized JSON.
    delta_bytes = sum(stat.size_diff for stat in snap_after.compare_to(snap_before, "lineno")
                      if stat.size_diff > 0)
    assert delta_bytes < len(payload) // 2, (delta_bytes, len(payload))
    try:
        m_dict.bridgestan_data()
    except ValueError as exc:
        assert "data=" in str(exc), exc
    else:
        raise AssertionError("expected ValueError when omitting data= on non-TD-RNG dict model")
    # Passing data= explicitly works, as does a file path without data=.
    bs_explicit = m_dict.bridgestan_data(data={"N": n, "y": [0.5] * n})
    assert '"__stanli"' in bs_explicit
    with tempfile.TemporaryDirectory() as tmp:
        data_file = pathlib.Path(tmp) / "data.json"
        data_file.write_text(payload, encoding="utf-8")
        m_path = stanli.Model(stan_code=code, data=data_file)
        assert m_path._data_json is None
        assert m_path._data_path == data_file.resolve()
        bs_path = m_path.bridgestan_data()
        assert '"__stanli"' in bs_path
    # A TD-RNG model retains its JSON snapshot so ephemeral runs work.
    rng_code = ("data { int<lower=0> N; vector[N] y; }\n"
                "transformed data { real z = normal_rng(0, 1); }\n"
                "parameters { real mu; }\nmodel { y ~ normal(mu + z, 1); }\n")
    m_rng = stanli.Model(stan_code=rng_code, data={"N": 2, "y": [0.1, 0.2]}, seed=1)
    assert m_rng._data_json is not None
    assert '"__stanli"' in m_rng.bridgestan_data()


def test_reseeding_whitened_td_rng_model_raises():
    code = (
        "transformed data { real r = normal_rng(0, 1); }\n"
        "parameters { real mu; }\n"
        "model { mu ~ normal(r, 1); }\n"
    )
    inner = stanli.Model(stan_code=code, data={}, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", stanli.ExperimentalWarning)
        whitened = inner.whiten(
            np.array([0.0]), np.array([0]),
            (np.array([0, 1]), np.array([0]), np.array([1.0])))
    handle = whitened._m
    # Matching seed succeeds.
    fit = whitened.sample(chains=1, seed=1, warmup=10, samples=5, refresh=0)
    assert fit.draws().shape[:2] == (1, 5)
    # Different seed raises across inference services without mutating handle.
    for call in (
        lambda: whitened.sample(chains=1, seed=2, warmup=10, samples=5, refresh=0),
        lambda: whitened.optimize(seed=2),
        lambda: whitened.fixed_param(chains=1, seed=2, samples=2),
        lambda: whitened.laplace(seed=2, draws=2),
        lambda: whitened.pathfinder(seed=2, draws=2),
        lambda: whitened.variational(seed=2, draws=2, iter=20),
    ):
        try:
            call()
        except ValueError as exc:
            assert "whitened" in str(exc) and "seed" in str(exc), exc
        else:
            raise AssertionError("expected ValueError when re-seeding whitened TD-RNG model")
    assert whitened._m == handle and whitened._seed == 1


def test_constructor_failure_after_attach_frees_handle_once():
    import gc

    code = "parameters { real mu; } model { mu ~ normal(0, 1); }"
    freed = []
    real_free = stanli._runtime._lib.stanli_model_free

    def spy_free(ptr):
        freed.append(ptr)
        return real_free(ptr)

    with mock.patch.object(stanli._runtime._lib, "stanli_warnings",
                           side_effect=RuntimeError("boom")), \
            mock.patch.object(stanli._runtime._lib, "stanli_model_free",
                              spy_free):
        try:
            stanli.Model(stan_code=code)
        except RuntimeError as exc:
            assert "boom" in str(exc), exc
        else:
            raise AssertionError("expected RuntimeError from stanli_warnings")
        gc.collect()
    assert len(freed) == 1, freed


def test_for_run_checks_owner_fork_status_before_adopting_handle():
    src = ("transformed data { real r = normal_rng(0, 1); }\n"
           "parameters { real mu; }\nmodel { mu ~ normal(r, 1); }\n")
    m = stanli.Model(stan_code=src, seed=1)
    real_construct = stanli._model._construct_handle
    freed = []
    real_free = stanli._runtime._lib.stanli_model_free
    built = []

    def forking_construct(*args, **kwargs):
        handle = real_construct(*args, **kwargs)
        built.append(handle)
        kwargs["owner"]._fork_error = stanli._model._FORK_ERROR
        return handle

    def spy_free(ptr):
        freed.append(ptr)
        return real_free(ptr)

    try:
        with mock.patch.object(stanli._model, "_construct_handle",
                               forking_construct), \
                mock.patch.object(stanli._model.Model, "_from_handle",
                                  side_effect=AssertionError("must not adopt")), \
                mock.patch.object(stanli._runtime._lib, "stanli_model_free",
                                  spy_free):
            try:
                m.sample(chains=1, seed=2, warmup=5, samples=5, refresh=0)
            except RuntimeError as exc:
                assert "forked" in str(exc), exc
            else:
                raise AssertionError("expected RuntimeError on forked owner")
        assert len(built) == 1 and freed == [], (built, freed)
    finally:
        # Clean up the intentionally leaked handle in this test process.
        m._fork_error = None
        for ptr in built:
            real_free(ptr)


# The model of test_threads_per_chain_auto in tests/test_capi.cpp: a long
# outlined log_prob loop, so auto can give a chain spare cores.
_PARFOR_CODE = """
data {
  int<lower=1> N;
  int<lower=1> M;
  array[N] int<lower=1, upper=M> g;
  vector[N] y;
}
parameters { vector[M] a; real<lower=0> s; }
model {
  a ~ normal(0, 1);
  s ~ lognormal(0, 1);
  for (n in 1:N) {
    vector[3] lp;
    for (k in 1:3) lp[k] = normal_lpdf(y[n] | a[g[n]] * k, s);
    if (y[n] > 0) target += log_sum_exp(lp);
    else target += lp[1];
  }
}
"""


def _parfor_data():
    # Long enough that a timed loop usually takes more than the 200 us
    # that auto needs in generated code (on an M-series Mac 6000 rows take
    # about 200 us), though no test depends on it.
    n, m = 30000, 7
    return {"N": n, "M": m, "g": [1 + (i * 5) % m for i in range(n)],
            "y": [math.sin(0.37 * i) * 1.5 for i in range(n)]}


def _parfor_counts():
    counts = [ctypes.c_int64() for _ in range(4)]
    stanli._runtime._lib.stanli_parfor_dispatch_counts(
        *[ctypes.byref(c) for c in counts])
    return np.array([c.value for c in counts])  # team, serial, probe, declined


@contextlib.contextmanager
def _stan_num_threads(value):
    saved = os.environ.get("STAN_NUM_THREADS")
    if value is None:
        os.environ.pop("STAN_NUM_THREADS", None)
    else:
        os.environ["STAN_NUM_THREADS"] = value
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("STAN_NUM_THREADS", None)
        else:
            os.environ["STAN_NUM_THREADS"] = saved


def test_threads_per_chain_auto_gives_spare_cores_and_the_same_draws():
    lib = stanli._runtime._lib
    lib.stanli_parfor_dispatch_counts.restype = None
    lib.stanli_parfor_dispatch_counts.argtypes = [
        ctypes.POINTER(ctypes.c_int64)] * 4
    lib.stanli_auto_threads_per_chain.restype = ctypes.c_int
    lib.stanli_auto_threads_per_chain.argtypes = [ctypes.c_int]
    data = _parfor_data()
    args = dict(chains=2, warmup=25, samples=25, seed=4242, refresh=0)

    def run(threads_per_chain, stan_num_threads=None, parallel_chains=2):
        with _stan_num_threads(stan_num_threads):
            m = stanli.Model(stan_code=_PARFOR_CODE, data=data,
                             threads_per_chain=threads_per_chain)
            before = _parfor_counts()
            fit = m.sample(**args, parallel_chains=parallel_chains)
            return m, fit, _parfor_counts() - before

    m_auto, auto, auto_delta = run("auto")
    m_one, one, one_delta = run(1)
    _, pinned, pinned_delta = run("auto", stan_num_threads="1")
    _, alone, alone_delta = run("auto", parallel_chains=1)
    assert auto.threads_per_chain == "auto" and one.threads_per_chain == 1
    for fit in (pinned, alone):
        assert _same_bits(fit.draws(), auto.draws())
        assert _same_bits(fit.sampler_stats, auto.sampler_stats)
    # Pinned threads_per_chain=1 skips OP_PAR_FOR outlining (runs inline), so
    # its lp/grad agree closely with auto rather than guaranteeing bit-parity.
    q = np.full(m_auto.n_unconstrained, 0.15)
    lp_auto, g_auto = m_auto.log_prob_grad(q)
    lp_one, g_one = m_one.log_prob_grad(q)
    assert np.allclose(lp_one, lp_auto, rtol=1e-12, atol=1e-12)
    assert np.allclose(g_one, g_auto, rtol=1e-12, atol=1e-12)
    assert np.all(np.isfinite(one.draws()))

    def quiet(c):
        team, serial, probe, declined = c
        return team == 0 and probe == 0 and declined == 0 and serial > 0

    def no_parfor(c):
        team, serial, probe, declined = c
        return team == 0 and probe == 0 and declined == 0 and serial == 0

    # threads_per_chain=1 skips outlining altogether; STAN_NUM_THREADS keeps
    # outlining (for bit-parity with auto) without timing or starting a team.
    assert no_parfor(one_delta), one_delta
    assert quiet(pinned_delta), pinned_delta
    if not stanli.thread_safe():
        # A build without threads keeps auto serial.
        assert quiet(auto_delta) and quiet(alone_delta), (auto_delta,
                                                          alone_delta)
        return
    # Whether a chain gets spare cores depends on the cores the runtime
    # counts, so ask it. A chain that gets them times its loop: at least 2
    # runs and at most 16 per chain. Whether the timed loop then runs on a
    # team depends on how fast this machine is, so this test asks only
    # that the site chose one way or the other; the draws above are the
    # same bits either way. tests/test_parfor_loops.cpp checks the choice
    # itself with a fixed loop cost.
    for c in (auto_delta, alone_delta):
        assert c[2] <= 2 * 2 * 16, c
    for concurrent, c in ((2, auto_delta), (1, alone_delta)):
        if lib.stanli_auto_threads_per_chain(concurrent) > 1:
            assert 2 * 2 <= c[2], (concurrent, c)
            assert c[0] > 0 or c[3] > 0, (concurrent, c)

    # continue_from keeps auto without rebuilding the model.
    handle = m_auto._m
    with _stan_num_threads(None):
        more, deprecations = _sample_and_deprecations(
            m_auto, continue_from=auto, samples=5, refresh=0)
    assert not deprecations and m_auto._m == handle
    assert more.threads_per_chain == "auto" == m_auto.threads_per_chain


# ---------------------------------------------------------------------------
# Native message queues: one pool per thread, reused by clean calls only.


def _installed_queue():
    """The queue installed on this thread's native side, left in place."""
    current = stanli._runtime._lib.stanli_set_thread_message_queue(None)
    stanli._runtime._lib.stanli_set_thread_message_queue(current)
    return current


def test_native_output_reuses_a_pooled_queue():
    m = stanli.Model(stan_code=PRINTING)
    q = np.array([0.25])
    m.log_prob_grad(q)  # Make sure this thread has a pool with a queue.
    pool = stanli._output._thread_output.pool
    assert len(pool) == 1
    pooled = pool[0]
    seen = []
    real = stanli._runtime._lib.stanli_set_thread_message_queue

    def spy(queue):
        seen.append(queue)
        return real(queue)

    with mock.patch.object(stanli._runtime._lib, "stanli_message_queue_new",
                           side_effect=AssertionError("allocated")), \
            mock.patch.object(
                stanli._runtime._lib, "stanli_message_queue_free",
                side_effect=AssertionError("freed")), \
            mock.patch.object(
                stanli._runtime._lib, "stanli_set_thread_message_queue",
                spy):
        for x in (0.5, 0.75, 1.25):
            _, out = _capture_stdout(lambda: m.log_prob_grad(np.array([x])))
            # Each call prints only its own message, once.
            assert out.count("model mu=") == 1 and f"mu={x}" in out, out
    assert seen[0::2] == [pooled] * 3, seen
    assert stanli._output._thread_output.pool == [pooled]
    # Outside a call no queue is installed on either side.
    assert _installed_queue() is None
    assert getattr(stanli._output._thread_output, "queue", None) is None


def test_nested_native_output_takes_distinct_queues_and_caps_the_pool():
    pool = stanli._output._thread_output.__dict__.setdefault(
        "pool", stanli._output._QueuePool())
    while pool:
        stanli._runtime._lib.stanli_message_queue_free(pool.pop())
    depth = pool.MAX + 2
    stack = contextlib.ExitStack()
    with stack:
        queues = []
        for _ in range(depth):
            stack.enter_context(stanli._output._native_output())
            queues.append(_installed_queue())
        assert len(set(queues)) == depth and None not in queues
        assert stanli._output._thread_output.queue == queues[-1]
    assert len(pool) == pool.MAX
    assert set(pool) <= set(queues)
    assert _installed_queue() is None
    assert getattr(stanli._output._thread_output, "queue", None) is None


def test_native_output_frees_the_queue_when_the_flush_fails():
    m = stanli.Model(stan_code=PRINTING)
    m.log_prob_grad(np.array([0.1]))
    pool = stanli._output._thread_output.pool
    before = list(pool)
    freed = []
    real_free = stanli._runtime._lib.stanli_message_queue_free

    def spy_free(q):
        freed.append(q)
        return real_free(q)

    def broken_flush(*_args, **_kwargs):
        raise OSError("stdout is gone")

    with mock.patch.object(stanli._runtime._lib, "stanli_message_queue_free",
                           spy_free), \
            mock.patch.object(stanli._output, "_flush_messages", broken_flush):
        try:
            m.log_prob_grad(np.array([0.2]))
        except OSError:
            pass
        else:
            raise AssertionError("the flush error was not raised")
    # The queue that the failed call used was freed, not pooled.
    assert len(freed) == 1 and freed[0] in before, (freed, before)
    assert freed[0] not in pool
    assert _installed_queue() is None
    _, out = _capture_stdout(lambda: m.log_prob_grad(np.array([0.3])))
    assert "model mu=0.3" in out, out


def test_native_output_frees_a_queue_that_was_not_installed_at_exit():
    # If something else replaced the queue during the call, the restore
    # stack may still mention it, so it is freed (which drops those
    # entries) rather than pooled.
    pool = stanli._output._thread_output.__dict__.setdefault(
        "pool", stanli._output._QueuePool())
    ctx = stanli._output._native_output()
    ctx.__enter__()
    q = ctx._queue
    before = list(pool)
    other = stanli._runtime._lib.stanli_message_queue_new()
    try:
        assert stanli._runtime._lib.stanli_set_thread_message_queue(other) == q
        freed = []
        real_free = stanli._runtime._lib.stanli_message_queue_free

        def spy_free(queue):
            freed.append(queue)
            return real_free(queue)

        with mock.patch.object(
                stanli._runtime._lib, "stanli_message_queue_free", spy_free):
            ctx.__exit__(None, None, None)
        assert freed == [q] and q not in pool and list(pool) == before
    finally:
        stanli._runtime._lib.stanli_set_thread_message_queue(None)
        stanli._runtime._lib.stanli_message_queue_free(other)
    assert _installed_queue() is None


def test_native_output_pool_is_freed_when_its_thread_ends():
    m = stanli.Model(stan_code=PRINTING)
    pooled = []
    freed = []
    real_free = stanli._runtime._lib.stanli_message_queue_free

    def spy_free(q):
        freed.append(q)
        return real_free(q)

    def work():
        _capture_stdout(lambda: m.log_prob_grad(np.array([0.5])))
        pooled.extend(stanli._output._thread_output.pool)

    with mock.patch.object(stanli._runtime._lib, "stanli_message_queue_free",
                           spy_free):
        t = threading.Thread(target=work)
        t.start()
        t.join()
        del t
        import gc
        gc.collect()
    assert len(pooled) == 1 and freed == pooled, (pooled, freed)


def test_fork_child_drops_the_inherited_queue_pool():
    _run_fork_script(r"""
import contextlib, io
m = stanli.Model(stan_code=(
    "parameters { real x; } "
    "model { print(x); target += std_normal_lpdf(x); }"
))
q = np.zeros(m.n_unconstrained)
with contextlib.redirect_stdout(io.StringIO()):
    want = m.log_prob_grad(q)
inherited = list(stanli._output._thread_output.pool)
assert inherited
freed = []
real_free = stanli._runtime._lib.stanli_message_queue_free
stanli._runtime._lib.stanli_message_queue_free = lambda q: (
    freed.append(q), real_free(q))[1]
pid = os.fork()
if pid == 0:
    # The at-fork hook dropped the pool without freeing the parent's queues.
    assert getattr(stanli._output._thread_output, "pool", None) is None
    assert not freed
    old = stanli._output._QueuePool()
    old.append(inherited[0])
    old.pid = os.getppid()
    del old  # A pool from another process never frees its queues.
    assert not freed
    if NATIVE_IN_CHILD:
        with contextlib.redirect_stdout(io.StringIO()):
            assert m.log_prob_grad(q)[0] == want[0]
        assert stanli._output._thread_output.pool
        assert not set(stanli._output._thread_output.pool) & set(inherited)
    sys.exit(0)
wait_for_child(pid)
with contextlib.redirect_stdout(io.StringIO()):
    assert m.log_prob_grad(q)[0] == want[0]
assert stanli._output._thread_output.pool == inherited
print("parent ok")
""")


def test_native_call_guard_refuses_reentry_and_keeps_the_flag():
    model, _, _ = _conjugate_normal_model()
    with model._native_call():
        assert model._in_native_call
        try:
            with model._native_call():
                raise AssertionError("re-entered")
        except RuntimeError as exc:
            assert str(exc) == stanli._model._REENTERED
        # A refused re-entry leaves the outer call marked.
        assert model._in_native_call
    assert not model._in_native_call
    try:
        with model._native_call():
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    assert not model._in_native_call
    model.log_prob_grad(np.zeros(model.n_unconstrained))


def test_variational_mean_supports_shaped_and_tuple_lookup():
    code = """
    parameters {
      vector[3] theta;
      matrix[2, 2] M;
      tuple(real, vector[2]) pair;
    }
    model {
      theta ~ std_normal();
      to_vector(M) ~ std_normal();
      pair.1 ~ std_normal();
      pair.2 ~ std_normal();
    }
    """
    model = stanli.Model(stan_code=code)
    vi = model.variational(algorithm="meanfield", seed=7, draws=50,
                           iter=200, show_messages=False)
    assert isinstance(vi.mean, dict)
    assert isinstance(vi.mean, stanli.OptimizeResult)
    assert vi.mean["theta"].shape == (3,)
    assert vi.mean["M"].shape == (2, 2)
    assert isinstance(vi.mean["pair"], tuple) and len(vi.mean["pair"]) == 2
    assert vi.mean["pair"][1].shape == (2,)
    assert vi.mean["theta[1]"] == vi.mean["theta"][0]
    assert np.isfinite(vi.mean["theta"]).all()
    rt = pickle.loads(pickle.dumps(vi))
    assert rt.mean["theta"].shape == (3,)
    assert np.array_equal(rt.mean["M"], vi.mean["M"])


def test_summary_str_uses_abi_stat_indices():
    abi = stanli._abi
    stats = np.zeros((1, len(stanli._runtime._SUMMARY_STATS)))
    stats[0, abi.STANLI_STAT_MEAN] = 1.25
    stats[0, abi.STANLI_STAT_MCSE_MEAN] = 0.05
    stats[0, abi.STANLI_STAT_SD] = 0.5
    stats[0, abi.STANLI_STAT_MCSE_SD] = 999.0  # omitted from table display
    stats[0, abi.STANLI_STAT_Q5] = 0.4
    stats[0, abi.STANLI_STAT_Q50] = 1.2
    stats[0, abi.STANLI_STAT_Q95] = 2.1
    stats[0, abi.STANLI_STAT_ESS_BULK] = 420.0
    stats[0, abi.STANLI_STAT_ESS_TAIL] = 310.0
    stats[0, abi.STANLI_STAT_RHAT] = 1.012
    lines = str(stanli.Summary(["alpha"], stats)).splitlines()
    assert len(lines) == 2
    cols = lines[1].split()
    assert cols[0] == "alpha"
    assert len(cols) == 10
    assert "999" not in lines[1]
    assert float(cols[1]) == 1.25
    assert float(cols[2]) == 0.05
    assert float(cols[3]) == 0.5
    assert float(cols[4]) == 0.4
    assert float(cols[5]) == 1.2
    assert float(cols[6]) == 2.1
    assert int(cols[7]) == 420
    assert int(cols[8]) == 310
    assert abs(float(cols[9]) - 1.012) < 1e-12


def test_log_prob_batch_matches_log_prob_grad_and_errors():
    model, _, _ = _conjugate_normal_model()
    qs = np.array([[-2.0], [-0.5], [0.0], [1.25], [3.0]], dtype=np.float64)
    want = np.array([model.log_prob_grad(row)[0] for row in qs])
    got_1 = model.log_prob_batch(qs)
    got_2 = model.log_prob_batch(qs, n_threads=2)
    np.testing.assert_array_equal(got_1, want)
    np.testing.assert_array_equal(got_2, want)
    # Empty batch returns empty float64 array.
    empty = model.log_prob_batch(np.empty((0, 1)))
    assert empty.shape == (0,) and empty.dtype == np.float64
    # Empty batch on a closed model still raises.
    closed = stanli.Model(
        stan_code="parameters { real x; } model { x ~ std_normal(); }")
    closed.close()
    try:
        closed.log_prob_batch(np.empty((0, 1)))
    except RuntimeError as exc:
        assert "no longer valid" in str(exc), exc
    else:
        raise AssertionError("log_prob_batch accepted empty batch when closed")
    # Parameter-free model works with (N, 0).
    gq = stanli.Model(
        stan_code="generated quantities { real y = normal_rng(0, 1); }")
    assert gq.log_prob_batch(np.empty((3, 0))).shape == (3,)
    # Jacobian=False works on constrained parameters.
    constrained = stanli.Model(
        stan_code="parameters { real<lower=0> s; } "
                  "model { s ~ std_normal(); }")
    lp_j = constrained.log_prob_batch(np.array([[0.5]]), jacobian=True)
    lp_nj = constrained.log_prob_batch(np.array([[0.5]]), jacobian=False)
    assert abs((lp_j[0] - lp_nj[0]) - 0.5) < 1e-12
    # Shape validation.
    for bad in (np.array([0.5]), np.zeros((2, 3))):
        try:
            model.log_prob_batch(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"log_prob_batch accepted shape {bad.shape}")
    # Rejection error surfaces cleanly.
    rej = stanli.Model(
        stan_code="parameters { real x; } "
                  "model { if (x > 0) reject(\"nope\"); x ~ std_normal(); }")
    try:
        rej.log_prob_batch(np.array([[-1.0], [1.0]]))
    except RuntimeError as exc:
        assert "nope" in str(exc), exc
    else:
        raise AssertionError("log_prob_batch ignored rejection")


def test_mir_has_messages_skips_queue_for_print_free_model_and_function():
    plain_m = stanli.Model(
        stan_code="parameters { real x; } model { x ~ std_normal(); }")
    print_m = stanli.Model(
        stan_code="parameters { real x; } "
                  "model { print(x); x ~ std_normal(); }")
    udf_print_m = stanli.Model(stan_code="""
        functions { real noisy(real x) { print("udf=", x); return x; } }
        parameters { real x; }
        model { target += -0.5 * square(noisy(x)); }
    """)
    plain_f = stanli.Function(
        "sq", stan_code="functions { real sq(real x) { return x * x; } }")
    print_f = stanli.Function(
        "noisy",
        stan_code="functions { real noisy(real x) { print(x); return x; } }")
    assert not plain_m._has_messages
    assert print_m._has_messages
    assert udf_print_m._has_messages
    assert not plain_f._has_messages
    assert print_f._has_messages

    calls = []
    real_set = stanli._runtime._lib.stanli_set_thread_message_queue

    def spy_set(q):
        calls.append(q)
        return real_set(q)

    stanli._runtime._lib.stanli_set_thread_message_queue = spy_set
    try:
        plain_m.log_prob_grad(np.array([0.5]))
        plain_f(x=2.0)
        assert not calls, f"unexpected message-queue FFI calls: {calls}"
        _, text_m = _capture_stdout(
            lambda: udf_print_m.log_prob_grad(np.array([1.5])))
        assert text_m == "udf=1.5\n", repr(text_m)
        _, text_f = _capture_stdout(lambda: print_f(x=3.5))
        assert text_f == "3.5\n", repr(text_f)
        assert calls
    finally:
        stanli._runtime._lib.stanli_set_thread_message_queue = real_set


def test_model_frees_native_handle_immediately_without_cyclic_gc():
    import gc

    freed = []
    real_free = stanli._runtime._lib.stanli_model_free
    stanli._runtime._lib.stanli_model_free = lambda h: (
        freed.append(h), real_free(h))[1]
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        m = stanli.Model(
            stan_code="parameters { real x; } model { x ~ std_normal(); }")
        handle = m._m
        w = m.whiten(np.zeros(1), np.zeros(1, dtype=np.int64),
                     (np.array([0, 1], dtype=np.int64),
                      np.array([0], dtype=np.int64),
                      np.array([1.0], dtype=np.float64)))
        w_handle = w._m
        del w
        assert w_handle in freed, "whitened Model leaked until cyclic GC"
        del m
        assert handle in freed, "Model was not freed immediately by refcount"
    finally:
        if gc_was_enabled:
            gc.enable()
        stanli._runtime._lib.stanli_model_free = real_free


def main():
    failed = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            fn()
            print(f"ok   {name}")
        except unittest.SkipTest as e:
            print(f"skip {name}: {e}")
        except Exception as e:  # noqa: BLE001 - report and count everything
            failed += 1
            print(f"FAIL {name}: {e}")
    print(f"\n{'FAILED' if failed else 'all passed'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
