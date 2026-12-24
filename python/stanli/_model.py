"""Model lifecycle, fork safety, native call guards, and inference services."""
from collections.abc import Mapping
import contextlib
import ctypes
import functools
import inspect
import math
import numbers
import operator
import os
import pathlib
import threading
import time
import warnings
import weakref

import numpy as np

from . import _abi
from ._compile import (
    _call_bridgestan_data,
    _compile_stan,
    _read_stan_source,
    _source_label,
    _warn_compiler_messages,
)
from ._fit import Fit, OptimizeResult, _continued_fit
from ._output import (
    _NativeRun,
    _data_to_json,
    _flush_messages,
    _mir_has_messages,
    _native_output,
    _print_sample_progress,
    _print_sample_reports,
    _sampling_warnings,
)
from ._runtime import (
    _ADVI_FULLRANK,
    _ADVI_MEANFIELD,
    _CONSTRAINED_COLUMNS,
    _EVAL_FAILURE,
    _FixedParamOpts,
    _LAPLACE_WHITENING_ADVICE,
    _LaplaceOpts,
    _METRICS,
    _MetricOpts,
    _ModelOpts,
    _N_SAMPLER_COLS,
    _OUTPUT_COLUMNS,
    _OptimizeOpts,
    _PARALLEL_WRITE_ARRAY,
    _PathfinderOpts,
    _SampleOpts,
    _SampleProgressCallback,
    _SampleReport,
    _VariationalOpts,
    _as_aligned_f64,
    _bool_arg,
    _bounded_c_int,
    _dptr,
    _experimental,
    _int_arg,
    _lib,
    _real_arg,
    _resolve_seed,
    _warn_caller,
    runtime_path,
)
from ._variables import _variable_columns, _variables_from_shapes

_byref = ctypes.byref
_c_double_from_buffer = ctypes.c_double.from_buffer

_PathfinderInitOpts = _abi.stanli_pathfinder_init_opts
_PATHFINDER_INIT_INT_KEYS = (
    "num_iterations", "num_elbo_draws", "history_size")
_PATHFINDER_INIT_KEYS = _PATHFINDER_INIT_INT_KEYS + ("init_radius",)


def _pathfinder_init_options(value):
    """Validate the small, deliberately separate Pathfinder-init surface."""
    if not isinstance(value, Mapping):
        raise TypeError("pathfinder_init must be a mapping of options")
    unknown = set(value) - set(_PATHFINDER_INIT_KEYS)
    if unknown:
        raise ValueError(
            "unknown pathfinder_init option"
            + ("s" if len(unknown) > 1 else "")
            + ": " + ", ".join(sorted(map(str, unknown))))
    opts = _PathfinderInitOpts()
    _lib.stanli_pathfinder_init_opts_init(_byref(opts))
    for name in _PATHFINDER_INIT_INT_KEYS:
        if name in value:
            raw = value[name]
            if isinstance(raw, (bool, np.bool_)):
                raise TypeError(
                    f"pathfinder_init {name} must be a positive integer")
            try:
                v = operator.index(raw)
            except TypeError:
                raise TypeError(
                    f"pathfinder_init {name} must be a positive integer"
                ) from None
            if v < -2147483648 or v > 2147483647:
                raise OverflowError(
                    f"pathfinder_init {name} does not fit in a C int")
            setattr(opts, name, v)
    if "init_radius" in value:
        radius = value["init_radius"]
        if isinstance(radius, (bool, np.bool_)):
            raise TypeError("pathfinder_init init_radius must be nonnegative")
        try:
            radius = float(radius)
        except (TypeError, ValueError):
            raise TypeError(
                "pathfinder_init init_radius must be nonnegative") from None
        opts.init_radius = radius
    err = ctypes.create_string_buffer(256)
    if _lib.stanli_pathfinder_init_opts_check(_byref(opts), err, len(err)):
        raise ValueError("pathfinder_init: " + err.value.decode())
    return {name: getattr(opts, name) for name in _PATHFINDER_INIT_KEYS}


def _reject_named_start(name, value):
    rows = value if isinstance(value, (list, tuple)) else [value]
    if any(isinstance(v, (Mapping, str)) for v in rows):
        raise TypeError(
            f"{name} must be the start as a vector on the unconstrained "
            f"scale (or one row per chain), not named values. To start from "
            f"named constrained values, convert them first: "
            f"{name}=model.unconstrain({{'theta': ...}})")


def _check_step_size(step_size):
    if step_size is None:
        return 1.0
    ok = (isinstance(step_size, numbers.Real)
          and not isinstance(step_size, (bool, np.bool_)))
    if not ok or not math.isfinite(step_size) or step_size <= 0:
        raise ValueError(
            f"step_size must be a single positive finite number, "
            f"got {step_size!r}")
    return float(step_size)


def _init_checked_opts(opts_cls, init_fn, check_fn, **fields):
    """Allocate, initialize, populate, and validate a C options struct."""
    opts = opts_cls()
    init_fn(_byref(opts))
    for field, value in fields.items():
        setattr(opts, field, value)
    err = ctypes.create_string_buffer(4096)
    if check_fn(_byref(opts), err, len(err)):
        raise ValueError(err.value.decode())
    return opts, err


def _inv_metric_buffer(inv_metric, metric, chains, n):
    if metric == "unit_e":
        raise ValueError("inv_metric cannot be used with metric='unit_e'")
    one = (n,) if metric == "diag_e" else (n, n)
    try:
        arr = np.asarray(inv_metric)
        if arr.dtype == object:
            raise TypeError
        arr = arr.astype(np.float64)
    except (TypeError, ValueError):
        raise ValueError(
            f"inv_metric for {metric} must be numeric with shape {one} or "
            f"{(chains,) + one}") from None
    if arr.shape == one:
        arr = np.broadcast_to(arr, (chains,) + one)
    elif arr.shape != (chains,) + one:
        raise ValueError(
            f"inv_metric for {metric} must have shape {one} or "
            f"{(chains,) + one}, got {arr.shape}")
    return np.ascontiguousarray(arr)


# Parameters allowed alongside sample(continue_from=); every other parameter
# comes from the fit and is derived into _CONTINUE_FIXED from Model.sample.
_CONTINUE_ALLOWED = frozenset({
    "self", "samples", "refresh", "show_messages",
    "parallel_chains", "continue_from",
})


# Model.sample settings that only NUTS reads; fixed_param=True takes them
# only at their defaults (derived into _SAMPLE_DEFAULTS from Model.sample).
_NUTS_ONLY = ("warmup", "delta", "max_depth", "metric", "inv_metric",
              "step_size", "adapt_engaged", "adapt_metric", "save_warmup")


def _non_default(value, default):
    """Whether a keyword argument was given a value other than its default.

    A None default compares by identity, so an array value never reaches
    an elementwise ==.
    """
    if default is None:
        return value is not None
    return value is not default and value != default


def _continue_settings(fit, given):
    if not isinstance(fit, Fit):
        raise TypeError(
            f"continue_from must be a Fit from Model.sample(), got "
            f"{type(fit).__name__}")
    passed = [name for name, default in _CONTINUE_FIXED.items()
              if _non_default(given[name], default)]
    if passed:
        raise ValueError(
            "continue_from continues the fit's chains with the fit's "
            "settings, so only samples, refresh, show_messages and "
            "parallel_chains can be given; got " + ", ".join(passed))
    records = getattr(fit, "_resume", None)
    if not records or len(records) != fit.n_chains:
        raise ValueError(
            "this fit has no resume record to continue from: continue_from "
            "needs a NUTS fit from Model.sample(), and fits made by earlier "
            "stanli versions carry none")
    return records


class _ModelLock:
    """A Model's reentrant lock, which counts how deeply it is held.

    Only the thread that holds the lock changes the count, so after a fork
    the child can tell that some thread, possibly the one that forked, was
    inside a call on the model. The lock alone cannot show that, because
    the forking thread still owns it in the child and can take it again.
    """

    __slots__ = ("_rlock", "depth")

    def __init__(self):
        self._rlock = threading.RLock()
        self.depth = 0

    def __enter__(self):
        self._rlock.acquire()
        self.depth += 1
        return self

    def __exit__(self, *_exc):
        self.depth -= 1
        self._rlock.release()
        return False


# Every live Model, so that the child of a fork can reset their locks. A
# fork copies only the thread that called it, so a lock that another thread
# held stays held forever in the child, and the native state that the
# thread was changing may be half changed. A WeakSet needs its members to be
# hashable and weakly referenceable, so Model must keep the default
# __hash__ (no __eq__ without one) and must not use __slots__ without
# __weakref__.
_MODELS = weakref.WeakSet()
_MODELS_LOCK = threading.RLock()
# The process whose Models are known to be reset. The after_in_child hook
# below resets them right after a fork. Some code runs in the child before
# that hook, such as an after_in_child hook that was registered before this
# module was imported, and a fork made directly from C runs no hooks at all.
# The package then sees a pid that differs from this one and resets the
# Models before it uses any of them.
_LAST_PID = os.getpid()
# One lock per process for that reset. Any lock that existed before the
# fork may be held by a thread that the child does not have, so the child
# makes a new one under its own pid.
_RESET_LOCKS = {}

_FORK_ERROR = ("this stanli Model was in use when the process forked, so "
               "its native state may be inconsistent in the child process; "
               "build a new Model in the child")


def _reset_after_fork():
    """Reset every Model once in a process that a fork created."""
    global _LAST_PID, _MODELS_LOCK
    pid = os.getpid()
    if pid == _LAST_PID:
        return
    with _RESET_LOCKS.setdefault(pid, threading.RLock()):
        if pid == _LAST_PID:
            return
        # A new lock, never the old one: the old one may be held by a
        # thread that the child does not have.
        _MODELS_LOCK = threading.RLock()
        # _after_fork_in_child catches its own errors, so one Model cannot
        # stop the others from being reset. CPython would only report an
        # exception from a fork hook as ignored and run the next hook.
        for model in list(_MODELS):
            model._after_fork_in_child()
        _LAST_PID = pid
        for old in [key for key in _RESET_LOCKS if key != pid]:
            _RESET_LOCKS.pop(old, None)


def _register_model(model):
    # Reset first, so that a Model built in the child of a fork does not
    # hide the fork from the Models that were inherited.
    _reset_after_fork()
    model._lock = _ModelLock()
    model._in_native_call = False
    with _MODELS_LOCK:
        _MODELS.add(model)


def _before_fork():
    # Only the registry lock: taking a Model's lock here would make fork()
    # wait for any run that another thread has in progress. A process that
    # is itself an unreset child resets first, so that it never waits for
    # a registry lock that a lost thread holds.
    _reset_after_fork()
    _MODELS_LOCK.acquire()


def _after_fork_in_parent():
    _MODELS_LOCK.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork,
                        after_in_parent=_after_fork_in_parent,
                        after_in_child=_reset_after_fork)


def _check_not_forked(model):
    # The pid test is inline because every native call runs this check.
    if os.getpid() != _LAST_PID:
        _reset_after_fork()
    if model._fork_error is not None:
        raise RuntimeError(model._fork_error)


_REENTERED = "Model cannot be re-entered while a native call is active"


def _check_usable(model):
    # Run with the Model's lock held. The pid was checked before taking it;
    # a fork while this thread waited for the lock marks the Model in the
    # child.
    if model._fork_error is not None:
        raise RuntimeError(model._fork_error)
    if getattr(model, "_in_native_call", False):
        raise RuntimeError(_REENTERED)


def _one_call_at_a_time(method):
    """Hold the Model's lock for the call, as Model._session does.

    The C API allows one evaluating call per handle at a time. This is the
    same protocol as Model._session, written out because log_prob_grad pays
    for it on every gradient.
    """
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        _check_not_forked(self)
        with self._lock:
            _check_usable(self)
            return method(self, *args, **kwargs)
    return call


class _NativeCallGuard:
    """Marks a Model as inside a native call; raises on a nested call.

    A plain class rather than a generator context manager, because
    log_prob_grad enters one on every gradient. Holds a weak reference so
    a Model can cache its guard without creating a reference cycle.
    """

    __slots__ = ("_model_ref",)

    def __init__(self, model):
        self._model_ref = weakref.ref(model)

    def _model(self):
        model = self._model_ref()
        if model is None:
            raise RuntimeError("stanli model handle is no longer valid")
        return model

    def __enter__(self):
        model = self._model()
        if model._in_native_call:
            raise RuntimeError(_REENTERED)
        # __exit__ runs only once __enter__ returns, so set the flag inside
        # try: so an interrupt on any line before return clears it cleanly.
        try:
            model._in_native_call = True
            return self
        except BaseException:
            model._in_native_call = False
            raise

    def __exit__(self, *_exc):
        model = self._model_ref()
        if model is not None:
            model._in_native_call = False
        return False


def _threads_per_chain(value):
    """``"auto"`` or a positive int: the public form of a thread count.

    0 means auto, as STANLI_THREADS_PER_CHAIN_AUTO does in C.
    """
    if isinstance(value, str):
        if value == "auto":
            return "auto"
        raise ValueError(
            f"threads_per_chain must be 'auto' or a positive integer, "
            f"got {value!r}")
    count = _bounded_c_int("threads_per_chain", value, minimum=0)
    return "auto" if count == 0 else count


def _native_threads_per_chain(value):
    """The C ABI's int for a value from _threads_per_chain."""
    return 0 if value == "auto" else value


_UNSET = object()


def _resolve_model_data(data):
    """Return ``(data_json, data_path, data_empty)`` for ``Model.__init__``.

    File paths are resolved and stored as a lightweight ``Path`` so
    ``bridgestan_data()`` can re-read them without keeping the JSON pinned.
    """
    if data is None:
        return "{}", None, True
    if isinstance(data, pathlib.Path):
        path = data.resolve()
        return path.read_text(), path, False
    if isinstance(data, str) and not data.lstrip().startswith("{"):
        path = pathlib.Path(data).resolve()
        return path.read_text(), path, False
    data_json = _data_to_json(data)
    return data_json, None, data_json == "{}"


def _construct_handle(mir, data_json, seed, threads_per_chain, *,
                      allow_interpreter, parallel_write_array, parallel_blas,
                      show_messages=True, owner=None):
    """Build a native model handle from portable MIR and JSON data text."""
    err = ctypes.create_string_buffer(8192)
    opts = _ModelOpts()
    _lib.stanli_model_opts_init(ctypes.byref(opts))
    opts.seed = seed
    opts.threads_per_chain = _native_threads_per_chain(threads_per_chain)
    opts.allow_interpreter = int(allow_interpreter)
    opts.parallel_write_array = parallel_write_array
    opts.parallel_blas = int(parallel_blas)
    guard = owner._native_call() if owner is not None else contextlib.nullcontext()
    m = None
    try:
        with guard, _native_output(show_messages):
            m = _lib.stanli_model_new_with_opts(
                mir.encode(), data_json.encode(), ctypes.byref(opts),
                err, len(err))
    except BaseException:
        # In the child of a fork made during the build, m may be half
        # built, so the child leaks it rather than free it.
        _reset_after_fork()
        if m and (owner is None or owner._fork_error is None):
            _lib.stanli_model_free(m)
        raise
    if not m:
        raise RuntimeError(err.value.decode())
    return m


class Model:
    """A compiled (model, data) pair.

    ``mir`` is portable MIR from ``stan_to_mir`` or stanli-compile, in place
    of ``stan_file`` or ``stan_code``. Other text, such as stock stanc's
    ``--debug-optimized-mir`` output, is refused.

    ``seed`` is the model-construction seed: RNG calls in transformed data
    draw from it once, here, the way CmdStan's generated constructor does,
    so the same seed reproduces the same transformed data. A ``Model`` and
    its native handle are immutable after construction. When transformed
    data draws from the RNG and an inference call (``sample``, ``optimize``,
    ``fixed_param``, ``laplace``, ``pathfinder``, ``variational``, or
    ``laplace_whiten``) passes a different ``seed``, that call runs on an
    ephemeral handle built for the run seed and leaves this object
    unchanged. Re-seeding a whitened model whose transformed data uses an
    RNG raises ``ValueError``, because its whitening factor was fit to the
    original transformed data.

    When transformed data does not use an RNG, serialized in-memory ``data``
    JSON is dropped after construction so large datasets are not pinned in
    Python memory. ``bridgestan_data()`` still works without arguments when
    ``data`` was ``None`` or a file path; for an in-memory dict or JSON
    string on a non-RNG model, pass ``data=...`` to ``bridgestan_data()``.

    ``threads_per_chain`` is the number of threads each chain can use for
    eligible ``reduce_sum`` calls. The model is compiled for this count, and
    sampling, optimization and direct gradient calls all use it. To use
    another count, build a new Model. Small or unsupported ``reduce_sum``
    calls stay serial. ``reduce_sum_count`` is the number that run in
    parallel, and ``reduce_sum_fallbacks`` gives the reasons that lowering
    refused others. A different count
    splits the sum differently, which can change floating-point rounding and
    so the NUTS draws.

    ``threads_per_chain="auto"`` (or 0) builds with automatic loop outlining
    enabled and one thread, then lets ``sample`` give each chain spare cores
    for the model's long outlined loops, as C's
    ``STANLI_THREADS_PER_CHAIN_AUTO`` and ``stanli`` do by default. A chain
    gets them only when the build has threads, the model has such a loop,
    ``STAN_NUM_THREADS`` is not set, and the chains running at once in the
    process are fewer than the performance cores. A loop uses them only after
    timing its first runs at 50 microseconds or more. Draws are bit-identical
    across ``"auto"`` and all ``threads_per_chain > 1`` (whether or not spare
    cores are used). The default, 1, keeps every chain on one thread and skips
    automatic loop outlining so loops run inline (agreeing to floating-point
    tolerance on log density and gradients, though chaotic NUTS trajectories
    can diverge), which suits several processes sharing a machine.
    ``model.threads_per_chain`` and ``fit.threads_per_chain`` then read
    ``"auto"``. See docs/within-chain-parallelism.md.

    ``include_paths`` accepts a directory or an iterable of directories for
    Stan ``#include`` files. These are searched in order, then the directory
    containing ``stan_file`` (or the current directory for ``stan_code``).
    Nested includes use the same search path. Included source is compiled
    once and retained for later sampling, even if its files change or move.

    ``parallel_blas=True`` lets this model's large dense operations, which a
    macOS build on Apple silicon runs through Apple's Accelerate on macOS 15
    or later, use Accelerate's own threads while the chains that run in
    parallel leave cores free. With it on, results can differ from those
    with it off by rounding: in our tests the threaded matrix products,
    symmetric products, Cholesky factorization and inverse from a Cholesky
    factor did. Whether a call uses threads depends on how many chains run in
    parallel, so results can also change with that number. The default runs
    each such operation on one thread, with the same result in every run.
    Elsewhere it does nothing.

    ``allow_interpreter=False`` makes construction raise, naming the parts,
    when parts of the model have no compiled path and would run through the
    much slower MIR interpreter.

    ``close()`` frees the native model at once rather than when the Model
    is garbage collected, and ``with Model(...) as m:`` closes it at the
    end of the block. A closed Model's native calls raise ``RuntimeError``.

    If the process forks while a thread is in a call on a Model, such as
    ``sample``, the child process inherits that Model marked unusable:
    native calls on it in the child raise ``RuntimeError``, ``close`` does
    nothing, and the child never frees its native model. Build a new Model
    in the child. A child that forks from inside a callback of a run, such
    as progress output during ``sample``, cannot return into that run, so
    it must leave with ``os._exit()`` or replace itself with ``exec()``.
    The child does not mark a Model that no thread was using at the fork.
    On Linux such a Model keeps working in the child. Other platforms do
    not promise that native code works in the child of a fork (macOS
    system libraries, for example, do not), so there build Models only
    after ``exec()``, such as with the "spawn" start method of
    ``multiprocessing``.

    The child resets only this package's own locks: each Model's lock and
    the module's registry of Models. The native runtime also has locks
    that the whole process shares, such as the one that lets only one
    thread at a time compile Stan source and the one around native
    diagnostic output, and a fork does not reset them. If another thread
    held one of them at the fork, a call in the child that needs the same
    lock can wait forever.
    """

    # Set in the child of a fork that happened during a call on this Model.
    _fork_error = None

    def __init__(self, stan_file=None, data=None, stan_code=None, mir=None,
                 seed=None, threads_per_chain=1, include_paths=None,
                 allow_interpreter=True,
                 parallel_blas=False, _parallel_write_array="auto"):
        threads_per_chain = _threads_per_chain(threads_per_chain)
        if _parallel_write_array not in _PARALLEL_WRITE_ARRAY:
            raise ValueError("_parallel_write_array must be one of "
                             + ", ".join(_PARALLEL_WRITE_ARRAY))
        parallel_write_array = _PARALLEL_WRITE_ARRAY[_parallel_write_array]
        seed = _resolve_seed(seed)
        if not isinstance(allow_interpreter, bool):
            raise TypeError("allow_interpreter must be True or False")
        if not isinstance(parallel_blas, bool):
            raise TypeError("parallel_blas must be True or False")
        label = None
        compiler_messages = []
        if mir is None:
            label = _source_label(stan_file, stan_code)
            stan_code, paths = _read_stan_source(stan_file, stan_code, include_paths)
            mir, compiler_messages = _compile_stan(
                stan_code, paths, label, model_only=True,
                emit_warnings=False)
        data_json, data_path, data_empty = _resolve_model_data(data)
        has_messages = _mir_has_messages(mir)
        # Register before constructing so a fork during construction marks
        # this object unusable in the child rather than half built.
        self._init_shell(
            allow_interpreter=allow_interpreter,
            parallel_write_array=parallel_write_array,
            parallel_blas=parallel_blas,
            label=label,
            mir=mir,
            has_messages=has_messages,
            data_path=data_path,
            data_empty=data_empty,
            whitening=None,
            seed=seed,
            threads_per_chain=threads_per_chain,
        )
        with self._lock:
            m = _construct_handle(
                mir, data_json, seed, threads_per_chain,
                allow_interpreter=allow_interpreter,
                parallel_write_array=parallel_write_array,
                parallel_blas=parallel_blas,
                owner=self,
            )
            try:
                self._attach_handle(m, data_json=data_json)
                # Read under the lock, so that no other thread can close the
                # Model between reading the handle and using it.
                note = _lib.stanli_warnings(self._handle)
            except BaseException:
                _reset_after_fork()
                self._m = None
                if self._fork_error is None:
                    _lib.stanli_model_free(m)
                raise
        # Compiler warnings wait for construction, so that a construction
        # error is not hidden when warnings are turned into errors.
        _warn_compiler_messages(compiler_messages)
        if note:
            warnings.warn(note.decode(), RuntimeWarning, stacklevel=2)

    def _init_shell(self, *, allow_interpreter, parallel_write_array,
                    parallel_blas, label, mir, has_messages, data_path,
                    data_empty, whitening, seed, threads_per_chain):
        _register_model(self)
        self._allow_interpreter = allow_interpreter
        self._parallel_write_array = parallel_write_array
        self._parallel_blas = parallel_blas
        self._label = label
        self._mir = mir
        self._has_messages = has_messages
        self._data_json = None
        self._data_path = data_path
        self._data_empty = data_empty
        self._has_td_rng = False
        self._whitening = whitening
        self._seed = seed
        self._threads_per_chain = threads_per_chain
        self._m = None
        self._output_columns = None
        self._err_buf = ctypes.create_string_buffer(4096)
        self._lp_buf = ctypes.c_double()
        self._lp_ptr = _byref(self._lp_buf)
        self._guard = _NativeCallGuard(self)
        self._guard_output = _native_output()

    def _attach_handle(self, m, *, data_json=None, has_td_rng=None):
        """Attach an immutable native handle and derive all cached metadata."""
        if getattr(self, "_in_native_call", False):
            raise RuntimeError(_REENTERED)
        _check_not_forked(self)
        self._m = m
        try:
            self._has_td_rng = (bool(_lib.stanli_transformed_data_rng(m))
                                if has_td_rng is None else bool(has_td_rng))
            # Drop serialized data JSON when transformed data does not use an
            # RNG so large datasets are not pinned for the life of the Model.
            self._data_json = data_json if self._has_td_rng else None
            self.n_unconstrained = _lib.stanli_n_unconstrained(m)
            self.constrained_names = _variable_columns(
                self._column_shapes(_CONSTRAINED_COLUMNS))
        except BaseException:
            _reset_after_fork()
            self._m = None
            raise

    @classmethod
    def _from_handle(cls, m, *, allow_interpreter, parallel_write_array,
                     parallel_blas, label, mir, has_messages, data_json=None,
                     data_path=None, data_empty=False, whitening=None, seed,
                     threads_per_chain, has_td_rng=None):
        """Construct a Model around an already-built native handle.

        Shared by ``whiten()`` and ephemeral run-scoped handles so every Model
        attribute is initialized in one place. Caller frees ``m`` if this
        raises (after checking ``_fork_error``).
        """
        out = cls.__new__(cls)
        out._init_shell(
            allow_interpreter=allow_interpreter,
            parallel_write_array=parallel_write_array,
            parallel_blas=parallel_blas,
            label=label,
            mir=mir,
            has_messages=has_messages,
            data_path=data_path,
            data_empty=data_empty,
            whitening=whitening,
            seed=seed,
            threads_per_chain=threads_per_chain,
        )
        with out._lock:
            out._attach_handle(m, data_json=data_json, has_td_rng=has_td_rng)
        return out

    def _native_call(self):
        return _NativeCallGuard(self)

    @contextlib.contextmanager
    def _session(self):
        """Hold this Model for a sequence of calls, as a decorated method
        does: the fork check comes before the lock, because after a fork
        the old lock may be held by a thread the child does not have."""
        _check_not_forked(self)
        with self._lock:
            _check_usable(self)
            yield

    def _run_native(self, call, *, show_messages=True, verbose=False):
        """call(handle, run) inside a session, marked as a native call.

        The way to make an evaluating C call on this Model's handle. While
        it runs, a callback that reaches Python (sys.stdout, progress,
        logging) cannot close the Model or call into it again: both raise
        RuntimeError. ``run`` is the call's _NativeRun. Stan's warning
        notes become a warning when the call returns 0.
        """
        with self._session(), self._native_call():
            with _NativeRun(show_messages, verbose) as run:
                rc = call(self._handle, run)
        if rc == 0 and run.notes and show_messages:
            _warn_caller("\n".join(run.notes))
        return rc

    def _unconstrained_vector(self, value, name, *, finite=False,
                              msg_prefix=None):
        """Validate a 1-D real unconstrained vector of length n."""
        raw = np.asarray(value)
        n = self.n_unconstrained
        if raw.ndim != 1:
            prefix = (msg_prefix
                      or f"{name} must be a 1-D real array of length {n}")
            raise ValueError(f"{prefix}, got shape {raw.shape}")
        if raw.dtype.kind not in ("i", "u", "f"):
            raise TypeError(
                f"{name} must contain real numbers, got dtype {raw.dtype}")
        arr = _as_aligned_f64(raw)
        if arr.shape != (n,) or (finite and not np.all(np.isfinite(arr))):
            prefix = (msg_prefix
                      or f"{name} must be ({n},)"
                      + (" finite" if finite else "")
                      + " on the unconstrained scale")
            raise ValueError(f"{prefix}, got shape {arr.shape}")
        return arr

    def _prepare_inits(self, inits, chains=None, name="init"):
        """(buffer, pointer) for unconstrained starting values.

        ``inits`` is one vector, or with ``chains`` one vector per chain or
        one shared by all. The pointer borrows the buffer, so keep the
        buffer until the native call returns. Both are None without inits;
        the pointer is None for a model with no unconstrained parameters.
        """
        if inits is None:
            return None, None
        n = self.n_unconstrained
        if chains is None:
            arr = self._unconstrained_vector(inits, name)
        else:
            arr = _as_aligned_f64(inits)
            if arr.ndim == 1:
                arr = _as_aligned_f64(np.tile(arr, (chains, 1)))
            if arr.shape != (chains, n):
                raise ValueError(
                    f"{name} must be ({chains}, {n}) or ({n},) on the "
                    f"unconstrained scale, got {arr.shape}")
        return arr, (_dptr(arr) if n > 0 else None)

    def _prepare_service(self, opts, *, inits=None, chains=None,
                         name="init", field="init"):
        """Bind optional inits and return output schema for this Model."""
        init_arr, init_ptr = self._prepare_inits(inits, chains, name=name)
        if init_ptr is not None:
            setattr(opts, field, init_ptr)
        names, variables = self._output_schema()
        return init_arr, names, variables

    def _run_service(self, label, err, call, *, init_arr=None,
                     show_messages=True, verbose=False):
        """Run a native service call while pinning init_arr, returning time."""
        started = time.perf_counter()
        try:
            rc = self._run_native(call, verbose=verbose,
                                  show_messages=show_messages)
        finally:
            del init_arr
        elapsed = time.perf_counter() - started
        if rc != 0:
            raise RuntimeError(f"{label} failed: {err.value.decode()}")
        return elapsed

    def _apply_whitening(self, inner, whitening=None):
        if whitening is None:
            whitening = self._whitening
        q_hat, perm, col_ptr, row_idx, values, lowrank = whitening
        err = ctypes.create_string_buffer(4096)
        if lowrank is None:
            c = b = w = None
            k = 0
        else:
            c, b, w = lowrank
            k = b.shape[1]
            c, b, w = (_dptr(c), _dptr(b), _dptr(w))
        m = _lib.stanli_model_whiten_lowrank(
            inner,
            q_hat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_hat.size,
            perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            col_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            row_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            values.size, k, c, b, w, err, len(err))
        if not m:
            raise ValueError(err.value.decode())
        return m

    @_one_call_at_a_time
    def bridgestan_data(self, name=None, data=_UNSET):
        """The data argument that makes the runtime serve this model to BridgeStan.

        Like the module-level ``bridgestan_data``, for the program and data
        this model was built from. On a model returned by ``whiten`` the
        manifest also carries the whitening (``q_hat``, the permutation, L
        and any low-rank factors, as exact little-endian bytes), so a
        BridgeStan client sees the same free vector z and the same log
        density, gradient and constrain/unconstrain maps as this object.
        Unconstrained parameter names are ``z.1``, ``z.2``, ... for a
        whitened model.

        Models whose transformed data does not use an RNG drop in-memory
        ``data`` JSON after construction so large datasets are not pinned in
        Python memory. When ``data`` is omitted on such a model, a stored
        file path is re-read or empty data (``"{}"``) is used; if the model
        was constructed from an in-memory dict or JSON string, pass
        ``data=...`` explicitly.
        """
        handle = self._handle
        if data is not _UNSET:
            data_json = _data_to_json(data)
        elif self._data_json is not None:
            data_json = self._data_json
        elif self._data_path is not None:
            data_json = self._data_path.read_text()
        elif self._data_empty:
            data_json = "{}"
        else:
            raise ValueError(
                "this Model did not retain its in-memory data JSON; pass "
                "data=... to bridgestan_data(data=...), construct Model from "
                "a data file path, or call stanli.bridgestan_data(...)")
        if name is None:
            name = (pathlib.Path(self._label).stem if self._label
                    else "stanli_model")
        return _call_bridgestan_data(
            handle, data_json, self._mir, name,
            is_whitened=self._whitening is not None)

    def bridgestan_model(self, name=None, data=_UNSET, **kw):
        """A ``bridgestan.StanModel`` over ``bridgestan_data(name, data=data)``."""
        import bridgestan

        kw.setdefault("warn", False)
        return bridgestan.StanModel(
            runtime_path(), self.bridgestan_data(name, data=data), **kw)

    @_one_call_at_a_time
    def whiten(self, q_hat, perm, L, lowrank=None):
        """EXPERIMENTAL. A new Model over whitened coordinates z.

        With q this model's unconstrained vector, the new model's free
        vector z satisfies ``q = q_hat + P.T @ inv(L.T) @ z`` where
        ``(P v)[i] = v[perm[i]]`` and ``L`` is a lower triangular Cholesky
        factor with ``P Q P.T = L L.T``; Q is typically the negative Hessian
        of the log density at ``q_hat``, so z is close to standard normal.
        The log density is this model's at q(z) plus the constant
        ``log|det(dq/dz)| = -log|det L|`` (and ``- sum(log|c|)`` with
        ``lowrank``), so it is a density over z with this model's
        normalizing constant. Every algorithm (sample, optimize, pathfinder,
        laplace, log_prob_grad, log_prob_hessian) runs on z unchanged, and
        sampler settings such as ``metric="unit_e"`` apply to z.

        Columns, constrained names and output rows are this model's own, at
        q(z). ``unconstrain`` returns z for given constrained values.
        Unconstrained inits, modes and Hessians passed in or read back are in
        z. The result does not depend on this model afterwards.

        ``L`` is a scipy.sparse matrix (any format; converted to CSC) or a
        ``(indptr, indices, data)`` tuple of CSC arrays. It must be lower
        triangular with a nonzero diagonal. scipy is not imported by this
        package; pass the tuple form to avoid needing it.

        ``lowrank=(c, B, W)`` inserts the factor ``C = diag(c) +
        tril(W B.T, -1)`` (``B`` and ``W`` are n by k): ``q = q_hat + P.T @
        inv(L.T) @ inv(C.T) @ z``. With ``L`` unit lower triangular and ``C
        C.T = D + W W.T`` the whitened precision is ``P.T L (D + W W.T) L.T
        P``. The per-gradient cost is O(nnz(L) + n k).
        """
        _experimental("Laplace whitening", _LAPLACE_WHITENING_ADVICE)
        n = self.n_unconstrained
        q_hat = np.ascontiguousarray(q_hat, dtype=np.float64)
        if q_hat.shape != (n,):
            raise ValueError(f"q_hat has shape {q_hat.shape}, the model has "
                             f"{n} unconstrained parameters")
        perm = np.ascontiguousarray(perm, dtype=np.int64)
        if perm.shape != (n,):
            raise ValueError(f"perm has shape {perm.shape}, expected ({n},)")
        if hasattr(L, "tocsc"):
            if tuple(L.shape) != (n, n):
                raise ValueError(f"L has shape {tuple(L.shape)}, expected "
                                 f"({n}, {n})")
            L = L.tocsc().copy()
            L.sum_duplicates()
            L.sort_indices()
            parts = (L.indptr, L.indices, L.data)
        else:
            parts = tuple(L)
            if len(parts) != 3:
                raise ValueError("L must be a scipy.sparse matrix or an "
                                 "(indptr, indices, data) tuple")
        col_ptr = np.ascontiguousarray(parts[0], dtype=np.int64)
        row_idx = np.ascontiguousarray(parts[1], dtype=np.int64)
        values = np.ascontiguousarray(parts[2], dtype=np.float64)
        if col_ptr.shape != (n + 1,) or row_idx.shape != values.shape:
            raise ValueError(f"L is not an {n} by {n} CSC matrix")
        if lowrank is not None:
            c, B, W = (np.ascontiguousarray(a, dtype=np.float64)
                       for a in lowrank)
            if (c.shape != (n,) or B.ndim != 2 or B.shape[0] != n
                    or B.shape != W.shape or B.shape[1] < 1):
                raise ValueError(f"lowrank must be (c, B, W) with c of "
                                 f"shape ({n},) and B, W of shape ({n}, k)")
            lowrank = (c.copy(), B.copy(), W.copy())
        whitening = (q_hat.copy(), perm.copy(), col_ptr.copy(),
                     row_idx.copy(), values.copy(), lowrank)
        # The callback records the new handle as soon as it exists, so
        # that an error raised when the call ends (Ctrl-C, a callback
        # error, a failed flush) or by _from_handle cannot leak it.
        built = []

        def build(m, _run):
            built.append(self._apply_whitening(m, whitening))
            return built[0]

        out = None
        try:
            self._run_native(build)
            _check_not_forked(self)
            out = Model._from_handle(
                built[0],
                allow_interpreter=self._allow_interpreter,
                parallel_write_array=self._parallel_write_array,
                parallel_blas=self._parallel_blas,
                label=self._label,
                mir=self._mir,
                has_messages=self._has_messages,
                data_json=self._data_json,
                data_path=self._data_path,
                data_empty=self._data_empty,
                whitening=whitening,
                seed=self._seed,
                threads_per_chain=self._threads_per_chain,
                has_td_rng=self._has_td_rng,
            )
        except BaseException:
            # In the child of a fork made during the build, the handle
            # may be half built, so the child leaks it rather than free
            # it.
            _reset_after_fork()
            if (built and (out is None or out._m is not built[0])
                    and (out is None or out._fork_error is None)
                    and self._fork_error is None):
                _lib.stanli_model_free(built[0])
            raise
        return out

    def _after_fork_in_child(self):
        # Runs once in the child of a fork, where only the forking thread
        # is alive. A thread that was inside a call on this Model, the
        # forking thread included, may have left the native model half
        # changed, so the child marks the Model unusable and never frees
        # its handle. The child always gets a fresh lock. A call that the
        # forking thread was making still unwinds, because its with
        # statement releases the old lock object that it holds.
        try:
            lock = self._lock
            in_use = lock.depth > 0 or self._in_native_call
            if not in_use:
                # A thread may hold the lock without the count, for
                # example one that took lock._rlock directly.
                if lock._rlock.acquire(blocking=False):
                    lock._rlock.release()
                else:
                    in_use = True
        except Exception:  # noqa: BLE001 - unknown state counts as in use
            in_use = True
        self._lock = _ModelLock()
        if in_use:
            self._fork_error = _FORK_ERROR
            self._m = None

    @property
    def _handle(self):
        _check_not_forked(self)
        m = getattr(self, "_m", None)
        if not m:
            raise RuntimeError("stanli model handle is no longer valid")
        return m

    def __reduce__(self):
        raise TypeError(
            "stanli models cannot be copied or pickled; build another with "
            "Model(...)")

    @property
    def parallel_blas(self):
        """Whether this model's accelerated dense operations may use
        Accelerate's own threads (results can then differ by rounding)."""
        return self._parallel_blas

    @property
    def threads_per_chain(self):
        """Threads per chain that the model was built for, or "auto"."""
        return self._threads_per_chain

    @property
    @_one_call_at_a_time
    def reduce_sum_count(self):
        """Number of retained native parallel reductions in the prepared program."""
        return _lib.stanli_reduce_sum_count(self._handle)

    @property
    @_one_call_at_a_time
    def reduce_sum_fallbacks(self):
        """Reasons why lowering ran a reduce_sum serially."""
        m = self._handle
        return [_lib.stanli_reduce_sum_fallback(m, i).decode()
                for i in range(_lib.stanli_n_reduce_sum_fallbacks(m))]

    @contextlib.contextmanager
    def _for_run(self, seed, *, show_messages=True):
        """Yield an immutable Model built for ``seed``.

        When transformed data does not draw from the RNG or ``seed`` matches
        this model's seed, yields ``self``. Otherwise constructs an ephemeral
        Model for ``seed`` and closes it on exit, leaving ``self`` untouched.
        Re-seeding a whitened transformed-data-RNG model raises ``ValueError``
        so the whitening factor is never applied to different transformed data.
        """
        handle = self._handle
        has_td_rng = (self._has_td_rng if hasattr(self, "_has_td_rng")
                      else bool(_lib.stanli_transformed_data_rng(handle)))
        if seed == self._seed or not has_td_rng:
            yield self
            return
        if self._whitening is not None:
            raise ValueError(
                "cannot run a whitened Model with a different seed when "
                "transformed data draws from an RNG: the whitening factor "
                f"was fit to seed={self._seed}, got seed={seed}. Build a new "
                "Model with the desired seed and whiten it instead.")
        m = _construct_handle(
            self._mir, self._data_json, seed, self._threads_per_chain,
            allow_interpreter=self._allow_interpreter,
            parallel_write_array=self._parallel_write_array,
            parallel_blas=self._parallel_blas,
            show_messages=show_messages,
            owner=self,
        )
        temp = None
        try:
            _check_not_forked(self)
            temp = Model._from_handle(
                m,
                allow_interpreter=self._allow_interpreter,
                parallel_write_array=self._parallel_write_array,
                parallel_blas=self._parallel_blas,
                label=self._label,
                mir=self._mir,
                has_messages=self._has_messages,
                data_json=self._data_json,
                data_path=self._data_path,
                data_empty=self._data_empty,
                whitening=None,
                seed=seed,
                threads_per_chain=self._threads_per_chain,
                has_td_rng=True,
            )
        except BaseException:
            _reset_after_fork()
            if self._fork_error is None:
                _lib.stanli_model_free(m)
            raise
        try:
            with self._native_call():
                yield temp
        finally:
            temp.close()

    def close(self):
        """Free the native model now. Later native calls raise.

        Closing again does nothing. On a Model that the child of a fork
        marked unusable, closing does nothing either: the child never frees
        that native model.
        """
        _reset_after_fork()
        if self._fork_error is not None:
            return
        with self._lock:
            if self._fork_error is not None:
                return
            if self._in_native_call:
                raise RuntimeError(
                    "Model cannot be closed while a native call is active")
            m, self._m = self._m, None
            if m:
                _lib.stanli_model_free(m)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False

    def __del__(self):
        # Never takes a lock. In a process that a fork created and that has
        # not reset its Models yet, a thread that the child does not have
        # may have been using this Model, so the child leaks the native
        # model rather than free state that may be torn.
        try:
            if self._fork_error is not None or os.getpid() != _LAST_PID:
                return
        except Exception:  # noqa: BLE001 - e.g. at interpreter shutdown
            return
        m = getattr(self, "_m", None)
        if m:
            self._m = None
            _lib.stanli_model_free(m)

    @_one_call_at_a_time
    def log_prob_grad(self, q):
        """log density (jacobian included) and gradient at unconstrained q."""
        n = self.n_unconstrained
        if not (isinstance(q, np.ndarray) and q.dtype == np.float64
                and q.flags.c_contiguous and q.flags.aligned):
            q = _as_aligned_f64(q)
        if q.size != n:
            raise ValueError(f"q has {q.size} elements, model has "
                             f"{n} unconstrained parameters")
        m = self._m
        if not m:
            raise RuntimeError("stanli model handle is no longer valid")
        lp = self._lp_buf
        lp_ptr = self._lp_ptr
        grad = np.empty(n)
        err = self._err_buf
        if n > 0:
            grad_ptr = _byref(_c_double_from_buffer(grad))
            q_ptr = (_byref(_c_double_from_buffer(q))
                     if q.flags.writeable else _dptr(q))
        else:
            grad_ptr = None
            q_ptr = None
        if self._has_messages:
            with self._guard, self._guard_output:
                status = _lib.stanli_grad_err(
                    m, q_ptr, lp_ptr, grad_ptr, err, len(err))
        else:
            with self._guard:
                status = _lib.stanli_grad_err(
                    m, q_ptr, lp_ptr, grad_ptr, err, len(err))
        if status != 0:
            # The gradient buffer is uninitialized on failure; never let a
            # caller see it.
            raise RuntimeError(f"{_EVAL_FAILURE[status]}: "
                               f"{err.value.decode(errors='replace')}")
        return lp.value, grad

    @_one_call_at_a_time
    def log_prob_batch(self, q, *, jacobian=True, n_threads=1):
        """Log density at each row of an (N, n_unconstrained) array q."""
        jacobian = _bool_arg("jacobian", jacobian)
        n_threads = _bounded_c_int("n_threads", n_threads, minimum=1)
        q = _as_aligned_f64(q)
        n = self.n_unconstrained
        if q.ndim != 2 or q.shape[1] != n:
            raise ValueError(
                f"q must have shape (N, {n}), got {q.shape}")
        m = self._m
        if not m:
            raise RuntimeError("stanli model handle is no longer valid")
        n_draws = q.shape[0]
        lp = np.empty(n_draws, dtype=np.float64)
        if n_draws == 0:
            return lp
        q_ptr = _dptr(q) if n > 0 else None
        lp_ptr = _byref(_c_double_from_buffer(lp))
        err = self._err_buf
        try:
            self._in_native_call = True
            if self._has_messages or not jacobian:
                with self._guard_output:
                    status = _lib.stanli_log_prob_batch(
                        m, q_ptr, n_draws, int(jacobian), n_threads,
                        lp_ptr, None, err, len(err))
            else:
                status = _lib.stanli_log_prob_batch(
                    m, q_ptr, n_draws, int(jacobian), n_threads,
                    lp_ptr, None, err, len(err))
        finally:
            self._in_native_call = False
        if status != 0:
            raise RuntimeError(f"{_EVAL_FAILURE[status]}: "
                               f"{err.value.decode(errors='replace')}")
        return lp

    @_one_call_at_a_time
    def log_prob_hessian(self, q):
        """log density, gradient and Hessian at unconstrained q.

        The density is that of `log_prob_grad`. The Hessian has shape (n, n)
        and is symmetric: Stan's finite-difference Hessian of the gradient,
        which costs 1 + 2n gradient evaluations. It is the routine Stan's Laplace
        approximation uses, so the error is that of a finite difference.
        """
        q = _as_aligned_f64(q)
        n = self.n_unconstrained
        if q.size != n:
            raise ValueError(f"q has {q.size} elements, model has "
                             f"{n} unconstrained parameters")
        lp = ctypes.c_double()
        grad = np.empty(n)
        hess = np.empty((n, n))
        err = ctypes.create_string_buffer(4096)
        rc = self._run_native(lambda m, run: _lib.stanli_hessian_with_poll(
            m, _dptr(q), ctypes.byref(lp), _dptr(grad), _dptr(hess),
            run.poll, None, ctypes.byref(run.interrupted), err, len(err)))
        if rc != 0:
            raise RuntimeError("Hessian evaluation failed at this point: "
                               + err.value.decode(errors="replace"))
        return lp.value, grad, hess

    @_one_call_at_a_time
    def unconstrain(self, values):
        """Starting values on the CONSTRAINED scale, as the free vector.

        `values` is a dict of parameter name to value, or a JSON string in
        CmdStan's data format. Every declared parameter must appear, at its
        declared size; a missing, unknown, wrong-length, or out-of-support
        value raises naming the parameter.

        Each value has its declared shape: a numpy array of that shape, or
        lists nested first index outermost. Extents of 1 may be added or left
        out, so a float works for `vector[1]` and `[x]` for a `real`. A flat
        list for a matrix, or a transposed one, raises. A zero-size parameter
        may be left out or given any empty array, such as `np.zeros((0, 3))`.

        The result is what `sample(inits=...)`, `optimize(init=...)`, and
        `log_prob_grad` all take, so unconstraining is a step you do once per
        starting point rather than a second kind of argument on every call.
        """
        # The same shapes data accepts: a dict, a path, or JSON text.
        document = _data_to_json(values).encode()
        q = np.empty(self.n_unconstrained)
        err = ctypes.create_string_buffer(4096)
        rc = self._run_native(lambda m, _run: _lib.stanli_unconstrain_inits(
            m, document, _dptr(q), err, len(err)))
        if rc != 0:
            raise ValueError(err.value.decode())
        return q

    @_one_call_at_a_time
    def _unconstrained_layout(self):
        """[(parameter name, unconstrained entries)] in vector order.

        Empty for a whitened model, whose vector is not in the declared
        parameters' terms.
        """
        return [(_lib.stanli_param_block_name(self._handle, i).decode(),
                 _lib.stanli_param_block_size(self._handle, i))
                for i in range(_lib.stanli_n_param_blocks(self._handle))]

    def _column_names(self):
        """The CSV columns of a draw: the row every entry point writes."""
        return self._output_schema()[0]

    def _output_schema(self):
        """(column names, declared variables) of a draw, as new objects.

        The runtime's output shapes cannot change for an immutable handle, so
        they are read once per Model. The cache holds only tuples, and each
        call builds a fresh list and dict, so a Fit that keeps or changes what
        it was given cannot change the next call's answer.
        """
        self._handle  # Raises on a closed Model or in a forked child.
        cached = getattr(self, "_output_columns", None)
        if cached is None:
            shapes = tuple(self._column_shapes(_OUTPUT_COLUMNS))
            cached = (shapes, tuple(_variable_columns(shapes)))
            self._output_columns = cached
        shapes, names = cached
        return list(names), _variables_from_shapes(shapes)

    def _column_shapes(self, which):
        """The runtime's (CmdStan name, dims) for one set of columns."""
        m = self._handle
        shapes = []
        for i in range(_lib.stanli_n_variables(m, which)):
            dims = tuple(_lib.stanli_variable_dim(m, which, i, k) for k in
                         range(_lib.stanli_variable_n_dims(m, which, i)))
            shapes.append((_lib.stanli_variable_name(m, which, i).decode(),
                           dims))
        return shapes

    @_one_call_at_a_time
    def parameter_annotations(self):
        """The declaration annotations on each parameter.

        A {name: [annotation, ...]} of the parameters that carry at least
        one, in source order and without the `@`: `@latent vector[J] a;`
        gives {"a": ["latent"]}. Transformed parameters and generated
        quantities are not listed; an annotation on one has no effect.
        """
        m = self._handle
        found = {}
        for i in range(_lib.stanli_n_variables(m, _CONSTRAINED_COLUMNS)):
            count = _lib.stanli_variable_n_annotations(
                m, _CONSTRAINED_COLUMNS, i)
            if count:
                name = _lib.stanli_variable_name(
                    m, _CONSTRAINED_COLUMNS, i).decode()
                found[name] = [
                    _lib.stanli_variable_annotation(
                        m, _CONSTRAINED_COLUMNS, i, k).decode()
                    for k in range(count)]
        return found

    def _service_fit(self, names, variables, out, stats, seed, *, algorithm,
                     sampler_columns, sampling_seconds, thin=1, mode=None,
                     mean=None):
        """The Fit of a service other than NUTS: no metric, no warmup."""
        fit = Fit(names, out, stats, 0, seed, metric=None, thin=thin,
                  delta=None, threads_per_chain=self.threads_per_chain,
                  variables=variables, algorithm=algorithm,
                  sampler_columns=sampler_columns, mode=mode, mean=mean)
        seconds = np.asarray(sampling_seconds, dtype=np.float64)
        fit.warmup_seconds = np.zeros(seconds.shape, dtype=np.float64)
        fit.sampling_seconds = seconds
        return fit

    @_one_call_at_a_time
    def optimize(self, *, seed=None, iter=2000, jacobian=False, init=None,
                 init_radius=2.0, show_messages=True):
        """The mode by L-BFGS -- the same optimizer CmdStan's `optimize` runs.

        Returns an OptimizeResult: a {name: float} of every CSV column at
        the mode, matching one draw of what `sample()` returns, with the
        unconstrained point and lp attached. `.unconstrained` is what
        `sample(inits=...)` takes.

        `jacobian=False` (the default, matching CmdStan and cmdstanpy)
        leaves out the Jacobian of the change of variables and returns
        the penalized maximum likelihood. `jacobian=True` returns the
        posterior mode of the unconstrained parameters, the point that
        Laplace and Pathfinder start from. The two differ for any
        constrained parameter. The first `jacobian=False` call compiles
        the model's log density again without the Jacobian terms, once
        per model, when the model has any.
        """
        show_messages = _bool_arg("show_messages", show_messages)
        resolved_seed = _resolve_seed(seed)
        opts, err = _init_checked_opts(
            _OptimizeOpts, _lib.stanli_optimize_opts_init,
            _lib.stanli_optimize_opts_check,
            seed=resolved_seed,
            iter=_int_arg("iter", iter),
            jacobian=int(bool(jacobian)),
            init_radius=_real_arg("init_radius", init_radius))
        if init is not None:
            _reject_named_start("init", init)
        with self._for_run(opts.seed, show_messages=show_messages) as target:
            init_arr, names, variables = target._prepare_service(
                opts, inits=init)
            q = np.empty(target.n_unconstrained)
            vals = np.empty(len(names))
            lp = ctypes.c_double()
            target._run_service(
                "optimize", err,
                lambda m, run: _lib.stanli_optimize_with_poll(
                    m, _byref(opts), _dptr(q), _dptr(vals), _byref(lp),
                    run.poll, None, _byref(run.interrupted), err, len(err)),
                init_arr=init_arr, show_messages=show_messages)
        out = OptimizeResult({n: vals[i] for i, n in enumerate(names)},
                             variables)
        out.unconstrained = q
        out.lp = lp.value
        out.seed = resolved_seed
        out.jacobian = bool(jacobian)
        return out

    def _sample_fixed_param(self, given, *, chains, seed, warmup, samples,
                            delta, max_depth, thin, save_warmup, inits,
                            init_radius, parallel_chains, refresh,
                            show_messages, pathfinder_init, continue_from,
                            chain_id):
        """Validate and dispatch sample(fixed_param=True)."""
        _bool_arg("save_warmup", save_warmup)
        if continue_from is not None:
            raise ValueError(
                "continue_from does not apply with fixed_param=True")
        if pathfinder_init is not None:
            raise ValueError(
                "pathfinder_init does not apply with fixed_param=True")
        warmup = _int_arg("warmup", warmup)
        delta = _real_arg("delta", delta)
        max_depth = _int_arg("max_depth", max_depth)
        if parallel_chains is not None:
            if _int_arg("parallel_chains", parallel_chains) < 1:
                raise ValueError("parallel_chains must be an integer >= 1")
        # warmup=0 is CmdStan's idiom for a run without warmup, so it
        # passes alongside the default.
        if any(_non_default(given[name], _SAMPLE_DEFAULTS[name])
               and not (name == "warmup" and warmup == 0)
               for name in _NUTS_ONLY):
            raise ValueError(
                "warmup, delta, max_depth, metric, inv_metric, step_size, "
                "adapt_engaged, adapt_metric and save_warmup do not apply "
                "with fixed_param=True")
        resolved_seed = _resolve_seed(seed)
        return self.fixed_param(
            chains=chains, seed=resolved_seed, samples=samples, thin=thin,
            inits=inits, init_radius=init_radius, chain_id=chain_id,
            refresh=refresh, show_messages=show_messages)

    def _prepare_sample_inits(self, opts, err, inits, pathfinder_init,
                              show_messages):
        """Populate opts.inits from Pathfinder or user values; keep buffer."""
        if inits is not None and pathfinder_init is not None:
            raise ValueError(
                "inits and pathfinder_init are mutually exclusive")
        if pathfinder_init is not None:
            pf = _pathfinder_init_options(pathfinder_init)
            init_arr = np.empty((opts.chains, self.n_unconstrained))
            rc = self._run_native(
                lambda m, run: _lib.stanli_pathfinder_inits_with_poll(
                    m, opts.seed, opts.chain_id, opts.chains,
                    pf["num_iterations"], pf["num_elbo_draws"],
                    pf["history_size"], pf["init_radius"], _dptr(init_arr),
                    _abi.stanli_path_cb(), None, run.poll, None,
                    _byref(run.interrupted), err, len(err)),
                show_messages=show_messages)
            if rc != 0:
                raise RuntimeError(
                    f"Pathfinder initialization failed: {err.value.decode()}")
            opts.inits = _dptr(init_arr)
            return init_arr
        if inits is not None:
            init_arr, init_ptr = self._prepare_inits(
                inits, opts.chains, name="inits")
            if init_ptr is not None:
                opts.inits = init_ptr
            return init_arr
        return None

    def _prepare_metric_opts(self, chains, metric, step_size_value,
                             adapt_engaged, adapt_metric, inv_metric):
        """Initialize _MetricOpts and allocate adapted/input metric buffers."""
        metric_opts = _MetricOpts()
        _lib.stanli_metric_opts_init(_byref(metric_opts))
        metric_opts.metric = _METRICS[metric]
        metric_opts.step_size = step_size_value
        metric_opts.adapt_engaged = 1 if adapt_engaged else 0
        metric_opts.adapt_metric = 1 if adapt_metric else 0
        inv_metric_arr = None
        if inv_metric is not None:
            inv_metric_arr = _inv_metric_buffer(
                inv_metric, metric, chains, self.n_unconstrained)
            metric_opts.inv_metric = _dptr(inv_metric_arr)
        adapted_step = np.full(chains, np.nan)
        metric_opts.adapted_step_size = _dptr(adapted_step)
        adapted_inv = None
        if metric != "unit_e":
            width = self.n_unconstrained * (
                self.n_unconstrained if metric == "dense_e" else 1)
            adapted_inv = np.full((chains, width), np.nan)
            metric_opts.adapted_inv_metric = _dptr(adapted_inv)
        return metric_opts, inv_metric_arr, adapted_step, adapted_inv

    def _prepare_resume_buffers(self, opts, resume_in):
        """Bind resume input/output buffers on opts and keep them alive."""
        pinned = None
        if resume_in is not None:
            resume_bufs = [(ctypes.c_char * len(r)).from_buffer_copy(r)
                           for r in resume_in]
            resume_ptrs = (ctypes.c_void_p * opts.chains)(
                *[ctypes.addressof(b) for b in resume_bufs])
            resume_lens = (ctypes.c_size_t * opts.chains)(
                *[len(r) for r in resume_in])
            opts.resume_in = resume_ptrs
            opts.resume_in_len = resume_lens
            pinned = (resume_bufs, resume_ptrs, resume_lens)
        record_size = _lib.stanli_resume_size(self._handle)
        resume_out = (ctypes.c_char * (opts.chains * record_size))()
        opts.resume_out = ctypes.addressof(resume_out)
        return pinned, record_size, resume_out

    @_one_call_at_a_time
    def sample(self, *, chains=4, seed=None, warmup=1000, samples=1000,
               delta=0.8, max_depth=10, thin=1, save_warmup=False,
               inits=None, init_radius=2.0, pathfinder_init=None,
               parallel_chains=None, refresh=100, show_messages=True,
               metric="diag_e", inv_metric=None, step_size=None,
               adapt_engaged=None, adapt_metric=True, continue_from=None,
               fixed_param=False, chain_id=1):
        """NUTS draws as a Fit.

        Four chains by default, because R-hat needs more than one and a
        single-chain run cannot be checked for convergence at all. Chain c
        uses CmdStan's stream for (seed, chain id c+1), so a matched seed
        means a matched stream per chain.

        Generated quantities consume that live stream between saved draws,
        including saved warmup; thinned-away transitions do not run them.
        Numerical differences between model implementations can still change
        trajectories. A generated-quantity domain error fills its output row
        with NaN and sampling continues with the already advanced RNG.

        `inits` is on the UNCONSTRAINED scale: one vector shared by every
        chain, or one row per chain. Start from constrained values by
        passing them through `unconstrain()` first -- one scale here means
        one contract for what a start is. `init_radius=0` starts every
        chain at the origin, which is CmdStan's `init=0`.

        `pathfinder_init={}` instead fits one single-path Pathfinder
        approximation and draws one unconstrained start per chain from it.
        The mapping can override `num_iterations` (1000), `num_elbo_draws`
        (25), `history_size` (5), and Pathfinder's own `init_radius` (2).
        It uses this call's seed and is mutually exclusive with `inits`.
        Single-path Pathfinder does not perform PSIS resampling.

        `parallel_chains` defaults to running every chain at once, capped
        at the machine's cores. Threading changes nothing about the
        answer -- the draws are byte-identical to a sequential run,
        because each chain has its own executor and its own RNG stream --
        so it is on by default. A build without thread support clamps it
        to 1 (see ``thread_safe()``).

        Sampling uses the `threads_per_chain` that the model was built with.
        Each active chain can use this many threads, including its sampling
        thread, so a run uses up to `parallel_chains * threads_per_chain`
        threads. To use another count, build the model with
        `Model(..., threads_per_chain=N)`.

        `metric` is "diag_e" (the default), "dense_e" or "unit_e", as in
        CmdStan. `inv_metric` is the starting inverse metric: shape (n,) for
        "diag_e" or (n, n) for "dense_e" with n the number of unconstrained
        parameters, shared by every chain, or with a leading chain axis, or a
        list of one array per chain such as `fit.inv_metric`. None starts from
        the identity. "unit_e" takes none. `step_size` is the initial step
        size (default 1). `adapt_engaged=False` runs no adaptation, so the
        metric and step size stay as given. The default, None, means True
        unless `warmup=0`, which then runs at exactly `step_size`; an explicit
        `adapt_engaged=True` with `warmup=0` is an error, as in CmdStan. With
        warmup under 150 Stan does not adapt the metric and a supplied one is
        kept, as in CmdStan. `adapt_metric=False` with `adapt_engaged=True` adapts only the step
        size and keeps `inv_metric` (the identity if None) unchanged; it has
        no effect with "unit_e" or `adapt_engaged=False`.

        The Fit reports `metric`, `step_size` (one per chain) and
        `inv_metric` (a list with one array per chain, None for "unit_e"):
        what each chain holds after warmup. A pilot fit's `inv_metric` and
        mean `step_size` can start a later fit with `warmup=0` and
        `adapt_engaged=False`.

        `refresh` is the number of transitions between CmdStan-shaped
        progress updates. The default is 100; zero disables the automatic
        progress, timing, and sampler-problem summaries. The sampler's own
        notices (a rejected proposal, too few warmup iterations to adapt) print
        whatever `refresh` is, as in CmdStan. `show_messages=False` drops them,
        and with them anything the model itself prints. Reporting only observes
        the run and does not change draws, sampler statistics, or RNG streams.

        `continue_from=fit` runs `samples` more transitions of each of the
        fit's chains, starting where they stopped with their own step size,
        inverse metric and random stream, and no warmup or adaptation. It
        returns a new Fit with the new draws and sampler statistics appended
        to the old ones per chain; `fit` itself is unchanged. The result is
        the run a single call with the summed `samples` would have made,
        bitwise, generated quantities included, when the model has the same
        `threads_per_chain` as the run that made the fit. Only `samples`,
        `refresh`, `show_messages` and `parallel_chains` can be given with
        it; the other settings come from the fit. The model and data must be
        the ones that made the fit.

        Columns are every column CmdStan's CSV would carry -- constrained
        parameters, transformed parameters, generated quantities, with RNG
        draws streamed per chain -- for models with a generate_quantities
        section, and the constrained parameters otherwise.
        """
        fixed_param = _bool_arg("fixed_param", fixed_param)
        show_messages = _bool_arg("show_messages", show_messages)
        if adapt_engaged is not None and not isinstance(
                adapt_engaged, (bool, np.bool_)):
            raise TypeError("adapt_engaged must be a bool or None")
        adapt_metric = _bool_arg("adapt_metric", adapt_metric)
        if metric not in _METRICS:
            raise ValueError(
                f"metric must be one of {', '.join(_METRICS)}, got {metric!r}")
        step_size_value = _check_step_size(step_size)
        if fixed_param:
            return self._sample_fixed_param(
                locals(), chains=chains, seed=seed, warmup=warmup,
                samples=samples, delta=delta, max_depth=max_depth, thin=thin,
                save_warmup=save_warmup, inits=inits, init_radius=init_radius,
                parallel_chains=parallel_chains, refresh=refresh,
                show_messages=show_messages,
                pathfinder_init=pathfinder_init, continue_from=continue_from,
                chain_id=chain_id)
        resume_in = None
        if continue_from is not None:
            resume_in = _continue_settings(continue_from, locals())
            chains, seed = continue_from.n_chains, continue_from.seed
            warmup = 0
            thin, delta = continue_from.thin, continue_from.delta
            max_depth, metric = continue_from.max_depth, continue_from.metric
            if metric != "unit_e":
                inv_metric = continue_from.inv_metric
            adapt_engaged = False
        threads_per_chain = self.threads_per_chain
        seed = _resolve_seed(seed)
        if inits is not None:
            _reject_named_start("inits", inits)
        refresh = _bounded_c_int("refresh", refresh, minimum=0)
        chains_val = _int_arg("chains", chains)
        warmup_val = _int_arg("warmup", warmup)
        if adapt_engaged is None:
            adapt_engaged = warmup_val != 0
        if parallel_chains is None:
            parallel_chains = min(max(chains_val, 1), os.cpu_count() or 1)
        parallel_chains = _int_arg("parallel_chains", parallel_chains)
        if parallel_chains < 1:
            raise ValueError("parallel_chains must be an integer >= 1")
        opts, err = _init_checked_opts(
            _SampleOpts, _lib.stanli_sample_opts_init,
            _lib.stanli_sample_opts_check,
            seed=seed,
            chain_id=_int_arg("chain_id", chain_id),
            chains=chains_val,
            warmup=warmup_val,
            samples=_int_arg("samples", samples),
            thin=_int_arg("thin", thin),
            delta=_real_arg("delta", delta),
            max_depth=_int_arg("max_depth", max_depth),
            save_warmup=1 if save_warmup else 0,
            init_radius=_real_arg("init_radius", init_radius),
            num_threads=parallel_chains)
        with self._for_run(seed, show_messages=show_messages) as target:
            # Held until stanli_sample_multi_metric returns: opts borrows them.
            init_arr = target._prepare_sample_inits(
                opts, err, inits, pathfinder_init, show_messages)
            metric_opts, inv_metric_arr, adapted_step, adapted_inv = (
                target._prepare_metric_opts(
                    opts.chains, metric, step_size_value,
                    adapt_engaged, adapt_metric, inv_metric))
            resume_pinned, record_size, resume_out = target._prepare_resume_buffers(
                opts, resume_in)

            n_stored = _lib.stanli_n_stored_draws(_byref(opts))
            stats = np.empty((opts.chains, n_stored, _N_SAMPLER_COLS))
            names, variables = target._output_schema()
            out = np.empty((opts.chains, n_stored, len(names)))
            reports = (_SampleReport * opts.chains)()

            def progress(chain_id, iteration, total, is_warmup, n_divergent,
                         n_max_treedepth, _user):
                _flush_messages(show_messages)
                _print_sample_progress(chain_id, iteration, total, is_warmup,
                                       n_divergent, n_max_treedepth,
                                       opts.max_depth)

            def run_sampler(m, run):
                # Keep the callback object in this frame until the sampler returns;
                # ctypes does not accept None for a CFUNCTYPE argtype.
                progress_cb = (_SampleProgressCallback(run.guarded(progress))
                               if refresh else _SampleProgressCallback())
                return _lib.stanli_sample_multi_metric(
                    m, _byref(opts), _byref(metric_opts), refresh, None,
                    _dptr(stats), _dptr(out), progress_cb, None, run.poll, None,
                    _byref(run.interrupted), reports, err, len(err))

            try:
                failed = target._run_native(run_sampler, show_messages=show_messages)
            finally:
                del init_arr, inv_metric_arr, resume_pinned
            n = target.n_unconstrained
        if failed < 0:
            raise RuntimeError(err.value.decode())
        if failed:
            raise RuntimeError(
                f"{failed} of {opts.chains} chains failed; first: "
                f"{err.value.decode()}")

        first_chain = opts.chain_id if opts.chain_id > 0 else 1
        fit_inv_metric = None
        if adapted_inv is not None:
            shape = (n, n) if metric == "dense_e" else (n,)
            fit_inv_metric = [row.reshape(shape).copy() for row in adapted_inv]
        records = [resume_out.raw[c * record_size:(c + 1) * record_size]
                   for c in range(opts.chains)]
        fit = Fit(names, out, stats, opts.max_depth, seed, reports,
                  metric=metric, step_size=adapted_step,
                  inv_metric=fit_inv_metric, thin=opts.thin,
                  delta=opts.delta, resume=records,
                  threads_per_chain=threads_per_chain, variables=variables,
                  warmup_draws=((opts.warmup + opts.thin - 1) // opts.thin
                                if opts.save_warmup else 0))
        if refresh:
            _print_sample_reports(reports, first_chain,
                                  _sampling_warnings(opts, reports, stats))
        if continue_from is not None:
            return _continued_fit(continue_from, fit)
        return fit

    @_one_call_at_a_time
    def fixed_param(self, *, chains=4, seed=None, samples=1000, thin=1,
                    inits=None, init_radius=2.0, chain_id=1,
                    refresh=0, show_messages=True):
        """Fixed-parameter sampling: Stan's ``fixed_param`` service.

        Parameters stay at each chain's starting point and only generated
        quantities are drawn. Works on parameter-free models (models with
        only ``generated quantities``) as well as parameterized models.

        ``inits`` is on the unconstrained scale: one vector shared by every
        chain, or one row per chain. ``init_radius=0`` starts at the origin.
        Returns a ``Fit`` with ``algorithm="fixed_param"`` and sampler
        columns ``("lp__", "accept_stat__")`` (both zero by definition).
        """
        show_messages = _bool_arg("show_messages", show_messages)
        refresh = _bounded_c_int("refresh", refresh, minimum=0)
        resolved_seed = _resolve_seed(seed)
        if inits is not None:
            _reject_named_start("inits", inits)

        opts, err = _init_checked_opts(
            _FixedParamOpts, _lib.stanli_fixed_param_opts_init,
            _lib.stanli_fixed_param_opts_check,
            seed=resolved_seed,
            chains=_int_arg("chains", chains),
            chain_id=_int_arg("chain_id", chain_id),
            samples=_int_arg("samples", samples),
            thin=_int_arg("thin", thin),
            init_radius=_real_arg("init_radius", init_radius),
            refresh=refresh)
        with self._for_run(resolved_seed, show_messages=show_messages) as target:
            init_arr, names, variables = target._prepare_service(
                opts, inits=inits, chains=opts.chains, name="inits",
                field="inits")
            n_draws = int(_lib.stanli_fixed_param_n_draws(_byref(opts)))
            out = np.empty((opts.chains, n_draws, len(names)), dtype=np.float64)
            seconds = np.zeros(opts.chains, dtype=np.float64)
            target._run_service(
                "fixed_param", err,
                lambda m, run: _lib.stanli_fixed_param(
                    m, _byref(opts), _dptr(out), _dptr(seconds), run.log_cb,
                    None, run.poll, None, _byref(run.interrupted), err, len(err)),
                init_arr=init_arr, verbose=opts.refresh > 0,
                show_messages=show_messages)

        stats = np.zeros((opts.chains, n_draws, 2), dtype=np.float64)
        return self._service_fit(
            names, variables, out, stats, resolved_seed,
            algorithm="fixed_param", sampler_columns=("lp__", "accept_stat__"),
            sampling_seconds=seconds, thin=opts.thin)

    @_one_call_at_a_time
    def laplace(self, *, seed=None, draws=1000, mode=None, jacobian=True,
                iter=2000, init=None, init_radius=2.0, calculate_lp=True,
                refresh=0, show_messages=True):
        """Draws from a Laplace approximation at a posterior mode.

        Runs Stan's ``laplace_sample`` service: draws from the normal
        distribution on the unconstrained scale centered at ``mode`` with
        covariance equal to the inverse of the negative Hessian there.

        ``mode`` may be an ``OptimizeResult`` from ``optimize()``, a 1-D
        real sequence of unconstrained parameter values, or ``None`` (the
        default), which runs ``optimize(seed=..., iter=iter,
        jacobian=jacobian, init=init, init_radius=init_radius,
        show_messages=show_messages)`` first.

        ``jacobian=True`` (the default, matching CmdStan) expands the
        posterior density of the unconstrained parameters including the
        change-of-variables Jacobian. If an ``OptimizeResult`` is passed,
        its ``jacobian`` setting must match.

        When ``calculate_lp=False``, the target log density is not evaluated
        at each draw and ``fit["lp__"]`` is ``NaN`` while ``fit["lp_approx__"]``
        still holds the Gaussian approximation log density.

        Returns a ``Fit`` with one chain of ``draws`` draws,
        ``algorithm="laplace"``, sampler columns ``("lp__", "lp_approx__")``,
        and ``fit.mode`` holding the unconstrained mode vector.
        """
        jacobian = _bool_arg("jacobian", jacobian)
        calculate_lp = _bool_arg("calculate_lp", calculate_lp)
        show_messages = _bool_arg("show_messages", show_messages)
        refresh = _bounded_c_int("refresh", refresh, minimum=0)
        resolved_seed = _resolve_seed(seed)

        opts, err = _init_checked_opts(
            _LaplaceOpts, _lib.stanli_laplace_opts_init,
            _lib.stanli_laplace_opts_check,
            seed=resolved_seed,
            draws=_int_arg("draws", draws),
            jacobian=1 if jacobian else 0,
            calculate_lp=1 if calculate_lp else 0,
            refresh=refresh)

        with self._for_run(resolved_seed, show_messages=show_messages) as target:
            if mode is None:
                mode = target.optimize(seed=resolved_seed, iter=iter,
                                       jacobian=jacobian, init=init,
                                       init_radius=init_radius,
                                       show_messages=show_messages)
            if isinstance(mode, OptimizeResult):
                if mode.jacobian is not None and bool(mode.jacobian) != jacobian:
                    raise ValueError(
                        f"mode was found with jacobian={mode.jacobian}; pass "
                        f"the same jacobian to laplace()")
                raw_mode = mode.unconstrained
            else:
                _reject_named_start("mode", mode)
                raw_mode = mode
            q_mode = target._unconstrained_vector(
                raw_mode, "mode", finite=True,
                msg_prefix=(f"mode must be an OptimizeResult or "
                            f"({target.n_unconstrained},) finite unconstrained "
                            f"values"))

            names, variables = target._output_schema()
            out = np.empty((1, opts.draws, len(names)), dtype=np.float64)
            lp = np.empty(opts.draws, dtype=np.float64)
            lp_approx = np.empty(opts.draws, dtype=np.float64)
            elapsed = target._run_service(
                "laplace", err,
                lambda m, run: _lib.stanli_laplace_sample(
                    m, _byref(opts), _dptr(q_mode), _dptr(out), _dptr(lp),
                    _dptr(lp_approx), run.log_cb, None, run.poll, None,
                    _byref(run.interrupted), err, len(err)),
                verbose=opts.refresh > 0, show_messages=show_messages)

        stats = np.stack([lp, lp_approx], axis=-1)[None, :, :]
        return self._service_fit(
            names, variables, out, stats, resolved_seed, algorithm="laplace",
            sampler_columns=("lp__", "lp_approx__"),
            sampling_seconds=[elapsed], mode=q_mode.copy())

    @_one_call_at_a_time
    def pathfinder(self, *, seed=None, num_paths=1, draws=1000,
                   max_lbfgs_iters=1000, num_elbo_draws=25, history_size=5,
                   init_alpha=0.001, tol_obj=1e-12, tol_rel_obj=1e4,
                   tol_grad=1e-8, tol_rel_grad=1e7, tol_param=1e-8,
                   calculate_lp=True, init=None, init_radius=2.0,
                   chain_id=1, refresh=0, show_messages=True):
        """Single-path Pathfinder variational inference.

        Runs Stan's ``pathfinder_lbfgs_single`` service. Multi-path
        Pathfinder is not available in this version because Stan 2.40's
        multi-path service reads past the end of an array while resampling;
        ``num_paths`` must be 1.

        When ``calculate_lp=False``, target log density evaluation is skipped
        for draws beyond the ``num_elbo_draws`` ELBO draws (leaving those
        entries of ``fit["lp__"]`` as ``NaN``), while ``fit["lp_approx__"]``
        and ``fit["path__"]`` remain populated for every draw.

        Returns a ``Fit`` with one chain of draws, ``algorithm="pathfinder"``,
        and sampler columns ``("lp__", "lp_approx__", "path__")``.
        """
        calculate_lp = _bool_arg("calculate_lp", calculate_lp)
        show_messages = _bool_arg("show_messages", show_messages)
        refresh = _bounded_c_int("refresh", refresh, minimum=0)
        resolved_seed = _resolve_seed(seed)
        if init is not None:
            _reject_named_start("init", init)

        num_draws = _int_arg("draws", draws)
        opts, err = _init_checked_opts(
            _PathfinderOpts, _lib.stanli_pathfinder_opts_init,
            _lib.stanli_pathfinder_opts_check,
            seed=resolved_seed,
            chain_id=_int_arg("chain_id", chain_id),
            num_paths=_int_arg("num_paths", num_paths),
            num_draws=num_draws,
            num_psis_draws=num_draws,
            num_elbo_draws=_int_arg("num_elbo_draws", num_elbo_draws),
            max_lbfgs_iters=_int_arg("max_lbfgs_iters", max_lbfgs_iters),
            history_size=_int_arg("history_size", history_size),
            init_alpha=_real_arg("init_alpha", init_alpha),
            tol_obj=_real_arg("tol_obj", tol_obj),
            tol_rel_obj=_real_arg("tol_rel_obj", tol_rel_obj),
            tol_grad=_real_arg("tol_grad", tol_grad),
            tol_rel_grad=_real_arg("tol_rel_grad", tol_rel_grad),
            tol_param=_real_arg("tol_param", tol_param),
            init_radius=_real_arg("init_radius", init_radius),
            psis_resample=1,
            calculate_lp=1 if calculate_lp else 0,
            refresh=refresh)
        if opts.num_paths != 1:
            raise ValueError(
                "multi-path Pathfinder is not available in this version: "
                "Stan 2.40's multi-path service reads past the end of an "
                "array while resampling. Use num_paths=1 for single-path "
                "Pathfinder.")
        with self._for_run(resolved_seed, show_messages=show_messages) as target:
            init_arr, names, variables = target._prepare_service(
                opts, inits=init, field="inits")
            max_draws = int(_lib.stanli_pathfinder_max_draws(_byref(opts)))
            vals = np.empty((max_draws, len(names)), dtype=np.float64)
            lp = np.empty(max_draws, dtype=np.float64)
            lp_approx = np.empty(max_draws, dtype=np.float64)
            path = np.empty(max_draws, dtype=np.float64)
            n_draws = ctypes.c_int64(0)
            elapsed = target._run_service(
                "pathfinder", err,
                lambda m, run: _lib.stanli_pathfinder(
                    m, _byref(opts), _dptr(vals), _dptr(lp), _dptr(lp_approx),
                    _dptr(path), _byref(n_draws), run.log_cb, None, run.poll,
                    None, _byref(run.interrupted), err, len(err)),
                init_arr=init_arr, verbose=opts.refresh > 0,
                show_messages=show_messages)

        k = int(n_draws.value)
        out = np.ascontiguousarray(vals[:k])[None, :, :]
        stats = np.stack([lp[:k], lp_approx[:k], path[:k]], axis=-1)[None, :, :]
        return self._service_fit(
            names, variables, out, stats, resolved_seed,
            algorithm="pathfinder",
            sampler_columns=("lp__", "lp_approx__", "path__"),
            sampling_seconds=[elapsed])

    @_one_call_at_a_time
    def variational(self, *, algorithm="meanfield", seed=None, iter=10000,
                    grad_samples=1, elbo_samples=100, eta=1.0,
                    adapt_engaged=True, adapt_iter=50, tol_rel_obj=0.01,
                    eval_elbo=100, draws=1000, init=None, init_radius=2.0,
                    chain_id=1, refresh=0, show_messages=True):
        """Automatic Differentiation Variational Inference (ADVI).

        Runs Stan's ``meanfield`` or ``fullrank`` ADVI service.

        Returns a ``Fit`` with one chain of ``draws`` draws,
        ``algorithm`` set to ``"meanfield"`` or ``"fullrank"``, sampler
        columns ``("lp__", "lp_approx__")``, and ``fit.mean`` mapping every
        output column name to its value at the variational mean.
        """
        if algorithm not in ("meanfield", "fullrank"):
            raise ValueError(
                f"algorithm must be 'meanfield' or 'fullrank', got {algorithm!r}")
        adapt_engaged = _bool_arg("adapt_engaged", adapt_engaged)
        show_messages = _bool_arg("show_messages", show_messages)
        refresh = _bounded_c_int("refresh", refresh, minimum=0)
        resolved_seed = _resolve_seed(seed)
        if init is not None:
            _reject_named_start("init", init)

        opts, err = _init_checked_opts(
            _VariationalOpts, _lib.stanli_variational_opts_init,
            _lib.stanli_variational_opts_check,
            seed=resolved_seed,
            chain_id=_int_arg("chain_id", chain_id),
            algorithm=(_ADVI_MEANFIELD if algorithm == "meanfield"
                       else _ADVI_FULLRANK),
            iter=_int_arg("iter", iter),
            grad_samples=_int_arg("grad_samples", grad_samples),
            elbo_samples=_int_arg("elbo_samples", elbo_samples),
            eta=_real_arg("eta", eta),
            adapt_engaged=1 if adapt_engaged else 0,
            adapt_iter=_int_arg("adapt_iter", adapt_iter),
            tol_rel_obj=_real_arg("tol_rel_obj", tol_rel_obj),
            eval_elbo=_int_arg("eval_elbo", eval_elbo),
            output_samples=_int_arg("draws", draws),
            init_radius=_real_arg("init_radius", init_radius))
        with self._for_run(resolved_seed, show_messages=show_messages) as target:
            init_arr, names, variables = target._prepare_service(
                opts, inits=init)
            mean_buf = np.empty(len(names), dtype=np.float64)
            out = np.empty((1, opts.output_samples, len(names)), dtype=np.float64)
            lp = np.empty(opts.output_samples, dtype=np.float64)
            lp_approx = np.empty(opts.output_samples, dtype=np.float64)
            elapsed = target._run_service(
                "variational", err,
                lambda m, run: _lib.stanli_variational(
                    m, _byref(opts), _dptr(mean_buf), _dptr(out), _dptr(lp),
                    _dptr(lp_approx), run.log_cb, None, run.poll, None,
                    _byref(run.interrupted), err, len(err)),
                init_arr=init_arr, verbose=refresh > 0,
                show_messages=show_messages)

        mean_result = OptimizeResult(
            {n: float(mean_buf[i]) for i, n in enumerate(names)}, variables)
        stats = np.stack([lp, lp_approx], axis=-1)[None, :, :]
        return self._service_fit(
            names, variables, out, stats, resolved_seed, algorithm=algorithm,
            sampler_columns=("lp__", "lp_approx__"),
            sampling_seconds=[elapsed], mean=mean_result)


_SAMPLE_DEFAULTS = {
    name: param.default
    for name, param in inspect.signature(Model.sample).parameters.items()
}
_CONTINUE_FIXED = {name: default for name, default in _SAMPLE_DEFAULTS.items()
                   if name not in _CONTINUE_ALLOWED}
