"""Runtime library loading, C ABI layout verification, and shared primitives."""
import ctypes
import math
import numbers
import operator
import pathlib
import secrets
import sys
import warnings

import numpy as np

from . import _abi

_BIN = pathlib.Path(__file__).parent / "_bin"

# The C ABI that _abi.py was generated from. The runtime must report the
# same version.
_ABI_VERSION = _abi.STANLI_ABI_VERSION

_COMPILER_WARNING = _abi.STANLI_COMPILER_WARNING
# The column sets of stanli_n_variables.
_CONSTRAINED_COLUMNS = _abi.STANLI_CONSTRAINED_COLUMNS
_OUTPUT_COLUMNS = _abi.STANLI_OUTPUT_COLUMNS
# stanli_eval_status, as the start of an error message.
_EVAL_FAILURE = {
    _abi.STANLI_EVAL_REJECTED: "the log density rejected this point",
    _abi.STANLI_EVAL_FAILED: "log density evaluation failed at this point",
    _abi.STANLI_EVAL_INTERNAL_ERROR:
        "log density evaluation failed inside stanli at this point (this is "
        "a bug in stanli; please report it)",
}


class ExperimentalWarning(UserWarning):
    """An experimental feature was used. Issued once per process per feature."""


_experimental_notified = set()


def _warn_caller(text, category=RuntimeWarning):
    """Warn, attributed to the first caller outside this package."""
    if not text:
        return
    level, frame = 1, sys._getframe(1)
    while frame is not None and frame.f_globals.get("__package__") == __package__:
        level, frame = level + 1, frame.f_back
    warnings.warn(text, category, stacklevel=level + 1)


def _experimental(feature, advice):
    if feature in _experimental_notified:
        return
    _experimental_notified.add(feature)
    _warn_caller(f"{feature} is experimental. {advice}", ExperimentalWarning)


_LAPLACE_WHITENING_ADVICE = (
    "A whitened fit can be wrong without any sampler warning, so compare it "
    "against one fit with the default sampler. See docs/laplace-whitening.md.")


# The C structs and callback types, generated from the C headers into
# _abi.py. A struct mirror that is wrong does not fail: the run reads the
# wrong bytes and runs with the wrong settings. So _check_layouts compares
# each one with the runtime's own layout table when the library loads, and
# tests/test_python.py checks the defaults that the opts structs come back
# with against the documented ones.
_OptimizeOpts = _abi.stanli_optimize_opts
_SampleOpts = _abi.stanli_sample_opts
_SampleReport = _abi.stanli_sample_report
_MetricOpts = _abi.stanli_metric_opts
_FixedParamOpts = _abi.stanli_fixed_param_opts
_LaplaceOpts = _abi.stanli_laplace_opts
_PathfinderOpts = _abi.stanli_pathfinder_opts
_VariationalOpts = _abi.stanli_variational_opts
_ModelOpts = _abi.stanli_model_opts
_FieldLayout = _abi.stanli_field_layout
_SampleProgressCallback = _abi.stanli_sample_progress_cb
_SamplePollCallback = _abi.stanli_sample_poll_cb
_LogCallback = _abi.stanli_log_cb

# Each struct that the runtime lists in its layout table, by C name: all but
# the table's own row type.
_MIRRORS = {name: cls for name, cls in _abi.STRUCTS.items()
            if cls is not _FieldLayout}

# stanli_metric_opts.metric for each metric name.
_METRICS = {"unit_e": _abi.STANLI_METRIC_UNIT,
            "diag_e": _abi.STANLI_METRIC_DIAG,
            "dense_e": _abi.STANLI_METRIC_DENSE}

_ADVI_MEANFIELD = _abi.STANLI_ADVI_MEANFIELD
_ADVI_FULLRANK = _abi.STANLI_ADVI_FULLRANK

# stanli_parallel_wa: where write_array is lowered while a model is built.
_PARALLEL_WRITE_ARRAY = {"auto": _abi.STANLI_PARALLEL_WA_AUTO,
                         "off": _abi.STANLI_PARALLEL_WA_OFF,
                         "force": _abi.STANLI_PARALLEL_WA_FORCE}


def _check_layouts(lib, mirrors=None):
    """Refuse a runtime whose structs differ from the ctypes mirrors here.

    A mirror with a field at the wrong offset does not fail: the call reads
    the wrong bytes and runs with the wrong settings.
    """
    mirrors = _MIRRORS if mirrors is None else mirrors
    table = lib.stanli_field_layouts()
    runtime = {}
    for i in range(lib.stanli_n_field_layouts()):
        e = table[i]
        runtime.setdefault(e.type.decode(), (e.type_size, {}))[1][
            e.field.decode()] = (e.offset, e.size)
    for name, mirror in mirrors.items():
        type_size, fields = runtime.get(name, (None, {}))
        ours = {f: (getattr(mirror, f).offset, getattr(mirror, f).size)
                for f, _ in mirror._fields_}
        if type_size != ctypes.sizeof(mirror) or ours != fields:
            raise ImportError(
                f"the stanli runtime's {name} differs from this package's "
                f"copy (runtime {type_size} bytes {fields}, package "
                f"{ctypes.sizeof(mirror)} bytes {ours}); reinstall stanli")


def _lib_suffix() -> str:
    return {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")


def runtime_path() -> pathlib.Path:
    """Path of the runtime library this package loaded.

    The library a BridgeStan client loads as the model library. The model
    itself travels in the data argument; see ``bridgestan_data``.
    """
    return _BIN / ("libstanli" + _lib_suffix() if sys.platform != "win32"
                   else "stanli.dll")


def _load_lib():
    lib = _abi.bind(ctypes.CDLL(str(runtime_path())))
    if lib.stanli_abi_version() != _ABI_VERSION:
        raise ImportError(
            f"the stanli runtime speaks C ABI {lib.stanli_abi_version()}, "
            f"this package {_ABI_VERSION}; reinstall stanli")
    _check_layouts(lib)
    return lib


_lib = _load_lib()

# The column names are the ABI's, not ours; the R bridge reads the same
# accessor.
_N_SAMPLER_COLS = _lib.stanli_n_sampler_columns()
SAMPLER_COLUMNS = tuple(_lib.stanli_sampler_column_name(i).decode()
                        for i in range(_N_SAMPLER_COLS))
_SUMMARY_STATS = tuple(_lib.stanli_summary_stat_name(i).decode()
                       for i in range(_lib.stanli_n_summary_stats()))
_N_SUMMARY_STATS = len(_SUMMARY_STATS)


def build_id() -> str:
    """Identifies the runtime binary this package loaded.

    Source revision plus the build choices that change what that source
    produces. Key cached artifacts on it and refuse a mismatch.
    """
    return _lib.stanli_build_id().decode()


def exact_lp() -> bool:
    """Always True: every build reproduces CmdStan's lp__ exactly."""
    return bool(_lib.stanli_exact_lp())


def thread_safe() -> bool:
    """True if this build can run chains in parallel threads.

    stan-math's autodiff stack is a plain static unless STAN_THREADS is
    defined at build time, and the legacy kernels build nested var tapes
    on it. Where this is False, ``parallel_chains`` is clamped to 1 rather
    than honoured -- a slow answer instead of a wrong one.
    """
    return bool(_lib.stanli_thread_safe())


def _as_aligned_f64(arr):
    """Return a C-contiguous, aligned float64 ndarray for safe C pointer use."""
    return np.require(arr, dtype=np.float64, requirements=("C", "A"))


def _dptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


_C_INT_MAX = 2 ** (8 * ctypes.sizeof(ctypes.c_int) - 1) - 1


def _bounded_c_int(name, value, *, minimum=1):
    kind = "positive" if minimum == 1 else "nonnegative"
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a {kind} integer")
    try:
        parsed = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be a {kind} integer") from None
    if parsed < minimum:
        raise ValueError(f"{name} must be {kind}")
    if parsed > _C_INT_MAX:
        raise OverflowError(f"{name} does not fit in a C int")
    return parsed


def _whole_number(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        return operator.index(value)
    except TypeError:
        pass
    if (isinstance(value, numbers.Real) and math.isfinite(value)
            and value == int(value)):
        return int(value)
    return None


def _int_arg(name, value):
    """A C int for the sampler; the runtime judges the range of values."""
    n = _whole_number(value)
    if n is None:
        raise ValueError(f"{name} must be an integer")
    if n > _C_INT_MAX:
        raise ValueError(f"{name} must be an integer no larger than {_C_INT_MAX}")
    return max(n, -_C_INT_MAX)


def _seed_arg(seed):
    n = _whole_number(seed)
    if n is None or n < 0:
        raise ValueError("seed must be an integer >= 0")
    if n > 2 ** 32 - 1:
        raise ValueError(f"seed must be at most {2 ** 32 - 1}")
    return n


def _resolve_seed(seed):
    if seed is None:
        return secrets.randbits(32)
    return _seed_arg(seed)


def _real_arg(name, value):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, numbers.Real)):
        raise ValueError(f"{name} must be a number")
    return float(value)


def _bool_arg(name, value):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool")
    return bool(value)
