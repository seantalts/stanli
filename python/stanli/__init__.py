"""stanli: the Stan Language Interpreter.

Compiles a .stan model with stanc3 (linked into the bundled shared library,
or a bundled compiler executable as a subprocess where it is not), lowers it
to an op graph in-process, and samples with NUTS. No C++ toolchain, no model
compilation on this machine.
"""
from . import _abi, _model
from ._compile import (
    _compile_stan,
    _compiler_command,
    _read_utf8_file,
    _stanc_mir,
    _subprocess_mir,
    bridgestan_data,
    bridgestan_model,
    stan_to_mir,
)
from ._fit import Fit, OptimizeResult, Summary
from ._function import Function
from ._model import (
    _FORK_ERROR,
    _MODELS,
    _NUTS_ONLY,
    _REENTERED,
    _SAMPLE_DEFAULTS,
    Model,
    _NativeCallGuard,
    _pathfinder_init_options,
)
from ._output import (
    _InterruptWatch,
    _QueuePool,
    _data_to_json,
    _flush_messages,
    _interruptible,
    _native_output,
    _print_sample_progress,
    _print_sample_reports,
    _run_service_call,
    _thread_output,
)
from ._runtime import (
    _BIN,
    _COMPILER_WARNING,
    _MIRRORS,
    _OUTPUT_COLUMNS,
    SAMPLER_COLUMNS,
    ExperimentalWarning,
    _check_layouts,
    _dptr,
    _experimental_notified,
    _FieldLayout,
    _FixedParamOpts,
    _LaplaceOpts,
    _lib,
    _MetricOpts,
    _ModelOpts,
    _PathfinderOpts,
    _SampleOpts,
    _SampleReport,
    _VariationalOpts,
    build_id,
    exact_lp,
    runtime_path,
    thread_safe,
)
from ._variables import _TupleArray, _variable_columns
from .laplace import LaplaceWhitenReport, laplace_whiten

__all__ = ["Model", "Function", "Fit", "Summary", "OptimizeResult",
           "laplace_whiten", "LaplaceWhitenReport",
           "exact_lp", "thread_safe", "stan_to_mir", "build_id",
           "bridgestan_model", "bridgestan_data", "runtime_path",
           "SAMPLER_COLUMNS", "ExperimentalWarning",
           "__version__"]
# The one place the version lives. setup.py and the release workflow both
# read it from here.
__version__ = "0.41.0"


def __getattr__(name):
    if name == "_MODELS_LOCK":
        return _model._MODELS_LOCK
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
