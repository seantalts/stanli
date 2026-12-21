"""stanli: the Stan Language Interpreter.

Compiles a .stan model with stanc3 (linked into the bundled shared library,
or a bundled compiler executable as a subprocess where it is not), lowers it
to an op graph in-process, and samples with NUTS. No C++ toolchain, no model
compilation on this machine.
"""
from ._compile import bridgestan_data, bridgestan_model, stan_to_mir
from ._fit import Fit, OptimizeResult, Summary
from ._function import Function
from ._model import Model
from ._runtime import (
    SAMPLER_COLUMNS,
    ExperimentalWarning,
    build_id,
    exact_lp,
    runtime_path,
    thread_safe,
)
# Retained so pre-0.40.0 Fit pickles referencing stanli._TupleArray unpickle.
from ._variables import _TupleArray
from .laplace import LaplaceWhitenReport, laplace_whiten

__all__ = ["Model", "Function", "Fit", "Summary", "OptimizeResult",
           "laplace_whiten", "LaplaceWhitenReport",
           "exact_lp", "thread_safe", "stan_to_mir", "build_id",
           "bridgestan_model", "bridgestan_data", "runtime_path",
           "SAMPLER_COLUMNS", "ExperimentalWarning",
           "__version__"]
# The one place the version lives. setup.py and the release workflow both
# read it from here.
__version__ = "0.44.1"
