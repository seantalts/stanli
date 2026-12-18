"""stanli: the Stan Language Interpreter.

Compiles a .stan model with stanc3 (linked into the bundled shared library,
or a bundled compiler executable as a subprocess where it is not), lowers it
to an op graph in-process, and samples with NUTS. No C++ toolchain, no model
compilation on this machine.
"""
import contextlib
import ctypes
import functools
import inspect
from collections.abc import Mapping
import json
import math
import numbers
import operator
import os
import pathlib
import secrets
import signal
import subprocess
import sys
import threading
import time
import warnings
import weakref

import numpy as np

__all__ = ["Model", "Function", "Fit", "Summary", "OptimizeResult",
           "laplace_whiten", "LaplaceWhitenReport",
           "exact_lp", "thread_safe", "stan_to_mir", "build_id",
           "bridgestan_model", "bridgestan_data", "runtime_path",
           "SAMPLER_COLUMNS", "ExperimentalWarning",
           "__version__"]
# The one place the version lives. setup.py and the release workflow both
# read it from here.
__version__ = "0.38.0"

_BIN = pathlib.Path(__file__).parent / "_bin"

# The C ABI this module's ctypes declarations are written against: must
# equal STANLI_ABI_VERSION in runtime/include/stanli/capi.h.
_ABI_VERSION = 8

# stanli_compiler_message_kind in capi.h.
_COMPILER_WARNING = 0
# The column sets of stanli_n_variables.
_CONSTRAINED_COLUMNS = 0
_OUTPUT_COLUMNS = 2
# stanli_eval_status in capi.h, as the start of an error message.
_EVAL_FAILURE = {
    1: "the log density rejected this point",
    2: "log density evaluation failed at this point",
    3: "log density evaluation failed inside stanli at this point (this is "
       "a bug in stanli; please report it)",
}


class ExperimentalWarning(UserWarning):
    """An experimental feature was used. Issued once per process per feature."""


_experimental_notified = set()


def _experimental(feature, advice):
    if feature in _experimental_notified:
        return
    _experimental_notified.add(feature)
    _warn_caller(f"{feature} is experimental. {advice}", ExperimentalWarning)


_LAPLACE_WHITENING_ADVICE = (
    "A whitened fit can be wrong without any sampler warning, so compare it "
    "against one fit with the default sampler. See docs/laplace-whitening.md.")


_MIRRORS = {}


def _register_mirror(c_type_name):
    """Register a ctypes.Structure mirror and verify its ABI layout."""
    def decorator(cls):
        _MIRRORS[c_type_name] = cls
        lib = globals().get("_lib")
        if lib is not None:
            _check_layouts(lib, {c_type_name: cls})
        return cls
    return decorator


@_register_mirror("stanli_optimize_opts")
class _OptimizeOpts(ctypes.Structure):
    """Mirrors stanli_optimize_opts in runtime/include/stanli/capi.h."""
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("chain_id", ctypes.c_int),
        ("iter", ctypes.c_int),
        ("jacobian", ctypes.c_int),
        ("init_alpha", ctypes.c_double),
        ("tol_obj", ctypes.c_double),
        ("tol_rel_obj", ctypes.c_double),
        ("tol_grad", ctypes.c_double),
        ("tol_rel_grad", ctypes.c_double),
        ("tol_param", ctypes.c_double),
        ("history_size", ctypes.c_int),
        ("init_radius", ctypes.c_double),
        ("init", ctypes.POINTER(ctypes.c_double)),
    ]


@_register_mirror("stanli_sample_opts")
class _SampleOpts(ctypes.Structure):
    """Mirrors stanli_sample_opts in runtime/include/stanli/capi.h.

    Field order and types must match the header exactly. A mismatch is a
    silent misread rather than an error -- the run samples successfully
    from the wrong configuration -- so tests/test_python.py checks the
    defaults this struct comes back with against the documented ones.
    """
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("chains", ctypes.c_int),
        ("chain_id", ctypes.c_int),
        ("warmup", ctypes.c_int),
        ("samples", ctypes.c_int),
        ("thin", ctypes.c_int),
        ("delta", ctypes.c_double),
        ("max_depth", ctypes.c_int),
        ("save_warmup", ctypes.c_int),
        ("init_radius", ctypes.c_double),
        ("inits", ctypes.POINTER(ctypes.c_double)),
        ("num_threads", ctypes.c_int),
        ("resume_in", ctypes.POINTER(ctypes.c_void_p)),
        ("resume_in_len", ctypes.POINTER(ctypes.c_size_t)),
        ("resume_out", ctypes.c_void_p),
    ]


@_register_mirror("stanli_sample_report")
class _SampleReport(ctypes.Structure):
    """Mirrors stanli_sample_report in runtime/include/stanli/capi.h."""
    _fields_ = [
        ("warmup_seconds", ctypes.c_double),
        ("sampling_seconds", ctypes.c_double),
        ("n_divergent", ctypes.c_int64),
        ("n_max_treedepth", ctypes.c_int64),
    ]


_SampleProgressCallback = ctypes.CFUNCTYPE(
    None, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p)
_SamplePollCallback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)


@_register_mirror("stanli_metric_opts")
class _MetricOpts(ctypes.Structure):
    """Mirrors stanli_metric_opts in runtime/include/stanli/capi.h."""
    _fields_ = [
        ("metric", ctypes.c_int),
        ("inv_metric", ctypes.POINTER(ctypes.c_double)),
        ("step_size", ctypes.c_double),
        ("adapt_engaged", ctypes.c_int),
        ("adapt_metric", ctypes.c_int),
        ("adapted_step_size", ctypes.POINTER(ctypes.c_double)),
        ("adapted_inv_metric", ctypes.POINTER(ctypes.c_double)),
    ]


_METRICS = ("unit_e", "diag_e", "dense_e")


_LogCallback = ctypes.CFUNCTYPE(None, ctypes.c_int32, ctypes.c_char_p,
                                ctypes.c_void_p)


@_register_mirror("stanli_fixed_param_opts")
class _FixedParamOpts(ctypes.Structure):
    """Mirrors stanli_fixed_param_opts in runtime/include/stanli/capi.h."""
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("chains", ctypes.c_int),
        ("chain_id", ctypes.c_int),
        ("samples", ctypes.c_int),
        ("thin", ctypes.c_int),
        ("init_radius", ctypes.c_double),
        ("inits", ctypes.POINTER(ctypes.c_double)),
        ("refresh", ctypes.c_int),
    ]


@_register_mirror("stanli_laplace_opts")
class _LaplaceOpts(ctypes.Structure):
    """Mirrors stanli_laplace_opts in runtime/include/stanli/capi.h."""
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("draws", ctypes.c_int),
        ("jacobian", ctypes.c_int),
        ("calculate_lp", ctypes.c_int),
        ("refresh", ctypes.c_int),
    ]


@_register_mirror("stanli_pathfinder_opts")
class _PathfinderOpts(ctypes.Structure):
    """Mirrors stanli_pathfinder_opts in runtime/include/stanli/capi.h."""
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("chain_id", ctypes.c_int),
        ("num_paths", ctypes.c_int),
        ("num_draws", ctypes.c_int),
        ("num_psis_draws", ctypes.c_int),
        ("num_elbo_draws", ctypes.c_int),
        ("max_lbfgs_iters", ctypes.c_int),
        ("history_size", ctypes.c_int),
        ("init_alpha", ctypes.c_double),
        ("tol_obj", ctypes.c_double),
        ("tol_rel_obj", ctypes.c_double),
        ("tol_grad", ctypes.c_double),
        ("tol_rel_grad", ctypes.c_double),
        ("tol_param", ctypes.c_double),
        ("init_radius", ctypes.c_double),
        ("inits", ctypes.POINTER(ctypes.c_double)),
        ("psis_resample", ctypes.c_int),
        ("calculate_lp", ctypes.c_int),
        ("refresh", ctypes.c_int),
    ]


_ADVI_MEANFIELD = 0
_ADVI_FULLRANK = 1


@_register_mirror("stanli_variational_opts")
class _VariationalOpts(ctypes.Structure):
    """Mirrors stanli_variational_opts in runtime/include/stanli/capi.h."""
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("chain_id", ctypes.c_int),
        ("algorithm", ctypes.c_int),
        ("iter", ctypes.c_int),
        ("grad_samples", ctypes.c_int),
        ("elbo_samples", ctypes.c_int),
        ("eta", ctypes.c_double),
        ("adapt_engaged", ctypes.c_int),
        ("adapt_iter", ctypes.c_int),
        ("tol_rel_obj", ctypes.c_double),
        ("eval_elbo", ctypes.c_int),
        ("output_samples", ctypes.c_int),
        ("init_radius", ctypes.c_double),
        ("init", ctypes.POINTER(ctypes.c_double)),
    ]


@_register_mirror("stanli_model_opts")
class _ModelOpts(ctypes.Structure):
    """Mirrors stanli_model_opts in runtime/include/stanli/capi.h."""
    _fields_ = [("seed", ctypes.c_uint32),
                ("threads_per_chain", ctypes.c_int),
                ("allow_interpreter", ctypes.c_int),
                ("execution_report", ctypes.c_int),
                ("parallel_write_array", ctypes.c_int),
                ("parallel_blas", ctypes.c_int)]


# stanli_parallel_wa: where write_array is lowered while a model is built.
_PARALLEL_WRITE_ARRAY = {"auto": 0, "off": 1, "force": 2}


class _FieldLayout(ctypes.Structure):
    _fields_ = [("type", ctypes.c_char_p), ("field", ctypes.c_char_p),
                ("offset", ctypes.c_size_t), ("size", ctypes.c_size_t),
                ("type_size", ctypes.c_size_t)]


def _check_layouts(lib, mirrors=None):
    """Refuse a runtime whose structs differ from the ctypes mirrors here.

    A mirror with a field at the wrong offset does not fail: the call reads
    the wrong bytes and runs with the wrong settings.
    """
    mirrors = _MIRRORS if mirrors is None else mirrors
    lib.stanli_n_field_layouts.restype = ctypes.c_int64
    lib.stanli_field_layouts.restype = ctypes.POINTER(_FieldLayout)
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
    lib = ctypes.CDLL(str(runtime_path()))
    lib.stanli_abi_version.restype = ctypes.c_int
    if lib.stanli_abi_version() != _ABI_VERSION:
        raise ImportError(
            f"the stanli runtime speaks C ABI {lib.stanli_abi_version()}, "
            f"this package {_ABI_VERSION}; reinstall stanli")
    _check_layouts(lib)
    lib.stanli_model_free.argtypes = [ctypes.c_void_p]
    lib.stanli_n_unconstrained.restype = ctypes.c_int64
    lib.stanli_n_unconstrained.argtypes = [ctypes.c_void_p]
    lib.stanli_grad_err.restype = ctypes.c_int
    lib.stanli_grad_err.argtypes = [ctypes.c_void_p,
                                    ctypes.POINTER(ctypes.c_double),
                                    ctypes.POINTER(ctypes.c_double),
                                    ctypes.POINTER(ctypes.c_double),
                                    ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_hessian_with_poll.restype = ctypes.c_int
    lib.stanli_hessian_with_poll.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), _SamplePollCallback, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_model_whiten_lowrank.restype = ctypes.c_void_p
    lib.stanli_model_whiten_lowrank.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_unconstrain_inits.restype = ctypes.c_int
    lib.stanli_unconstrain_inits.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                             ctypes.POINTER(ctypes.c_double),
                                             ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_n_param_blocks.restype = ctypes.c_int64
    lib.stanli_n_param_blocks.argtypes = [ctypes.c_void_p]
    lib.stanli_param_block_name.restype = ctypes.c_char_p
    lib.stanli_param_block_name.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.stanli_param_block_size.restype = ctypes.c_int64
    lib.stanli_param_block_size.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.stanli_has_embedded_stanc.restype = ctypes.c_int
    lib.stanli_exact_lp.restype = ctypes.c_int
    lib.stanli_reduce_sum_count.restype = ctypes.c_int
    lib.stanli_reduce_sum_count.argtypes = [ctypes.c_void_p]
    lib.stanli_n_reduce_sum_fallbacks.restype = ctypes.c_int64
    lib.stanli_n_reduce_sum_fallbacks.argtypes = [ctypes.c_void_p]
    lib.stanli_reduce_sum_fallback.restype = ctypes.c_char_p
    lib.stanli_reduce_sum_fallback.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.stanli_model_opts_init.restype = None
    lib.stanli_model_opts_init.argtypes = [ctypes.POINTER(_ModelOpts)]
    lib.stanli_model_new_with_opts.restype = ctypes.c_void_p
    lib.stanli_model_new_with_opts.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(_ModelOpts),
        ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_compile_stan.restype = ctypes.c_void_p
    lib.stanli_compile_stan.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t]
    lib.stanli_compile_stan_for_model.restype = ctypes.c_void_p
    lib.stanli_compile_stan_for_model.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t]
    lib.stanli_compilation_mir.restype = ctypes.c_char_p
    lib.stanli_compilation_mir.argtypes = [ctypes.c_void_p]
    lib.stanli_compilation_error.restype = ctypes.c_char_p
    lib.stanli_compilation_error.argtypes = [ctypes.c_void_p]
    lib.stanli_compilation_n_messages.restype = ctypes.c_int64
    lib.stanli_compilation_n_messages.argtypes = [ctypes.c_void_p]
    lib.stanli_compilation_message_kind.restype = ctypes.c_int
    lib.stanli_compilation_message_kind.argtypes = [ctypes.c_void_p,
                                                    ctypes.c_int64]
    lib.stanli_compilation_message.restype = ctypes.c_char_p
    lib.stanli_compilation_message.argtypes = [ctypes.c_void_p,
                                               ctypes.c_int64]
    lib.stanli_compilation_free.argtypes = [ctypes.c_void_p]
    lib.stanli_n_variables.restype = ctypes.c_int64
    lib.stanli_n_variables.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.stanli_variable_name.restype = ctypes.c_char_p
    lib.stanli_variable_name.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                         ctypes.c_int64]
    lib.stanli_variable_n_dims.restype = ctypes.c_int64
    lib.stanli_variable_n_dims.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                           ctypes.c_int64]
    lib.stanli_variable_dim.restype = ctypes.c_int64
    lib.stanli_variable_dim.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                        ctypes.c_int64, ctypes.c_int64]
    lib.stanli_variable_n_annotations.restype = ctypes.c_int64
    lib.stanli_variable_n_annotations.argtypes = [ctypes.c_void_p,
                                                  ctypes.c_int, ctypes.c_int64]
    lib.stanli_variable_annotation.restype = ctypes.c_char_p
    lib.stanli_variable_annotation.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                               ctypes.c_int64, ctypes.c_int64]
    lib.stanli_string_free.argtypes = [ctypes.c_void_p]
    lib.stanli_capture_messages.argtypes = [ctypes.c_int]
    lib.stanli_take_messages.restype = ctypes.c_void_p
    lib.stanli_take_messages.argtypes = []
    lib.stanli_message_queue_new.restype = ctypes.c_void_p
    lib.stanli_message_queue_new.argtypes = []
    lib.stanli_message_queue_free.restype = None
    lib.stanli_message_queue_free.argtypes = [ctypes.c_void_p]
    lib.stanli_message_queue_take.restype = ctypes.c_void_p
    lib.stanli_message_queue_take.argtypes = [ctypes.c_void_p]
    lib.stanli_set_thread_message_queue.restype = ctypes.c_void_p
    lib.stanli_set_thread_message_queue.argtypes = [ctypes.c_void_p]
    lib.stanli_build_id.restype = ctypes.c_char_p
    lib.stanli_build_id.argtypes = []
    lib.stanli_bridgestan_data.restype = ctypes.c_void_p
    lib.stanli_bridgestan_data.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_size_t]
    model_bs_data = getattr(lib, "stanli_model_bridgestan_data", None)
    if model_bs_data is not None:
        model_bs_data.restype = ctypes.c_void_p
        model_bs_data.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_warnings.restype = ctypes.c_char_p
    lib.stanli_warnings.argtypes = [ctypes.c_void_p]
    lib.stanli_transformed_data_rng.restype = ctypes.c_int
    lib.stanli_transformed_data_rng.argtypes = [ctypes.c_void_p]
    lib.stanli_wa_row.restype = ctypes.c_int
    lib.stanli_wa_row.argtypes = [ctypes.c_void_p,
                                  ctypes.POINTER(ctypes.c_double),
                                  ctypes.POINTER(ctypes.c_double)]
    # Multi-chain sampling, summaries, diagnostics.
    lib.stanli_sample_opts_init.argtypes = [ctypes.POINTER(_SampleOpts)]
    lib.stanli_sample_opts_check.restype = ctypes.c_int
    lib.stanli_sample_opts_check.argtypes = [
        ctypes.POINTER(_SampleOpts), ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_n_stored_draws.restype = ctypes.c_int64
    lib.stanli_n_stored_draws.argtypes = [ctypes.POINTER(_SampleOpts)]
    lib.stanli_thread_safe.restype = ctypes.c_int
    lib.stanli_resume_size.restype = ctypes.c_size_t
    lib.stanli_resume_size.argtypes = [ctypes.c_void_p]
    lib.stanli_metric_opts_init.argtypes = [ctypes.POINTER(_MetricOpts)]
    lib.stanli_sample_multi_metric.restype = ctypes.c_int
    lib.stanli_sample_multi_metric.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_SampleOpts),
        ctypes.POINTER(_MetricOpts), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        _SampleProgressCallback, ctypes.c_void_p, _SamplePollCallback,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(_SampleReport), ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_pathfinder_inits_with_poll.restype = ctypes.c_int
    lib.stanli_pathfinder_inits_with_poll.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.c_void_p,
        _SamplePollCallback, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_summary_stats.restype = ctypes.c_int
    lib.stanli_summary_stats.argtypes = [ctypes.POINTER(ctypes.c_double),
                                         ctypes.c_int64, ctypes.c_int64,
                                         ctypes.c_int64,
                                         ctypes.POINTER(ctypes.c_double)]
    lib.stanli_optimize_opts_init.argtypes = [ctypes.POINTER(_OptimizeOpts)]
    lib.stanli_optimize_opts_check.restype = ctypes.c_int
    lib.stanli_optimize_opts_check.argtypes = [ctypes.POINTER(_OptimizeOpts),
                                               ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_optimize_with_poll.restype = ctypes.c_int
    lib.stanli_optimize_with_poll.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_OptimizeOpts),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), _SamplePollCallback, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_diagnose_text.restype = ctypes.c_int64
    lib.stanli_diagnose_text.argtypes = [ctypes.POINTER(ctypes.c_double),
                                         ctypes.c_int64, ctypes.c_int64,
                                         ctypes.c_int64,
                                         ctypes.POINTER(ctypes.c_char_p),
                                         ctypes.POINTER(ctypes.c_double),
                                         ctypes.c_int, ctypes.c_char_p,
                                         ctypes.c_size_t]
    lib.stanli_sampling_warnings.restype = ctypes.c_int64
    lib.stanli_sampling_warnings.argtypes = [
        ctypes.POINTER(_SampleOpts), ctypes.POINTER(_SampleReport),
        ctypes.POINTER(ctypes.c_double), ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_sampler_column_name.restype = ctypes.c_char_p
    lib.stanli_sampler_column_name.argtypes = [ctypes.c_int]
    lib.stanli_summary_stat_name.restype = ctypes.c_char_p
    lib.stanli_summary_stat_name.argtypes = [ctypes.c_int]
    # fixed_param, Laplace, Pathfinder, and ADVI services.
    lib.stanli_fixed_param_opts_init.restype = None
    lib.stanli_fixed_param_opts_init.argtypes = [
        ctypes.POINTER(_FixedParamOpts)]
    lib.stanli_fixed_param_opts_check.restype = ctypes.c_int
    lib.stanli_fixed_param_opts_check.argtypes = [
        ctypes.POINTER(_FixedParamOpts), ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_fixed_param_n_draws.restype = ctypes.c_int64
    lib.stanli_fixed_param_n_draws.argtypes = [ctypes.POINTER(_FixedParamOpts)]
    lib.stanli_fixed_param.restype = ctypes.c_int
    lib.stanli_fixed_param.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_FixedParamOpts),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        _LogCallback, ctypes.c_void_p, _SamplePollCallback, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_laplace_opts_init.restype = None
    lib.stanli_laplace_opts_init.argtypes = [ctypes.POINTER(_LaplaceOpts)]
    lib.stanli_laplace_opts_check.restype = ctypes.c_int
    lib.stanli_laplace_opts_check.argtypes = [
        ctypes.POINTER(_LaplaceOpts), ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_laplace_sample.restype = ctypes.c_int
    lib.stanli_laplace_sample.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_LaplaceOpts),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        _LogCallback, ctypes.c_void_p, _SamplePollCallback, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_pathfinder_opts_init.restype = None
    lib.stanli_pathfinder_opts_init.argtypes = [
        ctypes.POINTER(_PathfinderOpts)]
    lib.stanli_pathfinder_opts_check.restype = ctypes.c_int
    lib.stanli_pathfinder_opts_check.argtypes = [
        ctypes.POINTER(_PathfinderOpts), ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_pathfinder_max_draws.restype = ctypes.c_int64
    lib.stanli_pathfinder_max_draws.argtypes = [
        ctypes.POINTER(_PathfinderOpts)]
    lib.stanli_pathfinder.restype = ctypes.c_int
    lib.stanli_pathfinder.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_PathfinderOpts),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64), _LogCallback, ctypes.c_void_p,
        _SamplePollCallback, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_variational_opts_init.restype = None
    lib.stanli_variational_opts_init.argtypes = [
        ctypes.POINTER(_VariationalOpts)]
    lib.stanli_variational_opts_check.restype = ctypes.c_int
    lib.stanli_variational_opts_check.argtypes = [
        ctypes.POINTER(_VariationalOpts), ctypes.c_char_p, ctypes.c_size_t]
    lib.stanli_variational.restype = ctypes.c_int
    lib.stanli_variational.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_VariationalOpts),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        _LogCallback, ctypes.c_void_p, _SamplePollCallback, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_size_t]
    return lib


_lib = _load_lib()
_thread_output = threading.local()


def _flush_messages(show=True, queue=None):
    """Write the active thread's queued messages to the current sys.stdout.

    With show false the messages are taken and dropped.
    """
    if queue is None:
        queue = getattr(_thread_output, "queue", None)
    if not queue:
        return
    p = _lib.stanli_message_queue_take(queue)
    if not p:
        return
    try:
        text = ctypes.cast(p, ctypes.c_char_p).value.decode("utf-8", "replace")
    finally:
        _lib.stanli_string_free(p)
    if not show:
        return
    out = sys.stdout
    if out is not None:
        out.write(text)
        out.flush()


class _QueuePool(list):
    """This thread's spare native message queues, reused across calls.

    A queue that a call has finished with, uninstalled and drained is kept
    here instead of freed, so the next call on the thread need not allocate
    one. Nested calls each take their own. The pool lives in a
    threading.local, so its __del__ frees the queues when the thread ends.

    The pool stores the pid of the process that made it. The child of a
    fork drops its forking thread's pool in an at-fork hook, and a pool
    never frees queues in a process other than its own: they belong to the
    parent. (A fork made from C runs no hook, so its child may reuse the
    pooled queues it inherited. That is safe: a pooled queue is installed
    on no thread and holds no lock or text.)
    """

    __slots__ = ("pid",)
    MAX = 4

    def __init__(self):
        super().__init__()
        self.pid = os.getpid()

    def __del__(self):
        try:
            if self.pid != os.getpid():
                return
            while self:
                _lib.stanli_message_queue_free(self.pop())
        except Exception:  # noqa: BLE001 - e.g. at interpreter shutdown
            pass


def _new_queue_pool():
    pool = _thread_output.pool = _QueuePool()
    return pool


def _new_queue():
    q = _lib.stanli_message_queue_new()
    if not q:
        raise MemoryError("failed to allocate stanli message queue")
    return q


def _drop_queue_pool_in_child():
    _thread_output.__dict__.pop("pool", None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_drop_queue_pool_in_child)


class _native_output:
    """Routes a native call's printed messages to this thread's stdout.

    Installs a thread-scoped message queue for the duration of the call so
    concurrent Python handles and BridgeStan callers sharing this runtime
    never steal, drop, or accumulate each other's messages. Outside a call
    no queue is installed. The queue comes from this thread's pool and goes
    back to it when the call ends cleanly; any other ending frees it, which
    also uninstalls it from the thread.
    """

    __slots__ = ("show", "_queue", "_prev_native", "_prev_py", "_pool")

    def __init__(self, show=True):
        self.show = show
        self._queue = None
        self._prev_native = None
        self._prev_py = None
        self._pool = None

    def __enter__(self):
        try:
            pool = _thread_output.pool
        except AttributeError:
            pool = _new_queue_pool()
        q = pool.pop() if pool else _new_queue()
        prev_py = getattr(_thread_output, "queue", None)
        try:
            # Native stanli_set_thread_message_queue records the previous queue
            # atomically with the swap, so stanli_message_queue_free(q)
            # restores the exact outer queue even if KeyboardInterrupt fires
            # before the return value is assigned in Python.
            prev_native = _lib.stanli_set_thread_message_queue(q)
            self._queue = q
            self._prev_native = prev_native
            self._prev_py = prev_py
            self._pool = pool
            _thread_output.queue = q
            return self
        except BaseException:
            _thread_output.queue = prev_py
            self._queue = None
            self._prev_native = None
            self._prev_py = None
            _lib.stanli_message_queue_free(q)
            raise

    def __exit__(self, exc_type, *_rest):
        clean = False
        try:
            q = self._queue
            prev_native = self._prev_native
            prev_py = self._prev_py
            if not q:
                return False
            installed = _lib.stanli_set_thread_message_queue(prev_native)
            _thread_output.queue = prev_py
            try:
                _flush_messages(self.show, q)
            except Exception:
                if exc_type is None:
                    raise
            else:
                # Only a queue that was still the installed one has left the
                # native restore stack; any other is freed, which also
                # removes the stack's entries for it.
                clean = installed == q
        finally:
            q = self._queue
            prev_py = self._prev_py
            pool = self._pool
            self._queue = None
            self._prev_native = None
            self._prev_py = None
            self._pool = None
            if q:
                if getattr(_thread_output, "queue", None) == q:
                    _thread_output.queue = prev_py
                if clean and len(pool) < pool.MAX:
                    # Uninstalled and drained: safe to hand to the next call.
                    pool.append(q)
                else:
                    _lib.stanli_message_queue_free(q)
        return False

# The column names are the ABI's, not ours; the R bridge reads the same
# accessor.
_N_SAMPLER_COLS = _lib.stanli_n_sampler_columns()
SAMPLER_COLUMNS = tuple(_lib.stanli_sampler_column_name(i).decode()
                        for i in range(_N_SAMPLER_COLS))
_SUMMARY_STATS = tuple(_lib.stanli_summary_stat_name(i).decode()
                       for i in range(_lib.stanli_n_summary_stats()))
_N_SUMMARY_STATS = len(_SUMMARY_STATS)


def _as_aligned_f64(arr):
    """Return a C-contiguous, aligned float64 ndarray for safe C pointer use."""
    return np.require(arr, dtype=np.float64, requirements=("C", "A"))


def _dptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _bracket(name):
    """CmdStan's CSV name in CmdStanPy's form: theta.1.2 -> theta[1,2],
    g.1:2.3 -> g[1].2[3]."""
    if "[" in name:
        return name
    parts = name.split(":")
    for i, part in enumerate(parts):
        head, *index = part.split(".")
        if index:
            parts[i] = head + "[" + ",".join(index) + "]"
    return ".".join(parts)


def _scalar_variables(names):
    """Every column a scalar variable under its own name."""
    return {n: ((), np.array(i, dtype=np.int64)) for i, n in enumerate(names)}


def _variable_columns(shapes):
    """Column names in Stan's order, ``theta[1,2]`` for an element."""
    out = []
    for name, dims in shapes:
        name = _bracket(name)
        if not dims:
            out.append(name)
            continue
        for col in np.ndindex(*reversed(dims)):
            out.append(name + "[" + ",".join(str(i + 1) for i in reversed(col))
                       + "]")
    return out


class _TupleArray:
    """An array of tuples: its dims and its elements, first index fastest."""

    def __init__(self, dims, elements):
        self.dims = dims
        self.elements = elements


def _tuple_path(name):
    """A CmdStan tuple column name as its base and its steps: an int for a
    slot, a tuple of ints for an array index. h.1.2:2 -> h, [(1, 2), 2]."""
    head, *rest = name.split(":")
    base, *index = head.split(".")
    path = [tuple(int(i) for i in index)] if index else []
    for part in rest:
        slot, *index = part.split(".")
        path.append(int(slot))
        if index:
            path.append(tuple(int(i) for i in index))
    return base, path


def _tuple_node(entries):
    """A tuple (a Python tuple of nodes) or a _TupleArray from nested
    {step: entry}; a leaf is its array of column indices."""
    if not isinstance(entries, dict):
        return entries
    keys = list(entries)
    if isinstance(keys[0], int):
        return tuple(_tuple_node(entries[k]) for k in sorted(keys))
    dims = tuple(max(k[d] for k in keys) for d in range(len(keys[0])))
    order = sorted(keys, key=lambda k: tuple(reversed(k)))
    return _TupleArray(dims, [_tuple_node(entries[k]) for k in order])


def _tuple_values(node, draws):
    """CmdStanPy's stan_variable values for a tuple node: an object array
    of (rows, *dims) from draws of (rows, columns)."""
    if isinstance(node, np.ndarray):
        return draws[:, node]
    rows = draws.shape[0]
    if isinstance(node, _TupleArray):
        out = np.empty((rows,) + node.dims, dtype=object)
        for pos, element in zip(np.ndindex(*reversed(node.dims)),
                                node.elements):
            out[(slice(None),) + tuple(reversed(pos))] = \
                _tuple_values(element, draws)
        return out
    parts = [_tuple_values(slot, draws) for slot in node]
    out = np.empty(rows, dtype=object)
    for k in range(rows):
        out[k] = tuple(part[k] for part in parts)
    return out


def _tuple_leaves(name, node):
    """[(column-style name, column indices)] for each leaf of a tuple."""
    if isinstance(node, np.ndarray):
        return [(name, node)]
    if isinstance(node, _TupleArray):
        return [leaf for pos, element in zip(np.ndindex(*reversed(node.dims)),
                                             node.elements)
                for leaf in _tuple_leaves(
                    name + "[" + ",".join(str(i + 1) for i in reversed(pos))
                    + "]", element)]
    return [leaf for i, slot in enumerate(node, 1)
            for leaf in _tuple_leaves(f"{name}.{i}", slot)]


def _variable_indices(idx):
    """The columns of a variable, in column order."""
    if isinstance(idx, np.ndarray):
        return [int(c) for c in np.atleast_1d(idx).flatten("F")]
    return [int(c) for _, leaf in _tuple_leaves("", idx)
            for c in np.atleast_1d(leaf).flatten("F")]


def _variables_from_shapes(shapes):
    """{variable: (dims, index_array)} from the runtime's (name, dims) list.

    Variables cover consecutive columns in order, first index fastest. A
    tuple is one variable under its base name, with the dims of its array
    (none for a plain tuple) and its slots as a tree of index arrays.
    """
    out, tuples, start = {}, {}, 0
    for name, dims in shapes:
        size = int(np.prod(dims, dtype=np.int64)) if dims else 1
        cols = np.arange(start, start + size, dtype=np.int64)
        idx = (cols.reshape(dims, order="F") if dims
               else np.array(start, dtype=np.int64))
        start += size
        if ":" not in name:
            out[name] = (dims, idx)
            continue
        base, path = _tuple_path(name)
        out.setdefault(base, None)
        node = tuples.setdefault(base, {})
        for step in path[:-1]:
            node = node.setdefault(step, {})
        node[path[-1]] = idx
    for base, entries in tuples.items():
        node = _tuple_node(entries)
        out[base] = (node.dims if isinstance(node, _TupleArray) else (), node)
    return out


def _resolve(name, variables, columns):
    """(dims, index_array) for a variable, flat bracket, or dot name."""
    if name in variables:
        return variables[name]
    if name in columns:
        return (), np.array(columns[name], dtype=np.int64)
    bracketed = _bracket(name)
    if bracketed in variables:
        return variables[bracketed]
    if bracketed in columns:
        return (), np.array(columns[bracketed], dtype=np.int64)
    raise ValueError(f"{name!r} is not a column or variable of this fit")


class _InterruptWatch:
    """Turns Ctrl-C during a native call into a stop the sampler polls.

    Python only runs its SIGINT handler when the main thread executes
    bytecode, which during a foreign call is exactly the poll callback. A
    handler that raised there would be swallowed by ctypes, so this one
    records the signal and the poll answers it; the caller raises once the
    sampler has returned. Off the main thread no handler can be installed
    and the poll simply never fires.
    """

    def __init__(self, show_messages=True):
        self.tripped = False
        self.previous = None
        self.flush_error = None
        self.show_messages = show_messages
        self.poll = _SamplePollCallback(self._poll)

    def _poll(self, _user):
        if self.flush_error is None:
            try:
                _flush_messages(self.show_messages)
            except BaseException as exc:  # ctypes cannot propagate it
                self.flush_error = exc
        return 1 if self.tripped else 0

    def _handle(self, _signum, _frame):
        self.tripped = True

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            self.previous = signal.signal(signal.SIGINT, self._handle)
        return self

    def __exit__(self, *_exc):
        if self.previous is not None:
            signal.signal(signal.SIGINT, self.previous)
        return False

    def raise_interrupt(self):
        previous = self.previous
        if callable(previous) and previous is not signal.default_int_handler:
            previous(signal.SIGINT, None)
        raise KeyboardInterrupt


class _NativeRun:
    """Ctrl-C, message output and callback errors for one native call.

    Inside the ``with`` block the call gets ``poll``, ``interrupted`` (pass
    ``ctypes.byref`` of it) and ``log_cb``, and wraps any other callback in
    ``guarded``. ctypes cannot raise through a callback, so each callback
    records its first error instead. On leaving the block this raises, in
    order: KeyboardInterrupt if Ctrl-C stopped the call, the first callback
    error, then an error from flushing the model's messages. The caller
    checks the native return code only after that, so a Python error is
    never hidden behind the failure it may have caused. ``notes`` collects
    Stan's warning-level log lines.
    """

    def __init__(self, show_messages=True, verbose=False):
        self.show_messages = show_messages
        self.verbose = verbose
        self.watch = _InterruptWatch(show_messages)
        self.poll = self.watch.poll
        self.interrupted = ctypes.c_int(0)
        self.errors = []
        self.notes = []
        self.log_cb = _LogCallback(self.guarded(self._on_log))
        self._output = None

    def guarded(self, fn):
        def call(*args):
            if self.errors:
                return
            try:
                fn(*args)
            except BaseException as exc:  # ctypes cannot propagate it
                self.errors.append(exc)
        return call

    def _on_log(self, level, text_ptr, _user):
        _flush_messages(self.show_messages)
        text = text_ptr.decode("utf-8", "replace") if text_ptr else ""
        if level >= 1 and text:
            self.notes.append(text)
        if self.verbose and level == 0 and self.show_messages and text:
            out = sys.stdout
            if out is not None:
                out.write(text + "\n")
                out.flush()

    def __enter__(self):
        self.watch.__enter__()
        self._output = _native_output(self.show_messages)
        try:
            self._output.__enter__()
        except BaseException:
            self.watch.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        try:
            self._output.__exit__(*exc)
        finally:
            self.watch.__exit__(*exc)
        if exc[0] is not None:
            return False
        if self.interrupted.value or self.watch.tripped:
            self.watch.raise_interrupt()
        if self.errors:
            raise self.errors[0]
        if self.watch.flush_error is not None:
            raise self.watch.flush_error
        return False


def _interruptible(call, *, show_messages=True):
    """call(poll, interrupted) for a native entry point that takes a poll.

    Raises KeyboardInterrupt when Ctrl-C stopped the call, else returns
    what the call returned. Not for calls on a Model handle: those go
    through Model._run_native.
    """
    with _NativeRun(show_messages) as run:
        rc = call(run.poll, ctypes.byref(run.interrupted))
    return rc


def _run_service_call(call, *, verbose=False, show_messages=True):
    """Run a Stan service entry point taking (log_cb, poll_cb, interrupted).

    Handles Ctrl-C interruption, stdout flushing, optional progress logging,
    and warning notes emitted by Stan (level >= 1). Not for calls on a
    Model handle: those go through Model._run_native.
    """
    with _NativeRun(show_messages, verbose) as run:
        rc = call(run.log_cb, run.poll, ctypes.byref(run.interrupted))
    if rc == 0 and run.notes and show_messages:
        _warn_caller("\n".join(run.notes))
    return rc


_PATHFINDER_INIT_DEFAULTS = {
    "num_iterations": 1000,
    "num_elbo_draws": 25,
    "history_size": 5,
    "init_radius": 2.0,
}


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


def _pathfinder_init_options(value):
    """Validate the small, deliberately separate Pathfinder-init surface."""
    if not isinstance(value, Mapping):
        raise TypeError("pathfinder_init must be a mapping of options")
    unknown = set(value) - set(_PATHFINDER_INIT_DEFAULTS)
    if unknown:
        raise ValueError(
            "unknown pathfinder_init option" + ("s" if len(unknown) > 1 else "")
            + ": " + ", ".join(sorted(map(str, unknown))))
    out = dict(_PATHFINDER_INIT_DEFAULTS)
    out.update(value)
    for name in ("num_iterations", "num_elbo_draws", "history_size"):
        out[name] = _bounded_c_int(f"pathfinder_init {name}", out[name],
                                   minimum=1)
    radius = out["init_radius"]
    if isinstance(radius, (bool, np.bool_)):
        raise TypeError("pathfinder_init init_radius must be nonnegative")
    try:
        radius = float(radius)
    except (TypeError, ValueError):
        raise TypeError(
            "pathfinder_init init_radius must be nonnegative") from None
    if not math.isfinite(radius) or radius < 0:
        raise ValueError(
            "pathfinder_init init_radius must be finite and nonnegative")
    out["init_radius"] = radius
    return out


def _compiler_command(model_path: pathlib.Path, include_paths=(),
                      filename=None, messages_json=None, model_only=False):
    """The argv for the packaged stanli-compile."""
    suffix = ".exe" if sys.platform == "win32" else ""
    portable = _BIN / ("stanli-compile" + suffix)
    if not portable.is_file():
        raise RuntimeError("the bundled Stan compiler is missing "
                           f"(expected {portable.name} in {_BIN})")
    flags = [arg for path in include_paths for arg in ("--include-path", path)]
    if model_only:
        flags.append("--model-only")
    if filename is not None:
        flags.extend(["--filename", filename])
    if messages_json is not None:
        flags.extend(["--messages-json", str(messages_json)])
    return [str(portable), *flags, str(model_path)]


def _warn_caller(text, category=RuntimeWarning):
    """Warn, attributed to the first caller outside this package."""
    if not text:
        return
    level, frame = 1, sys._getframe(1)
    while frame is not None and frame.f_globals.get("__package__") == __package__:
        level, frame = level + 1, frame.f_back
    warnings.warn(text, category, stacklevel=level + 1)


def _warn_compiler_messages(kinds_and_texts):
    for _kind, text in kinds_and_texts:
        _warn_caller(text)


def _read_compiler_messages(path):
    """stanli-compile's --messages-json file as (kind, text) pairs."""
    messages = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return [(_COMPILER_WARNING, text) for text in messages["warnings"]]


def _stanc_mir(model_path: pathlib.Path, include_paths=(),
               filename=None, model_only=False):
    """(mir, messages) from the packaged stanli-compile; raises on failure."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="stanli-messages-") as tmpdir:
        messages = pathlib.Path(tmpdir) / "messages.json"
        argv = _compiler_command(model_path, include_paths,
                                 filename, messages, model_only)
        try:
            r = subprocess.run(argv, capture_output=True, text=True,
                               encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(
                f"could not run the bundled Stan compiler: {exc}") from exc
        if r.returncode != 0 or not r.stdout:
            if r.stderr:
                raise RuntimeError(f"stanc failed:\n{r.stderr}")
            # The compiler prints every error of its own to stderr, so a
            # failure with empty stderr means that it did not finish.
            raise RuntimeError(
                f"stanc failed: the Stan compiler exited with status "
                f"{r.returncode} and printed no error message.\n"
                f"Compiler: {argv[0]}\n"
                "The compiler prints an error for every problem that it "
                "finds, so this means that the program did not start or was "
                "stopped before it finished.\n"
                "To fix this:\n"
                "1. Run `pip install --force-reinstall stanli` to install "
                "the compiler again.\n"
                "2. If it still fails, check whether security or antivirus "
                f"software on this machine blocked or removed {argv[0]}, "
                "and allow it.")
        return r.stdout, _read_compiler_messages(messages)


def _subprocess_mir(stan_code: str, include_paths=(),
                    filename=None, model_only=False):
    """Compile source in an isolated directory and remove every side effect."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="stanli-compile-") as tmpdir:
        source = pathlib.Path(tmpdir) / "model.stan"
        # Binary UTF-8 avoids the locale-dependent encoding and CRLF rewriting
        # of text-mode files on Windows.
        source.write_bytes(stan_code.encode("utf-8"))
        extra = {} if filename is None else {"filename": filename}
        if model_only:
            extra["model_only"] = True
        return (_stanc_mir(source, include_paths, **extra) if include_paths
                else _stanc_mir(source, **extra))


def _read_utf8_file(path) -> str:
    """Read source bytes as UTF-8 without universal-newline rewriting."""
    return pathlib.Path(path).read_bytes().decode("utf-8")


def _include_paths(include_paths, stan_file=None):
    """Snapshot an ordered search path without changing the process directory."""
    if include_paths is None:
        include_paths = []
    elif isinstance(include_paths, (str, os.PathLike)):
        include_paths = [include_paths]
    paths = []
    for path in include_paths:
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError("include_paths must contain directory paths")
        raw = os.fspath(path)
        if not isinstance(raw, str) or not raw or "\0" in raw:
            raise ValueError("include_paths must contain nonempty paths without NUL")
        directory = pathlib.Path(raw).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError(f"include_paths directory does not exist: {directory}")
        paths.append(str(directory))
    paths.append(str(pathlib.Path(stan_file).resolve().parent
                     if stan_file is not None else pathlib.Path.cwd()))
    return list(dict.fromkeys(paths))


def _read_stan_source(stan_file, stan_code, include_paths):
    if stan_code is None:
        if stan_file is None:
            raise ValueError("provide stan_file, stan_code, or mir")
        stan_code = _read_utf8_file(stan_file)
    else:
        stan_file = None
    paths = (_include_paths(include_paths, stan_file)
             if include_paths is not None or "#include" in stan_code else [])
    return stan_code, paths


def stan_to_mir(stan_code: str, include_paths=None) -> str:
    """Stan source to optimized-MIR text, without building a model.

    The first half of compiling a model, on its own. Useful when the MIR
    is what you want to keep -- to cache it, ship it, or hand it to
    ``Model(mir=...)`` in another process. The result is stanli's versioned
    portable format.

    ``include_paths`` is a directory or an iterable of directories searched
    in order for ``#include`` files, followed by the current directory.
    Nested includes use the same search path.
    """
    stan_code, paths = _read_stan_source(None, stan_code, include_paths)
    return _compile_stan(stan_code, paths)


def _compile_stan(stan_code, include_paths, filename=None, model_only=False,
                  emit_warnings=True):
    """Stan source to MIR, raising on a compile error before any warning.

    With ``emit_warnings=False`` it returns ``(mir, messages)`` instead, so
    that a caller can warn only once its own later steps have succeeded.
    """
    include_paths = include_paths if "#include" in stan_code else []
    if _lib.stanli_has_embedded_stanc():
        mir, messages = _embedded_mir(stan_code, include_paths, filename,
                                      model_only)
    else:
        extra = {} if filename is None else {"filename": filename}
        if model_only:
            extra["model_only"] = True
        mir, messages = (_subprocess_mir(stan_code, include_paths, **extra)
                         if include_paths
                         else _subprocess_mir(stan_code, **extra))
    if not emit_warnings:
        return mir, messages
    _warn_compiler_messages(messages)
    return mir


def _embedded_mir(stan_code, include_paths, filename, model_only):
    """(mir, messages) from the compiler linked into the runtime."""
    paths = (ctypes.c_char_p * len(include_paths))(
        *(path.encode("utf-8") for path in include_paths))
    compile_fn = (_lib.stanli_compile_stan_for_model if model_only
                  else _lib.stanli_compile_stan)
    comp = None
    try:
        # Free the compilation even if delivering its printed output raises.
        with _native_output():
            comp = compile_fn(
                stan_code.encode(),
                None if filename is None else filename.encode(),
                paths, len(paths))
        if not comp:
            raise MemoryError("stanli could not allocate a compilation")
        mir = _lib.stanli_compilation_mir(comp)
        if mir is None:
            raise RuntimeError(_lib.stanli_compilation_error(comp).decode())
        return mir.decode(), [
            (_lib.stanli_compilation_message_kind(comp, i),
             _lib.stanli_compilation_message(comp, i).decode())
            for i in range(_lib.stanli_compilation_n_messages(comp))]
    finally:
        if comp:
            _lib.stanli_compilation_free(comp)


def _source_label(stan_file, stan_code):
    return None if stan_code is not None or stan_file is None else os.fspath(stan_file)


def _resolve_program(stan_file, stan_code, mir, name, include_paths=None,
                     model_only=False):
    """(mir, name) from whichever form the caller has, compiling if needed."""
    if mir is None:
        label = _source_label(stan_file, stan_code)
        stan_code, paths = _read_stan_source(stan_file, stan_code, include_paths)
        mir = _compile_stan(stan_code, paths, filename=label,
                            model_only=model_only)
    if name is None:
        name = pathlib.Path(stan_file).stem if stan_file else "stanli_model"
    return mir, name


def bridgestan_data(stan_file=None, stan_code=None, mir=None, data=None,
                    name=None, include_paths=None) -> str:
    """The data argument that makes the runtime serve this program to BridgeStan.

    The model travels inside the data argument: the manifest rides under
    the reserved key ``"__stanli"`` (never a data variable; Stan
    identifiers begin with a letter), and ``bs_model_construct`` reads it
    out before binding the rest as the model's data. Every model shares
    the one runtime library already inside this package, so nothing is
    copied and nothing touches disk. Path-form ``data`` is read and
    inlined to make room for the splice.

    Any BridgeStan client can sample the program by loading
    ``runtime_path()`` as the model library and passing the returned JSON
    text as the data. ``include_paths`` has the same search order as
    ``Model``.
    """
    mir, name = _resolve_program(stan_file, stan_code, mir, name, include_paths,
                                 model_only=True)
    return _call_bridgestan_data(None, _data_to_json(data), mir, name,
                                 is_whitened=False)


def _call_bridgestan_data(handle, data_json, mir, name, is_whitened=False):
    for label, text in (("data", data_json), ("mir", mir), ("name", name)):
        if "\x00" in text:
            raise ValueError(f"{label} must not contain NUL bytes")
    data_b = data_json.encode("utf-8")
    mir_b = mir.encode("utf-8")
    name_b = name.encode("utf-8")
    err = ctypes.create_string_buffer(8192)
    if handle is not None:
        fn = getattr(_lib, "stanli_model_bridgestan_data", None)
        if fn is not None:
            p = fn(handle, data_b, mir_b, name_b, err, len(err))
        elif is_whitened:
            raise RuntimeError(
                "this stanli runtime does not support bridgestan_data() on a "
                "whitened model; upgrade or reinstall stanli")
        else:
            p = _lib.stanli_bridgestan_data(data_b, mir_b, name_b, err, len(err))
    else:
        p = _lib.stanli_bridgestan_data(data_b, mir_b, name_b, err, len(err))
    if not p:
        raise ValueError(err.value.decode("utf-8", "replace")
                         or "bridgestan_data failed")
    try:
        return ctypes.cast(p, ctypes.c_char_p).value.decode("utf-8")
    finally:
        _lib.stanli_string_free(p)


def bridgestan_model(stan_file=None, stan_code=None, mir=None, data=None,
                     name=None, include_paths=None, **kw):
    """A ``bridgestan.StanModel`` for this program, with nothing written.

    The payload is ``bridgestan_data(...)`` and the library is
    ``runtime_path()``.

    ``bridgestan`` is imported lazily and is not a stanli dependency.
    Extra keyword arguments pass through to ``bridgestan.StanModel``.
    ``include_paths`` has the same search order as ``Model``.
    """
    import bridgestan

    text = bridgestan_data(stan_file, stan_code, mir, data, name,
                           include_paths)
    # bridgestan warns that the library is "already loaded" -- it is, by
    # stanli's own import, and sharing it is this function's design, so
    # the warning is off unless the caller asks for it.
    kw.setdefault("warn", False)
    return bridgestan.StanModel(runtime_path(), text, **kw)


def build_id() -> str:
    """Identifies the runtime binary this package loaded.

    Source revision plus the build choices that change what that source
    produces. Key cached artifacts on it and refuse a mismatch.
    """
    return _lib.stanli_build_id().decode()


def _data_to_json(data) -> str:
    """Accept what callers naturally have: a dict, a path, or JSON text.

    numpy arrays are converted, since data almost always arrives as one.
    """
    if data is None:
        return "{}"
    if isinstance(data, pathlib.Path):
        return data.read_text()
    if isinstance(data, str):
        stripped = data.lstrip()
        if stripped.startswith("{"):
            return data
        return pathlib.Path(data).read_text()

    def encode(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError(f"cannot serialise {type(value).__name__} as Stan data")

    return json.dumps(_stan_json_value(data), default=encode)


def _stan_json_value(value):
    """Tuples as CmdStan's JSON objects keyed "1", "2", ..., as CmdStanPy
    writes them, including inside lists and object arrays."""
    if isinstance(value, tuple):
        return {str(i): _stan_json_value(v) for i, v in enumerate(value, 1)}
    if isinstance(value, Mapping):
        return {k: _stan_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_stan_json_value(v) for v in value]
    if isinstance(value, np.ndarray) and value.dtype == object:
        return _stan_json_value(value.tolist())
    return value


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


def _fmt(v, prec=4):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "nan"
    if abs(v) >= 1e5 or (v != 0 and abs(v) < 1e-3):
        return f"{v:.{prec}g}"
    return f"{v:.{prec}f}"


def _print_sample_progress(chain_id, iteration, total, warmup,
                           n_divergent=0, n_max_treedepth=0, max_depth=10):
    """One CmdStan-shaped progress line, through Python's live stdout."""
    width = max(1, len(str(total)))
    percent = 100 if total == 0 else 100 * iteration // total
    phase = "Warmup" if warmup else "Sampling"
    problems = []
    if n_divergent:
        problems.append(f"{n_divergent} divergent")
    if n_max_treedepth:
        problems.append(f"{n_max_treedepth} at max treedepth ({max_depth})")
    suffix = "  " + ", ".join(problems) if problems else ""
    print(f"Chain [{chain_id}] Iteration: {iteration:{width}d} / {total} "
          f"[{percent:3d}%]  ({phase}){suffix}", flush=True)


def _sampling_warnings(opts, reports, stats):
    """The runtime's warnings for a finished run, "" when there are none."""
    need = _lib.stanli_sampling_warnings(ctypes.byref(opts), reports,
                                         _dptr(stats), None, 0)
    buf = ctypes.create_string_buffer(max(int(need), 1))
    _lib.stanli_sampling_warnings(ctypes.byref(opts), reports, _dptr(stats),
                                  buf, len(buf))
    return buf.value.decode()


def _print_sample_reports(reports, first_chain, warnings):
    """Per-chain timing, then the sampler warnings the runtime wrote."""
    print()
    for c, report in enumerate(reports):
        label = f"Chain [{first_chain + c}] Elapsed Time: "
        indent = " " * len(label)
        total = report.warmup_seconds + report.sampling_seconds
        print(f"{label}{report.warmup_seconds:.3f} seconds (Warm-up)")
        print(f"{indent}{report.sampling_seconds:.3f} seconds (Sampling)")
        print(f"{indent}{total:.3f} seconds (Total)")
        print()
    if warnings:
        print(warnings)


class Summary:
    """Per-parameter posterior summary: the columns stansummary prints.

    R-hat is rank-normalized split-R-hat and ESS is the bulk/tail pair,
    both Vehtari et al. 2021, computed by stan's own estimators. A
    constant column (a fixed transformed parameter) reports NaN for both
    rather than a passing number.

    Each statistic is also an attribute holding the whole column, so
    ``summary.r_hat.max()`` works without indexing by name.
    """

    def __init__(self, names, stats):
        self.names = list(names)
        self.stats = stats  # (n_cols, len(_SUMMARY_STATS))
        for i, key in enumerate(_SUMMARY_STATS):
            setattr(self, key, stats[:, i])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, name):
        """The row for one parameter, as a dict. Dot names are also accepted."""
        if name not in self.names:
            name = _bracket(name)
        i = self.names.index(name)
        return {k: self.stats[i, j] for j, k in enumerate(_SUMMARY_STATS)}

    def to_pandas(self):
        """A DataFrame, for callers that have pandas. Not a dependency."""
        import pandas as pd
        return pd.DataFrame(self.stats, index=self.names,
                            columns=list(_SUMMARY_STATS))

    def __str__(self):
        w = max([len("name")] + [len(n) for n in self.names])
        head = ["Mean", "MCSE", "StdDev", "5%", "50%", "95%", "ESS_bulk",
                "ESS_tail", "R_hat"]
        out = ["name".ljust(w) + "".join(h.rjust(11) for h in head)]
        for i, n in enumerate(self.names):
            r = self.stats[i]
            cells = [_fmt(r[0]), _fmt(r[1]), _fmt(r[2]), _fmt(r[4]),
                     _fmt(r[5]), _fmt(r[6]), _fmt(r[7], 0), _fmt(r[8], 0),
                     _fmt(r[9], 3)]
            out.append(n.ljust(w) + "".join(c.rjust(11) for c in cells))
        return "\n".join(out)

    __repr__ = __str__


class Fit:
    """Draws from one sampling run, plus the sampler's own diagnostics.

    Indexing by name gives every draw with the chains concatenated, which
    is what an estimate wants and what ``sample()`` returned before it grew
    chains::

        fit["mu"].mean()
        fit["theta"]        # (chains*draws, 8), the declared shape
        fit["theta[1]"]     # (chains*draws,), one column

    ``fit.draws("mu")`` keeps the chain axis -- shape (chains, draws) --
    which is what a trace plot or a per-chain check wants.

    ``warmup_seconds`` and ``sampling_seconds`` hold each chain's times, and
    ``threads_per_chain`` the setting the run used.

    With ``save_warmup=True`` the first ``warmup_draws`` rows of each chain
    are the saved warmup iterations. ``draws()``, indexing and ``n_draws``
    include them; ``summary()``, ``diagnose()``, ``ebfmi()``, the
    divergence and treedepth counts, and the ``posterior`` group of
    ``to_arviz()`` use only the rows after them.
    """

    def __init__(self, names, draws, sampler_stats, max_depth, seed,
                 reports=None, metric="diag_e", step_size=None,
                 inv_metric=None, thin=1, delta=0.8, resume=None,
                 threads_per_chain=1, variables=None,
                 algorithm="sampling", sampler_columns=None,
                 mode=None, mean=None, warmup_draws=0):
        self.names = list(names)
        self._columns = {n: i for i, n in enumerate(self.names)}
        self._variables = (_scalar_variables(self.names) if variables is None
                           else variables)
        self._draws = draws               # (chains, draws, cols)
        self.sampler_stats = sampler_stats  # (chains, draws, k)
        self.algorithm = algorithm
        self.sampler_columns = (SAMPLER_COLUMNS if sampler_columns is None
                                else tuple(sampler_columns))
        self.mode = mode
        self.mean = mean
        self.max_depth = max_depth
        self.seed = seed
        self.metric = metric
        self.step_size = (np.full(draws.shape[0], np.nan) if step_size is None
                          else step_size)
        self.inv_metric = ([None] * draws.shape[0] if inv_metric is None
                           else inv_metric)
        self.thin = thin
        self.delta = delta
        self.threads_per_chain = threads_per_chain
        self._warmup_draws = warmup_draws
        # Per-chain resume records (bytes) for sample(continue_from=).
        self._resume = resume
        self._divergence_counts = None
        self._max_treedepth_counts = None
        self.warmup_seconds = np.full(draws.shape[0], np.nan)
        self.sampling_seconds = np.full(draws.shape[0], np.nan)
        if reports is not None:
            self.warmup_seconds = np.array([r.warmup_seconds for r in reports])
            self.sampling_seconds = np.array(
                [r.sampling_seconds for r in reports])
            self._divergence_counts = np.array(
                [r.n_divergent for r in reports], dtype=np.int64)
            self._max_treedepth_counts = np.array(
                [r.n_max_treedepth for r in reports], dtype=np.int64)

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "algorithm" not in self.__dict__:
            self.algorithm = "sampling"
        if "sampler_columns" not in self.__dict__:
            self.sampler_columns = SAMPLER_COLUMNS
        if "mode" not in self.__dict__:
            self.mode = None
        if "mean" not in self.__dict__:
            self.mean = None
        if "_warmup_draws" not in self.__dict__:
            self._warmup_draws = 0

    @property
    def n_chains(self):
        return self._draws.shape[0]

    @property
    def n_draws(self):
        return self._draws.shape[1]

    @property
    def warmup_draws(self):
        """Saved warmup rows at the start of each chain (0 unless
        ``save_warmup=True``)."""
        return self._warmup_draws

    def _post_warmup(self, values):
        """The rows of a (chains, rows, k) array after the saved warmup."""
        return values[:, self._warmup_draws:, :]

    @property
    def variables(self):
        """{name: dims} for every declared variable, in declaration order."""
        return {name: dims for name, (dims, idx) in self._variables.items()}

    def draws(self, name=None):
        """(chains, draws, *dims) for one variable, or all columns if None.

        A scalar variable, or a flat or dot column name, keeps the plain
        (chains, draws) shape.
        """
        if name is None:
            return self._draws
        dims, idx = _resolve(name, self._variables, self._columns)
        if not isinstance(idx, np.ndarray):
            flat = self._draws.reshape(-1, self._draws.shape[2])
            return _tuple_values(idx, flat).reshape(
                self._draws.shape[:2] + dims)
        return self._draws[:, :, idx]

    def __getitem__(self, name):
        """Every draw of one variable or column, chains concatenated.

        A variable name keeps its declared shape; a flat or dot name gives
        one column. Sampler columns (lp__, divergent__, ...) are reachable
        by name here too, so `fit["lp__"]` works the way a CSV reader would
        expect even though they are not posterior columns.
        """
        if name in self.sampler_columns:
            col = self.sampler_columns.index(name)
            return self.sampler_stats[:, :, col].reshape(-1)
        dims, idx = _resolve(name, self._variables, self._columns)
        if not isinstance(idx, np.ndarray):
            return _tuple_values(
                idx, self._draws.reshape(-1, self._draws.shape[2]))
        return self._draws[:, :, idx].reshape(
            self.n_chains * self.n_draws, *dims)

    def stan_variable(self, name):
        """One declared variable's draws, chains concatenated, as
        CmdStanPy's ``stan_variable`` returns them: a tuple variable is an
        object array of Python tuples."""
        if name not in self._variables:
            raise ValueError(f"{name!r} is not a variable of this fit")
        return self[name]

    def stan_variables(self):
        """{name: stan_variable(name)} for every declared variable."""
        return {name: self[name] for name in self._variables}

    # The dict protocol the pre-chains API returned, so `fit["mu"]` and
    # `for k, v in fit.items()` keep working unchanged.
    def keys(self):
        return list(self.names)

    def items(self):
        return [(n, self[n]) for n in self.names]

    def values(self):
        return [self[n] for n in self.names]

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)

    def __contains__(self, name):
        try:
            _resolve(name, self._variables, self._columns)
        except ValueError:
            return False
        return True

    def _require_nuts(self, what):
        if self.algorithm != "sampling":
            raise ValueError(
                f"{what} requires a NUTS fit; this fit is from algorithm "
                f"{self.algorithm!r}")

    @property
    def divergences(self):
        """Divergent transitions per chain."""
        self._require_nuts("divergences")
        if self._divergence_counts is not None:
            return self._divergence_counts.copy()
        col = SAMPLER_COLUMNS.index("divergent__")
        return self._post_warmup(self.sampler_stats)[:, :, col] \
            .sum(axis=1).astype(np.int64)

    @property
    def max_treedepth_hits(self):
        """Transitions that saturated max_depth, per chain."""
        self._require_nuts("max_treedepth_hits")
        if self._max_treedepth_counts is not None:
            return self._max_treedepth_counts.copy()
        col = SAMPLER_COLUMNS.index("treedepth__")
        depth = self._post_warmup(self.sampler_stats)[:, :, col]
        return (depth >= self.max_depth).sum(axis=1).astype(np.int64)

    @property
    def stepsize(self):
        """Adapted stepsize per chain (constant after warmup)."""
        self._require_nuts("stepsize")
        col = SAMPLER_COLUMNS.index("stepsize__")
        return self.sampler_stats[:, -1, col].copy()

    def ebfmi(self):
        """E-BFMI per chain (Betancourt); below 0.3 is a problem.

        The ratio of the mean square of successive energy differences to
        the marginal energy variance. Low values mean momentum resampling
        is not moving the chain across the energy distribution, so the
        tails go unexplored -- a failure R-hat and ESS are both blind to.
        """
        self._require_nuts("ebfmi()")
        col = SAMPLER_COLUMNS.index("energy__")
        e = self._post_warmup(self.sampler_stats)[:, :, col]
        if e.shape[1] == 0:
            return np.full(e.shape[0], np.nan)
        num = np.square(np.diff(e, axis=1)).sum(axis=1)
        den = np.square(e - e.mean(axis=1, keepdims=True)).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    def summary(self, params=None):
        """Per-parameter summary. `params` selects columns by name.

        Each entry in `params` may be a variable, flat, or dot name; a
        variable name expands to all of its columns in column order.
        """
        if params is None:
            cols = list(range(len(self.names)))
        else:
            cols = []
            for p in params:
                _, idx = _resolve(p, self._variables, self._columns)
                cols.extend(_variable_indices(idx))
        sub = _as_aligned_f64(self._post_warmup(self._draws)[:, :, cols])
        n_chains, n_draws, n_cols = sub.shape
        out = np.full((n_cols, _N_SUMMARY_STATS), np.nan, dtype=np.float64)
        if n_cols > 0 and n_draws > 0 and _lib.stanli_summary_stats(
                _dptr(sub), n_chains, n_draws, n_cols, _dptr(out)) != 0:
            raise RuntimeError("summary failed")
        return Summary([self.names[i] for i in cols], out)

    def diagnose(self):
        """Convergence checks as text: what passed, what failed, what to do.

        Covers divergences, treedepth saturation, E-BFMI, R-hat and
        bulk/tail ESS -- the set Betancourt's workflow checks, at the
        thresholds the rank-normalized estimators call for.
        """
        self._require_nuts("diagnose()")
        d = _as_aligned_f64(self._post_warmup(self._draws))
        st = _as_aligned_f64(self._post_warmup(self.sampler_stats))
        n_chains, n_draws, n_cols = d.shape
        arr = (ctypes.c_char_p * n_cols)(*[n.encode() for n in self.names])
        # Pass an initial 64 KiB buffer so the common case computes diagnostics
        # in a single pass; retry only if the formatted text exceeds it.
        init_cap = 65536
        buf = ctypes.create_string_buffer(init_cap)
        need = _lib.stanli_diagnose_text(_dptr(d), n_chains, n_draws, n_cols,
                                         arr, _dptr(st), self.max_depth,
                                         buf, init_cap)
        if need > init_cap:
            buf = ctypes.create_string_buffer(int(need))
            _lib.stanli_diagnose_text(_dptr(d), n_chains, n_draws, n_cols, arr,
                                      _dptr(st), self.max_depth, buf, len(buf))
        return buf.value.decode()

    def to_arviz(self):
        """An arviz InferenceData (or DataTree) with algorithm stats attached.

        Works for NUTS and non-NUTS fits (``fixed_param``, ``laplace``,
        ``pathfinder``, ``variational``) and supports both ArviZ 0.x and
        ArviZ 1.x ``from_dict`` signatures.

        arviz is not a dependency; this raises ImportError without it.
        """
        import arviz as az

        def variables(draws):
            out = {}
            for var, (dims, idx) in self._variables.items():
                if isinstance(idx, np.ndarray):
                    out[var] = draws[:, :, idx]
                else:
                    for name, leaf in _tuple_leaves(var, idx):
                        out[name] = draws[:, :, leaf]
            return out

        def sampler(stats):
            return {n.rstrip("_"): stats[:, :, i]
                    for i, n in enumerate(self.sampler_columns)}

        w = self._warmup_draws
        groups = {"posterior": variables(self._post_warmup(self._draws))}
        stats = sampler(self._post_warmup(self.sampler_stats))
        if stats:
            groups["sample_stats"] = stats
        warmup = {}
        if w:
            warmup["warmup_posterior"] = variables(self._draws[:, :w, :])
            if stats:
                warmup["warmup_sample_stats"] = sampler(
                    self.sampler_stats[:, :w, :])
        # ArviZ 0.x takes from_dict(posterior=..., sample_stats=...);
        # ArviZ 1.x takes from_dict({"posterior": ..., "sample_stats": ...}).
        # Either keeps the saved warmup as warmup_* groups when its
        # from_dict takes save_warmup; otherwise the warmup is left out.
        try:
            params = inspect.signature(az.from_dict).parameters
        except (TypeError, ValueError):
            try:
                return az.from_dict(**groups)
            except TypeError:
                return az.from_dict(groups)
        keep_warmup = bool(warmup) and "save_warmup" in params
        if "posterior" in params:
            if keep_warmup:
                return az.from_dict(**groups, **warmup, save_warmup=True)
            return az.from_dict(**groups)
        if keep_warmup:
            return az.from_dict({**groups, **warmup}, save_warmup=True)
        return az.from_dict(groups)

    def __repr__(self):
        prefix = ("" if self.algorithm == "sampling"
                  else f"({self.algorithm}) ")
        return (f"<stanli.Fit {prefix}{self.n_chains} chains x "
                f"{self.n_draws} draws, {len(self.names)} columns>")


class OptimizeResult(dict):
    """The mode, by column name, plus where it is on the sampler's scale.

    A dict so `result["mu"]` reads the way a draw does, with the
    unconstrained point and lp attached for handing to `sample(inits=)`.
    A variable name instead returns an array with its declared shape, e.g.
    `result["theta"]` for a `vector[8]`; flat and dot names still give a
    single float.
    """
    unconstrained = None
    lp = None
    seed = None
    jacobian = None

    def __init__(self, data, variables=None):
        super().__init__(data)
        self._names = list(data)
        self._columns = {n: i for i, n in enumerate(self._names)}
        self._variables = (_scalar_variables(self._names) if variables is None
                           else variables)

    @property
    def variables(self):
        """{name: dims} for every declared variable, in declaration order."""
        return {name: dims for name, (dims, idx) in self._variables.items()}

    def __missing__(self, key):
        try:
            dims, idx = _resolve(key, self._variables, self._columns)
        except ValueError:
            raise KeyError(key) from None
        if not isinstance(idx, np.ndarray):
            values = np.array([dict.__getitem__(self, n) for n in self._names])
            return _tuple_values(idx, values[None, :])[0]
        if dims == ():
            return self[self._names[int(idx)]]
        cols = idx.ravel("C")
        return np.array([self[self._names[int(c)]] for c in cols],
                        dtype=np.float64).reshape(dims)

    def __contains__(self, key):
        if super().__contains__(key):
            return True
        try:
            _resolve(key, self._variables, self._columns)
        except ValueError:
            return False
        return True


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
    "parallel_chains", "threads_per_chain", "continue_from",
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
            "settings, so only samples, refresh, show_messages, "
            "parallel_chains and threads_per_chain can be given; got " + ", ".join(passed))
    records = getattr(fit, "_resume", None)
    if not records or len(records) != fit.n_chains:
        raise ValueError(
            "this fit has no resume record to continue from: continue_from "
            "needs a NUTS fit from Model.sample(), and fits made by earlier "
            "stanli versions carry none")
    return records


def _continued_fit(old, new):
    """`old` with `new`'s draws appended per chain."""
    fit = Fit(old.names, np.concatenate([old._draws, new._draws], axis=1),
              np.concatenate([old.sampler_stats, new.sampler_stats], axis=1),
              old.max_depth, old.seed, metric=old.metric,
              step_size=old.step_size.copy(),
              inv_metric=[None if a is None else a.copy()
                          for a in old.inv_metric],
              thin=old.thin, delta=old.delta, resume=new._resume,
              threads_per_chain=new.threads_per_chain,
              variables=old._variables, warmup_draws=old._warmup_draws)
    fit._divergence_counts = old.divergences + new.divergences
    fit._max_treedepth_counts = (old.max_treedepth_hits
                                 + new.max_treedepth_hits)
    fit.warmup_seconds = old.warmup_seconds.copy()
    fit.sampling_seconds = old.sampling_seconds + new.sampling_seconds
    return fit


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

    The C API allows one evaluating call per handle at a time, and a run
    can rebuild the model and free the old handle. This is the same
    protocol as Model._session, written out because log_prob_grad pays for
    it on every gradient.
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
    log_prob_grad enters one on every gradient.
    """

    __slots__ = ("model",)

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        model = self.model
        if model._in_native_call:
            raise RuntimeError(_REENTERED)
        model._in_native_call = True
        # __exit__ runs only once __enter__ returns, so an interrupt that
        # arrives before then must clear the mark here, or the Model would
        # stay busy for good.
        try:
            return self
        except BaseException:
            model._in_native_call = False
            raise

    def __exit__(self, *_exc):
        self.model._in_native_call = False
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


class Model:
    """A compiled (model, data) pair.

    ``mir`` is portable MIR from ``stan_to_mir`` or stanli-compile, in place
    of ``stan_file`` or ``stan_code``. Other text, such as stock stanc's
    ``--debug-optimized-mir`` output, is refused.

    ``seed`` is the model-construction seed: RNG calls in transformed data
    draw from it once, here, the way CmdStan's generated constructor does,
    so the same seed reproduces the same transformed data. ``sample`` and
    ``optimize`` forward their own seed here when transformed data drew
    from it, rebuilding the model for that run, so one seed governs a whole
    run as it does in CmdStan. The rebuild replaces this object's model:
    afterwards ``log_prob_grad``, ``n_unconstrained`` and
    ``constrained_names`` all describe the model as built under the run
    seed.

    ``threads_per_chain`` is the number of threads each chain can use for
    eligible ``reduce_sum`` calls. The model is compiled for this count, and
    sampling, optimization and direct gradient calls all use it. To use
    another count, build a new Model. Small or unsupported ``reduce_sum``
    calls stay serial. ``reduce_sum_count`` is the number that run in
    parallel, and ``reduce_sum_fallbacks`` gives the reasons that lowering
    refused others. A different count
    splits the sum differently, which can change floating-point rounding and
    so the NUTS draws.

    ``threads_per_chain="auto"`` (or 0) builds the model as for 1, then lets
    ``sample`` give each chain spare cores for the model's long outlined
    loops, as C's ``STANLI_THREADS_PER_CHAIN_AUTO`` and ``stanli_run`` do by
    default. A chain gets them only when the build has threads, the model
    has such a loop, ``STAN_NUM_THREADS`` is not set, and the chains running
    at once in the process are fewer than the performance cores. A loop
    uses them only after timing its first runs at 200 microseconds or more.
    The draws are the same bits as with 1. The default, 1, keeps every
    chain on one thread, which suits several processes sharing a machine.
    ``model.threads_per_chain`` and ``fit.threads_per_chain`` then read
    ``"auto"``. See docs/native-reduce-sum.md.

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
        _register_model(self)
        threads_per_chain = _threads_per_chain(threads_per_chain)
        if _parallel_write_array not in _PARALLEL_WRITE_ARRAY:
            raise ValueError("_parallel_write_array must be one of "
                             + ", ".join(_PARALLEL_WRITE_ARRAY))
        self._parallel_write_array = _PARALLEL_WRITE_ARRAY[_parallel_write_array]
        seed = _resolve_seed(seed)
        if not isinstance(allow_interpreter, bool):
            raise TypeError("allow_interpreter must be True or False")
        self._allow_interpreter = allow_interpreter
        if not isinstance(parallel_blas, bool):
            raise TypeError("parallel_blas must be True or False")
        self._parallel_blas = parallel_blas
        self._label = None
        compiler_messages = []
        if mir is None:
            self._label = _source_label(stan_file, stan_code)
            stan_code, paths = _read_stan_source(stan_file, stan_code, include_paths)
            mir, compiler_messages = _compile_stan(
                stan_code, paths, self._label, model_only=True,
                emit_warnings=False)
        self._source = (mir, _data_to_json(data))
        self._whitening = None
        self._m = None
        self._err_buf = ctypes.create_string_buffer(4096)
        self._lp_buf = ctypes.c_double()
        # Held so that a fork during construction leaves this Model unusable
        # in the child rather than half built.
        with self._lock:
            self._adopt(self._construct(seed, threads_per_chain), seed,
                        threads_per_chain)
            # Read under the lock, so that no other thread can close the
            # Model between reading the handle and using it.
            note = _lib.stanli_warnings(self._handle)
        # Compiler warnings wait for construction, so that a construction
        # error is not hidden when warnings are turned into errors.
        _warn_compiler_messages(compiler_messages)
        if note:
            warnings.warn(note.decode(), RuntimeWarning, stacklevel=2)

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
        arr = _as_aligned_f64(inits)
        if chains is None:
            if arr.shape != (n,):
                raise ValueError(
                    f"{name} must be ({n},) on the unconstrained scale, "
                    f"got {arr.shape}")
        else:
            if arr.ndim == 1:
                arr = _as_aligned_f64(np.tile(arr, (chains, 1)))
            if arr.shape != (chains, n):
                raise ValueError(
                    f"{name} must be ({chains}, {n}) or ({n},) on the "
                    f"unconstrained scale, got {arr.shape}")
        return arr, (_dptr(arr) if n > 0 else None)

    def _adopt(self, m, seed, threads_per_chain):
        if getattr(self, "_in_native_call", False):
            raise RuntimeError(_REENTERED)
        # If the process forked while m was being built, m may be half
        # built, and the child neither keeps nor frees it.
        _check_not_forked(self)
        # Everything this object caches about its model is derived from the
        # handle, so a rebuild under another seed must refresh all of it:
        # transformed data can size a parameter (`int k = poisson_rng(3);`
        # then `vector[k] mu;`), which changes the free vector length and
        # the column names along with the draws. The output columns are read
        # from the handle on first use. Clear them before the handle
        # changes, so that an interrupt while the metadata below is read
        # cannot leave columns from the old handle cached for the new one.
        self._output_columns = None
        if self._m:
            _lib.stanli_model_free(self._m)
        self._m, self._seed = m, seed
        self._threads_per_chain = threads_per_chain
        self.n_unconstrained = _lib.stanli_n_unconstrained(m)
        self.constrained_names = _variable_columns(
            self._column_shapes(_CONSTRAINED_COLUMNS))

    def _construct(self, seed, threads_per_chain, *, show_messages=True):
        mir, data_json = self._source
        err = ctypes.create_string_buffer(8192)
        opts = _ModelOpts()
        _lib.stanli_model_opts_init(ctypes.byref(opts))
        opts.seed = seed
        opts.threads_per_chain = _native_threads_per_chain(threads_per_chain)
        opts.allow_interpreter = int(self._allow_interpreter)
        opts.parallel_write_array = self._parallel_write_array
        opts.parallel_blas = int(self._parallel_blas)
        m = None
        try:
            with self._native_call(), _native_output(show_messages):
                m = _lib.stanli_model_new_with_opts(
                    mir.encode(), data_json.encode(), ctypes.byref(opts),
                    err, len(err))
        except BaseException:
            # In the child of a fork made during the build, m may be half
            # built, so the child leaks it rather than free it.
            _reset_after_fork()
            if m and self._fork_error is None:
                _lib.stanli_model_free(m)
            raise
        if not m:
            raise RuntimeError(err.value.decode())
        if self._whitening is not None:
            # A sys.stdout that forks while the build flushes its messages
            # brings this thread into the child, so check before more
            # native work. The child leaks m rather than free it.
            _check_not_forked(self)
            try:
                whitened = self._apply_whitening(m)
            finally:
                _reset_after_fork()
                if self._fork_error is None:
                    _lib.stanli_model_free(m)
            m = whitened
        return m

    def _apply_whitening(self, inner):
        q_hat, perm, col_ptr, row_idx, values, lowrank = self._whitening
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
    def bridgestan_data(self, name=None):
        """The data argument that makes the runtime serve this model to BridgeStan.

        Like the module-level ``bridgestan_data``, for the program and data
        this model was built from. On a model returned by ``whiten`` the
        manifest also carries the whitening (``q_hat``, the permutation, L
        and any low-rank factors, as exact little-endian bytes), so a
        BridgeStan client sees the same free vector z and the same log
        density, gradient and constrain/unconstrain maps as this object.
        Unconstrained parameter names are ``z.1``, ``z.2``, ... for a
        whitened model.
        """
        mir, data_json = self._source
        if name is None:
            name = (pathlib.Path(self._label).stem if self._label
                    else "stanli_model")
        return _call_bridgestan_data(
            self._handle, data_json, mir, name,
            is_whitened=self._whitening is not None)

    def bridgestan_model(self, name=None, **kw):
        """A ``bridgestan.StanModel`` over ``bridgestan_data(name)``."""
        import bridgestan

        kw.setdefault("warn", False)
        return bridgestan.StanModel(runtime_path(), self.bridgestan_data(name),
                                    **kw)

    @_one_call_at_a_time
    def whiten(self, q_hat, perm, L, lowrank=None):
        """EXPERIMENTAL. A new Model over whitened coordinates z.

        With q this model's unconstrained vector, the new model's free
        vector z satisfies ``q = q_hat + P.T @ inv(L.T) @ z`` where
        ``(P v)[i] = v[perm[i]]`` and ``L`` is a lower triangular Cholesky
        factor with ``P Q P.T = L L.T``; Q is typically the negative Hessian
        of the log density at ``q_hat``, so z is close to standard normal.
        The log density is this model's at q(z) with the constant
        ``log|det L|`` dropped. Every algorithm (sample, optimize, pathfinder,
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
        out = Model.__new__(Model)
        _register_model(out)
        out._allow_interpreter = self._allow_interpreter
        out._parallel_write_array = self._parallel_write_array
        out._parallel_blas = self._parallel_blas
        out._label = self._label
        out._source = self._source
        out._whitening = (q_hat.copy(), perm.copy(), col_ptr.copy(),
                          row_idx.copy(), values.copy(), lowrank)
        out._m = None
        out._err_buf = ctypes.create_string_buffer(4096)
        out._lp_buf = ctypes.c_double()
        # Held, as in __init__, so that a fork during the build leaves the
        # new Model unusable in the child rather than half built.
        with out._lock:
            # The callback records the new handle as soon as it exists, so
            # that an error raised when the call ends (Ctrl-C, a callback
            # error, a failed flush) or by _adopt cannot leak it.
            built = []

            def build(m, _run):
                built.append(out._apply_whitening(m))
                return built[0]

            try:
                self._run_native(build)
                out._adopt(built[0], self._seed, self._threads_per_chain)
            except BaseException:
                # In the child of a fork made during the build, the handle
                # may be half built, so the child leaks it rather than free
                # it.
                _reset_after_fork()
                if (built and out._m is not built[0]
                        and out._fork_error is None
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

    @_one_call_at_a_time
    def _prepare_run(self, seed, threads_per_chain=None, *,
                     show_messages=True):
        # threads_per_chain is given only by sample()'s deprecated argument.
        if threads_per_chain is None:
            threads_per_chain = self.threads_per_chain
        construction_seed = (seed if _lib.stanli_transformed_data_rng(self._handle)
                             else self._seed)
        if (construction_seed != self._seed or
                threads_per_chain != self.threads_per_chain):
            m = self._construct(construction_seed, threads_per_chain,
                                show_messages=show_messages)
            self._adopt(m, construction_seed, threads_per_chain)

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
        if not (isinstance(q, np.ndarray) and q.dtype == np.float64
                and q.flags.c_contiguous and q.flags.aligned):
            q = _as_aligned_f64(q)
        if q.size != self.n_unconstrained:
            raise ValueError(f"q has {q.size} elements, model has "
                             f"{self.n_unconstrained} unconstrained parameters")
        lp = self._lp_buf
        grad = np.empty(self.n_unconstrained)
        err = self._err_buf
        with self._native_call(), _native_output():
            status = _lib.stanli_grad_err(self._handle, _dptr(q),
                                          ctypes.byref(lp), _dptr(grad), err,
                                          len(err))
        if status != 0:
            # The gradient buffer is uninitialized on failure; never let a
            # caller see it.
            raise RuntimeError(f"{_EVAL_FAILURE[status]}: "
                               f"{err.value.decode(errors='replace')}")
        return lp.value, grad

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

        The runtime's output shapes cannot change for a handle, so they are
        read once per handle; _adopt clears them on a rebuild. The cache
        holds only tuples, and each call builds a fresh list and dict, so a
        Fit that keeps or changes what it was given cannot change the next
        call's answer.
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
        opts = _OptimizeOpts()
        _lib.stanli_optimize_opts_init(ctypes.byref(opts))
        resolved_seed = _resolve_seed(seed)
        opts.seed = resolved_seed
        opts.iter = _int_arg("iter", iter)
        opts.jacobian = int(bool(jacobian))
        opts.init_radius = _real_arg("init_radius", init_radius)
        err = ctypes.create_string_buffer(4096)
        if _lib.stanli_optimize_opts_check(ctypes.byref(opts), err, len(err)):
            raise ValueError(err.value.decode())
        if init is not None:
            _reject_named_start("init", init)
        self._prepare_run(opts.seed, show_messages=show_messages)
        init_arr, init_ptr = self._prepare_inits(init)
        if init_ptr is not None:
            opts.init = init_ptr

        names, variables = self._output_schema()
        q = np.empty(self.n_unconstrained)
        vals = np.empty(len(names))
        lp = ctypes.c_double()
        rc = self._run_native(
            lambda m, run: _lib.stanli_optimize_with_poll(
                m, ctypes.byref(opts), _dptr(q), _dptr(vals),
                ctypes.byref(lp), run.poll, None,
                ctypes.byref(run.interrupted), err, len(err)),
            show_messages=show_messages)
        del init_arr
        if rc != 0:
            raise RuntimeError(f"optimize failed: {err.value.decode()}")
        out = OptimizeResult({n: vals[i] for i, n in enumerate(names)},
                             variables)
        out.unconstrained = q
        out.lp = lp.value
        out.seed = resolved_seed
        out.jacobian = bool(jacobian)
        return out

    def _sample_threads_per_chain(self, threads_per_chain):
        """sample()'s deprecated threads_per_chain, resolved.

        None means the model's own count. A different count warns; the
        caller's _prepare_run then rebuilds the model for it.
        """
        if threads_per_chain is None:
            return self.threads_per_chain
        threads_per_chain = _threads_per_chain(threads_per_chain)
        if threads_per_chain != self.threads_per_chain:
            _warn_caller(
                f"passing threads_per_chain to sample() is deprecated. This "
                f"call rebuilds the model for {threads_per_chain} threads, "
                f"and the model keeps that count. Build the model with "
                f"Model(..., threads_per_chain={threads_per_chain!r}) "
                f"instead.",
                DeprecationWarning)
        return threads_per_chain

    @_one_call_at_a_time
    def sample(self, *, chains=4, seed=None, warmup=1000, samples=1000,
               delta=0.8, max_depth=10, thin=1, save_warmup=False,
               inits=None, init_radius=2.0, pathfinder_init=None,
               parallel_chains=None, refresh=100, show_messages=True,
               threads_per_chain=None, metric="diag_e", inv_metric=None, step_size=None,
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
        threads. The `threads_per_chain` argument here is deprecated. When it
        differs from the model's count, sample() warns and rebuilds this model
        for the new count, and the model keeps that count afterwards. Build
        the model with `Model(..., threads_per_chain=N)` instead.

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
        `refresh`, `show_messages`, `parallel_chains` and the deprecated
        `threads_per_chain` can be given with it; the other settings come
        from the fit. The model and data must be the ones that made the fit.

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
            save_warmup = _bool_arg("save_warmup", save_warmup)
            if continue_from is not None:
                raise ValueError(
                    "continue_from does not apply with fixed_param=True")
            if pathfinder_init is not None:
                raise ValueError(
                    "pathfinder_init does not apply with fixed_param=True")
            warmup = _int_arg("warmup", warmup)
            if warmup < 0:
                raise ValueError("warmup must be >= 0")
            delta = _real_arg("delta", delta)
            if not (0.0 < delta < 1.0):
                raise ValueError("delta must be between 0 and 1")
            max_depth = _int_arg("max_depth", max_depth)
            if max_depth < 1:
                raise ValueError("max_depth must be >= 1")
            if parallel_chains is not None:
                pc = _int_arg("parallel_chains", parallel_chains)
                if pc < 1:
                    raise ValueError("parallel_chains must be an integer >= 1")
            given = locals()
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
            threads_per_chain = self._sample_threads_per_chain(
                threads_per_chain)
            if threads_per_chain != self.threads_per_chain:
                self._prepare_run(resolved_seed, threads_per_chain,
                                  show_messages=show_messages)
            return self.fixed_param(
                chains=chains, seed=resolved_seed, samples=samples, thin=thin,
                inits=inits, init_radius=init_radius, chain_id=chain_id,
                refresh=refresh, show_messages=show_messages)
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
        threads_per_chain = self._sample_threads_per_chain(threads_per_chain)
        seed = _resolve_seed(seed)
        if inits is not None:
            _reject_named_start("inits", inits)
        refresh = _bounded_c_int("refresh", refresh, minimum=0)

        opts = _SampleOpts()
        _lib.stanli_sample_opts_init(ctypes.byref(opts))
        opts.seed = seed
        opts.chain_id = _int_arg("chain_id", chain_id)
        opts.chains = _int_arg("chains", chains)
        opts.warmup = _int_arg("warmup", warmup)
        if adapt_engaged is None:
            adapt_engaged = opts.warmup != 0
        opts.samples = _int_arg("samples", samples)
        opts.thin = _int_arg("thin", thin)
        opts.delta = _real_arg("delta", delta)
        opts.max_depth = _int_arg("max_depth", max_depth)
        opts.save_warmup = 1 if save_warmup else 0
        opts.init_radius = _real_arg("init_radius", init_radius)
        if parallel_chains is None:
            parallel_chains = min(max(opts.chains, 1), os.cpu_count() or 1)
        parallel_chains = _int_arg("parallel_chains", parallel_chains)
        if parallel_chains < 1:
            raise ValueError("parallel_chains must be an integer >= 1")
        opts.num_threads = parallel_chains
        err = ctypes.create_string_buffer(4096)
        if _lib.stanli_sample_opts_check(ctypes.byref(opts), err, len(err)):
            raise ValueError(err.value.decode())
        self._prepare_run(seed, threads_per_chain, show_messages=show_messages)

        # Held in a local until sample_multi returns: opts.inits borrows
        # this buffer, so letting it fall out of scope would hand the
        # sampler freed memory.
        init_arr = None
        if inits is not None and pathfinder_init is not None:
            raise ValueError("inits and pathfinder_init are mutually exclusive")
        if pathfinder_init is not None:
            pf = _pathfinder_init_options(pathfinder_init)
            init_arr = np.empty((opts.chains, self.n_unconstrained))
            err = ctypes.create_string_buffer(4096)
            rc = self._run_native(
                lambda m, run: _lib.stanli_pathfinder_inits_with_poll(
                    m, opts.seed, opts.chain_id, opts.chains,
                    pf["num_iterations"], pf["num_elbo_draws"],
                    pf["history_size"], pf["init_radius"], _dptr(init_arr),
                    None, None, run.poll, None,
                    ctypes.byref(run.interrupted), err, len(err)),
                show_messages=show_messages)
            if rc != 0:
                raise RuntimeError(
                    f"Pathfinder initialization failed: {err.value.decode()}")
            opts.inits = _dptr(init_arr)
        elif inits is not None:
            init_arr, init_ptr = self._prepare_inits(
                inits, opts.chains, name="inits")
            if init_ptr is not None:
                opts.inits = init_ptr

        metric_opts = _MetricOpts()
        _lib.stanli_metric_opts_init(ctypes.byref(metric_opts))
        metric_opts.metric = _METRICS.index(metric)
        metric_opts.step_size = step_size_value
        metric_opts.adapt_engaged = 1 if adapt_engaged else 0
        metric_opts.adapt_metric = 1 if adapt_metric else 0
        inv_metric_arr = None
        if inv_metric is not None:
            inv_metric_arr = _inv_metric_buffer(
                inv_metric, metric, opts.chains, self.n_unconstrained)
            metric_opts.inv_metric = _dptr(inv_metric_arr)
        adapted_step = np.full(opts.chains, np.nan)
        metric_opts.adapted_step_size = _dptr(adapted_step)
        adapted_inv = None
        if metric != "unit_e":
            width = self.n_unconstrained * (
                self.n_unconstrained if metric == "dense_e" else 1)
            adapted_inv = np.full((opts.chains, width), np.nan)
            metric_opts.adapted_inv_metric = _dptr(adapted_inv)

        # Locals until the end of the call: opts borrows them.
        resume_bufs = resume_ptrs = resume_lens = None
        if resume_in is not None:
            resume_bufs = [(ctypes.c_char * len(r)).from_buffer_copy(r)
                           for r in resume_in]
            resume_ptrs = (ctypes.c_void_p * opts.chains)(
                *[ctypes.addressof(b) for b in resume_bufs])
            resume_lens = (ctypes.c_size_t * opts.chains)(
                *[len(r) for r in resume_in])
            opts.resume_in = resume_ptrs
            opts.resume_in_len = resume_lens
        record_size = _lib.stanli_resume_size(self._handle)
        resume_out = (ctypes.c_char * (opts.chains * record_size))()
        opts.resume_out = ctypes.addressof(resume_out)

        n_stored = _lib.stanli_n_stored_draws(ctypes.byref(opts))
        stats = np.empty((opts.chains, n_stored, _N_SAMPLER_COLS))
        names, variables = self._output_schema()
        out = np.empty((opts.chains, n_stored, len(names)))
        reports = (_SampleReport * opts.chains)()
        err = ctypes.create_string_buffer(4096)

        def progress(chain_id, iteration, total, is_warmup, n_divergent,
                     n_max_treedepth, _user):
            _flush_messages(show_messages)
            _print_sample_progress(chain_id, iteration, total, is_warmup,
                                   n_divergent, n_max_treedepth,
                                   opts.max_depth)

        def run_sampler(m, run):
            # A typed null function pointer: ctypes does not accept Python
            # None for a CFUNCTYPE argtype. The callback object stays in this
            # frame until the sampler returns; ctypes callbacks are raw
            # function pointers, so collecting it early would leave the
            # sampler calling freed memory.
            progress_cb = (_SampleProgressCallback(run.guarded(progress))
                           if refresh else _SampleProgressCallback())
            return _lib.stanli_sample_multi_metric(
                m, ctypes.byref(opts), ctypes.byref(metric_opts), refresh,
                None, _dptr(stats), _dptr(out), progress_cb, None, run.poll,
                None, ctypes.byref(run.interrupted), reports, err, len(err))

        failed = self._run_native(run_sampler, show_messages=show_messages)
        del init_arr, inv_metric_arr
        if failed < 0:
            raise RuntimeError(err.value.decode())
        if failed:
            raise RuntimeError(
                f"{failed} of {opts.chains} chains failed; first: "
                f"{err.value.decode()}")

        first_chain = opts.chain_id if opts.chain_id > 0 else 1
        n = self.n_unconstrained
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
        del resume_bufs, resume_ptrs, resume_lens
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

        opts = _FixedParamOpts()
        _lib.stanli_fixed_param_opts_init(ctypes.byref(opts))
        opts.seed = resolved_seed
        opts.chains = _int_arg("chains", chains)
        opts.chain_id = _int_arg("chain_id", chain_id)
        opts.samples = _int_arg("samples", samples)
        opts.thin = _int_arg("thin", thin)
        opts.init_radius = _real_arg("init_radius", init_radius)
        opts.refresh = refresh
        err = ctypes.create_string_buffer(4096)
        if _lib.stanli_fixed_param_opts_check(ctypes.byref(opts), err,
                                              len(err)):
            raise ValueError(err.value.decode())
        self._prepare_run(resolved_seed, show_messages=show_messages)

        init_arr, init_ptr = self._prepare_inits(inits, opts.chains,
                                                 name="inits")
        if init_ptr is not None:
            opts.inits = init_ptr

        n_draws = int(_lib.stanli_fixed_param_n_draws(ctypes.byref(opts)))
        names, variables = self._output_schema()
        out = np.empty((opts.chains, n_draws, len(names)), dtype=np.float64)
        seconds = np.zeros(opts.chains, dtype=np.float64)
        rc = self._run_native(
            lambda m, run: _lib.stanli_fixed_param(
                m, ctypes.byref(opts), _dptr(out), _dptr(seconds), run.log_cb,
                None, run.poll, None, ctypes.byref(run.interrupted), err,
                len(err)),
            verbose=opts.refresh > 0, show_messages=show_messages)
        del init_arr
        if rc != 0:
            raise RuntimeError(f"fixed_param failed: {err.value.decode()}")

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

        opts = _LaplaceOpts()
        _lib.stanli_laplace_opts_init(ctypes.byref(opts))
        opts.seed = resolved_seed
        opts.draws = _int_arg("draws", draws)
        opts.jacobian = 1 if jacobian else 0
        opts.calculate_lp = 1 if calculate_lp else 0
        opts.refresh = refresh
        err = ctypes.create_string_buffer(4096)
        if _lib.stanli_laplace_opts_check(ctypes.byref(opts), err, len(err)):
            raise ValueError(err.value.decode())

        if mode is None:
            mode = self.optimize(seed=resolved_seed, iter=iter,
                                 jacobian=jacobian, init=init,
                                 init_radius=init_radius,
                                 show_messages=show_messages)
        else:
            self._prepare_run(resolved_seed, show_messages=show_messages)

        if isinstance(mode, OptimizeResult):
            if mode.jacobian is not None and bool(mode.jacobian) != jacobian:
                raise ValueError(
                    f"mode was found with jacobian={mode.jacobian}; pass "
                    f"the same jacobian to laplace()")
            raw_mode = np.asarray(mode.unconstrained)
        else:
            _reject_named_start("mode", mode)
            raw_mode = np.asarray(mode)
        if raw_mode.ndim != 1:
            raise ValueError(
                f"mode must be an OptimizeResult or 1-D real array of "
                f"length {self.n_unconstrained}, got shape {raw_mode.shape}")
        if raw_mode.dtype.kind not in ("i", "u", "f"):
            raise TypeError(
                f"mode must contain real numbers, got dtype {raw_mode.dtype}")
        q_mode = _as_aligned_f64(raw_mode)
        n = self.n_unconstrained
        if q_mode.shape != (n,) or not np.all(np.isfinite(q_mode)):
            raise ValueError(
                f"mode must be an OptimizeResult or ({n},) finite "
                f"unconstrained values, got shape {q_mode.shape}")

        names, variables = self._output_schema()
        out = np.empty((1, opts.draws, len(names)), dtype=np.float64)
        lp = np.empty(opts.draws, dtype=np.float64)
        lp_approx = np.empty(opts.draws, dtype=np.float64)
        started = time.perf_counter()
        rc = self._run_native(
            lambda m, run: _lib.stanli_laplace_sample(
                m, ctypes.byref(opts), _dptr(q_mode), _dptr(out), _dptr(lp),
                _dptr(lp_approx), run.log_cb, None, run.poll, None,
                ctypes.byref(run.interrupted), err, len(err)),
            verbose=opts.refresh > 0, show_messages=show_messages)
        elapsed = time.perf_counter() - started
        if rc != 0:
            raise RuntimeError(f"laplace failed: {err.value.decode()}")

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

        opts = _PathfinderOpts()
        _lib.stanli_pathfinder_opts_init(ctypes.byref(opts))
        opts.seed = resolved_seed
        opts.chain_id = _int_arg("chain_id", chain_id)
        opts.num_paths = _int_arg("num_paths", num_paths)
        opts.num_draws = _int_arg("draws", draws)
        opts.num_psis_draws = opts.num_draws
        opts.num_elbo_draws = _int_arg("num_elbo_draws", num_elbo_draws)
        opts.max_lbfgs_iters = _int_arg("max_lbfgs_iters", max_lbfgs_iters)
        opts.history_size = _int_arg("history_size", history_size)
        opts.init_alpha = _real_arg("init_alpha", init_alpha)
        opts.tol_obj = _real_arg("tol_obj", tol_obj)
        opts.tol_rel_obj = _real_arg("tol_rel_obj", tol_rel_obj)
        opts.tol_grad = _real_arg("tol_grad", tol_grad)
        opts.tol_rel_grad = _real_arg("tol_rel_grad", tol_rel_grad)
        opts.tol_param = _real_arg("tol_param", tol_param)
        opts.init_radius = _real_arg("init_radius", init_radius)
        opts.psis_resample = 1
        opts.calculate_lp = 1 if calculate_lp else 0
        opts.refresh = refresh
        err = ctypes.create_string_buffer(4096)
        if _lib.stanli_pathfinder_opts_check(ctypes.byref(opts), err,
                                             len(err)):
            raise ValueError(err.value.decode())
        if opts.num_paths != 1:
            raise ValueError(
                "multi-path Pathfinder is not available in this version: "
                "Stan 2.40's multi-path service reads past the end of an "
                "array while resampling. Use num_paths=1 for single-path "
                "Pathfinder.")
        self._prepare_run(resolved_seed, show_messages=show_messages)

        init_arr, init_ptr = self._prepare_inits(init)
        if init_ptr is not None:
            opts.inits = init_ptr

        max_draws = int(_lib.stanli_pathfinder_max_draws(ctypes.byref(opts)))
        names, variables = self._output_schema()
        vals = np.empty((max_draws, len(names)), dtype=np.float64)
        lp = np.empty(max_draws, dtype=np.float64)
        lp_approx = np.empty(max_draws, dtype=np.float64)
        path = np.empty(max_draws, dtype=np.float64)
        n_draws = ctypes.c_int64(0)
        started = time.perf_counter()
        rc = self._run_native(
            lambda m, run: _lib.stanli_pathfinder(
                m, ctypes.byref(opts), _dptr(vals), _dptr(lp),
                _dptr(lp_approx), _dptr(path), ctypes.byref(n_draws),
                run.log_cb, None, run.poll, None,
                ctypes.byref(run.interrupted), err, len(err)),
            verbose=opts.refresh > 0, show_messages=show_messages)
        elapsed = time.perf_counter() - started
        del init_arr
        if rc != 0:
            raise RuntimeError(f"pathfinder failed: {err.value.decode()}")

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

        opts = _VariationalOpts()
        _lib.stanli_variational_opts_init(ctypes.byref(opts))
        opts.seed = resolved_seed
        opts.chain_id = _int_arg("chain_id", chain_id)
        opts.algorithm = (_ADVI_MEANFIELD if algorithm == "meanfield"
                          else _ADVI_FULLRANK)
        opts.iter = _int_arg("iter", iter)
        opts.grad_samples = _int_arg("grad_samples", grad_samples)
        opts.elbo_samples = _int_arg("elbo_samples", elbo_samples)
        opts.eta = _real_arg("eta", eta)
        opts.adapt_engaged = 1 if adapt_engaged else 0
        opts.adapt_iter = _int_arg("adapt_iter", adapt_iter)
        opts.tol_rel_obj = _real_arg("tol_rel_obj", tol_rel_obj)
        opts.eval_elbo = _int_arg("eval_elbo", eval_elbo)
        opts.output_samples = _int_arg("draws", draws)
        opts.init_radius = _real_arg("init_radius", init_radius)
        err = ctypes.create_string_buffer(4096)
        if _lib.stanli_variational_opts_check(ctypes.byref(opts), err,
                                              len(err)):
            raise ValueError(err.value.decode())
        self._prepare_run(resolved_seed, show_messages=show_messages)

        init_arr, init_ptr = self._prepare_inits(init)
        if init_ptr is not None:
            opts.init = init_ptr

        names, variables = self._output_schema()
        mean_buf = np.empty(len(names), dtype=np.float64)
        out = np.empty((1, opts.output_samples, len(names)), dtype=np.float64)
        lp = np.empty(opts.output_samples, dtype=np.float64)
        lp_approx = np.empty(opts.output_samples, dtype=np.float64)
        started = time.perf_counter()
        rc = self._run_native(
            lambda m, run: _lib.stanli_variational(
                m, ctypes.byref(opts), _dptr(mean_buf), _dptr(out),
                _dptr(lp), _dptr(lp_approx), run.log_cb, None, run.poll,
                None, ctypes.byref(run.interrupted), err, len(err)),
            verbose=refresh > 0, show_messages=show_messages)
        elapsed = time.perf_counter() - started
        del init_arr
        if rc != 0:
            raise RuntimeError(f"variational failed: {err.value.decode()}")

        mean_dict = {n: float(mean_buf[i]) for i, n in enumerate(names)}
        stats = np.stack([lp, lp_approx], axis=-1)[None, :, :]
        return self._service_fit(
            names, variables, out, stats, resolved_seed, algorithm=algorithm,
            sampler_columns=("lp__", "lp_approx__"),
            sampling_seconds=[elapsed], mean=mean_dict)


_SAMPLE_DEFAULTS = {
    name: param.default
    for name, param in inspect.signature(Model.sample).parameters.items()
}
_CONTINUE_FIXED = {name: default for name, default in _SAMPLE_DEFAULTS.items()
                   if name not in _CONTINUE_ALLOWED}


# Kept separate from Model's JSON data path: functions bind typed buffers.
from ._function import Function  # noqa: E402
from .laplace import LaplaceWhitenReport, laplace_whiten  # noqa: E402
