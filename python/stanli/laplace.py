"""EXPERIMENTAL. Build a Laplace-whitened model from an ordinary one.

See `laplace_whiten`. The builder itself runs in the native library
(stanli_laplace_whiten); this module chooses the latent block and the
starting point. It hands the builder's CSC arrays straight to
`Model.whiten`, and needs scipy only to return ``report.L`` as a scipy matrix:
without scipy, ``report.L`` is the ``(indptr, indices, data)`` tuple that
`Model.whiten` also takes.
"""
import ctypes
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import _lib, _dptr, _register_mirror, _SamplePollCallback
from . import _experimental, _LAPLACE_WHITENING_ADVICE, _resolve_seed

_lib.stanli_pathfinder_mean_with_poll.restype = ctypes.c_int
_lib.stanli_pathfinder_mean_with_poll.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double), _SamplePollCallback, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_size_t]

_REPAIRS = {"abs": 0, "abs_dense": 1, "clip": 2}


@_register_mirror("stanli_laplace_whiten_opts")
class _Opts(ctypes.Structure):
    _fields_ = [("seed", ctypes.c_uint32), ("max_outer", ctypes.c_int),
                ("inner_iter", ctypes.c_int),
                ("pattern_tolerance", ctypes.c_double),
                ("threshold", ctypes.c_double), ("repair", ctypes.c_int),
                ("clip", ctypes.c_double), ("dense_pattern", ctypes.c_int),
                ("dense_hessian", ctypes.c_int),
                ("keep_precision", ctypes.c_int)]


@_register_mirror("stanli_whitening_report")
class _Report(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int64) for name in (
        "n", "n_latent", "n_theta", "nnz", "rank", "n_clipped")] + [
        ("has_spectrum", ctypes.c_int),
        ("min_eigenvalue", ctypes.c_double),
        ("max_eigenvalue", ctypes.c_double)] + [
        (name, ctypes.c_int64) for name in (
            "n_colors", "pattern_gradients", "marginal_gradients",
            "final_gradients", "outer_iterations", "outer_evaluations")] + [
        ("pattern_fallback", ctypes.c_int), ("has_precision", ctypes.c_int)]


_I64 = ctypes.POINTER(ctypes.c_int64)
_F64 = ctypes.POINTER(ctypes.c_double)
_lib.stanli_laplace_whiten_opts_init.restype = None
_lib.stanli_laplace_whiten_opts_init.argtypes = [ctypes.POINTER(_Opts)]
_lib.stanli_laplace_whiten.restype = ctypes.c_void_p
_lib.stanli_laplace_whiten.argtypes = [
    ctypes.c_void_p, _F64, ctypes.c_int64, _I64, ctypes.POINTER(_Opts),
    _SamplePollCallback, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
    ctypes.c_char_p, ctypes.c_size_t]
_lib.stanli_whitening_get_report.restype = None
_lib.stanli_whitening_get_report.argtypes = [ctypes.c_void_p,
                                             ctypes.POINTER(_Report)]
_lib.stanli_whitening_get_spec.restype = None
_lib.stanli_whitening_get_spec.argtypes = [
    ctypes.c_void_p, _F64, _I64, _I64, _I64, _F64, _F64, _F64, _F64]
_lib.stanli_whitening_get_theta.restype = None
_lib.stanli_whitening_get_theta.argtypes = [ctypes.c_void_p, _F64, _F64]
_lib.stanli_whitening_outer_message.restype = ctypes.c_char_p
_lib.stanli_whitening_outer_message.argtypes = [ctypes.c_void_p]
_lib.stanli_whitening_n_warnings.restype = ctypes.c_int64
_lib.stanli_whitening_n_warnings.argtypes = [ctypes.c_void_p]
_lib.stanli_whitening_warning.restype = ctypes.c_char_p
_lib.stanli_whitening_warning.argtypes = [ctypes.c_void_p, ctypes.c_int64]
_lib.stanli_whitening_get_precision.restype = ctypes.c_int
_lib.stanli_whitening_get_precision.argtypes = [ctypes.c_void_p, _F64]
_lib.stanli_whitening_free.restype = None
_lib.stanli_whitening_free.argtypes = [ctypes.c_void_p]


@dataclass
class LaplaceWhitenReport:
    """What `laplace_whiten` did.

    ``theta_hat`` is the marginal mode of the hyperparameters on the
    unconstrained scale (the entries of ``q_hat`` outside ``latent_index``).
    ``gradients`` counts gradient evaluations by stage, not counting
    Pathfinder, whose cost is ``pathfinder_seconds``. ``nnz_L / n**2`` is the
    fill of the factor. ``rank`` is the number of repaired eigenpairs the
    whitening carries as a low-rank correction (zero unless ``repair="abs"``
    found some). ``n_colors`` is the colour count of the Hessian pattern
    (``n`` for the dense Hessian). ``precision`` is kept only on request.
    """
    n: int
    n_latent: int
    n_theta: int
    latent_index: np.ndarray
    q_hat: np.ndarray
    theta_hat: np.ndarray
    theta_start: np.ndarray
    n_clipped: int
    min_eigenvalue: float
    max_eigenvalue: float
    nnz_L: int
    ordering: str
    perm: np.ndarray
    L: object
    gradients: dict
    pathfinder_seconds: float
    wall_seconds: float
    outer: dict = field(default_factory=dict)
    precision: object = None
    rank: int = 0
    n_colors: int = 0
    hessian: str = ""
    repair: str = ""
    seed: int = 0


def _annotated_latent(model):
    names = [name for name, notes in model.parameter_annotations().items()
             if "latent" in notes]
    if not names:
        raise ValueError(
            "no parameter is annotated @latent; pass latent=[...] or "
            "declare the random effects with @latent, for example "
            "'@latent vector[J] a;'")
    return names


def _block_index(model, latent):
    if isinstance(latent, str) or not hasattr(latent, "__iter__"):
        raise TypeError("latent must be a list of parameter names")
    latent = list(latent)
    if not latent:
        raise ValueError("latent needs at least one parameter name")
    if not all(isinstance(name, str) for name in latent):
        raise TypeError("latent must be a list of parameter names")
    seen = set()
    for name in latent:
        if name in seen:
            raise ValueError(f"latent names {name!r} twice")
        seen.add(name)
    layout = model._unconstrained_layout()
    if not layout:
        raise ValueError("this model is already whitened; build the whitened "
                         "model from the original one")
    start, ranges = 0, {}
    for name, size in layout:
        ranges[name] = (start, start + size)
        start += size
    columns = {c.split("[")[0] for c in model._column_names()}
    for name in latent:
        if name in ranges:
            continue
        what = ("is a transformed parameter or generated quantity, not a "
                "parameter" if name in columns else
                "is not a parameter of this model (data and "
                "undeclared names are not parameters)")
        raise ValueError(f"latent {name!r} {what}; the parameters are "
                         + ", ".join(repr(k) for k, _ in layout))
    index = np.concatenate([np.arange(*ranges[name]) for name in latent])
    return np.sort(index)


def _pathfinder_mean(model, seed, n):
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    # num_draws 0 lets the runtime choose the count, so that R and Python
    # share one policy.
    num_draws = 0
    mean = np.empty(n, dtype=np.float64)
    err = ctypes.create_string_buffer(4096)
    rc = model._run_native(
        lambda m, run: _lib.stanli_pathfinder_mean_with_poll(
            m, seed, 1, num_draws, _dptr(mean), run.poll, None,
            ctypes.byref(run.interrupted), err, len(err)))
    if rc != 0:
        msg = err.value.decode(errors="replace")
        if "pass init" in msg:
            raise RuntimeError(msg)
        raise RuntimeError("Pathfinder failed (" + msg
                           + "); pass init= to choose the starting point")
    return mean


def _report_factor(out, n):
    """``report.L``: a scipy CSC matrix, or the CSC tuple without scipy."""
    parts = (out["col_ptr"], out["row_idx"], out["values"])
    try:
        import scipy.sparse as sp
    except ImportError:
        return parts
    return sp.csc_matrix(parts[::-1], shape=(n, n))


def _run(model, q_start, iu, opts):
    """The native builder's result as numpy arrays and its warnings."""
    err = ctypes.create_string_buffer(4096)
    handle = None

    def call(m, run):
        nonlocal handle
        handle = _lib.stanli_laplace_whiten(
            m, _dptr(q_start), len(iu), iu.ctypes.data_as(_I64),
            ctypes.byref(opts), run.poll, None,
            ctypes.byref(run.interrupted), err, len(err))
        return 0

    try:
        # The builder's result is freed below even when the run raises
        # after the native call returned it (Ctrl-C, a callback error).
        model._run_native(call)
        if not handle:
            raise RuntimeError("laplace_whiten: "
                               + err.value.decode(errors="replace"))
        rep = _Report()
        _lib.stanli_whitening_get_report(handle, ctypes.byref(rep))
        n, k = rep.n, rep.rank
        out = dict(q_hat=np.empty(n), perm=np.empty(n, dtype=np.int64),
                   col_ptr=np.empty(n + 1, dtype=np.int64),
                   row_idx=np.empty(rep.nnz, dtype=np.int64),
                   values=np.empty(rep.nnz), c=np.empty(n),
                   b=np.empty((n, k)), w=np.empty((n, k)),
                   theta_start=np.empty(rep.n_theta),
                   theta_hat=np.empty(rep.n_theta), precision=None)
        _lib.stanli_whitening_get_spec(
            handle, _dptr(out["q_hat"]), out["perm"].ctypes.data_as(_I64),
            out["col_ptr"].ctypes.data_as(_I64),
            out["row_idx"].ctypes.data_as(_I64), _dptr(out["values"]),
            _dptr(out["c"]), _dptr(out["b"]), _dptr(out["w"]))
        _lib.stanli_whitening_get_theta(handle, _dptr(out["theta_start"]),
                                        _dptr(out["theta_hat"]))
        if rep.has_precision:
            out["precision"] = np.empty((n, n))
            _lib.stanli_whitening_get_precision(handle,
                                                _dptr(out["precision"]))
        out["message"] = _lib.stanli_whitening_outer_message(handle).decode()
        out["warnings"] = [
            _lib.stanli_whitening_warning(handle, i).decode()
            for i in range(_lib.stanli_whitening_n_warnings(handle))]
    finally:
        if handle:
            _lib.stanli_whitening_free(handle)
    return rep, out


def laplace_whiten(model, latent=None, *, init=None, seed=None, max_outer=60,
                   inner_iter=2000, pattern_tolerance=1e-6,
                   threshold=1e-6, repair="abs", clip=None,
                   hessian="coloured", keep_precision=False,
                   pattern="probe"):
    """EXPERIMENTAL. Whiten `model` around its Laplace-approximate marginal
    mode and return ``(whitened_model, report)``.

    `latent` lists the parameters (Stan names) that make up the random
    effects u; every other parameter is a hyperparameter theta. Within the
    unconstrained vector the latent block is those parameters' entries, in
    declaration order, so a simplex of K entries contributes K - 1.

    With `latent=None` the latent parameters are the ones declared `@latent`
    (`model.parameter_annotations()`), and a model with none raises. A
    `latent` list wins over the annotations when both are present.

    Steps, with the harness' fixed thresholds as defaults:

    1. Start at the Pathfinder mean (or at the unconstrained `init`) and
       take the sparsity pattern of the Hessian block over the latent
       coordinates there, entries above `pattern_tolerance` relative to the
       square root of the diagonal. `pattern="probe"`, the default, finds it
       without the dense Hessian: random-weight gradient differences along
       groups of coordinates give a superset (a missed nonzero would need a
       cancellation of probability zero), the coloured Hessian over that
       superset is thresholded, and three random central differences of the
       gradient check that nothing was missed. If a check fails the builder
       warns and uses the dense pattern. On a hierarchical model it costs a
       few hundred gradients and O(nnz) memory however many groups there
       are. `pattern="dense"` forms the dense Hessian, 2 n + 1 gradients and
       8 n^2 bytes.
    2. Maximize over theta the marginal
       ``log p(theta, u_hat(theta)) - 1/2 log det(-H_uu)``. u_hat comes from
       an inner L-BFGS over u, H_uu from central differences of the gradient
       along the pattern (one gradient pair per colour of its distance-2
       colouring), its log determinant from a sparse factorization, theta
       from an outer L-BFGS with finite differences.
    3. At the result take Q = -H and drop entries below `threshold`
       relative to ``sqrt(Q_ii Q_jj)``. `hessian="coloured"` (the default)
       differences gradients along the same colouring, at 2 (colours +
       hyperparameters) gradients and sparse storage; `hessian="dense"`
       calls `log_prob_hessian` at 2 n + 1 gradients.
    4. Factor Q with a sparse LDL^T under an approximate minimum degree
       ordering. If Q is not positive definite, repair its eigenvalues and
       warn. `repair="abs"`, the default and what the benchmark measured,
       replaces each eigenvalue below `clip` (default 1e-8) times the
       largest absolute eigenvalue by its absolute value, floored at that
       level. It does this without densifying: the few such eigenpairs
       (lambda_i, v_i) come from a Lanczos search, Q' = Q + V diag(delta)
       V^T with delta_i = max(|lambda_i|, floor) - lambda_i, and the
       whitening applies the Cholesky factor of ``D + W W^T`` (W = L^{-1}
       P V sqrt(delta)) to the sparse LDL^T factor, so the whitened
       coordinates have exactly the precision Q'. Per-gradient cost is
       O(nnz(L) + n k) for k repaired eigenvalues.
       `repair="abs_dense"` does the same with a dense eigendecomposition and
       a dense Cholesky of the repaired matrix (O(n^3), and a dense
       factor sparsified afterwards). `repair="clip"` raises every
       eigenvalue below `clip` (default 1e-3) times the largest to that
       value, which can make a negative-curvature direction much wider than
       the posterior; it is dense too.
    5. Call ``model.whiten(q_hat, perm, L, lowrank=...)``.

    Run the whitened model with ``metric="unit_e"`` and step-size-only
    adaptation (``adapt_metric=False``); a short warmup is enough. If the
    mode search stops at ``max_outer`` (or ``inner_iter``) without converging,
    the builder warns: raise that limit, or sample the whitened model with
    ``metric="diag_e"`` and metric adaptation enabled (``adapt_metric=True``).
    ``report.L`` is a scipy CSC matrix when scipy is installed, and
    otherwise the ``(indptr, indices, data)`` tuple of its CSC arrays.

    `init` is an unconstrained starting point that replaces Pathfinder.
    `keep_precision` stores the repaired Q' on the report as a dense array.
    """
    _experimental("Laplace whitening", _LAPLACE_WHITENING_ADVICE)
    t0 = time.time()
    if repair not in _REPAIRS:
        raise ValueError('repair must be "abs", "abs_dense" or "clip"')
    if hessian not in ("coloured", "dense"):
        raise ValueError('hessian must be "coloured" or "dense"')
    if pattern not in ("probe", "dense"):
        raise ValueError('pattern must be "probe" or "dense"')
    if clip is None:
        clip = 1e-3 if repair == "clip" else 1e-8
    seed = _resolve_seed(seed)
    # One session for the whole build, so no other thread can rebuild or
    # close the model between its steps. Each native call below marks
    # itself, which is what stops a callback from closing the model or
    # calling into it while the call runs.
    with model._session():
        model._prepare_run(seed)
        if latent is None:
            latent = _annotated_latent(model)
        iu = _block_index(model, latent)
        n = model.n_unconstrained
        pathfinder_seconds = 0.0
        if init is None:
            t = time.time()
            q_start = _pathfinder_mean(model, seed, n)
            pathfinder_seconds = time.time() - t
        else:
            q_start = np.ascontiguousarray(init, dtype=np.float64)
            if q_start.shape != (n,):
                raise ValueError(f"init has shape {q_start.shape}, the model has "
                                 f"{n} unconstrained parameters")
        opts = _Opts()
        _lib.stanli_laplace_whiten_opts_init(ctypes.byref(opts))
        opts.seed = seed
        opts.max_outer = max_outer
        opts.inner_iter = inner_iter
        opts.pattern_tolerance = pattern_tolerance
        opts.threshold = threshold
        opts.repair = _REPAIRS[repair]
        opts.clip = clip
        opts.dense_pattern = int(pattern == "dense")
        opts.dense_hessian = int(hessian == "dense")
        opts.keep_precision = int(bool(keep_precision))
        rep, out = _run(model, q_start, np.ascontiguousarray(iu, dtype=np.int64),
                        opts)
        # The builder's arrays are already in the form the runtime takes:
        # CSC with each column's diagonal first, and row-major n by k
        # low-rank factors.
        lowrank = (out["c"], out["b"], out["w"]) if rep.rank else None
        whitened = model.whiten(
            out["q_hat"], out["perm"],
            (out["col_ptr"], out["row_idx"], out["values"]), lowrank=lowrank)
    for message in out["warnings"]:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    spectrum = rep.has_spectrum
    gradients = {"pattern_hessian": rep.pattern_gradients,
                 "marginal_mode": rep.marginal_gradients,
                 "final_hessian": rep.final_gradients}
    gradients["total"] = sum(gradients.values())
    outer = {}
    if rep.n_theta:
        outer = dict(iterations=rep.outer_iterations,
                     evaluations=rep.outer_evaluations,
                     message=out["message"])
    return whitened, LaplaceWhitenReport(
        n=n, n_latent=len(iu), n_theta=n - len(iu), latent_index=iu,
        q_hat=out["q_hat"], theta_hat=out["theta_hat"],
        theta_start=out["theta_start"], n_clipped=rep.n_clipped,
        min_eigenvalue=rep.min_eigenvalue if spectrum else None,
        max_eigenvalue=rep.max_eigenvalue if spectrum else None,
        nnz_L=rep.nnz, ordering="amd", perm=out["perm"],
        L=_report_factor(out, n),
        gradients=gradients, pathfinder_seconds=pathfinder_seconds,
        wall_seconds=time.time() - t0, outer=outer,
        precision=out["precision"], rank=rep.rank, n_colors=rep.n_colors,
        hessian=hessian, repair=repair, seed=seed)
