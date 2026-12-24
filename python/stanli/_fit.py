"""Fit, Summary, OptimizeResult, diagnostics, and ArviZ conversion."""
import ctypes
import inspect

import numpy as np

from . import _abi
from ._output import _fmt
from ._runtime import (
    SAMPLER_COLUMNS,
    _N_SUMMARY_STATS,
    _SUMMARY_STATS,
    _as_aligned_f64,
    _dptr,
    _lib,
)
from ._variables import (
    _bracket,
    _resolve,
    _scalar_variables,
    _tuple_leaves,
    _tuple_values,
    _variable_indices,
)


_SUMMARY_COLUMNS = (
    ("Mean", _abi.STANLI_STAT_MEAN, 4),
    ("MCSE", _abi.STANLI_STAT_MCSE_MEAN, 4),
    ("StdDev", _abi.STANLI_STAT_SD, 4),
    ("5%", _abi.STANLI_STAT_Q5, 4),
    ("50%", _abi.STANLI_STAT_Q50, 4),
    ("95%", _abi.STANLI_STAT_Q95, 4),
    ("ESS_bulk", _abi.STANLI_STAT_ESS_BULK, 0),
    ("ESS_tail", _abi.STANLI_STAT_ESS_TAIL, 0),
    ("R_hat", _abi.STANLI_STAT_RHAT, 3),
)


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
        out = ["name".ljust(w)
               + "".join(h.rjust(11) for h, _, _ in _SUMMARY_COLUMNS)]
        for i, n in enumerate(self.names):
            r = self.stats[i]
            cells = [_fmt(r[idx], prec) for _, idx, prec in _SUMMARY_COLUMNS]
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
        need = _lib.stanli_diagnose_report(_dptr(d), n_chains, n_draws, n_cols,
                                           arr, _dptr(st), self.max_depth,
                                           None, None, buf, init_cap)
        if need > init_cap:
            buf = ctypes.create_string_buffer(int(need))
            _lib.stanli_diagnose_report(_dptr(d), n_chains, n_draws, n_cols,
                                        arr, _dptr(st), self.max_depth,
                                        None, None, buf, len(buf))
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

        arviz_names = {
            "lp__": "lp",
            "accept_stat__": "acceptance_rate",
            "stepsize__": "step_size",
            "treedepth__": "tree_depth",
            "n_leapfrog__": "n_steps",
            "divergent__": "diverging",
            "energy__": "energy",
        }

        def sampler(stats):
            out = {}
            for i, n in enumerate(self.sampler_columns):
                name = arviz_names.get(n, n.rstrip("_"))
                col = stats[:, :, i]
                out[name] = col.astype(bool) if name == "diverging" else col
            return out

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

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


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
