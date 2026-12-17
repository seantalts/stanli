# tools/hp

A high-precision reference for stanli's log density and gradient, used to
measure how far CmdStan and stanli each are from the true value.

The reference is an mpmath interpreter over stanli's MIR (`stanc --O0
--debug-optimized-mir`, from the pinned stanc3; see
[Where the MIR comes from](#where-the-mir-comes-from)). It evaluates
`log_prob_propto_jacobian` at 80 digits with the same propto term dropping
as Stan Math. It needs `mpmath` and, for
speed, `gmpy2` and `numpy` (for [the dense path](#the-dense-path)); point
`PYTHONPATH` at a directory holding them. Without `numpy` the results are the
same, only slower.

It is also the oracle of the [default tier](../../TESTING.md#the-default-tier):
`contract.py` holds that tier's gate, and `hp_eval.py` scores every arm with
it ([The default gate](#the-default-gate)).

## One model

    PYTHONPATH=... tools/hp/hp_eval.py radon_pooled --out /tmp/hp
    PYTHONPATH=... tools/hp/hp_eval.py gp_pois_regr --dps-check --timeout 600

For each of the three recorded points it prints, per arm (`cmds` CmdStan
reference values, `defa` `build-rel/stanli_check` or the binary that
`--check` names), the log-density and
gradient error. Build `stanli_check` first. `--dps-check` repeats point 0
at twice the precision to show that the reference has converged.
`--no-grad` skips gradients, `--skip-stanli` skips the stanli arm.

Gradients: up to `--full-grad-max` (300) unconstrained parameters the
reference is a central finite difference per coordinate at step
`10^-(dps/3)`. Above that it is `--dirs` (4) directional derivatives along
unit vectors drawn from `random.Random("MODEL:POINT:K")`, each by a central
difference with two evaluations. The seeds are in the output JSON.
`--grad-index 1,387` adds, above that size, a central difference along each
listed coordinate (1-based, as the ULP ledger names gradient entries), stored
as `grad_coord` in the point's entry. `--coord-sample K` adds `K` coordinates
drawn with the seed `MODEL:POINT:coords`, because a projection dilutes the
error of one coordinate by about `1/sqrt(n)`. `--all-coords` takes the full
gradient at any size. `--jobs J` runs the evaluations of a gradient in `J`
processes forked from the one that prepared the data.

A model given as a path to a `.stan` file is read with the `.json` file
beside it (or no data). It has no CmdStan values; use it for the fixtures
corpus and for scaled data, such as the files of `tools/gen_size_sweep.py`.

Transformed parameters and generated quantities:

    PYTHONPATH=... tools/hp/hp_eval.py epinow2_estimate_infections --wa infections.56
    PYTHONPATH=... tools/hp/hp_eval.py MODEL --wa mu sigma.2

`--wa` also runs the model's `generate_quantities` MIR at each point and
stores the whole write_array row, with CmdStan's column names, under `wa` in
the point's entry. A variable whose value depends on an `_rng` call is left
out and listed under `wa_refused` with the function. For each named column,
or every column of a named variable, it prints the 80-digit value and each
arm's distance from it in ULPs of the magnitude of CmdStan's value, the
scale that the replay gate uses for write_array. With no names it only
stores the row, which `ledger_accuracy.py` reads.

Errors, in `metrics.py`: log density `|a-b| / max(|a|,|b|,1)`; full gradient
`max|g-r| / max(1, max|g|, max|r|)`; directional `|g.v - D| / max(1,
|g_cmdstan|_2)` with `|v| = 1`, where `g` is the arm's gradient and `D` the
reference derivative.

## The default gate

At each point `hp_eval.py` stores under `cond` the condition scale `A` of
the log density (`lp`, and `lp_nudge` with `--nudges`), of each gradient entry
(`grad`), of each direction (`dirs`) and of each sampled coordinate
(`grad_coord`). Under `gate` it stores, for each arm, the verdict of the log
density and a summary of the gradient's verdicts: the count of each verdict,
the worst one, the largest `ratio = |y - t| / (u S)` and the largest
condition number. A value passes the bound when its ratio is at most 20.
The printed `gate` line gives the verdict and the ratio.

The verdicts, from best to worst:

- `pass`: within `k u S`.
- `cmdstan`: outside that, but no farther from the true value than CmdStan
  (for a value with method error, within CmdStan's distance plus `k u S`).
- `method`: the value depends on a function that approximates by design
  (`method_error` in the point's entry lists them) and there is no CmdStan
  value.
- `ill_conditioned`: passes only with a condition number above `2^19`.
- `fail`.

`A` comes from the terms of the target, which the evaluator records in each
evaluation (`Interp.logp(theta, record=True)`, `Interp.terms`). Each density
records its elements through `mpvals.term_sum`, and `Interp.add_target`
keeps them only when they add up to the increment, so the terms always sum
to the target. `--nudges R` adds the sensitivity to `R` 1-ULP nudges of the
point. [TESTING.md](../../TESTING.md#the-default-tier) gives the formula,
the reasons for `k = 20` and `2^19`, and the limits of both estimates.

The gate is `|y - t| <= max(20 * 2^-53 * S, |c - t|)`, or `|y - c| <=
10 * ulp(c)` for a finite CmdStan value `c`: by the second clause, a value
within 10 ULP of CmdStan passes, as `cmdstan` with the reason
`cmdstan_ulps`. Scoring CmdStan itself drops both clauses that use `c`.

**Provenance.** The calibration numbers in this README and in TESTING.md were
measured against CmdStan on MIR from stanc3 `1083383`, not `6909f36`,
which `deps/pins.env` pinned at the time. The pin has moved since, and the
calibration has not been repeated against the current pin.

## Points

`--point-profile` picks named points instead of `--points`:

| profile | points |
| --- | --- |
| `default` | 0, 1, 2: the points of the CmdStan references |
| `extended` | also 3 and 4, stanli_check's other points (`contract.point_value` is `check_status.eval_point`, the Python copy of `eval_point` in `tools/check_protocol.hpp`) |
| `near-mode` | `near0` to `near2`: a centre plus 1e-3 times a seeded random sign in each coordinate. The centre is `--center FILE`, a JSON list of unconstrained values such as a posterior mode; without it, zero, which is not a mode |
| `tail` | `tail4`, `tail8`: point 3's coordinates scaled to at most 4 and 8 |
| `all` | all of these |

CmdStan has values only at 0 to 2, and stanli_check runs only 0 to 4. At the
other points the entry stores `theta`, and `--engine-values FILE` (a JSON
object `{"POINT": [lp, g1, ...]}`) scores any engine that can evaluate there.

## The dense path

`mpdense.py` keeps a data matrix of at least 2^16 doubles as a `DMat`, a
numpy array that reads like a `Mat` and makes mpf values on demand, and it
multiplies matrices of at least 2^15 multiply-adds exactly. Each row of the
left factor and each column of the right factor is written as integers times
a power of two. The integers are split into limbs of 8 to 40 bits, with
`bits_a + bits_b + ceil(log2 K) <= 53`, so that BLAS adds up `K` limb products
without rounding, whatever its order or its use of FMA. The limb products are
added exactly in int64 digits, and each entry is rounded once. The result is
the exact product rounded to the working precision, at least as accurate as
the `mp.fsum` of mpf products. Without numpy, for non-finite entries, or for
a row that spans more than 4096 bits, the mpmath path runs.
`STANLI_HP_DENSE=0` turns the fast path off.

The module pins BLAS to one thread, because a forked worker deadlocks in a
BLAS thread pool that its parent started.

For `nn_rbm1bJ100` (a 60,000 x 785 data matrix times a 785 x 100 parameter
matrix) one log density took over 11 minutes without finishing and held 9 GB
of mpf data. It now takes 32 to 54 s, and the whole model (3 points, 4
directions, `--jobs 8`) 449 s; each worker process reaches 12.3 GB, so `--jobs 8` needs
proportionally more memory in total. Most of the rest is the 6 million `tanh` calls
and the conversion of the product to mpf.

## Functions

Beyond Stan's arithmetic, densities and transforms, the evaluator has:

- `csr_matrix_times_vector`; `qr_thin_Q`, `qr_thin_R`, `qr_R`, and `qr_Q` for
  a matrix with no more rows than columns. R's diagonal is made non-negative,
  as Stan Math does, which makes the decomposition unique for full-rank
  input. A zero on that diagonal, or the full `qr_Q` of a tall matrix, is
  refused, because Stan's result then depends on Eigen's Householder vectors.
- `rows_dot_product`, `columns_dot_product`, their `_self` forms, and the
  `unit_vector` transform.
- `map_rect`, run job by job.
- With method error, marked in `method_error`:
  - `algebra_solver`, `solve_newton`, `solve_powell` and their `_tol` forms
    (`mpsolve.py`): Newton's method until the root is exact to the working
    precision. Stan's tolerances and `max_num_steps` are not used, so a point
    where Stan rejects for running out of steps gets a value here. With
    several roots, the two solvers can find different ones.
  - `integrate_1d`, `integrate_1d_double_exponential`,
    `integrate_1d_gauss_kronrod` and their `_tol` forms: mpmath's tanh-sinh
    quadrature, with Stan Math's `xc` (the signed distance to the nearest
    limit, splitting at 0; always NaN for Gauss-Kronrod).
  - `ode_rk45`, `ode_bdf`, `ode_adams`, `ode_ckrk`, their `_tol` forms and
    `integrate_ode_*`: mpmath's Taylor-series integrator (`mp.odefun`). Stiff
    systems are too slow for it and reach the timeout. A Taylor series is
    wrong without warning where the right-hand side has a kink, such as
    linear interpolation of data, so `check_ode` in `mpinterp.py` also
    solves the system with a Dormand-Prince 5(4) integrator at a tolerance
    of 1e-16 for each step. When the two differ in any component by more than 1e-12 of that
    component's largest value, the model stops with `Unsupported`.
    `beeguts_guts_sd` and `rbioacc_odetk` stop there.
  - `wiener_lpdf` with four parameters: the full small-time or large-time
    series, whichever converges faster. Stan Math stops them at an error
    bound of 1e-6.

Not supported: the adjoint ODE solver (`ode_adjoint_tol_ctl`), the DAE solver,
the five- and seven-parameter `wiener_lpdf`, and `_rng` functions in the log
density. A model that needs one stops with `Unsupported`.

## The corpus

    PYTHONPATH=... tools/hp/survey.py --out /tmp/hp --jobs 6 -- --dps-check
    PYTHONPATH=... tools/hp/report.py /tmp/hp

`survey.py` runs `hp_eval.py` once per model and skips models that already
have a JSON file, so an interrupted run resumes. A model that exceeds
`--timeout` is recorded as a timeout, with the points it finished. `report.py` prints coverage, the validity gate and error quantiles.

Validity: a model is used for conclusions only if every CmdStan and stanli
default error is below 1e-12. Otherwise it is `ill_conditioned` (a member of
`verify_refs.ILL_CONDITIONED`) or `gate_fail`.

## The accuracy columns of TESTING.md

    PYTHONPATH=... tools/hp/survey.py --out /tmp/hp --jobs 26 --timeout 2400 -- --skip-stanli --wa
    PYTHONPATH=... tools/hp/accuracy.py /tmp/hp --check build-rel/stanli_check
    python3 tools/gen_docs.py

`accuracy.py` writes
[`docs/internal/artifacts/accuracy.json`](../../docs/internal/artifacts/accuracy.json).
It scores every log density, gradient entry and write_array value that has an
80-digit value. It scores CmdStan's recorded value and the value that
`stanli_check` gives now. A score is the distance from the 80-digit value in
ULP, with the same scale as the replay gate. For a log density or
write_array value that is exactly 0 in CmdStan, the score counts the
doubles between the value and the 80-digit value, as the gate does.

For each model and kind of value, the record has:

- the number of values scored
- the mean and the largest distance for each engine
- `worse`, the values where stanli is more than 10 ULP from the true value and
  farther from it than CmdStan. A value that both engines miss by more than
  1e6 ULP is not listed there.

`--only MODEL ...` scores the named models and merges them into the existing
record. The survey takes about 40 minutes on 26 cores, and the scoring takes
about 3 minutes. Run both on macOS arm64, where the CmdStan references were
recorded, after a change that moves results.

## The ULP ledger

    PYTHONPATH=... tools/hp/ledger_accuracy.py --check build-rel/stanli_check
    PYTHONPATH=... tools/hp/ledger_accuracy.py --only ldaK5 --switch NO_REROLL NO_REROLL+NO_PARTITION
    PYTHONPATH=... tools/hp/ledger_accuracy.py HP_DIR --census --only ch12_m12_5 --switch NO_REROLL

Scores each `main` entry of the `true_values` in `tests/ulp_ledger.json`
against the 80-digit values that the entry stores. For the value that is
farthest from its true value, it prints how many ULPs of the stored scale
each engine is from it, and `OVER` when stanli is farther than the entry's
bound on this platform. `--switch` repeats the stanli run with
`STANLI_<NAME>` set and adds a column for it. `--census` scores every value
of the listed models against the 80-digit values in `HP_DIR` instead
(write_array values need a run with `--wa`), and counts how often stanli is
the closer one.

    PYTHONPATH=... tools/hp/ledger_accuracy.py HP_DIR --write-true-values

Refreshes the existing entries of the ledger's `true_values`, which the
corpus replay checks stanli against
([TESTING.md](../../TESTING.md#true-values)). Each entry keeps the values
that it lists. They get their 80-digit values from `HP_DIR` again, and the
bound becomes the largest distance of stanli from them over the points. A
refresh never raises a bound. An entry that cannot be refreshed keeps what
it had, and the run prints why: no 80-digit run, directional derivatives
only, a point that CmdStan rejects, stanli farther from a true value than
the old bound, or stanli more than 5 ULP farther from it than CmdStan.
`--only` limits the run to some models. A refreshed entry keeps its
`platform_bounds`, which `tools/verify_refs.py --truth-bounds-from` writes
from replay logs of other platforms. The tool adds no entries. The ledger
stores no condition scale: the replay scores the default gate with `A = 0`,
and only `hp_eval.py` scores the full `A`.

## Where the MIR comes from

`common.py` compiles each model with `deps/stanc3/stanc`, which
`tools/dev_setup.sh` builds from `STANC3_SRC_SHA` in `deps/pins.env`, the
same stanc3 that stanli embeds. Before the first compile it checks that
`deps/stanc3/stanc.src`, the record of that build, names this revision, and
it stops with the command that rebuilds the compiler when it does not.
Other tools read stanli's portable MIR (`STANLI6:`). The reference reads
stanc3's own S-expression MIR instead, so that it does not depend on
`compiler/ocaml/portable_mir.ml`, and a bug there shows up as a difference
from the reference.

The S-expression format has no schema of its own. It is the printed form of
stanc3's MIR types (`Program.t`, `Stmt.Fixed`, `Expr.Fixed`) at the pinned
revision. `sexp.py` parses it into nested lists, and `mpinterp.py` reads:

- the program fields `functions_block` (each with `fdname`, `fdargs` and
  `fdbody`), `prepare_data`, `log_prob` and `generate_quantities`;
- statements and expressions as `((pattern P) (meta M))`, where an
  expression's meta holds its type and its autodiff level (`pat`, `meta`,
  `ty_of` and `ad_of` in `mpinterp.py`);
- the fields of the statement patterns, such as `decl_id`, `decl_type`
  and `initialize` of `Decl`, `loopvar`, `lower`, `upper` and `body` of
  `For`, `constrain` and `dims` of `FnReadParam`, and `var` of
  `FnWriteParam`.

A pin bump can change any of these. `tests/test_hp_reference.py` and
`tests/test_hp_oracle.py` compile small models through them to catch that.

## Other files

`census.py` (with the same pinned stanc3, or the one that `--stanc` names)
and `census_report.py` record why multiprecision stanli (Stan Math with a
wider scalar type) was not used.
`mpinterp.py` is the interpreter; `mpdens.py`, `mpextra.py`, `mpfun.py`,
`mptrans.py` and `mpvals.py` hold densities, transforms, functions and value
types. `contract.py` holds the default gate, the condition scale, the points
and the parallel evaluations; `mpdense.py` the dense path; `mpsolve.py` the
algebraic solver. Tests are in `tests/test_hp_reference.py` and
`tests/test_hp_oracle.py`.
