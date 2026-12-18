# The `stanli` command line

`stanli` runs a Stan model from the shell. It takes the arguments that a
CmdStan model executable takes and writes the CSV files that CmdStan writes,
so scripts and readers built for CmdStan (cmdstanr's `read_cmdstan_csv`,
`posterior`, `stansummary`) work on its output. Nothing is compiled per
model: the binary embeds the Stan compiler.

`stanli_run` is the same program under its older name.

## Running a model

CmdStan's syntax, with the model file in place of the model executable:

```sh
stanli model.stan sample num_samples=1000 num_chains=4 \
  data file=data.json output file=out.csv
```

The same run with flags:

```sh
stanli model.stan data.json --chains 4 --samples 1000 -o out.csv
```

The two styles can be mixed. Leave out the data file for a model that has no
data. `sample` is the default method. The model can also be stanli's portable
MIR, the `STANLI6:` text that `stanli-compile` writes.

With `num_chains` above 1, `output file=out.csv` writes one file per chain,
named by chain id: `out_1.csv` to `out_4.csv`, or `out_3.csv` and `out_4.csv`
for `id=3 num_chains=2`. Each file holds the configuration as `#` lines, the
seven sampler columns, the step size and inverse metric after warmup, and the
elapsed times. Unlike CmdStan, which writes the first chain's `id` in every
file, each file records the id of the chain it holds.

Without an output file the draws go to stdout as plain CSV with no `#` lines,
chain after chain. Add `--sampler-stats` to include the sampler columns
there.

## Methods

| Method | Columns | Notes |
| --- | --- | --- |
| `sample` | `lp__`, `accept_stat__`, `stepsize__`, `treedepth__`, `n_leapfrog__`, `divergent__`, `energy__`, then the model's | NUTS with `metric=diag_e`, `dense_e` or `unit_e`, `metric_file=`, and every `adapt` setting. |
| `sample algorithm=fixed_param` | `lp__`, `accept_stat__`, then the model's | The parameters stay at the starting point. |
| `optimize` | `lp__`, then the model's | L-BFGS. `jacobian=1` finds the mode on the unconstrained scale. `save_iterations=1` is not supported. |
| `variational` | `lp__`, `log_p__`, `log_g__`, then the model's | `algorithm=meanfield` or `fullrank`. The first row is the mean of the approximation. |
| `pathfinder` | `lp_approx__`, `lp__`, `path__`, then the model's | Single path only: `num_paths` must be 1, which is stanli's default. `save_single_paths=1` is not supported. |
| `laplace` | `log_p__`, `log_q__`, then the model's | `mode=` takes an optimize CSV or a JSON file of parameter values. Without it, stanli runs `optimize` first with the same `jacobian`. |
| `generate_quantities` | the generated quantities | `fitted_params=` takes a CmdStan CSV. With `num_chains=N` it reads one file per chain, named as the output files are. |

`init=` takes a radius or a JSON file of parameter values. `random seed=`
defaults to 1, so a run without a seed is still reproducible.
`output sig_figs=` sets the significant digits written. Its default of -1
writes every value exactly, with 17 significant digits.

`log_p__` from `variational` and `lp__` from `pathfinder` leave out the
constant terms of the log density, as `lp__` from `sample` does. CmdStan keeps
them in those two methods, so its values differ from stanli's by a constant
for each model. Because ADVI's convergence test compares relative changes in
the ELBO, the constant can also change the iteration at which `variational`
stops.

Run `stanli --help` for every argument and flag.

## Summaries and diagnostics

```sh
stanli summary out_1.csv out_2.csv out_3.csv out_4.csv
stanli summary out_*.csv --sig-figs 3 --percentiles 10,50,90 --csv-file sum.csv
stanli diagnose out_*.csv
```

`summary` prints the mean, its Monte Carlo standard error, the standard
deviation, quantiles, bulk and tail ESS, and R-hat for every column, skipping
saved warmup rows. `diagnose` checks divergences, saturation of the maximum
tree depth, E-BFMI, R-hat, and ESS. Both use the estimators that `stansummary`
uses. `--summary` and `--diagnose` on a model run print the same reports to
stderr when the run ends.
