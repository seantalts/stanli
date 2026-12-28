# The `stanli` command line

`stanli` runs a Stan model from the shell. It takes the arguments that a
CmdStan model executable takes and writes the CSV files that CmdStan writes,
so scripts and readers built for CmdStan work on its output. Nothing is
compiled per model: the binary embeds the Stan compiler, so you need no C++
toolchain and no separate `stanc`.

`stanli_run` is the same program under its older name.

## Install

**Homebrew** (macOS and Linux — simplest standalone install):

```sh
brew install seantalts/tap/stanli
```

**Python**: the `stanli` package installs the same command. It runs the same
C++ program through the runtime library in the wheel, so it adds no second
copy of the runtime:

```sh
pip install stanli        # or: uv tool install stanli
```

**Prebuilt binaries** ([GitHub Releases](https://github.com/seantalts/stanli/releases/latest)):
every release ships `stanli-cli-<os>-<arch>.tar.gz` for `darwin-arm64`,
`darwin-x86_64`, `linux-x86_64`, and `linux-aarch64`, and
`stanli-cli-windows-x86_64.zip`, each holding the single `stanli` executable
and its licenses, with checksums in `SHA256SUMS`. Unpack the archive and put
`stanli` on your `PATH`.

**Windows** (PowerShell): unpack the release zip into a folder and add that
folder to your `PATH`:

```powershell
$d = "$env:LOCALAPPDATA\stanli"; New-Item -ItemType Directory -Force $d | Out-Null; Invoke-WebRequest https://github.com/seantalts/stanli/releases/latest/download/stanli-cli-windows-x86_64.zip -OutFile "$env:TEMP\stanli.zip"; Expand-Archive -Force "$env:TEMP\stanli.zip" $d; [Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path", "User") + ";$d", "User")
```

Open a new terminal afterwards. `Get-FileHash -Algorithm SHA256` gives the
checksum to compare with the release's `SHA256SUMS`.

**Optional install script** (macOS arm64 and x86_64, Linux x86_64 and
aarch64): if you prefer a scripted download, `install.sh` fetches the matching
release archive, verifies it against `SHA256SUMS`, and installs `stanli` into
`~/.local/bin`:

```sh
curl -fsSL https://raw.githubusercontent.com/seantalts/stanli/main/install.sh | sh
```

Set `STANLI_VERSION=0.46.0` to pick a release, and `STANLI_INSTALL_DIR` to
install somewhere else.

## Updating

Update `stanli` using the same method you used to install it:

- **Homebrew:** `brew upgrade stanli`
- **Python:** `pip install -U stanli` (or `uv tool upgrade stanli`)
- **Install script:** re-run the `curl ... | sh` command above to fetch the
  latest release
- **Prebuilt binaries:** download the latest archive from
  [GitHub Releases](https://github.com/seantalts/stanli/releases/latest) and
  replace the `stanli` executable on your `PATH`

## Quick start

```sh
cat > normal.stan <<'STAN'
data { int<lower=0> N; vector[N] y; }
parameters { real mu; real<lower=0> sigma; }
model { y ~ normal(mu, sigma); }
STAN
echo '{"N": 4, "y": [1.2, 0.4, -0.3, 2.1]}' > normal.json

stanli normal.stan normal.json --chains 4 -o fit.csv   # fit_1.csv ... fit_4.csv
stanli summary fit_*.csv
```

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

Beside each CSV file stanli writes CmdStan's `_config.json` file:
`out_config.json` for `out.csv`. It holds the same settings as the `#` lines,
in the JSON layout that CmdStan 2.40 writes with `save_cmdstan_config=1`.
CmdStan writes this file only when asked; stanli writes it by default, and
`output save_cmdstan_config=0` turns it off. With several chains CmdStan
writes one `out_config.json` for all the files. stanli instead writes one per
file, `out_1_config.json` to `out_4_config.json`, each describing one chain.
That is the layout that CmdStanPy 2.0 reads (see below).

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

`init=` takes a radius or a JSON file of parameter values. Without
`random seed=` (or `--seed`), or with `seed=-1`, the seed comes from the
clock, as in CmdStan, so two runs give different draws. The CSV files and
their `_config.json` files record the seed that was used. A run that writes
to stdout prints it to stderr instead. Pass that seed to repeat the run.
This is the command line's default only: stanli's Python, R and JavaScript
functions keep their own seed defaults.
`output sig_figs=` sets the significant digits written. Its default of -1
writes every value exactly, with 17 significant digits.

`log_p__` from `variational` and `lp__` from `pathfinder` leave out the
constant terms of the log density, as `lp__` from `sample` does. CmdStan keeps
them in those two methods, so its values differ from stanli's by a constant
for each model. Because ADVI's convergence test compares relative changes in
the ELBO, the constant can also change the iteration at which `variational`
stops.

Run `stanli --help` for every argument and flag.

## Reading the CSV files

The files follow CmdStan's layout: the configuration as `#` lines, the
header, the draws, the adaptation block and the elapsed times. These readers
take them as they take CmdStan's own files:

- R: `cmdstanr::read_cmdstan_csv()`, which stanli's tests run on the files
  of every method, and from there the `posterior` package's draws formats.
- CmdStan itself: its `generate_quantities` and `laplace` methods read
  stanli's sample and optimize files.
- Python: CmdStanPy 1.3's `cmdstanpy.from_csv()` reads the files of
  `sample`, `optimize`, `variational`, `pathfinder` and `laplace`, and
  ArviZ 0.23's `az.from_cmdstan(posterior=[...])` reads the sample files.
  CmdStanPy 2.0's `from_csv()` reads them through the `_config.json` files:
  give it one CSV or config file, a list of CSV files, a glob, or the
  directory. It reads `sample`, `optimize`, `variational`, `pathfinder` and
  `laplace` (CmdStanPy 2.0 does not load `generate_quantities` files this
  way). For `laplace` it also needs the `optimize` run named by `mode=`,
  with its own `_config.json` file and the same `jacobian`, so a `laplace`
  run that optimizes first, or that takes its mode from JSON, does not load.
  ArviZ 1.x reads only CmdStanPy fits.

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
