# stanli

Stanli is a Stan Language Interpreter. It runs upstream Stan (the `stanc3`
compiler, Stan Math, and Stan's algorithms and services) with **no C++
toolchain** on your machine. Across <!--gen:benchmark_models-->404<!--/gen-->
real models, median gradients are **<!--gen:corpus_median-->2.69x<!--/gen-->**
faster than CmdStan's and total end-to-end compile+sample time is
**<!--gen:corpus_total_median-->28x<!--/gen-->** faster
([benchmarks](docs/benchmarks.md)).

[![PyPI](https://img.shields.io/pypi/v/stanli.svg)](https://pypi.org/project/stanli/)
[![npm](https://img.shields.io/npm/v/@seantalts/stanli.svg)](https://www.npmjs.com/package/@seantalts/stanli)
[![wheels](https://github.com/seantalts/stanli/actions/workflows/wheels.yml/badge.svg)](https://github.com/seantalts/stanli/actions/workflows/wheels.yml)
[![R](https://github.com/seantalts/stanli/actions/workflows/r.yml/badge.svg)](https://github.com/seantalts/stanli/actions/workflows/r.yml)
[![License](https://img.shields.io/pypi/l/stanli.svg)](LICENSE)

**Try it in your browser, no install:**
[seantalts.github.io/stanli](https://seantalts.github.io/stanli/) compiles and
samples Stan models directly in a browser tab via WebAssembly.

## Install

Every language package wraps the same StanLIR runtime, so a model gives the
same draws from Python, R, or JavaScript.

| Language | Install | Guide |
| --- | --- | --- |
| **Python** | `pip install stanli` | [python/README.md](python/README.md), [PyPI](https://pypi.org/project/stanli/) |
| **R** | `install.packages("stanli", repos = "https://seantalts.r-universe.dev")` then `stanli_install()` | [r/README.md](r/README.md) |
| **Browser / Node** | `npm install @seantalts/stanli` | [js/README.md](js/README.md), [npm](https://www.npmjs.com/package/@seantalts/stanli) |

The Python wheel depends only on NumPy and bundles the compiler and runtime.
In R, `stanli_install()` downloads the matching prebuilt runtime once per
release. You never compile C++ or Stan Math.

## 30-second example

```python
import stanli

model = stanli.Model(stan_file="eight_schools.stan", data={"J": 8, "y": y, "sigma": s})
fit = model.sample(seed=1, chains=4, warmup=1000, samples=1000)

fit["mu"].mean()          # every draw of a column, chains concatenated
print(fit.summary())      # stansummary-compatible table
print(fit.diagnose())     # divergences, treedepth, E-BFMI, R-hat, ESS
```

Four chains run in parallel by default, each with its own RNG stream, so
parallel runs are byte-identical to sequential runs. See the
[Python](python/README.md), [R](r/README.md), and [JavaScript](js/README.md)
guides for full language examples.

## What is included

- **Inference algorithms (Python & R):** NUTS with CmdStan adaptation
  (`diag_e`, `dense_e`, or `unit_e` metric, custom initial step size and
  inverse metric, chain continuation), L-BFGS optimization, mean-field and
  full-rank ADVI, single-path Pathfinder, Laplace approximation, and
  fixed-parameter sampling.
- **Generated quantities & Stan functions:** Every CSV column CmdStan writes
  in CmdStan order, plus calling pure Stan functions directly from Python or
  C++.
- **Ecosystem integration:** Built-in BridgeStan interface (including
  `nutpie`), ArviZ in Python, and automatic `posterior::as_draws*`,
  `bayesplot`, `loo`, `tidybayes`, `rstan`, `brms`, and `rmsb` compatibility
  in R.
- **Within-chain parallelism:** Multi-threaded `reduce_sum` and
  `reduce_sum_static` ([docs/native-reduce-sum.md](docs/native-reduce-sum.md)).
- **Platforms:** Prebuilt binaries for macOS (arm64, x86_64), Linux
  (manylinux_2_28 x86_64, aarch64), and Windows x86_64, plus WebAssembly for
  browsers, Node, and webR.

## Verified correctness and speed

- **Speed:** Across <!--gen:benchmark_models-->404<!--/gen--> models, the
  median gradient is <!--gen:corpus_median-->2.69x<!--/gen--> faster than
  CmdStan's ([benchmarks](docs/benchmarks.md)).
- **Model coverage:** We compare <!--gen:corpus_reference_models-->418<!--/gen-->
  models against CmdStan's recorded log densities and gradients at three
  points each. In the posteriordb subset,
  the <!--gen:corpus_verified-->118/120<!--/gen--> verified models match
  CmdStan's log density and full gradient; of those
  all <!--gen:corpus_verified_n-->118<!--/gen-->,
  exactly <!--gen:corpus_bitwise-->55<!--/gen--> are bitwise identical, and
  the worst relative deviation is <!--gen:corpus_worst-->7.1e-13<!--/gen-->
  ([every model](TESTING.md#every-model)).
- **Language & distribution coverage:** We test stanc3's own language suite
  ([tests/stanc3_good/README.md](tests/stanc3_good/README.md)), all
  of the <!--gen:lang_verified-->14/14<!--/gen--> regression models
  ([tests/regressions/README.md](tests/regressions/README.md)), 71 of 72
  densities, and all 105 CDF/LCDF/LCCDF functions
  ([docs/coverage.md](docs/coverage.md)).
- **Testing & install size:** See [TESTING.md](TESTING.md) for the full
  verification contract and [docs/install-size.md](docs/install-size.md) for
  the ~11 MB wheel / ~30 MB shared library breakdown.

## How it works

`stanc3` parses and optimizes your Stan model into portable MIR. Stanli lowers
it into **StanLIR** (backed by a unified Stan standard library with
`@vjp(...)` custom derivatives), folds data-known constants, and generates the
reverse-mode autodiff program once when the model loads. Execution starts
immediately in the StanLIR interpreter while the **Cranelift native JIT**
compiles hot programs to machine code asynchronously in the background (using
Apple Accelerate BLAS on macOS). In browsers, Node, and webR, a **WASM
SIMD128 JIT** compiles hot blocks with a clean scalar/interpreter fallback.

Read [docs/how-it-works.md](docs/how-it-works.md) for the full explanation or
[docs/lowering-walkthrough.md](docs/lowering-walkthrough.md) to trace three
models step by step.

## Documentation

Browse the full map in [docs/README.md](docs/README.md).

- **User guides:** [Python](python/README.md), [R](r/README.md),
  [JavaScript](js/README.md), [Coming from cmdstanr](docs/from-cmdstanr.md),
  [Teaching with stanli](docs/teaching.md),
  [Within-chain `reduce_sum`](docs/native-reduce-sum.md)
- **Reference & benchmarks:** [TESTING.md](TESTING.md),
  [Distribution coverage](docs/coverage.md),
  [Benchmarks](docs/benchmarks.md),
  [WASM & interpreter benchmarks](docs/interpreter-wasm-benchmarks.md),
  [`lp__` and dropped constants](docs/lp-constant.md)
- **Architecture & contributing:** [How it works](docs/how-it-works.md),
  [Lowering walkthrough](docs/lowering-walkthrough.md),
  [Hacking on stanli](docs/hacking.md), [Releasing](RELEASING.md)
