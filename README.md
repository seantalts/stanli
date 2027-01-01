# stanli

Stanli is a Stan Language Interpreter. It runs upstream Stan (the `stanc3`
compiler, Stan Math, and Stan's algorithms and services) with **no C++
toolchain** on your machine. Across <!--gen:benchmark_models-->415<!--/gen-->
real models, median gradients are **<!--gen:corpus_median-->4.80x<!--/gen-->**
faster than CmdStan's, with an estimated
**<!--gen:corpus_total_median-->39x<!--/gen-->** speedup in total
compile+sample time (model setup plus warm gradient time over a fixed
gradient budget; see [docs/benchmarks.md](docs/benchmarks.md) for the
measured revision and [methodology](docs/benchmarks.md#total-sampling-estimate)).

[![PyPI](https://img.shields.io/pypi/v/stanli.svg)](https://pypi.org/project/stanli/)
[![npm](https://img.shields.io/npm/v/@seantalts/stanli.svg)](https://www.npmjs.com/package/@seantalts/stanli)
[![wheels](https://github.com/seantalts/stanli/actions/workflows/wheels.yml/badge.svg)](https://github.com/seantalts/stanli/actions/workflows/wheels.yml)
[![R](https://github.com/seantalts/stanli/actions/workflows/r.yml/badge.svg)](https://github.com/seantalts/stanli/actions/workflows/r.yml)
[![License](https://img.shields.io/pypi/l/stanli.svg)](LICENSE)

**Try a demo in your browser, no install:**
[seantalts.github.io/stanli](https://seantalts.github.io/stanli/) compiles and
samples Stan models directly in a browser tab via WebAssembly.

## Install

Every language package wraps the same StanLIR runtime and Stan algorithms
(see [TESTING.md](TESTING.md) for cross-platform numerical tolerances).

| Language | Install | Update | Guide |
| --- | --- | --- | --- |
| **Python** | `pip install stanli` | `pip install -U stanli` | [python/README.md](python/README.md), [PyPI](https://pypi.org/project/stanli/) |
| **R** | `install.packages("stanli", repos = c("https://seantalts.r-universe.dev", "https://cloud.r-project.org"))` | Re-run `install.packages(...)` | [r/README.md](r/README.md) |
| **Browser (WASM)** | `npm install @seantalts/stanli` | `npm install @seantalts/stanli@latest` | [js/README.md](js/README.md), [npm](https://www.npmjs.com/package/@seantalts/stanli) |
| **Command line** | [Prebuilt binaries](https://github.com/seantalts/stanli/releases/latest), `brew install seantalts/tap/stanli`, or `pip install stanli` | `brew upgrade stanli`, `pip install -U stanli`, or download latest binary | [docs/cli.md](docs/cli.md) |

The Python wheel depends only on NumPy, and both it and the prebuilt R-universe
package bundle the compiler and runtime—you never compile C++ or Stan Math.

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
[Python](python/README.md), [R](r/README.md), [JavaScript](js/README.md), and
[CLI](docs/cli.md) guides for full language examples.

## What is included

- **Inference algorithms (Python & R):** NUTS with CmdStan adaptation
  (`diag_e`, `dense_e`, or `unit_e` metric, custom initial step size and
  inverse metric, chain continuation), L-BFGS optimization, mean-field and
  full-rank ADVI, single-path Pathfinder, Laplace approximation,
  fixed-parameter sampling, and WALNUTS (R and JavaScript).
- **Sampling starts at once, then speeds up:** the first gradients run on a
  direct IR walker with no compile wait. Meanwhile [`veclift`](https://github.com/seantalts/veclift)
  compiles the model to machine code (on a spare core when one is free), and
  the chains switch to it mid-run with bit-identical finite results. It emits
  ARM64 NEON, x86-64 (SSE2, SSE4.1, AVX2/FMA, or opt-in AVX-512), and
  WebAssembly SIMD128 (browsers, Node.js, and webR).
- **Within-chain parallelism without rewriting your model:** explicit
  `reduce_sum` / `reduce_sum_static` and automatic outlining of heavy
  independent `for` loops (including data-segmented loops with resetting
  recurrences) run across threads with bit-identical draws across `auto` and
  all `threads_per_chain > 1` (explicitly pinned `threads_per_chain = 1`
  skips automatic loop outlining to run inline without outlining overhead,
  agreeing to floating-point tolerance on log density and gradients). On
  8 cores with no `reduce_sum` rewrite, `cm_invgaussian` runs
  **6.9× faster** and a 100-subject continuous-time state-space model
  (`ctsem_ctsm_post4_100`) runs **5.8× faster** automatically. In Python and R,
  pass
  `threads_per_chain > 1` (or `"auto"` in Python); in the C API and `stanli`
  CLI, spare cores are used automatically for slow outlined loops when fewer
  chains than cores are running
  ([docs/within-chain-parallelism.md](docs/within-chain-parallelism.md)).
- **Optimizations that adapt to your data:** with the data already bound,
  stanli compresses sparse and 0/1 design matrices in `X * beta`, computes
  repeated predictor rows once, collapses eligible likelihoods to sufficient
  statistics, lowers small fixed-size matrix operations inline, turns scalar
  loops into vector operations, and drops constant terms under `~` — with no
  edits to your `.stan` file. On real models, sufficient-statistic and
  repeated-row collapse speed up `ch12_m12_4` by **4,120×** and
  `nes_logit_model` by **59.5×**; inline small-matrix lowering speeds up
  `ctsem_ctsm_400` by **16.2×** single-threaded
  ([docs/optimizations.md](docs/optimizations.md)).
- **A standard library written in Stan:** <!--gen:stdlib_files-->146<!--/gen--> `.stanfunctions` files in
  [runtime/stdlib/](runtime/stdlib/README.md) implement distributions and
  helpers in plain readable Stan (for example,
  [normal_lpdf.stanfunctions](runtime/stdlib/scalar/normal_lpdf.stanfunctions)
  is 13 lines). Because both stdlib and user-defined distributions are ordinary
  Stan rather than opaque C++ templates, they automatically get inlining, data
  hoisting, `propto` constant pruning, static AD, and 64-lane SIMD fusion—for
  example, SIMD block fusion speeds up a 5,000-term Student-t loop by **3×**
  (75.6 → 25.2 µs), `radon_pooled` (inlining `normal_lpdf` from the stdlib)
  runs **33.7× faster**, and `brms_com_poisson` (inlining a custom `brms`
  user-defined density) runs **27.6× faster** than CmdStan.
- **Generated quantities & Stan functions:** Every CSV column CmdStan writes
  in CmdStan order, plus calling pure Stan functions directly from Python or
  C++.
- **Ecosystem integration:** Built-in BridgeStan interface (including
  `nutpie`), ArviZ in Python, and automatic `posterior::as_draws*`,
  `bayesplot`, `loo`, `tidybayes`, `rstan`, `brms`, and `rmsb` compatibility
  in R.
- **Platforms:** Prebuilt binaries for macOS (arm64, x86_64), Linux
  (`manylinux_2_28` x86_64, aarch64), and Windows x86_64, plus WebAssembly
  (browser npm package, standalone Emscripten module for Node.js, and webR).

## Differences from Stan & language extensions

stanli compiles models with its own fork of `stanc3`, adding three
stanli-specific attributes documented in
[docs/language-extensions.md](docs/language-extensions.md):

- **`@vjp(g)`** — supply a custom reverse-mode pullback function in Stan.
- **`@grad`** — return a function's value and partials in a single pass with
  scoped variadic `return with_grad(v, dx, ...);` (zero global namespace
  collision; unused partials are dead-code-eliminated when arguments are `data`
  or in `generated quantities`).
- **`@vectorize`** — let a scalar user function accept container arguments
  (with loop lowering and automatic `propto` pruning for densities).

Declaration annotations (`@name`, e.g. `@latent`) are an upstream `stanc3`
feature, not a stanli-only fork. stanli also offers experimental
[Laplace whitening](docs/laplace-whitening.md) for hierarchical models with
correlated random effects (opt-in via `stanli.laplace_whiten` in Python or
`stanli:::laplace_whiten()` in R).

## Verified correctness and speed

- **Speed:** Across <!--gen:benchmark_models-->415<!--/gen--> models, the
  median gradient is <!--gen:corpus_median-->4.80x<!--/gen--> faster than
  CmdStan's ([benchmarks](docs/benchmarks.md)).
- **Model coverage:** We compare <!--gen:corpus_reference_models-->454<!--/gen-->
  models against CmdStan's recorded log densities and gradients at three
  points each. In the posteriordb subset,
  the <!--gen:corpus_verified-->118/120<!--/gen--> verified models match
  CmdStan's log density and full gradient; of those
  all <!--gen:corpus_verified_n-->118<!--/gen-->, a total
  of <!--gen:corpus_bitwise-->5<!--/gen--> are bitwise identical, and
  the worst relative deviation is <!--gen:corpus_worst-->2.0e-11<!--/gen-->
  ([every model](TESTING.md#every-model)).
- **Comparing against CmdStan or `rstan`:** If `log_prob()` or `lp__` does not
  match CmdStan or `rstan` bit-for-bit, do not assume CmdStan is the ground
  truth: (1) under `~` / `_lupdf`, `lp__` can differ by a fixed
  parameter-independent constant because stanli drops data-only constants
  uniformly across densities (while gradients, `lp__` differences, and
  `_lpdf`/`_lpmf` match), and (2) against an 80-digit oracle across 370 models,
  stanli is closer to the true mathematical value than CmdStan on **176 vs 82**
  models for log density and **221 vs 56** for gradients
  ([TESTING.md](TESTING.md#how-accurate-each-engine-is)). See
  [Comparing `lp__` & accuracy against CmdStan](docs/lp-constant.md) for
  examples where CmdStan loses precision in tails while stanli stays exact.
- **Language & distribution coverage:** We test stanc3's own language suite
  ([tests/stanc3_good/README.md](tests/stanc3_good/README.md)), all
  of the <!--gen:lang_verified-->16/16<!--/gen--> regression models
  ([tests/regressions/README.md](tests/regressions/README.md)), 73/73
  densities, and 108/108 CDF/LCDF/LCCDF functions (name metric: zero
  unexpected unsupported signatures; [docs/coverage.md](docs/coverage.md)).
- **Testing & install size:** See [TESTING.md](TESTING.md) for the full
  verification contract and [docs/install-size.md](docs/install-size.md) for
  the 18.4 MB (macOS) / 24.2 MB (Linux) stripped shared-library and 8.4 MiB
  WASM breakdowns.

## How it works

![How stanli compiles and runs a Stan model](docs/architecture.svg)

- **StanLIR (one core IR):** embedded `stanc3` lowers your model into a typed,
  staged IR (`Data` vs. `Gradient`), folds data-only work and loop tables at
  load time, differentiates statically into a Joint `FwdBwd` program, and
  outlines eligible heavy loops for deterministic within-chain parallelism
  (`OP_PAR_FOR`).
- **Unified [`veclift`](https://github.com/seantalts/veclift) JIT (no C++
  compiler):** one pure-C++17 frontend lowers StanLIR-Core to `veclift` SSA IR
  and compiles directly to ARM64 (NEON), x86-64 (SSE2 / SSE4.1 / AVX2+FMA,
  opt-in AVX-512), or WebAssembly SIMD128 (zero-copy over shared linear memory
  in browsers, Node.js, and webR). Process-once `veclift` Layer 2 micro-kernels
  also accelerate BLAS/LAPACK, block math, fused GLMs, and small-matrix linear
  algebra.
- **Direct IR walker fallback & oracle:** before native code is ready—and on
  W^X-restricted or JIT-disabled paths—a direct IR walker (`DirectEval`)
  executes immediately over preallocated slots with no compilation wait and
  serves as the reference oracle verified bit-identical to the JIT (which
  covers 100% of StanLIR-Core ops) on finite values.
- **Stan-Math-in-Stan (`runtime/stdlib/`):** <!--gen:stdlib_files-->146<!--/gen--> `.stanfunctions` files are
  written in plain Stan (getting staging, automatic `propto` pruning, SIMD, and
  JIT compilation for free) on top of pure-double BLAS/LAPACK primitives (with
  zero `stan::math::var` in the runtime, and Apple Accelerate enabled by
  default on Apple silicon for selected dense kernels).

Read [docs/how-it-works.md](docs/how-it-works.md) for the full architectural
story or [docs/lowering-walkthrough.md](docs/lowering-walkthrough.md) to trace
three models step by step.

## Documentation

Browse the full map in [docs/README.md](docs/README.md).

- **User guides:** [Python](python/README.md), [R](r/README.md),
  [JavaScript](js/README.md), [Command line](docs/cli.md),
  [Coming from cmdstanr](docs/from-cmdstanr.md),
  [Teaching with stanli](docs/teaching.md),
  [Within-chain parallelism](docs/within-chain-parallelism.md)
- **Reference & benchmarks:** [TESTING.md](TESTING.md),
  [Distribution coverage](docs/coverage.md),
  [Language extensions](docs/language-extensions.md),
  [Benchmarks](docs/benchmarks.md),
  [WASM & interpreter benchmarks](docs/interpreter-wasm-benchmarks.md),
  [Comparing `lp__` & accuracy against CmdStan](docs/lp-constant.md)
- **Architecture & contributing:** [How it works](docs/how-it-works.md),
  [Optimization passes](docs/optimizations.md),
  [Lowering walkthrough](docs/lowering-walkthrough.md),
  [Hacking on stanli](docs/hacking.md), [Releasing](RELEASING.md)

## Courses & tutorials using stanli

- **[Applied Modelling in Drug Development (BAMDD) — Browser Workshop](https://bamdd.lukaswidmer.dev/)**
  ([source](https://github.com/luwidmer/bamdd-webr)) — Lukas Widmer & Sebastian
  Weber (Novartis, Bayes 2026 Leiden). Runs all seven pharma case studies and
  workshop exercises (`brms`, `RBesT`, `OncoBayes2`, `rbmi`, and direct Stan)
  offline in the browser via webR and stanli.
- **[Hierarchical Linear Models foR Psychologists](https://github.com/mattansb/Hierarchical-Linear-Models-foR-Psychologists)**
  — Mattan S. Ben-Shachar (Ben-Gurion University of the Negev & Tel-Aviv
  University). Open-licensed graduate multilevel modeling course using `brms`
  with `backend = "stanli"`.
- **[Statistical Rethinking (`rethinking`, `Experimental` branch)](https://github.com/rmcelreath/rethinking/tree/Experimental)**
  — Richard McElreath (MPI for Evolutionary Anthropology). Adds experimental
  `ulam(..., stanli = TRUE)` support for the *Statistical Rethinking* book and
  course package.
- **[UCSB PSTAT 215 (Bayesian Inference) Course Environment](https://github.com/UCSB-PSTAT/pstat215-container-image)**
  — UC Santa Barbara Dept. of Statistics & Applied Probability. Course container
  image preinstalling `stanli` alongside `cmdstanr` and `rstan`.
- **Walkthroughs:**
  [Nonlinear modeling workflow for the ChickWeight dataset](https://benjamin-rosenbaum.github.io/posts/nonlinear-workflow/index.html)
  (Benjamin Rosenbaum, `brms` + `stanli`) and
  [A Review of the Heat Equation](https://dpananos.github.io/posts/2026-12-13-heat/)
  (Demetri Pananos, direct `stanli` PDE fit).

Using stanli in a public course or workshop? See
[docs/teaching.md](docs/teaching.md) for classroom setup notes, or open a PR to
add your course here.
