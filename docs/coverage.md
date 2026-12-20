# Language and probability-function coverage

stanli implements Stan's core probability functions, scalar and matrix math,
and parameter transforms, compiling models through StanLIR to a native
JIT (x86-64 and ARM64) or a WebAssembly SIMD128 JIT in the browser. If a model
uses an unsupported overload or construct, stanli stops with an explicit error —
it never substitutes an approximation.

For whole-model verification, see
[the table of every model](../TESTING.md#every-model). For language constructs,
see the [stanc3 test models](../tests/stanc3_good/README.md). For numerical
limits and test methodology, see [TESTING.md](../TESTING.md).

## Coverage at a glance

The checked-in conformance baseline
([`conformance-baseline.json.gz`](internal/artifacts/conformance-baseline.json.gz))
contains 24,291 Stan Math signatures and 31 language-construct cases (24,322
items total). Every applicable item is verified against CmdStan: **19,035
verified**, **0 `unexpected_unsupported`**, **0 `mismatch`**, **0 `crashed`**,
and **0 `harness_error`** (with 3,665 `inapplicable`, 923 `generator_gap`, and
699 `expected_unsupported`). A separate generated replay covers 7,407 builtin
and 12,131 density signatures in 66,698 cases across 73 models, including mixed
data/parameter argument splits.

| family | name metric | verified | unexpected unsupported | generator gaps | inapplicable |
| --- | ---: | ---: | ---: | ---: | ---: |
| densities (`_lpdf`, `_lpmf`) | 73 / 73 | 3,858 | 0 | 188 | 9 |
| distribution functions (`_cdf`, `_lcdf`, `_lccdf`) | 108 / 108 | 8,068 | 0 | 18 | 24 |
| scalar math | 100 / 100 | 95 | 0 | 0 | 5 |

The name metric counts function names with zero `unexpected_unsupported`
signatures. Status columns count individual signatures across the inventory
(the scalar-math row covers the 100 all-`real` 1–5 argument signatures,
excluding densities, distribution functions, RNGs, and quantiles; the baseline
also verifies all 256 `student_t_qf` overloads).

### Unified Stan stdlib, custom derivatives, and matrix densities

stanli's probability and math library is unified into a single embedded Stan
standard library ([`runtime/stdlib/`](../runtime/stdlib/), 120
`.stanfunctions` files compiled with stanc3 `--stdlib` into per-function
Portable MIR programs bundled with their required helpers in `stdlib_mir.inc`),
paired with `@vjp(...)` custom reverse-mode pullbacks for special functions such
as `std_normal_lcdf` and `log_inv_logit_diff` (user models can also use `@vjp`,
`@grad`, and `@vectorize`; see [language-extensions.md](language-extensions.md)).

This includes the expanded multivariate and matrix density families lowered
directly through StanLIR with automatic `Stage::Data` `propto` pruning:

- `wishart`, `wishart_cholesky`, `inv_wishart`, `inv_wishart_cholesky`
- `lkj_corr`, `lkj_corr_cholesky`, `lkj_cov`
- `multi_gp`, `multi_gp_cholesky`
- `multi_normal`, `multi_normal_cholesky`, `multi_normal_prec`
- `multi_student_t`, `multi_student_t_cholesky`
- `multinomial`, `multinomial_logit`, `dirichlet`, `dirichlet_multinomial`

## How to read the classifications

| status | meaning |
| --- | --- |
| `verified` | CmdStan and stanli evaluated the generated case and passed its numerical check. |
| `unexpected_unsupported` | CmdStan accepted the case and stanli rejected it (implementation backlog). |
| `generator_gap` | The harness cannot yet generate a valid differential case; says nothing about support. |
| `inapplicable` | No gradient comparison applies (e.g., RNG-only, no real input/result, or zero Stan gradient). |
| `expected_unsupported` | Unsupported by policy (currently complex values and unsupported tuple-returning builtins). |
| `mismatch` | Both answered, and the results failed the numerical or semantic check. |
| `crashed` | The stanli worker terminated before returning a result. |
| `harness_error` | The harness could not construct or compare the case. |

## Numerical agreement

For each applicable signature, the conformance suite builds equivalent CmdStan
and stanli models, evaluates three deterministic parameter points, and compares
the log density, every gradient component, and rejection parity. The default
limit is 10 ULP, with reviewed exceptions where ULP is the wrong scale (for
example `wiener_lpdf` uses a `1e-12` relative limit on near-zero gradient
lanes). See [TESTING.md](../TESTING.md#numerical-policy).

Two small numerical differences are known and expected:

1. **Cross-platform FMA and libm rounding:** On ARM64, Eigen vectorized kernels
   use fused multiply-add instructions that the default x86-64 build does not,
   so cross-platform CmdStan references can differ by a few ULP of the largest
   entry in matrix reductions (see [the ULP gate](../TESTING.md#the-ulp-gate)).
   Similarly, `lkj_corr_rng` depends on the platform's `tan` via Boost's gamma
   sampler.
2. **`logit` pullback near `x = 1`:** stanli divides the incoming adjoint by
   `x * (1 - x)` rather than multiplying by `1 / (x - x * x)`, avoiding
   cancellation near `x = 1` (within 1 ULP of exact arithmetic at `x = 0.999`,
   where Stan Math is ~250 ULP away).

Under `~` and `_lupdf` / `_lupmf`, stanli drops pure data-only normalizing
constants automatically; see [lp__ and dropped constants](lp-constant.md).

## Known unsupported forms

- **Recursive user-defined functions:** Recursion with a static bound unrolls
  during lowering. Unbounded recursion is explicitly refused with a clear
  diagnostic (`"recursive user-defined function '...' is not supported beyond
  inlining depth ..."`).
- **`gp_dot_prod_cov`:** Refused. The other five GP kernels work in every Stan
  square and cross-covariance form: exponentiated quadratic, Matern 3/2,
  Matern 5/2, exponential, and periodic.
- **Complex numbers:** Refused by policy; StanLIR operates on real and integer
  values only.
- **Tuples:** Tuples work in data, parameters, locals, generated quantities,
  and user functions (stanli splits each tuple into per-component variables).
  Tuple-returning builtins `qr`, `qr_thin`, and `eigendecompose_sym` are
  supported; `svd`, `csr_extract`, complex decompositions,
  `generate_laplace_options`, parameter arrays of tuples, and `print`/`reject`
  of arrays of tuples are refused.

stanli tracks whether each GLM argument is a scalar or array so scalar outcomes
and trial counts match Stan Math's broadcast overload, and supports both scalar
and per-row vector intercepts.

## Parameter transforms

`n` is the number of scalar elements before any structure-specific reduction.

| declaration or transform | unconstrained size per value |
| --- | ---: |
| unconstrained scalar, vector, row vector, or matrix | `n` |
| `lower`, `upper`, or `lower, upper` | `n` |
| `offset`, `multiplier`, or both | `n` |
| `simplex[K]` | `K - 1` |
| `sum_to_zero_vector[K]` | `K - 1` |
| `sum_to_zero_matrix[M, N]` | `(M - 1)(N - 1)` |
| `unit_vector[K]` | `K` |
| `ordered[K]`, `positive_ordered[K]` | `K` |
| `corr_matrix[K]` | `K(K - 1) / 2` |
| `cov_matrix[K]` | `K(K + 1) / 2` |
| `cholesky_factor_corr[K]` | `K(K - 1) / 2` |
| `cholesky_factor_cov[M, N]` | `N(N + 1) / 2 + (M - N)N` |

Arrays of structured parameters work (multiply per-value size by element
count). Offset and multiplier expressions may be data or parameters, scalar or
per-element. [`harnesses/transform_sweep.py`](../harnesses/transform_sweep.py)
verifies 30 representative declarations against CmdStan within 2 ULP.

## Truncation and censoring

Stan's `T[lower, upper]` truncation rewrites a sampling statement into a
proportional density, normalization term, and support checks:

```stan
target += normal_lupdf(y | mu, sigma);
target -= log_diff_exp(normal_lcdf(upper | mu, sigma),
                       normal_lcdf(lower | mu, sigma));
```

stanli supports scalar and vectorized truncation on both data and parameter
variates (`tests/fixtures/trunc.stan`, `tests/fixtures/truncvec.stan`, and
parameter-truncation tests in `tests/test_lower.cpp`).

Explicit censoring works wherever stanli supports the CDFs and surrounding
control flow:

```stan
target += normal_lcdf(limit | mu, sigma);   // left-censored
target += normal_lccdf(limit | mu, sigma);  // right-censored
target += log_diff_exp(normal_lcdf(upper | mu, sigma),
                       normal_lcdf(lower | mu, sigma));  // interval-censored
```

## `print`, `reject`, and parameter-dependent control

`print` and `reject` work in `transformed data` and in `model`:

- A taken `reject` in `transformed data` stops model construction.
- In `model`, `reject` throws `std::domain_error`, which the sampler treats as
  a rejected proposal.
- `print` writes one line to the active message sink (stdout by default;
  thread-scoped message queues isolate concurrent chains and models). Up to six
  interpolated values are supported; scalars and flat vectors format like
  CmdStan.

Parameter-dependent `if` statements and ternary expressions are lowered to
StanLIR regions. `for` loops with static bounds lower to rolled or unrolled
StanLIR loops, with `break` and `continue` inside parameter-dependent branches
supported. `while` loops—including loops with runtime parameter-dependent conditions—are
lowered directly to structured StanLIR `While` ops. Probability functions (scalar, vectorized, discrete, CDFs, GLMs, and
matrix densities) work inside parameter-dependent control the same way as
outside.

## How functions enter the runtime

Most probability functions, distribution functions, and math helpers live as
plain Stan code in [`runtime/stdlib/`](../runtime/stdlib/) (with `@vjp(...)`
custom pullbacks where needed). At build time `stdlib_mir.inc` embeds separate Portable MIR programs per
stdlib function alongside their required helpers; at model compile time
StanLIR decodes only the functions a model calls, lowers, prunes `Stage::Data` `propto`
terms, optimizes, and JIT-compiles them natively (or to WASM SIMD128).
Specialized C++ kernels remain only for operations that need external libraries
or custom numerical routines (ODE/DAE/algebra solvers, fused GLMs, and special
CDFs). See [the contributor guide](hacking.md) for details.

## Reproducing

`python3 tools/coverage_summary.py` prints the name-metric summary:

```text
densities (73, 73)
distribution functions (108, 108)
scalar math (100, 100)
```

To run a differential conformance slice after `tools/dev_setup.sh --conformance`:

```sh
.venv-conformance/bin/python harnesses/stan_conformance.py \
  --stanc deps/stanc3/stanc-pinned --cmdstan deps/cmdstan \
  --build build-rel --stanli-pythonpath python --filter normal_lpdf
```

A sliced run reports `partial_run`, which is not a failure. See the
[conformance harness README](../harnesses/conformance/README.md) for setup,
artifacts, and snapshot updates.
