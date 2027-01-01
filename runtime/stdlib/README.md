# runtime/stdlib: Stan's distributions, written in Stan

## What this is

Most Stan tools compute distributions such as `normal_lpdf` or `wishart_lpdf`
with the C++ templates of Stan Math. For the distributions and special
functions in this folder, stanli does not use those templates. Each one is
written here in Stan itself, as a `.stanfunctions` file, so you can read the
exact math behind it in plain Stan code.

You do not need to know C++ to read these files. When a model calls one of
these functions, stanli inlines the Stan code at the call, then fuses it with
the code around it, differentiates it and JIT-compiles it. The file that you
read is the code that runs.

The math and error behavior follow Stan Math: each distribution file names
the Stan Math source that it follows (for example `prim/prob/gamma_lpdf.hpp`), and its
argument checks print Stan Math's error messages word for word. Functions that
are not in this folder, such as `gamma_lcdf`, are implemented in C++
elsewhere in the runtime. Some functions are in both places, split by the
types of their arguments: a call of `multi_normal` or
`multi_normal_cholesky` with an array of vectors, of `categorical` or
`categorical_logit` with an array of outcomes, and of `ordered_logistic` or
`ordered_probit` with an array of cutpoint vectors runs the Stan code here.
The other calls of these functions run a C++ kernel.

For the bigger picture, see [How stanli works](../../docs/how-it-works.md)
and [Optimizations](../../docs/optimizations.md).

## Why writing distributions in Stan is fast

Because distributions are ordinary Stan code rather than opaque C++ templates,
stanli inlines them directly into the model IR before optimization and AD. They
automatically compose with data hoisting, `propto` constant pruning, elementwise
loop fusion, and 64-lane SIMD block lowering:

- 64-lane SIMD block fusion speeds up a 5,000-term Student-t loop **3×** on
  Mac ARM64 (75.6 → 25.2 µs; forward and reverse passes stay fused inside
  64-element SIMD blocks with no temporary buffers — see
  [block-vs-vector-loops](../../notes/performance/2026-12-16-block-vs-vector-loops.md)).
- Single-threaded against CmdStan (see [docs/benchmarks.md](../../docs/benchmarks.md)),
  `brms_com_poisson` runs **23.3× faster** and `radon_pooled` **32.8× faster**.

## Browsing the folders

There are <!--gen:stdlib_files-->146<!--/gen--> `.stanfunctions` files in total.

| Folder | Files | What is in it |
| --- | --- | --- |
| [`scalar/`](scalar/) | 96 | Univariate distributions, one function per file: 27 `_lpdf`, 12 `_lpmf`, 17 `_cdf`, 16 `_lcdf` and 16 `_lccdf`. Examples: `normal_lpdf`, `poisson_log_lpmf`, `weibull_lccdf`, `von_mises_lpdf`. |
| [`matrix/`](matrix/) | 35 | Distributions over vectors and matrices: `wishart`, `inv_wishart`, `lkj_corr`, `multi_gp`, `multi_student_t` and `multi_normal`, each with its `_cholesky` form, plus `lkj_cov`, `multi_normal_prec`, `multinomial`, `multinomial_logit`, `dirichlet_multinomial` and `dirichlet`; the array forms of `categorical`, `categorical_logit`, `ordered_logistic` and `ordered_probit`; and GP covariance functions (`gp_dot_prod_cov`, `gp_exp_quad_cov`, `gp_exponential_cov`, `gp_matern32_cov`, `gp_matern52_cov`, `gp_periodic_cov`). `multi_normal` and `multi_normal_cholesky` hold only the overloads where `y` or `mu` is an array, `categorical` and `categorical_logit` only those with an array of outcomes, and `ordered_logistic` and `ordered_probit` only those with an array of cutpoint vectors. |
| [`special/`](special/) | 2 | Functions with a hand-written derivative (`@vjp`): `log_inv_logit_diff` and `std_normal_lcdf_scaled`. |
| [`common/`](common/) | 13 | Shared helpers that the other files call. See below. |
| [`gen/`](gen/) | 2 | Generated build output (`stdlib_mir.inc`, `stdlib_names.inc`). You can skip it when reading. Do not edit it. |

The files in `common/`:

| File | What it holds |
| --- | --- |
| `checks.stanfunctions` | Stan Math's checks of scalar arguments (`check_positive`, `check_finite`, `check_bounded`, `check_greater`, ...). |
| `matrix_checks.stanfunctions` | Stan Math's checks of vector and matrix arguments (`check_square`, `check_symmetric`, `check_cholesky_factor`, `check_ldlt_factor`, `check_corr_matrix`, `check_simplex`, ...). |
| `math.stanfunctions` | Math that several files share: `lkj_constant`, `symmetric_part`, `log_determinant_chol` and `to_col_vectors`. |
| `symmetric_lower.stanfunctions` | `symmetric_lower`, for `multi_normal`: a covariance matrix read from its lower triangle, as Stan Math's LDLT factorization reads it, with a hand-written derivative (`@vjp`) that gives both triangles Stan Math's partials. |
| `log_Phi_std.stanfunctions` | `log(Phi(z))`, for `lognormal_lcdf` and `lognormal_lccdf`. |
| `log1m_exp_pos.stanfunctions` | `log(1 - exp(-u))`, for the `_lcdf` and `_lccdf` of the exponential, Frechet, Gumbel, Pareto, Rayleigh and Weibull families. |
| `log_erfc_dx.stanfunctions` | `log(erfc(x + dx))`, for `skew_normal_lpdf`. |
| `log_i0_minus_z.stanfunctions` | `log(I_0(z)) - z`, for `von_mises_lpdf` at large `kappa`. |
| `gp.stanfunctions` | Shared checks and pairwise-distance helpers for the GP covariance kernels in `matrix/`. |
| `glm_checks.stanfunctions` | Generated shared argument checks for GLM Stan stdlib densities (`tools/stdlib_emit/gen_glm_stdlib.py`). |
| `exp_mod_normal_erfcx.stanfunctions` | Asymptotic `erfcx(x) = exp(x^2) * erfc(x)` helper for `x >= 20`. |
| `stop_grad.stanfunctions` | `stop_grad(x)` identity whose `@vjp` returns zero to detach normalizing shifts from AD. |
| `student_t_std_cdf.stanfunctions` | Standardized Student-t CDF/CCDF helper handling `t == 0` derivatives and large-`nu` asymptotics. |

Some tips on names:

- A file in `scalar/` is named after the one function that it defines. A file
  in `matrix/` drops the suffix: `matrix/wishart.stanfunctions` defines
  `wishart_lpdf`, and `matrix/multinomial.stanfunctions` defines
  `multinomial_lpmf`.
- `std_normal_lcdf.stanfunctions` exists twice. `scalar/std_normal_lcdf`
  checks its argument and calls `std_normal_lcdf_scaled`, which
  `special/std_normal_lcdf` defines. `normal_lcdf` calls the same helper.
- A file can define several overloads of its function. For example,
  `matrix/multi_student_t.stanfunctions` has 16 overloads: `y` and `mu` can
  each be a vector, a row vector, or an array of either.

## How to read a typical file

Most files in `scalar/` have three parts, in this order. Here is
`scalar/uniform_lpdf.stanfunctions` in full:

```stan
// uniform_lpdf(y | alpha, beta), after Stan Math's prim/prob/uniform_lpdf.hpp.
real uniform_lpdf(real y, real alpha, real beta) {
  check_not_nan("uniform_lpdf", "Random variable", y);
  check_finite("uniform_lpdf", "Lower bound parameter", alpha);
  check_finite("uniform_lpdf", "Upper bound parameter", beta);
  check_greater("uniform_lpdf", "Upper bound parameter", beta, alpha);
  if (any_empty()) return 0;
  if (y < alpha || y > beta) return negative_infinity();
  real lp = 0;
  lp += -log(beta - alpha);
  return lp;
}
```

1. **Argument checks.** The `check_*` calls come from `common/` and run in the
   same order as in Stan Math, so a bad argument gives the same error as in
   CmdStan. `if (any_empty()) return 0;` returns 0 for a call with an empty
   container. It sits where Stan Math puts its own size check: after the
   checks here, but first in `scalar/pareto_lpdf.stanfunctions`.
2. **Support check.** `if (...) return negative_infinity();` handles a value
   outside the support of the distribution. Many files, such as
   `scalar/gamma_lpdf.stanfunctions`, have no support check, because their
   argument checks already reject such values.
3. **The math.** The log density, written as a sum of terms.

Each function takes scalar arguments (`real`, or `int` for an `_lpmf`), but a
model can still call it with vectors or arrays, as in `y ~ normal(mu, sigma)`
with a vector `y`. stanli runs every check over every element first, then
adds up the results for each element (a `_cdf` multiplies them).

The files in `matrix/` follow the same pattern with matrix checks: for
example `matrix/wishart.stanfunctions` checks its arguments with
`check_square`, `check_symmetric` and `check_ldlt_factor` before it computes
the density.

## Reading guide: things that look unusual

### There are no `include_summand` or `propto` branches

In Stan Math's C++, each density tests `include_summand<propto, ...>` before
it adds each term, so that `y ~ normal(mu, sigma)` can skip constants such as
`-0.5 * log(2 * pi)`. The files here have no such tests. They always compute
the full density.

stanli drops those terms for you. When a model calls a density with `~`,
`_lupdf` or `_lupmf`, stanli looks at the top-level additive terms of the
result and drops each finite term that reads no parameter. A call with
`_lpdf` or `_lpmf` keeps every term. CDFs (`_cdf`, `_lcdf`, `_lccdf`) have no
`propto` form, so nothing is dropped from them. The argument checks always
run.

### Helpers and intrinsics that only this folder uses

- **`check_*(fn, arg, x)`** are the argument checks of `common/checks.stanfunctions`
  and `common/matrix_checks.stanfunctions`. The first two arguments are the
  name of the function and the name of the argument, which go into the error
  message. When a check fails, it calls `reject` (which raises
  `std::domain_error`) or `fatal_error` (which raises `std::invalid_argument`),
  as Stan Math does. The compiler expands each check in place, so a check
  costs no function call.

Four intrinsics can be called only from inside this folder:

| Intrinsic | Meaning |
| --- | --- |
| `any_empty()` | True when a container argument of the call is empty. |
| `stanli_idx()` | In a vectorized call, the 1-based index of the element that a check is checking, or 0 for a scalar argument. The checks use it to print `y[3]` in an error message, as Stan Math does. |
| `fixed6(x)` | Just `x`. Inside an error message it prints with six decimals, the way that Stan Math prints a bound (for example in `check_greater`). |
| `ldlt_d(A)` | The diagonal `D` of Eigen's pivoted `LDLT` factorization of `A`. Stan Math's `check_ldlt_factor` and its positive-definite check test this diagonal. It has no derivative, and only checks read it (`check_ldlt_factor` and `check_corr_matrix` in `common/matrix_checks.stanfunctions`). |

### `@vjp(...)` means a hand-written derivative

stanli usually differentiates a function automatically from its Stan code.
`@vjp(g)` above a function `f` tells stanli to use `g` as the derivative of
`f` instead. `g` takes `f`'s arguments, then `f`'s result, then the incoming
adjoint `dy`. It returns the adjoint of each argument, as a tuple when there
are several. In the reverse pass, stanli runs `g` and does not differentiate
the body of `f`.

Three files use it, for different reasons:

- [`special/log_inv_logit_diff.stanfunctions`](special/log_inv_logit_diff.stanfunctions)
  needs a derivative that stays accurate. Stan Math's formula subtracts two
  numbers that are both near 1 when `a` is large, and it loses 13 digits at
  `a = 30, b = 0`. The comments at the top of the file explain the rewritten
  form, which loses none.
- [`special/std_normal_lcdf.stanfunctions`](special/std_normal_lcdf.stanfunctions)
  reproduces Stan Math's derivative of `std_normal_lcdf` exactly. Stan Math
  uses piecewise polynomial approximations for that derivative, not the
  derivative of the value's formula, and `normal_lcdf` and `std_normal_lcdf`
  match it this way.
- [`common/symmetric_lower.stanfunctions`](common/symmetric_lower.stanfunctions)
  reproduces Stan Math's derivative with respect to a covariance matrix.
  Stan Math reads the matrix from its lower triangle but gives both
  triangles the same partial, so the value and the derivative come from
  different formulas.

### Conditional expressions clamp the inputs of both arms

Inside this folder, stanli evaluates both arms of `c ? a : b` and then picks
one, instead of branching, whenever neither arm can throw an error. This keeps the code straight-line, which lets
stanli run a vectorized call on many elements at once. (A ternary in your own
model still branches.)

So the arm that is not picked still runs, and still takes part in the
reverse pass with an adjoint of 0. If that arm produces an infinite value or
derivative, `0 * inf` makes the gradient `NaN`. To prevent this, the files
clamp the input of each arm into the range where that arm is safe. From
`common/log_erfc_dx.stanfunctions`:

```stan
  real xa = x >= c15 ? x : c15;
```

`xa` is at least 15 for every `x`, so the asymptotic series that uses `xa`
stays finite even when `x` is small and the other arm is the one picked.
`scalar/von_mises_lpdf.stanfunctions` and `common/log1m_exp_pos.stanfunctions`
use the same idea.

### Why `ldlt_d` is checked before `cholesky_decompose`

Stan Math checks the positive definiteness of many matrix arguments with a
pivoted LDLT factorization, and its error messages refer to that
factorization ("LDLT_Factor of scale parameter ... is not positive definite").
To give the same errors, `wishart`, `inv_wishart`, `multi_gp`,
`multi_normal`, `multi_normal_prec` and `multi_student_t` first call
`check_ldlt_factor`,
which reads `ldlt_d`. `lkj_corr` and `lkj_cov` do the same through
`check_corr_matrix`, then call `cholesky_decompose`.

After the check, these files use `cholesky_decompose` of the matrix's
symmetric part (`symmetric_part` in `common/math.stanfunctions`) for the log
determinant and the solves, where Stan Math reuses the LDLT. For a
well-conditioned matrix, the two give the same values and derivatives. In
principle, a nearly singular matrix can pass the LDLT check and then fail in
`cholesky_decompose`, and stanli then rejects the call with
`cholesky_decompose`'s message.

### Vector forms serve every container shape

Some functions, such as `log_inv_logit_diff`, have a `real` form and a
`vector` form with the same number of arguments. stanli treats such a
function as elementwise. A call whose container arguments all have one type
(all vectors, all row vectors, all matrices or all arrays of reals) runs the
`vector` form on the elements in storage order, and the result takes the
shape of the containers. When the containers have different sizes, stanli
calls Stan Math's function instead, whose size check rejects the call with
Stan Math's message.

## For contributors: building and testing

**How the build uses these files.** `tools/stdlib_emit/gen_stdlib_mir.py`
compiles each file of `matrix/`, `scalar/` and `special/` with the build's
pinned stanc3 (`stanli-compile --stdlib`), together with the files of
`common/` and `special/` whose functions it calls. The result is one portable
MIR program per file. The programs repeat the same checks and helpers, so the
tool packs them together (a small LZ77 format, about 19 times smaller) into
`gen/stdlib_mir.inc`, and the runtime unpacks them once, in well under a
millisecond, the first time that a model calls a stdlib function.
`gen/stdlib_names.inc` maps each function name to its program, so a model
decodes only the programs of the functions that it calls
(`runtime/src/stdlib_mir.cpp`).

**Adding or changing a function.**

1. Write it in its own `.stanfunctions` file under `matrix/`, `scalar/` or
   `special/`, under the name of the Stan Math function that it replaces, or
   add a helper to `common/`. A helper needs a name that no Stan function
   uses.
2. Regenerate the embedded MIR:

   ```sh
   python3 tools/stdlib_emit/gen_stdlib_mir.py
   ```

   A stanc3 pin bump changes the MIR, so it needs a regeneration too.
3. Rebuild.

**Rules the code relies on.**

- A scalar density must keep the three-part order shown above: the checks and
  the optional `if (any_empty()) return 0;`, then the support guards, then the
  terms. `runtime/src/stdlib_mir.cpp` splits the function at these points and
  throws when a density does not have this shape (`StdlibDensity` in
  `runtime/include/stanli/stdlib_mir.hpp` documents it). The density must
  also be listed in `STANLI_STDLIB_DENSITY_LIST`, `STANLI_STDLIB_LPMF_LIST` or
  `STANLI_STDLIB_CDF_LIST` in `runtime/include/stanli/optable.hpp`.
- Error messages must match Stan Math's word for word.
- Write each scan in a check to run to the end of its loop. Do not `return`
  from inside the loop: with an early return, the lowering copies the loop
  body once per element (see the note at the top of
  `common/matrix_checks.stanfunctions`).
- Write both arms of every `c ? a : b` to be safe for every input (see above).

**Where the C++ lives.**

| What | Where |
| --- | --- |
| Decoding programs, choosing an overload, the intrinsic names, splitting a scalar density | `runtime/src/stdlib_mir.cpp`, `runtime/include/stanli/stdlib_mir.hpp` |
| Inlining a call, `propto` pruning (`prune_additive_terms`), both-arm selects (`Lowerer::stdlib_select`) | `Lowerer::stdlib_call` in `runtime/src/stanlir_lower_mir.cpp` |
| Lowering every scalar density call, scalar or vectorized | `pass_inline_stdlib_densities` in `runtime/src/stanlir_stdlib_inline.cpp` |
| Placeholder kernels for the scalar densities, which throw if they ever run | `runtime/kernels/densities.cpp` |

**Tests.** From a build directory configured as in
[docs/hacking.md](../../docs/hacking.md):

```sh
ctest --test-dir build -R test_stdlib
```

| Test | What it checks |
| --- | --- |
| `test_stdlib_mir_generated` | The committed `gen/` files match what the generator prints (`gen_stdlib_mir.py --check`). Needs the embedded stanc3; not run on Windows. |
| `test_stdlib_density_0` to `_7` | Every scalar density, CDF and LPMF against Stan Math and against high-precision reference values from `tools/stdlib_emit/density_points.py` (`tests/stdlib_density_points.inc`), and the interpreter against the compiled code. Sources: `tests/test_stdlib_density.cpp` and `tests/test_stdlib_density_part1.cpp` to `_part5.cpp`. |
| `test_stdlib_matrix_0` to `_7`, `test_stdlib_matrix_jit_0` to `_7` | All 22 matrix distributions and their other overloads against Stan Math: values, gradients, every check and its message, on the interpreter and (with the JIT enabled) on the JIT. Source: `tests/test_stdlib_matrix.cpp`. |
| `test_stdlib_custom_vjp`, `test_stdlib_custom_vjp_jit` | The `@vjp` functions against Stan Math, closed forms and finite differences, on the interpreter and (with the JIT enabled) on the JIT. Needs the embedded stanc3. Source: `tests/test_stdlib_custom_vjp.cpp`. |
