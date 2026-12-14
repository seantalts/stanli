# runtime/stdlib: Stan functions that stanli runs in place of Stan Math

Each `.stanfunctions` file under `matrix/`, `scalar/` and `special/`
defines one Stan function, with its overloads and any pullback, under the
name of the Stan Math function that it replaces. `tools/stdlib_emit/gen_stdlib_mir.py`
compiles each file with `stanc --stdlib`, together with the helpers of
`common/` and `special/` that it calls, to its own portable MIR program,
and the build embeds those programs (`gen/stdlib_mir.inc`).
`gen/stdlib_names.inc` names the functions of each program, so a model
decodes only the programs of the functions that it calls
(`runtime/src/stdlib_mir.cpp`). When a model calls a function that this
library defines, the MIR lowering (`Lowerer::stdlib_call` in
`runtime/src/stanlir_lower_mir.cpp`) and the MIR interpreter
(`MirInterp::stdlib_call` in `runtime/include/stanli/mir_interp.hpp`)
inline it at the call.

The scalar densities of `scalar/` have no C++ kernel: see
[Scalar densities](#scalar-densities).

## Layout

| Path | What it holds |
| --- | --- |
| `common/checks.stanfunctions` | Stan Math's argument checks, with its messages. |
| `common/matrix_checks.stanfunctions` | The checks of matrix arguments. |
| `common/math.stanfunctions` | Helpers that several functions share (`lkj_constant`, `symmetric_part`, `log_determinant_chol`, `to_col_vectors`). |
| `common/log_Phi_std.stanfunctions`, `log_erfc_dx.stanfunctions`, `log1m_exp_pos.stanfunctions`, `log_i0_minus_z.stanfunctions` | Helpers of the scalar densities. |
| `matrix/*.stanfunctions` | `wishart`, `inv_wishart`, `lkj_corr`, `multi_gp` and `multi_student_t` and their Cholesky forms; `lkj_cov`, `multi_normal_prec`, `multinomial`, `multinomial_logit` and `dirichlet_multinomial`. |
| `scalar/*.stanfunctions` | The scalar densities, CDFs and LPMFs: `normal_lpdf`, `gamma_lcdf`, `poisson_lpmf` and 85 more. |
| `special/*.stanfunctions` | Functions with a hand-written derivative (`@vjp`): `std_normal_lcdf_scaled`, `log_inv_logit_diff`. |
| `gen/` | Generated. Do not edit it. |

## Adding or changing a function

1. Write it in its own `.stanfunctions` file under `matrix/`, `scalar/`
   or `special/`, or as a helper under `common/`.
2. Regenerate the embedded program:

       python3 tools/stdlib_emit/gen_stdlib_mir.py

   The ctest `test_stdlib_mir_generated` runs the generator with `--check`
   and fails if the committed `gen/` files differ. A stanc3 pin bump
   changes the MIR, so it must regenerate them too.
3. Rebuild. A function that a model calls by the name of a Stan Math
   function now runs from here. A function that no model can call (a
   helper) only needs a name that no model function uses.

Every function in these directories that has no string parameter is in
`gen/stdlib_names.inc`. When `stdlib_mir.cpp` decodes a program, it
checks that the program defines the name that led to it, and the build
checks that the names are sorted.

## Choosing an overload

A call runs the overload whose parameter types match the call's argument
types. An int argument may go where the overload declares a real; the
lowering converts it first.

A function that has a real form and a vector form of the same arity is
**elementwise**. A call whose containers all have one type (vectors, row
vectors, matrices or arrays of reals) runs the vector form on the
elements in storage order, and the result takes the containers' shape.
`special/log_inv_logit_diff.stanfunctions` is an example: four overloads
serve every container shape. When the containers have different extents,
the call goes to the Stan Math builtin instead, and its size check
rejects the call with Stan Math's message.

## Intrinsics

`stanc --stdlib` accepts these functions only inside this library. The
lowering and the interpreter define them.

| Intrinsic | Meaning |
| --- | --- |
| `any_empty()` | True when a container argument of the outermost stdlib call is empty. |
| `stanli_idx()` | The 1-based element that a vectorized call's check is checking, or 0 for a scalar argument. A scalar density's message prints it as Stan Math prints the element (`y[3]`). |
| `fixed6(x)` | `x` itself. Inside a `reject`/`fatal_error` message it prints as `std::to_string` does (six decimals), as Stan Math prints the bound in `check_greater`. |
| `ldlt_d(A)` | The diagonal `D` of Eigen's `LDLT` of `A`, as Stan Math's `check_ldlt_factor` and `check_pos_definite` compute it. It has no derivative: only checks read it. |

## Checks and errors

A check helper is a `void` function whose first parameters are strings:
the calling function's name and the argument's name. `stanc --stdlib`
expands each call in place, so a check leaves no function call in the
MIR. `reject` raises `std::domain_error` and `fatal_error` raises
`std::invalid_argument`, as Stan Math's checks do. A message must match
Stan Math's word for word; `tests/test_stdlib_matrix.cpp` compares them.

Write the scans in a check to run to the end of the loop. With a
`return` inside the loop, the lowering copies the loop body once per
entry.

## Conditional expressions

Inside this library the lowering evaluates both arms of `c ? a : b` and
then selects one (`Lowerer::stdlib_select`), whenever neither arm can
throw or has an effect. This keeps a density's terms straight-line, which
a vectorized call needs. A model's own ternary keeps its branch.

So write each arm to be safe to evaluate for every input, including the
inputs for which `c` picks the other arm. The untaken arm still runs and
still takes part in the reverse sweep with an adjoint of 0. If it gives
an infinite value or derivative there, `0 * inf` makes the gradient NaN,
and no test of the value shows it. Clamp the arm's input or use a
literal, as `common/log_erfc_dx.stanfunctions` does: in
`real xa = x >= c15 ? x : c15;` the arm that reads `x` gets a value of at
least `c15`, so the terms computed from `xa` stay finite for any `x`.

## Dense matrices near singular

`wishart`, `inv_wishart` and `multi_gp` check their matrices as Stan Math
does, with the pivoted LDLT that `ldlt_d` computes. Stan Math then uses
the same LDLT for the log determinant and the solves. This library uses
`cholesky_decompose` of the symmetric part for those instead. For a
well-conditioned matrix the two give the same values and derivatives.
A matrix whose condition number is near `1e16` can pass the LDLT check
and then fail in `cholesky_decompose`. That call is rejected with
`cholesky_decompose`'s message, while Stan Math accepts it or rejects it
with a different message.

## Scalar densities

A file in `scalar/` defines one density, CDF or LPMF of scalar arguments
(`STANLI_STDLIB_DENSITY_LIST`, `_LPMF_LIST` and `_CDF_LIST` in
`optable.hpp`). `gamma_lpdf.stanfunctions` is typical:

    real gamma_lpdf(real y, real alpha, real beta) {
      check_positive_finite("gamma_lpdf", "Random variable", y);
      ...
      if (any_empty()) return 0;
      real lp = -lgamma(alpha) + alpha * log(beta)
                + (alpha - 1.0) * log(y) - beta * y;
      return lp;
    }

Its statements come in the order that `StdlibDensity` in
`runtime/include/stanli/stdlib_mir.hpp` states: the checks and optional
`if (any_empty()) return 0;` in Stan Math's order, then the support guards
(`if (cond) return negative_infinity();`), then the textbook-math terms.
Explicit `include_summand` guards are not needed: for `propto = true` calls,
the terms that read no autodiff argument are dropped (each top-level
additive term of the result; `propto = false` keeps every term).
`stdlib_mir.cpp` splits the function into those parts, and two engines
run them:

- `pass_inline_stdlib_densities` (`runtime/src/stanlir_stdlib_inline.cpp`)
  lowers every call: a scalar call in place, a vectorized call as a loop
  that runs each check over every element in argument order, then the
  support, then the terms (summed; a `_cdf` multiplies them), an
  elementwise call as a loop of scalar calls, and a call with an empty
  container as the identity. It runs in `log_prob`, `write_array`, solver
  callbacks and every other program (`finish_program`), and throws when a
  call of a shape that it does not take is left. Its CSE merges a value
  that the density's terms share (`PassOptions::cse_regroup_from`), so that
  the value has one pullback.
- `MirInterp::stdlib_density_eval` runs the same parts, and drops the
  same terms for `propto` (`stdlib_density_propto_terms`).

These densities have no kernel. Their opcodes stay kernel calls until the
pass runs, so that the passes before it see a density call, and
`kernels/densities.cpp` registers a placeholder that throws if one runs.

Each arm of a select runs for every input (see
[Conditional expressions](#conditional-expressions)), so a density whose
terms switch form, as `von_mises_lpdf` does at `kappa >= 7.75`, clamps the
input of each arm.

A scalar density takes its messages, check order and support from Stan
Math, so `verify_refs` and `tests/test_stdlib_density.cpp` compare it with
CmdStan and Stan Math.

## Custom derivatives (`@vjp`)

`@vjp(g)` on a function `f` makes `g` the derivative of `f`. The
arguments of `f` that are neither data nor integers take an adjoint. `g`
takes `f`'s arguments, then `f`'s results, then one adjoint `dy` per
result. It returns one value per argument that takes an adjoint, in
order, as a tuple when there are several. The lowering emits a
`CustomVjp` op: the forward pass runs `f`'s body, and the reverse sweep
runs `g` and never differentiates `f`'s body.

A pullback runs once per gradient and may only compute: a `print`,
`reject` or `fatal_error` that can run there is refused. A solver callback
(ODE, DAE, algebraic solver, quadrature) is differentiated by reverse
sweeps of its StanLIR program, which run a `CustomVjp`'s pullback. A
stdlib density that reaches `@vjp` (`normal_lcdf`, `std_normal_lcdf`) is
inlined there as everywhere, and keeps Stan Math's derivative
(`test_stdlib_custom_vjp` checks rk45 and bdf). A call of another stdlib
function that has `@vjp` or calls one (`stdlib_reaches_vjp`) still runs
Stan Math's function inside a callback, and a user function with `@vjp`
is refused there.

Write `f` so that it is accurate. Write `g` so that it does not cancel.
The comments in `special/log_inv_logit_diff.stanfunctions` show an
example: Stan Math's derivative loses 13 digits at `a = 30`, and the form
used here loses none.

## Tests

- `tests/test_stdlib_matrix.cpp`: the eight matrix densities against
  Stan Math, with every activity mask, every check and its message, on the
  interpreter (`test_stdlib_matrix`) and the JIT (`test_stdlib_matrix_jit`).
- `tests/test_stdlib_custom_vjp.cpp`: the `@vjp` functions against Stan
  Math, closed forms and finite differences. It checks linearity in `dy`,
  every activity mask and shape, and that the interpreter and the JIT give
  the same bits.
- `tests/test_stdlib_density.cpp`: every scalar density, CDF and LPMF
  through the StanLIR program that `pass_inline_stdlib_densities` makes,
  against Stan Math and the true values of `tests/stdlib_density_points.inc`
  (`tools/stdlib_emit/density_points.py`), and against `MirInterp` for
  every family of `optable.hpp` (`test_every_family`).
- `test_stdlib_mir_generated`: the committed `gen/` files are current.
