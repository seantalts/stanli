# runtime/stdlib: Stan functions that stanli runs in place of Stan Math

This directory holds two libraries.

- **`stdlib.stan`** and the directories `common/`, `matrix/` and
  `special/`. These are Stan functions that `stanc --stdlib` compiles to
  one portable MIR program, which the build embeds
  (`gen/stdlib_mir.inc`). When a model calls a Stan function that this
  library defines, the MIR lowering (`Lowerer::stdlib_call` in
  `runtime/src/stanlir_lower_mir.cpp`) and the MIR interpreter
  (`MirInterp::stdlib_call` in `runtime/include/stanli/mir_interp.hpp`)
  inline the stdlib function at the call. `runtime/src/stdlib_mir.cpp`
  decodes the program and chooses the overload.
- **The `*.stan` files at the top level** (`normal.stan`, `gamma_lcdf.stan`
  and the like). These are the scalar density families that
  `tools/stdlib_emit/gen_stdlib.py` turns into C++ (`gen/*.inc`). That
  pipeline is separate and is not described here.

## Layout

| Path | What it holds |
| --- | --- |
| `stdlib.stan` | A `functions` block that `#include`s every file below. |
| `common/checks.stanfunctions` | Stan Math's argument checks, with its messages. |
| `common/math.stanfunctions` | Helpers that several functions share (`lkj_constant`, `symmetric_part`, `log_determinant_chol`). |
| `matrix/*.stanfunctions` | `wishart`, `inv_wishart`, `lkj_corr`, `multi_gp` and their Cholesky forms, one density per file. |
| `special/*.stanfunctions` | Functions with a hand-written derivative (`@vjp`): `std_normal_lcdf`, `std_normal_lccdf`, `log_inv_logit_diff`. |
| `gen/stdlib_mir.inc`, `gen/stdlib_names.inc` | Generated. Do not edit them. |

## Adding or changing a function

1. Write it in a `.stanfunctions` file under `common/`, `matrix/`,
   `scalar/` or `special/`, and `#include` that file from `stdlib.stan`.
   The generator fails if `stdlib.stan` leaves out a file.
2. Regenerate the embedded program:

       python3 tools/stdlib_emit/gen_stdlib_mir.py

   The ctest `test_stdlib_mir_generated` runs the generator with `--check`
   and fails if the committed `gen/` files differ. A stanc3 pin bump
   changes the MIR, so it must regenerate them too.
3. Rebuild. A function that a model calls by the name of a Stan Math
   function now runs from here. A function that no model can call (a
   helper) only needs a name that no model function uses.

Every function in these directories that has no string parameter is in
`gen/stdlib_names.inc`. At startup `stdlib_mir.cpp` checks that the
decoded program defines exactly those names.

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
| `include_summand(x...)` | Stan Math's `include_summand<propto, T...>`: true without `propto`, or when any argument is an autodiff variable at this call. The lowering knows the answer when it lowers the call, so a term that `propto` drops costs nothing. |
| `any_empty()` | True when a container argument of the outermost stdlib call is empty. |
| `stanli_idx()` | The 1-based element that a vectorized check is checking, or 0 for a scalar argument. No function vectorizes a check yet, so it is always 0. |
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

## Custom derivatives (`@vjp`)

`@vjp(g)` on a function `f` makes `g` the derivative of `f`. The
arguments of `f` that are neither data nor integers take an adjoint. `g`
takes `f`'s arguments, then `f`'s results, then one adjoint `dy` per
result. It returns one value per argument that takes an adjoint, in
order, as a tuple when there are several. The lowering emits a
`CustomVjp` op: the forward pass runs `f`'s body, and the reverse sweep
runs `g` and never differentiates `f`'s body. The interpreter
`MirInterp<var>` does the same with one `reverse_pass_callback`.

A pullback runs once per gradient and may only compute: a `print`,
`reject` or `fatal_error` that can run there is refused. A solver callback
(ODE, DAE, algebraic solver, quadrature) is differentiated as a whole,
which would lose the pullback. So inside a callback, a call of a stdlib
function that has `@vjp` or calls one (`stdlib_reaches_vjp`) runs Stan
Math's function instead, as CmdStan does.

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
  the same bits. It also runs them in `MirInterp<var>`.
- `test_stdlib_mir_generated`: the committed `gen/` files are current.
