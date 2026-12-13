# 2026-12-12 · One stdlib MIR program, the dense matrix densities, and `@vjp` special functions

> The next step ([scalar densities](2026-12-12-stdlib-scalar-migration.md))
> replaced the single program with one program per function and removed
> `OP_STD_NORMAL_LCDF_SCALAR`, `std_normal_lcdf.hpp` and
> `stdlib_inline.inc`. This record describes the code as it was before that
> step.

The first step of the unified stdlib (`stanc --stdlib`) and custom-VJP
(`@vjp`) work. Base: `@vjp` in user functions (#811). Machine: Apple
M-series laptop, release build with the JIT and the embedded stanc3.

## What changed

- **One program.** `runtime/stdlib/stdlib.stan` `#include`s every
  `.stanfunctions` file under `common/`, `matrix/` and `special/`.
  `tools/stdlib_emit/gen_stdlib_mir.py` compiles it with `--stdlib` into
  `runtime/stdlib/gen/stdlib_mir.inc` (portable MIR, 80 KB) and
  `stdlib_names.inc` (20 names). The program replaces `matrix.stan`,
  `gen_stdlib_matrix.py`, `stdlib_matrix.{hpp,cpp}` and the old generated
  files. `runtime/src/stdlib_mir.cpp` decodes it once per process, and only
  when a model calls a name in `stdlib_names.inc`.
- **Dispatch by Stan name.** A model's call of a Stan Math function that
  the stdlib defines runs the stdlib overload, in the lowering and in
  `MirInterp`. The old dispatch went through each density family's
  registry. A function that has real and vector forms of the same arity is
  elementwise: containers of one type run the vector form, and containers
  of different extents go to the Stan Math builtin, whose size check
  rejects the call (`runtime/stdlib/README.md`).
- **Intrinsics.** `include_summand`, `any_empty`, `stanli_idx`, `fixed6` and
  `ldlt_d` are defined in both engines. `ldlt_d` is a values-only kernel
  (`OP_LDLT_D`, in its own opcode list after the pass list) that returns
  Eigen's `LDLT::vectorD()`.
- **All eight matrix densities** are single Stan functions in
  `runtime/stdlib/matrix/`. The four dense var-tape kernels (`wishart`,
  `inv_wishart`, `lkj_corr`, `multi_gp`) are deleted. Their opcodes and
  registry specs stay, so later opcodes keep their numbers (the precedent
  from the Cholesky forms in #810).
- **`@vjp` special functions.** `special/std_normal_lcdf.stanfunctions`
  defines `std_normal_lcdf(real)` and `std_normal_lccdf(real)`, and
  `special/log_inv_logit_diff.stanfunctions` defines `log_inv_logit_diff`
  for every shape. The hand-written backward of `log_inv_logit_diff` in
  `scalar_binary.cpp` is deleted.
- **`MirInterp<var>` runs `@vjp`.** It runs `f`'s body on doubles, makes
  the results new `vari`s, and registers one `reverse_pass_callback`. The
  callback runs `g` on the values, the results and their adjoints, and adds
  `g`'s results to the arguments' adjoints. This holds for stdlib functions
  and for user functions with `@vjp`. Its state lives in the arena.

## Decisions and measurements

### `log_inv_logit_diff`: the primal without a branch

The first version looped over the scalar `@vjp` primal, which has a branch
for `a = +inf`. On `rmsb_ormcon_logistic` (one call on vectors of 1000)
that loop cost 8 ns per element: the gradient went from 55.5 to 63.7 µs
(minimum of the points, two ABBA rounds). Stan Math's
`a - log1p_exp(a)` is `log_inv_logit(a)`, which is 0 at `a = +inf`. So

    log_inv_logit(a) + log1m_exp(b - a) - log1p_exp(b)

needs no branch, and the vector forms are three vector operations. For
`a < 0` it performs the same operations as Stan Math. For `a > 0` it is more
accurate, because `a - log1p_exp(a)` subtracts two numbers near `a`. NaN,
`a <= b` and infinite arguments give Stan Math's values; the test checks
each case. With this form the logistic gradient is level with the base.

The derivative with respect to `a` is `inv_logit(-a) + 1/expm1(a - b)`, two
positive terms. Stan Math's `-(1/expm1(b - a) + inv_logit(a))` cancels for
large `a`: at `a = 30, b = 29.25` it keeps 3 digits.
`test_stdlib_custom_vjp` compares the program with the closed form to
1e-13 everywhere, and with Stan Math to 1e-9 where Stan Math keeps 9
digits.

### `std_normal_lcdf`: bits

Values: 0 ULP from `runtime/include/stanli/std_normal_lcdf.hpp`, the C++
that the table op `OP_STD_NORMAL_LCDF_SCALAR` computes, at 863 points
across every branch. Derivative: at most 7 ULP, at `y = -1.125`, in A&S
7.1.26's alternating polynomial. The StanLIR program contracts that
polynomial into FMAs and the C++ reference does not. A 50-digit evaluation
of the same formula puts each result 3.6 ULP from the exact one, on
opposite sides, so neither is the more accurate. Against finite
differences the derivative is within 6.0e-5 relative, at `s = 2.9` where
the derivative's pieces meet. That is the method error of Stan Math's
approximation; the program matches Stan Math to 1e-9.

### `OP_STD_NORMAL_LCDF_SCALAR` stays

The scalar density pipeline (`gen_stdlib.py`) still uses it, for the
vectorized `std_normal_lcdf`/`lccdf` (which return a sum) and for every
`normal_lcdf`/`normal_lccdf`. Removing it means migrating those families
to stdlib Stan functions, which is the next step's job. A model's scalar
`std_normal_lcdf(real)` and `std_normal_lccdf(real)` now run the stdlib
`@vjp` function.

### rmsb ormcon gradients

`bench_grad --timed`, median and minimum over the points, µs per gradient,
ABBA order (base, new, new, base), two rounds:

| model | base median | new median | base min | new min |
|---|---|---|---|---|
| `rmsb_ormcon_probit` | 102.5–104.3 | 94.0–96.3 | 94.8–97.7 | 88.0–90.6 |
| `rmsb_ormcon_logistic` | 61.5–62.2 | 58.4–59.7 | 59.2–59.7 | 57.7–58.0 |

(Final state of this change, on an otherwise idle machine. Earlier runs
during development gave the same ratios.)

Probit is about 8% faster. Its `std_normal_lcdf` calls are now IR in the
fused loop, not a table op. The gradient function keeps the derivative's
branches as `If` regions (105 `If`, 16 `Select`). It still pushes two
values per trip on the tape, where the base pushed four, and two branch
bits. Logistic is level: its 2–4% is under the 5% that a few timing runs
can show.

**The plan's targets are not met.** It set probit ≤ 70 µs and logistic
≤ 45 µs. The design document estimated 55–70 µs for probit against 65–80
µs with the table op, about 15% faster, with no tape pushes on the
pullback. On this machine the base is about 100 µs, and the change gives
about 8%, not 15%. The remaining tape pushes are the likely difference, and
they are not investigated here. For logistic, the design expected the
straight-line `@vjp` ops to run as SIMD blocks (`kForBlock`, `F64X2`); this
change does not check whether they do.

### Dense densities: the table by K, again

The note of 2026-12-12 on the matrix densities kept the dense forms on
their kernels because their checks cost up to 758 ms of preparation. With
`ldlt_d` and the vectorized symmetry check, one-density models now measure
as follows. Preparation is the best of three `bench_grad --prep` runs. The
gradient is the median over finite points of two `--timed` runs per build,
interleaved:

| density | K | prep ms base / new | peak RSS MB base / new | gradient µs base / new |
|---|---|---|---|---|
| wishart | 8 | 0.58 / 2.90 | 11 / 15 | 2.90–3.19 / 2.83–2.94 |
| wishart | 30 | 0.94 / 3.20 | 11 / 16 | 31.8 / 31.2–31.4 |
| wishart | 50 | 1.80 / 4.18 | 12 / 17 | 101–105 / 83–90 |
| inv_wishart | 8 | 0.61 / 2.58 | 11 / 15 | 3.23–3.26 / 3.53–3.54 |
| inv_wishart | 30 | 0.94 / 3.12 | 12 / 16 | 33.5–35.6 / 35.4–36.0 |
| inv_wishart | 50 | 1.64 / 4.03 | 12 / 17 | 100–112 / 97–107 |
| lkj_corr | 8 | 0.50 / 2.36 | 11 / 14 | 5.73–6.30 / 4.46–4.54 |
| lkj_corr | 30 | 0.99 / 2.83 | 11 / 15 | 76.6–81.5 / 58.5–58.6 |
| lkj_corr | 50 | 1.57 / 4.04 | 12 / 16 | 237 / 141 |
| multi_gp (data Sigma) | 8 | 0.60 / 2.35 | 11 / 15 | 1.01–1.14 / 0.54–0.55 |
| multi_gp (data Sigma) | 30 | 0.97 / 3.13 | 11 / 16 | 6.45–7.20 / 1.98–2.09 |
| multi_gp (data Sigma) | 50 | 1.66 / 4.90 | 12 / 17 | 17.8–18.9 / 3.73–3.90 |
| wishart_cholesky | 50 | 3.22 / 3.60 | 14 / 15 | 27.6 / 27.9–28.1 |
| inv_wishart_cholesky | 50 | 3.22 / 4.08 | 14 / 16 | 31.7–32.4 / 34.1–34.6 |
| lkj_corr_cholesky | 50 | 2.70 / 3.09 | 14 / 15 | 28.5–31.9 / 28.6–32.0 |
| multi_gp_cholesky | 50 | 3.32 / 4.11 | 14 / 16 | 3.89 / 3.67–3.96 |

(The Cholesky rows were stdlib functions in the base too.) Gradients are
level or faster, except for `inv_wishart` at K = 8, which stays 6–7%
slower in every pair of rounds (final: 3.20–3.26 → 3.45–3.46 µs). The +7% of
`inv_wishart_cholesky` at K = 50 in the first rounds is not a change of
program: `execution_manifest --program` prints the same program for both
builds, and the final rounds give 33.7–34.2 against 33.1–34.0 µs. Preparation costs 1.8–3.2 ms more than the kernels, and
peak RSS 4–5 MB more. Of that:

- **Decoding the stdlib program** takes 0.75 ms and 2.3 MB (a two-parameter
  model with and without one `log_inv_logit_diff` call: 0.75 → 1.50 ms,
  11.6 → 13.9 MB). A model that calls no stdlib function pays nothing.
  The program grew from 26 KB to 80 KB, and the decoded `mir::Program`
  takes about 30 bytes per payload byte. Decoding each function the first
  time that a model calls it would remove most of both costs. It is not
  done here.
- **Lowering and the passes** take the rest, about 1.5 ms for a dense
  density. That is under the regression threshold of max(2%, 5 ms) of a
  standard run.

## Findings

- **`loop_data_tables` dropped the region of a `CustomVjp` op.** It copied
  every op that it could not evaluate as an instance without regions, so a
  `@vjp` call in a loop over data (brms's `cumulative_logit_lpmf`, corpus
  model `sw_cumulative_cs`) failed IR verification. That was a bug from
  the `@vjp` work (#811), which this stage exposed because
  `log_inv_logit_diff` became a `@vjp` call. The pass now copies a `CustomVjp` whole, as it copies a control op.
  `test_stdlib_custom_vjp` has a regression case for it, which fails
  without the fix.
- **`test_mir_binary_fallback` gave the interpreter false types.** It
  declared both arguments real scalars and passed vectors. The interpreter
  now chooses an overload from the declared types, so the test declares
  vectors where it passes vectors, as stanc3 does.
- **A stdlib `@vjp` function in a solver callback lost its pullback.** A
  callback is differentiated as a whole, so `std_normal_lcdf` there gave
  its primal's derivative, which differs from Stan Math's approximate
  `dncdf` by up to 6e-5. On an ODE whose right-hand side calls it, the
  gradient moved by 6e-6 relative from the base and from CmdStan. A
  callback now calls Stan Math's function for any stdlib function that
  reaches `@vjp` through its calls (`stdlib_reaches_vjp`), and the bits
  equal the base's. `test_stdlib_custom_vjp` compares that ODE's gradient
  with Stan Math's `ode_rk45_tol` on vars, to 1e-9. The case fails without
  the fix. No corpus model has this shape, so `verify_refs` did not show
  it.
- **`ldlt_d` sees non-finite diagonals.** Stan Math's `check_symmetric`
  reads only the entries off the diagonal, and wishart and inv_wishart
  have no `check_finite`. So a NaN or ±inf on the diagonal of W or S
  reaches `check_ldlt_factor`. `test_stdlib_matrix` covers those cases for
  both families, in the first and the last row, and the errors match Stan
  Math's. In lkj_corr and multi_gp an earlier check rejects them.
- **`tools/hp/probe_interp.cpp` does not build at the base either.** It
  instantiates `MirInterp` on a Boost multiprecision type. With
  `-fsyntax-only` it gives 21 errors at the base and 20 here, and none of
  them is in code that this change adds.

## Tests

- `test_stdlib_custom_vjp` and `test_stdlib_custom_vjp_jit` (new): the
  checks listed in the file's header comment. Its `MirInterp<var>` checks
  run under both registrations.
- `test_stdlib_matrix` and its JIT variant: the eight families. They now
  include the shape cases that `test_densities` ran on the deleted
  kernels.
- `test_stdlib_mir_generated` (renamed from `test_stdlib_matrix_generated`).
- `verify_refs`: 418/418 models within 1e-9 of CmdStan at all three points,
  with `STANLI_VERIFY_IR=1`. The 418 include `rmsb_ormcon_probit` and
  `rmsb_ormcon_logistic`, which also pass `stanli_check --cross`.
- The in-process check that the interpreter and the JIT give the same bits
  does switch engines: with the JIT disabled from outside, its 38 calls
  compile 38 programs.
- Sanitizers: `test_stdlib_custom_vjp`, `test_custom_vjp` and
  `test_mir_binary_fallback` pass under ASan with UBSan, on both engines.
  `test_stdlib_matrix` passes under ASan on both engines. With UBSan it
  stops in its own Stan Math reference: `stan::math::trace` of an empty var
  matrix binds a reference to null in `arena_matrix` (Eigen's
  `PlainObjectBase.h:202`). That is in Stan Math, and the build cannot
  continue past a UBSan report. The new tests are in the `san_pr` label.

## Size

`libstanli.dylib`, stripped: 27,272,304 → 27,238,896 bytes (−33 KB);
gzipped: 10,203,305 → 10,179,050 (−24 KB). The four deleted kernels
outweigh the 54 KB of extra embedded MIR and the generic nested-tape
backward that `OP_LOG_INV_LOGIT_DIFF` now instantiates.

## Left for the scalar migration

- Move the scalar families of `gen_stdlib.py` to stdlib Stan functions.
  `normal_lcdf`/`lccdf` can call `std_normal_lcdf_scaled` with
  `(y - mu) / (sigma * SQRT_TWO)` and round as Stan Math does. After that,
  `OP_STD_NORMAL_LCDF_SCALAR` and `std_normal_lcdf.hpp` can go.
- A vectorized `std_normal_lcdf(vector)` returns a sum. An elementwise
  function returns a container, so the sum needs its own overload.
- `stanli_idx()` is always 0 until a check is vectorized.
- Decode stdlib functions lazily (see above), before the library grows
  much larger.
- `OP_LOG_INV_LOGIT_DIFF` remains for a call whose sizes Stan Math
  rejects, for solver callbacks, and as an opcode that tests run directly.
  It now uses the generic backward.
- In a solver callback, a function that reaches `@vjp` calls Stan Math.
  When the scalar families move, they need either the same rule or a way
  for a callback to keep a pullback.
- `OP_STD_NORMAL_LCDF_SCALAR` was not removed experimentally. Its users
  are the generated `std_normal_lcdf`, `std_normal_lccdf`, `normal_lcdf`
  and `normal_lccdf` families and `stdlib_inline.inc`, which callbacks also
  reach now.
- Find the two tape pushes per trip that remain in the probit loop.
