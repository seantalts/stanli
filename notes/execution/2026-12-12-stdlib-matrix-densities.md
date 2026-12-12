# Matrix-argument densities as stdlib Stan functions (stanli-tux, Phase 2)

Branch `feat/mvt-stdlib-phase2`, base 44ed93703. Measured on an Apple M-series
laptop (macOS, Apple clang, `build-rel`, JIT on, embedded stanc off).

## What shipped

`wishart_cholesky`, `inv_wishart_cholesky`, `lkj_corr_cholesky` and
`multi_gp_cholesky` are Stan functions in `runtime/stdlib/matrix`. Stanc
compiles them to one portable MIR program
(`tools/stdlib_emit/gen_stdlib_matrix.py`). The MIR lowering
(`Lowerer::stdlib_density`) and the MIR interpreter
(`MirInterp::stdlib_density_eval`) both run a density as its `_check` function
and then the sum of the `_term` functions that propto keeps. The suffix of each
term's name says which arguments must be autodiff for propto to keep it
(`runtime/include/stanli/stdlib_matrix.hpp`). Their four var-tape kernels are
gone from `runtime/kernels/matrix_fns.cpp`.

`tests/test_stdlib_matrix` compares these densities, and the ones that remain
on kernels, with Stan Math at every activity mask with and without propto,
through both engines. For arguments that Stan Math rejects, it compares the
error class and the message.

## What did not, and why

`wishart`, `inv_wishart`, `lkj_corr` and `multi_gp` were written and pass the
same comparison. Their `.stanfunctions` sources, and a `stdlib_asymmetric`
helper for `stdlib_checks.stanfunctions`, are kept as a patch in commit
7ec220b1f at `notes/execution/2026-12-12-stdlib-dense-matrix-families.patch`
(`git show 7ec220b1f:notes/execution/2026-12-12-stdlib-dense-matrix-families.patch`).
They stay on their kernels because their checks cost too much. Stan Math checks a
dense argument for symmetry and with a pivoted LDLT (`check_ldlt_factor`),
whose message names the last element of Eigen's D. In Stan that LDLT is O(K^3)
scalar code. The lowering unrolls it, and with data arguments it evaluates it
at preparation, copying the matrix at each element update.

One-density models, old build (kernels) against the stdlib versions, best of
three preparations and of two 400 ms warm-gradient runs:

| density | K | prep ms old / new | warm gradient µs old / new |
|---|---|---|---|
| wishart | 8 | 0.53 / 30.1 | 3.09 / 4.30 |
| wishart | 30 | 0.79 / 288 | 34.4 / 63.1 |
| wishart | 50 | 1.28 / 758 | 101 / 223 |
| inv_wishart | 50 | 1.15 / 778 | 102 / 263 |
| lkj_corr | 30 | 0.70 / 258 | 81.0 / 87.4 |
| lkj_corr | 50 | 1.26 / 672 | 243 / 287 |
| multi_gp (data Sigma) | 50 | 1.28 / 33.6 (+105 MB) | 18.5 / 3.6 |
| wishart_cholesky | 50 | 1.30 / 3.49 | 56.2 / 25.9 |
| inv_wishart_cholesky | 50 | 1.29 / 3.59 | 55.2 / 32.9 |
| lkj_corr_cholesky | 50 | 1.27 / 2.98 | 37.6 / 29.1 |
| multi_gp_cholesky | 50 | 1.25 / 2.98 | 14.6 / 3.6 |

Phase 2b moves these four once their checks are cheap. It needs two
things. The first is a values-only LDLT primitive that returns
Eigen's D. A check has no adjoint, so this is a linear-algebra primitive, not
a distribution kernel. A stdlib file can name it: the probe accepts
`--allow-undefined`, so `vector stdlib_ldlt_d(matrix a);` can be a
declaration that the lowering and the interpreter bind to the primitive. The
second is a symmetry check written as one vectorized test, with the
element-wise scan that finds the first asymmetric entry only on its failure
path. With both, the patch's sources should need only their checks rewritten,
and the table above should be measured again.

## Findings about the lowering

- A loop that returns from its body is copied once per entry. With
  `stdlib_upper_nonzero` returning from inside its loops, `lkj_corr_cholesky`
  of a 30 x 30 factor lowered to 13,435 ops, against 881 once the scan ran to the
  end. The stdlib scans record the first failing index instead.
- lkj_corr_cholesky of a 2 x 2 factor adds 6.5 ms (median of 10 interleaved
  preparations, 16.1 -> 22.6 ms) to dogs_nonhierarchical. The same model
  without that statement prepares in the same time on both builds, and a
  model holding only that statement adds 1.6 ms. One batch suggested that any
  loop costs about 2.5 ms in this model on the old build too, but batches drift
  by 2 ms, so the cause is not established. The model is lowered once (no
  refusal retries). Finding the pass needs a `STANLI_DEBUG_SWITCHES=ON` build
  of this tree. The cost is under the regression threshold: 0.85% of the
  model's 0.65 s of gradients in a standard run, against max(2%, 5 ms) =
  13.1 ms.
- Keeping stdlib loops rolled changed neither op counts nor preparation time.
  The change was reverted.

## Kernels that remain wrong

The remaining four kernels skip Stan Math's `check_square` and
`check_size_match`: they read K x K values from each matrix, with K from the
first matrix's rows (bead stanli-uka). `test_stdlib_matrix` prints the seven shape
cases that it does not compare for them.

## Review round 1

- `Library` in `runtime/src/stdlib_matrix.cpp` is now built where it stays,
  with copy and move deleted. Each family's `funs` points into it, and before
  this a build without NRVO (MSVC at `/Od`) would have left that pointer to a
  destroyed local.
- A Cholesky factor with fewer columns than rows passes Stan Math's
  `check_cholesky_factor`. `lkj_corr_cholesky` then reads the last K - 1
  entries of the diagonal, which has `cols(L)` entries; the stdlib function
  now takes that slice too, instead of `diagonal(L)[2:K]`, which raised an
  index error. With `cols(L) < K - 1` Stan Math's `tail(K - 1)` reads outside
  the diagonal, and stanli raises an index error; that case is not compared.
- `multi_gp_cholesky` with a 3 x 2 factor fails in Stan Math's
  `mdivide_left_tri_low` (`check_square`, std::invalid_argument) where the
  quadratic term runs, and not under propto with only data. The lowering
  refused every `mdivide_left_tri_low` with a non-square divisor, so the
  model failed to compile for such data. It now raises Stan Math's message
  when the call runs. The other solves still refuse: their overloads name
  their arguments differently (`b` and `B`), and the spd ones check in
  another order.
- Non-finite inputs: the Wishart Cholesky densities with a NaN or infinite
  entry below the diagonal (at [2, 1] and [3, 1] for K = 3 and at [2, 1] for
  K = 4, data or parameter, either matrix), a NaN or infinite diagonal entry,
  a zero diagonal entry and a NaN `nu`, and `lkj_corr_cholesky` with
  `eta == 1` and an infinite or NaN diagonal entry, all give Stan Math's
  value or error. The comparison now requires a non-finite value to match
  exactly; before, an infinite expected value made any finite result pass.
  Summing all of `a` rather than its lower triangle does not change the
  result: where the solve puts `0 * inf = NaN` above the diagonal, the same
  product also puts a NaN on it (`a[2, 2]` with an infinite `L[2, 1]`), so
  Stan Math returns NaN too. Stan Math also returns NaN for
  `lkj_corr_cholesky` with `eta == 1` data and `L[2, 2] = +inf`.
- A user function's `fatal_error()` in an argument of one of these densities
  stays a `FatalError` in both engines
  (`tests/fixtures/stdlib_matrix_fatal_error.stan`).
- `Lowerer::stdlib_density` keeps its scan of the region for a Reject.
  Recording `message()`'s rejects in `rejects_` and `reject_region_` and
  testing `unreachable()` instead failed 12 cases: `reject_region_` keeps only
  the last reject, and a check's later conditional rejects (its positivity
  scans) sit in child regions, so an earlier size mismatch was forgotten.
- The program is embedded as the bytes of its binary payload rather than as
  base64 text (`decode_program_payload`): 26,716 bytes instead of 35,632.
  On macOS arm64 (Release), `libstanli.a` went from 47,517,088 to 47,496,752
  bytes and `libstanli.dylib` from 29,509,552 to 29,477,584 bytes (the
  dylib's segments are padded to 16 KB pages, so it moves in steps), which
  leaves the dylib 29,824 bytes smaller than before this branch.
- `test_stdlib_matrix` now compares 1610 cases (764 before).
- `runtime/stdlib/gen/matrix_stdlib.inc` depends on the stanc3 build, so a
  stanc3 pin bump must regenerate it; `test_stdlib_matrix_generated` fails
  until it does.
