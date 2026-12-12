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
same comparison (the sources are in
[2026-12-12-stdlib-dense-matrix-families.patch](2026-12-12-stdlib-dense-matrix-families.patch)).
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

The next step (Phase 2b) is a values-only LDLT primitive that returns
Eigen's D. A check has no adjoint, so this is a linear-algebra primitive, not
a distribution kernel. A stdlib file can name it: the probe accepts
`--allow-undefined`, so `vector stdlib_ldlt_d(matrix a);` can be a
declaration that the lowering and the interpreter bind to the primitive. The
symmetry scan should also become one vectorized test with the element-wise scan
only on its failure path.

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
