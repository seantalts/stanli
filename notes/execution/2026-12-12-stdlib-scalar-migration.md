# 2026-12-12 · The scalar densities as stdlib Stan functions

Stage 2B-2 of the unified stdlib (`stanc --stdlib`) work. Base: `61f3c17f1`
(Stage 2B-1, [one stdlib program](2026-12-12-stdlib-unified-mir.md)).
Machine: Apple M-series laptop, release build with the JIT and the
embedded stanc3. Timings are medians of `bench_grad --timed` over two or
four interleaved rounds, base and candidate binaries side by side.

## What changed

- **One file per function.** The 88 scalar densities, CDFs and LPMFs
  that `runtime/stdlib/*.stan` held as several helper functions each
  (`_t1`, `_check1`, `_support`) are each one function in
  `runtime/stdlib/scalar/<stan name>.stanfunctions`, written as Stan Math
  writes it: its checks from `common/checks.stanfunctions`, its two
  returns of 0 (`any_empty()`, `!include_summand(...)`), its support
  guards, then each term under the `include_summand` of the arguments
  that it reads. 3,735 lines of `.stan` became 1,624 lines, with three
  shared helpers in `common/` (`log_Phi_std`, `log_erfc_dx`,
  `log1m_exp_pos`).
- **Lazy decoding.** `stdlib.stan` is gone: `gen_stdlib_mir.py` compiles
  each file to its own program, and `stdlib_names.inc` points each name at
  its program, so a model decodes only the functions that it calls.
- **One reader of the parts.** `stdlib_mir.cpp` splits a density into
  checks, support, gates and statements (`StdlibDensity`). Both
  `pass_inline_stdlib_densities` and `gen_stdlib.py` read those parts:
  the pass through `stdlib_density()`, the generator through
  `execution_manifest --stdlib-table` and `--stdlib-probe`. The generated
  `stdlib_inline.inc` (13,787 lines) and its IR-builder helpers are
  deleted, as are the optable tables that described the old sources
  (`STANLI_STDLIB_DENSITY_ARGS`, `STANLI_STDLIB_CHECK_BOUND_FORMATS`,
  `StdlibChecks`, `StdlibBoundFormat`, `stdlib_args`).
- **One `std_normal_lcdf`.** `normal_lcdf`, `normal_lccdf`,
  `std_normal_lcdf` and `std_normal_lccdf` call `std_normal_lcdf_scaled`
  (`special/`, with `@vjp`). `OP_STD_NORMAL_LCDF_SCALAR`, the
  `STANLI_INTERNAL_UNARY_LIST` plumbing, `stdlib_emit_primitives` and
  `std_normal_lcdf.hpp` are deleted. `ordered_probit` calls the generated
  kernel through `stdlib_std_normal_lcdf()`, one call per chunk of 64
  elements. The solver-callback rule stays: inside a callback, a function
  that reaches `@vjp` runs Stan Math's.
- **Messages.** `reject_scalars` in `message.hpp` formats a kernel's
  reject, with `fixed6` operands printed as `std::to_string` prints them.
  `stanli_idx()` now names the element in a vectorized call's message.

## Decisions

- **lognormal keeps the exact derivative.** `lognormal_lcdf`/`lccdf` call
  `log_Phi_std` (straight-line log Phi), not `std_normal_lcdf_scaled`.
  Stan Math differentiates lognormal's CDF exactly (through `erfc`), while
  `std_normal_lcdf`'s derivative is Stan Math's approximation, with about
  1e-8 relative method error. With the approximation, the gradient gates
  failed by 6.5e-8, 4.7e-9 and 1.8e-9.
- **The inline budget for CDFs.** `pass_inline_stdlib_densities` inlines a
  CDF call while sites × term ops stay within 4096
  (`kStdlibCdfInlineBudget`). Densities have no budget. Measured:
  rmsb_ormcon_probit (4 × 472 = 1,888 ops) runs 15% faster inline;
  epinow2_estimate_infections (58 × 121 = 7,018) ran 4–11% slower inline
  and prepared in 54 ms against 34 ms; epinow2_estimate_secondary has 122
  calls and 14,762 ops.
- **An element keeps its branches.** `gen_stdlib.py` prints an `If` whose
  arms only compute values as a select inside a check (so that a check's
  loop has no branch), but as a branch inside an element. Only the four
  `@vjp` families have such `If`s, and their kernels run one element at
  a time. Selecting the four derivative corrections cost 1.5 ns of 18
  per call for y in [-1, -0.6].
- **One guard for the corrections.** `std_normal_lcdf_scaled_vjp` tests
  `s < -2.1` once before its four cubic corrections. As a chain of four
  tests, Clang computed two corrections for every s in [-3.9, 0.1] and
  selected: 19.9 ns against 15.4 ns per call (value and derivative) for y
  in [-1, -0.6]. With the guard: 15.2 ns, level with the deleted C++ in
  every range from -6 to 4.8.
- **Batched ordered_probit.** A call of `stdlib_std_normal_lcdf()` per
  probability cost 0.08 µs of 1.6 µs per gradient on
  `tests/brms/s2_cumulative_probit` (N = 40); the deleted header was
  inlined. One call per chunk of 64 elements removes that cost.
- **Opcode numbers.** Deleting `STANLI_INTERNAL_UNARY_LIST` renumbers the
  three accelerate BLAS opcodes that follow it, so `lowering_digest`
  hashes change.
- **Core printer hooks.** `test_core_cpp_printer.py` drops its binomial
  hook (an elementwise call with two int arguments stays a kernel call, in
  the base too) and checks lognormal's support instead of uniform's.

## Numbers

Gradient time, µs (base / candidate, two rounds):

| Model | Round 1 | Round 2 |
| --- | --- | --- |
| rmsb_ormcon_probit | 95.0 / 87.6 | 91.1 / 88.7 |
| rmsb_ormcon_logistic | 59.1 / 59.1 | 59.1 / 59.2 |
| brms s2_cumulative_probit | 1.80 / 1.69 | 1.79 / 1.71 |
| brms s2_cumulative_cloglog (control) | 1.71 / 1.73 | 1.71 / 1.69 |
| vlcdf | 79.4 / 79.8 | 80.5 / 78.7 |
| sw_cens | 0.86 / 0.84 | 0.85 / 0.83 |
| cm_weibull | 18.6 / 18.1 | 19.0 / 19.0 |
| epinow2_estimate_infections | 38.9 / 38.5 | 37.3 / 37.1 |
| epinow2_estimate_secondary | 13.0 / 12.8 | 12.7 / 12.8 |

Preparation (best of five) and peak RSS:

| Model | Prep, ms (base / candidate) | Peak RSS, MB |
| --- | --- | --- |
| vlcdf | 1.32 / 2.17 | 12.1 / 13.9 |
| sw_cens | 1.93 / 3.13 | 18.0 / 19.6 |
| cm_weibull | 3.55 / 4.18 | 19.2 / 19.5 |
| brms s2_cumulative_probit | 1.59 / 1.78 | 12.9 / 13.0 |
| rmsb_ormcon_probit | 29.1 / 20.7 | 35.6 / 34.7 |
| rmsb_ormcon_logistic | 9.26 / 8.88 | 42.0 / 39.7 |
| epinow2_estimate_infections | 31.3 / 32.9 | 35.3 / 36.1 |
| epinow2_estimate_secondary | 19.4 / 20.6 | 28.3 / 29.2 |

The small CDF models prepare 0.6–1.2 ms slower and hold 1.6–1.8 MB more.
The inline lowering now decodes and splits each density's program, which
the deleted generated code did not need: 0.1–0.3 ms per family, once per
process, plus about 1 ms of cold pages on the first decode. Their
prepared programs are unchanged.

Size: stripped `libstanli.dylib` 27,238,888 → 26,642,472 bytes (−596 KB),
gzipped 10,179,052 → 10,063,747 (−115 KB); `libstanli.a` (`strip -S`)
47,417,448 → 43,604,024.

Accuracy: `verify_refs` 418/418 within 1e-9 of CmdStan (worst
hbayesdm_dd_hyperbolic, 5.3e-10). `test_stdlib_custom_vjp`: values 0 ULP
from Stan Math's `std_normal_lcdf`, derivative within 7 ULP (at -1.5625,
where the program contracts A&S 7.1.26 into FMAs), `std_normal_lccdf`'s
derivative within 7 ULP.

## Limits

- `build-nojit` (JIT and embedded stanc3 off) compiles every object
  without a diagnostic, but its tests did not run: generating the MIR
  fixtures needs a `stanli-compile`, and building one writes under
  `deps/`.
- The preparation and memory cost above remains for models that call
  several CDF families. A faster MIR decoder would remove most of it.
- No corpus benchmark or `bench_select` run backs these numbers; the
  table above covers the models that the change targets and two controls.
