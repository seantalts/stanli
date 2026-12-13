# 2026-12-12 · The scalar densities as stdlib Stan functions

The second step of the unified stdlib (`stanc --stdlib`) work. Base: the
first step, [one stdlib program](2026-12-12-stdlib-unified-mir.md).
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
- **MirInterp.** A scalar call of a scalar density runs its Stan function
  in `MirInterp`; `test_mir` checks a failing check's message, the
  support guard and propto against Stan Math. A vectorized call finds no
  overload there and runs Stan Math's function.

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
  a time. Printing the four derivative corrections as selects cost 1.5 ns
  per call (value and derivative) for y in [-1, -0.6]: 19.9 ns against
  18.4 ns.
- **One guard for the corrections.** `std_normal_lcdf_scaled_vjp` tests
  `s < -2.1` once before its four cubic corrections. As a chain of four
  tests, Clang computed two corrections for every s in [-3.9, 0.1] and
  selected: 18.4 ns per call for y in [-1, -0.6], against 15.4 ns for the
  deleted C++. With the guard: 15.2 ns, and level with the deleted C++
  within 0.5 ns in every range from -6 to 4.8, and on inputs mixed across
  [-4, 4].
- **Batched ordered_probit.** A call per probability cost 0.08 µs of the
  kernel's 1.6 µs per gradient on `tests/brms/s2_cumulative_probit`
  (N = 40), where the deleted header was inlined: the old header behind
  `noinline` took 1.62 µs against 1.54 µs inlined. One call per chunk of
  64 elements removes that cost; the kernel now takes 1.42–1.49 µs.
  `test_densities` covers 150 observations, so that chunks end on each
  outcome kind.
- **Decode only what inlines.** `pass_inline_stdlib_densities` asked for a
  density's parts before it knew whether a call could inline, so a
  vectorized call of a density off the graduated list decoded and split
  its program for nothing. It now counts the int arguments from
  `optable.hpp` (`stdlib_density_n_int`, which the splitter checks against
  the signature) and decodes only for a call that can inline. vlcdf
  decoded five programs and now decodes one.
- **Opcode numbers.** Against main, no opcode renumbers: `OP_LDLT_D`
  (`STANLI_STDLIB_OPCODE_LIST`) takes the slot of
  `OP_STD_NORMAL_LCDF_SCALAR`, the only entry of the deleted
  `STANLI_INTERNAL_UNARY_LIST`, so the `*_BLAS` opcodes after it keep
  their numbers. Against the first step, which had both lists, the
  `*_BLAS` opcodes move down by one, so `lowering_digest` hashes differ
  between the two commits.
- **Core printer hooks.** `test_core_cpp_printer.py` drops its binomial
  hook (an elementwise call with two int arguments stays a kernel call, in
  the base too) and checks lognormal's support instead of uniform's.

## Numbers

Gradient time, µs (base / candidate, two rounds):

| Model | Round 1 | Round 2 |
| --- | --- | --- |
| rmsb_ormcon_probit | 91.8 / 83.8 | 91.7 / 88.0 |
| rmsb_ormcon_logistic | 58.6 / 58.1 | 58.0 / 58.2 |
| brms s2_cumulative_probit | 1.73 / 1.70 | 1.79 / 1.69 |
| brms s2_cumulative_cloglog (control) | 1.65 / 1.74 | 1.63 / 1.69 |
| vlcdf | 77.8 / 77.0 | 76.1 / 77.8 |
| sw_cens | 0.85 / 0.80 | 0.83 / 0.79 |
| cm_weibull | 19.2 / 18.2 | 19.2 / 17.6 |
| epinow2_estimate_infections | 38.9 / 39.0 | 38.3 / 36.1 |
| epinow2_estimate_secondary | 12.7 / 12.4 | 12.4 / 12.6 |

Four more rounds of the two brms models: probit 1.82/1.69, 1.77/1.70,
1.76/1.67, 1.78/1.72; the cloglog control 1.76/1.72, 1.63/1.67, 1.73/1.73,
1.68/1.70, so its first two rounds above are noise.

Preparation (best of five) and peak RSS:

| Model | Prep, ms (base / candidate) | Peak RSS, MB |
| --- | --- | --- |
| vlcdf | 1.31 / 1.66 | 12.1 / 12.4 |
| sw_cens | 1.92 / 2.30 | 18.0 / 18.2 |
| cm_weibull | 3.57 / 4.13 | 19.2 / 19.5 |
| brms s2_cumulative_probit | 1.74 / 1.79 | 12.8 / 13.0 |
| rmsb_ormcon_probit | 28.5 / 20.2 | 35.4 / 34.3 |
| rmsb_ormcon_logistic | 9.23 / 8.91 | 41.7 / 39.6 |
| epinow2_estimate_infections | 31.3 / 32.8 | 35.4 / 35.9 |
| epinow2_estimate_secondary | 19.3 / 20.6 | 28.3 / 28.8 |

Models whose scalar density calls inline prepare 0.3–1.5 ms slower and
hold up to 0.5 MB more. Each density that inlines is decoded from MIR and
split, which the deleted generated C++ did not need: 0.1–0.3 ms per
density, once per process. The prepared programs of vlcdf, sw_cens and
the brms probit model have as many lines as the base's; they differ only
in message numbers and the order of two ops. Before the change under
"Decode only what inlines", vlcdf took 2.17 ms and 13.9 MB.

Size: stripped `libstanli.dylib` 27,238,888 → 26,642,488 bytes (−596 KB),
gzipped 10,179,052 → 10,064,134 (−115 KB); `libstanli.a` (`strip -S`)
47,417,448 → 43,605,808.

Accuracy: `verify_refs` 418/418 within 1e-9 of CmdStan (worst
hbayesdm_dd_hyperbolic, 5.3e-10). `test_stdlib_custom_vjp`: values 0 ULP
from Stan Math's `std_normal_lcdf`, derivative within 7 ULP (at -1.5625,
where the program contracts A&S 7.1.26 into FMAs), `std_normal_lccdf`'s
derivative within 7 ULP.

## Limits

- `build-nojit` (JIT and embedded stanc3 off) compiles every object
  without a diagnostic, and `test_densities`, `test_lower`,
  `test_stdlib_density` and `test_stdlib_matrix` linked from its objects
  pass. Its ctest did not run: generating the MIR fixtures needs a
  `stanli-compile`, and building one writes under `deps/`.
- The preparation cost above remains for models whose scalar density
  calls inline. A faster MIR decoder would remove most of it.
- No corpus benchmark or `bench_select` run backs these numbers; the
  table above covers the models that the change targets and two controls.
