# StanLIR milestone 0B: Cranelift JIT crate and fused-loop smoke test

Status: spike, built at the user's request. Native code generation was
tabled on 2026-09-28 ([decision](2026-09-28-codegen-decision.md)). This
milestone measures the backend that the StanLIR plan proposes; it does not
reopen that decision by itself. Nothing in the runtime calls the crate.

Base: `381708ab` (origin/main). Host: macOS arm64, rustc 1.100.1
(Homebrew), Cranelift 0.138.1, AppleClang, `build-rel` (Release).

## What was built

- [`rust/stanli_jit`](../../rust/stanli_jit/README.md): a static library with
  a C ABI. It decodes a StanLIR module serialized as SLR1, lowers every
  entry with Cranelift into one position-independent buffer with no
  relocations, and installs the code in W^X memory. It detects `fork()`
  with an epoch. The README gives the design, the ops that it cannot lower
  and the Fable A3 choices.
- `STANLI_ENABLE_JIT` in `CMakeLists.txt`, and
  [`tests/test_stanli_jit.cpp`](../../tests/test_stanli_jit.cpp): 417
  checks. The test builds SLR1 buffers with a local `Slr1Builder` that
  writes the same bytes as 0A's `serialize_slr1`, and it runs them on a
  `TestFrame` whose offsets come from `offsetof`. It covers the ABI and
  error codes, arithmetic at opt levels 0 and 2, every comparison
  predicate, signed zeros through `Select`, `For` (ascending, descending,
  zero-trip, nested, bounds at `INT32_MAX` and `INT32_MIN`), `While`, `If`,
  kernels with scratch pads and a kernel that throws, the integer and
  index guards, `reject` inside a loop and followed by dead ops, the tape
  (growth, a grow that fails, underflow), validation refusals, containers,
  every adjoint mode, the unary and binary rules, one installation run on
  eight threads, a deliberate Rust panic, and `fork`. The first version's
  3,498 checks included loop bounds at `INT64_MAX`/`INT64_MIN`; StanLIR
  loop bounds are `i32`, so the new test uses the `i32` extremes.

## Alignment with milestone 0A (2026-12-07)

The first version of the crate defined its own flat-region ABI
(`stanli_jit_abi.h`). It was rewritten to accept 0A's interface instead,
so that 0B can merge onto 0A and run differential tests against
`InterpRunner` at once:

- `include/stanli_jit.h` is a byte-for-byte copy of 0A's header at
  `16990d91` (SLR1 version 1, ABI 1). `include/stanli_jit_exec.h` adds
  installation and execution. Only the seven `stanli_jit_*` functions stay
  global after the prelink.
- The decoder in `src/slr1.rs` follows `serialize_slr1` field by field
  and returns `ERR_BAD_ABI`, `ERR_BAD_IR` and `ERR_TOO_LARGE` as the
  header defines them.
- Ops that the 29 callouts cannot compute exactly (`fmax`/`fmin`, `atan2`,
  `hypot`, `inv_logit`, `logit`, `log_sum_exp`, the `lgamma` and
  `inv_logit` pullbacks, sums that are not plain in-order sums, `Fma` on
  x86_64 and others) return `ERR_UNSUPPORTED` with the op's name.

**Conformance with real 0A code.** A throwaway program
(`/tmp/slr1_conf/conf.cpp` and `build.sh`, not in the repository) built modules with 0A's `Builder`, ran `build_reverse_ad` and
`serialize_slr1`. It ran `InterpRunner` on one runner's frame and this
crate on a second runner's frame that the interpreter never touched, and
it compared `lp`, the results, the gradient and the whole `vals` and `adj`
arrays. It compiled 0A's `stanlir_ad.cpp` and `stanlir_interp.cpp` from
`git archive 16990d91`, because 0A's working tree had moved on (see
below). The cases were: `While` with 0, 1 and 5 trips; a multi-sweep
callback with in-place `Insert` in a `For` loop, three seed rows; nested
`For` loops with `If`; a kernel with scratch, `idata` and an inactive input;
`Select` with a `-0.0` seed; `Insert` with duplicate indices and
saved-old values; `Gather` and `ScatterAdd` with colliding indices;
integer division and modulus on data, including division by zero,
`INT_MIN / -1`, NaN, 3e9 and 2.5; and twelve unary and five binary rules
at awkward inputs. Every value had the same bits at opt levels 0 and 2
(NaNs compared by class): 1,670 checks, no failures. The seven `lgamma`
cases were skipped, because the crate refuses that pullback. Where both sides failed,
they gave the same message.

**ABI 2 is not implemented.** On 2026-12-07, 0A's working tree held an
uncommitted header with `STANLI_JIT_ABI_VERSION` 2: SLR1 version 2, the
`states`, `module` and `ctx_state` offsets, and five more callouts (table
rows, Stan Math specials, message templates). This crate refuses those
buffers with `ERR_BAD_ABI`. When 0A commits ABI 2, the header must be
copied again and the decoder and lowering extended.

## Results

**Bitwise agreement.** The fused `bernoulli_logit_glm` plus group-gather
loop (K = 5, G = 50) is now written as StanLIR Fwd and Bwd functions. It
gives `lp`, `d_alpha`, `d_beta` and `d_r` with the same bits as a scalar
C++ reference in the same operation order, compiled with
`-ffp-contract=off`. Checked at N = 7 and 10,000, and at 100,000 under
`--bench`.

**Speed.** The SLR1 lowering keeps every value in `IrFrame::vals`, as the
interpreter does, and the GLM writes `log1p_exp` as a `Select` and
`inv_logit` as `1 / (1 + exp(-x))`. In ordinary test runs at N = 10,000
(single runs, not the benchmark protocol), forward plus reverse took
857–881 µs in the JIT against 184–211 µs in scalar C++, a ratio of 4.2 to
4.7. The first version, which kept values in registers, measured 1.62 at
N = 10,000 and 1.38 at N = 100,000 under `--bench`. The `--bench` numbers
for the SLR1 version (GLM timing and compile latency at 10, 100 and 1,000
ops) are still to be recorded. The GLM module compiles in about 1.3 ms to
5,760 bytes of code.

The first version's analysis still applies: Cranelift neither unrolls nor
schedules across calls, and it spills floating-point values and pointers
around each call. The memory-based lowering adds a load and a store for
every value. Keeping scalar values in registers within a region is the
obvious next step, but it must preserve the interpreter's results bit for
bit.

**Size.** Before the rewrite, a program that referenced the whole API grew
by 2.14 MB stripped, or 0.85 MB under gzip -9. This has not been measured
again. Nothing in the runtime references the archive, and with the JIT on,
the stripped `libstanli.dylib` was byte-identical to the one built with it
off, once the linker's ad-hoc code signature was removed.

## A link hazard, found and fixed

Linked as-is, the Rust archive changed the C++ runtime. With the JIT on,
`libstanli.dylib` defined Rust's `compiler_builtins` version of `___muldc3`
(complex multiply) instead of importing the one in libSystem. The archive
comes before compiler-rt on the link line, so any C helper that it defines
wins. CMake now prelinks the archive (`cc -r`) into one object with only
the seven `stanli_jit_*` functions global. After that, `___muldc3` is
imported again, and no Rust symbol reaches the dylib. Any Rust static
library added to the runtime needs the same treatment.

## Limits and open questions

- Built and tested only on macOS arm64. The x86-64 paths (SSE4.1 probing,
  rounding through `fns`, `Fma` refused), the Linux `objcopy` prelink and
  Windows were never compiled.
- Known differences from the interpreter, which the differential tests
  must allow for: tape underflow and a missing data pointer raise
  `std::domain_error` where the interpreter raises `std::logic_error`;
  integer modulus by zero gives the division message; and the sign bit of
  an arithmetic NaN can differ, because clang rearranges negations, so
  NaNs are compared by class.
- The runner must load `ctxs[site].idata`, `n_idata` and `udata` from the
  module's sites before a run, because SLR1 does not carry `udata`.
- At 4.2–4.7× slower than clang on the GLM loop, the JIT is not yet a
  case for native code. A go decision would need register allocation of
  values within regions and loop-level work (unrolling, tape state in
  registers, vector bodies), or a comparison where the interpreter, not
  clang, is the baseline.
- `stanli_jit_*` matches the `stanli_*` export patterns. The first runtime
  caller must keep these symbols out of the exports.
- GitHub-hosted runners have cargo installed, so the default of ON
  changes what CI builds. Jobs without a container turn it on:
  `wheels.yml` `mac-replay`, the macOS entries of `build` (main and
  nightly, including `macos-15-intel`, the first x86-64 build), `asan` and
  `tsan`; `fuzz-nightly.yml` and the `stan-conformance-nightly.yml` builds.
  The manylinux container jobs have no cargo and stay off. Windows is
  opt-in, because the MSYS2 jobs that inherit `PATH` would find an
  MSVC-target cargo. Vendoring, license notices and the CI toolchain pin
  are not done.
- `STANLI_HAS_JIT` is defined for the `stanli_shared` and `stanli` sources
  only, not for `stanli_runtime_objects`, where a runner would live.
