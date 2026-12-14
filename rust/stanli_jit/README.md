# stanli_jit: the Cranelift JIT crate

This crate is milestone 0B of the StanLIR plan. It compiles a StanLIR
module, serialized as SLR1, into native code with Cranelift, and it installs
that code in executable memory. The runtime calls it through
`stanli::ir::JitRunner`
([`runtime/src/stanlir_jit_runner.cpp`](../../runtime/src/stanlir_jit_runner.cpp)),
which the StanLIR loop engine uses by default; its other client is
[`tests/test_stanli_jit.cpp`](../../tests/test_stanli_jit.cpp). The measured results are in
[the milestone note](../../notes/execution/2026-12-06-stanlir-jit-crate.md).

## The interface

- [`runtime/include/stanli/stanli_jit.h`](../../runtime/include/stanli/stanli_jit.h)
  is the runtime's header, which the crate reads in place: `src/header.rs`
  embeds it with `include_bytes!` and reads its numbers when the crate is
  built. The crate keeps no copy, so it builds only inside the stanli tree
  (`publish = false`). The header declares `stanli_jit_compile`,
  `stanli_jit_code_free` and `stanli_jit_version`, the frame offsets, and
  the callouts.
- [`include/stanli_jit_exec.h`](include/stanli_jit_exec.h) is this crate's
  own companion header. It declares `stanli_jit_available`,
  `stanli_jit_exec_install`, `stanli_jit_exec_run`,
  `stanli_jit_exec_entry`, `stanli_jit_exec_current`,
  `stanli_jit_exec_free` and `stanli_jit_process_token`, which put a compiled `stanli_jit_code` into W^X
  memory and run one of its entries. `stanli_jit_exec_entry` gives an
  entry's address to a caller that runs it many times, such as a solver
  callback; that caller checks `stanli_jit_exec_current` once per batch of
  calls instead of once per call. A module has up to five entries (Fwd,
  Bwd, WriteArray, Jvp and, since ABI 3, the Jacobian of the Fwd/Bwd pair).
  An entry that the module lacks has the offset `STANLI_JIT_NO_ENTRY`
  (`UINT64_MAX`), and running it returns `STANLI_JIT_EXEC_ERR_NO_ENTRY`.
  The Jacobian entry takes a `stanli_jit_jacobian_io` as a third argument,
  so only `stanli_jit_exec_entry` reaches it. It loads the inputs, calls
  the Fwd entry once and the Bwd entry once per result element, zeroes the
  adjoint ranges that the SLR1 buffer lists before each sweep, and writes
  each row where the io says; the runtime computes those ranges with
  `touched_adjoint_ranges`. `stanli_jit_process_token` returns a value that
  changes in the child of every fork.
- `src/lib.rs` implements these ten functions, and they are the only
  global symbols of the prelinked archive.

## How a compile works

- **Decoding** (`src/slr1.rs`). The decoder reads the exact layout that
  0A's `serialize_slr1` writes: the header, the frame offsets, types,
  ops, operands, regions, functions, the constant pool, kernel sites and
  messages. It bounds every count by the bytes that remain before it
  allocates anything. A bad magic, version or ABI, or frame offsets that
  disagree with the layout, return `STANLI_JIT_ERR_BAD_ABI`. A buffer over
  `STANLI_JIT_MAX_IR_BYTES` returns `STANLI_JIT_ERR_TOO_LARGE`. Any other
  structural problem, including trailing bytes and a module with no
  entry, returns `STANLI_JIT_ERR_BAD_IR`. Lowering also checks every
  value, region and site reference, so bad input never reaches a Cranelift
  assertion.
- **Lowering** (`src/lower.rs`). Every value lives in `IrFrame::vals`, as
  in the interpreter, and the generated code reads and writes it there in
  the interpreter's order. The code finds every frame and `KernelCtx` field
  through the offsets in the SLR1 header, so it never depends on the C++
  struct layout. Loop-carried values and region results are parallel
  assignments; when a source overlaps a destination, the code copies
  through a stack buffer first. Every CallKernel and Rng op has a
  `KernelCtx` of its own. The entry stores the fields that stay the same
  from call to call once per frame; a call stores its output adjoints,
  aligns the scratch pad, and calls `site_fns[2 * site + backward]`.
- **One buffer.** Every present entry goes into one position-independent
  buffer, aligned to 16 bytes. The compiler refuses any function whose
  code needs a relocation (`STANLI_JIT_ERR_RELOC`). All external
  calls go through `frame->fns`, so the crate needs neither
  `cranelift-module` nor `cranelift-jit`.
- **Errors at run time.** An entry returns 0, or 1 with
  `IrFrame::exception` set. Every value-dependent error goes through a
  callout that stores the exception: index and range checks, integer
  division by zero, `reject`, tape growth and the tape underflow check.
  Compiled code never traps.

### What the runtime must do before a run

`frame.ctxs` holds one zeroed `KernelCtx` per site, then one per CallKernel
and Rng op in op order. SLR1 carries no kernel `udata`, so the runner must
load `idata`, `n_idata` and `udata` into each from its site before it runs
an entry (`JitRunner::bind_sites`). The generated code writes every other
`KernelCtx` field that has an offset; a stateful site's `state` comes from
`frame.states[site]` (null when the frame has no states). The entry of
function `f` stores the call-invariant fields when bit `f` of
`frame.ctx_bound` is clear and then sets it; the runner clears the bits when
it changes `data`, or any other address that the contexts hold. A site with `dyn_lengths` calls
`FN_CALL_KERNEL_DYN`, which sets the `dyn_*` fields, runs
`apply_dynamic_length` and, on a forward, zeroes the output past the live
length, as the interpreter does. `frame.module` must point at the
`stanli::ir::Module` for the message and `CheckIndex` callouts.
Everything else is the same as for the interpreter: reset the tape, set
`lp`, `mode` and `lp_adj`, load the parameters and, for a multi-sweep
backward, rewind the tape cursors.

### What it cannot lower

ABI 5 lowers every op of the IR. Where the interpreter's result comes from
C++ that the generator must not re-derive, the code calls that C++ through
a callout: `FN_UNARY_VALUE` and `FN_UNARY_PULLBACK` (Stan Math functions
such as `inv_logit`, `log1m` and `lgamma`'s digamma rule, and the graph's
table rows, which M1 also uses for the pullbacks of `inv`, `expm1`, `erf`,
`erfc`, `atan`, `asin` and `acos`), `FN_BINARY_VALUE` and
`FN_BINARY_PULLBACK` (`fmax`, `fmin`, `atan2`, `hypot`, `log_sum_exp`,
`log_diff_exp`, `multiply_log`), `FN_SPECIAL_*` (`log_mix`),
`FN_REDUCE_VALUE` and `FN_REDUCE_PULLBACK` (grouped sums, Eigen extrema,
`log_sum_exp`), `FN_MESSAGE_SPEC` (`reject`, `fatal_error` and `print`,
with or without operands and templates) and `FN_CHECK_INDEX`. A value
callout that throws stores the exception and returns 1, as the
interpreter's throw does. `TargetAdd` adds each element to `lp` in order.

These still return `STANLI_JIT_ERR_UNSUPPORTED`, with the op's index and
name in the message:

- `Fma` on x86_64, which has no fused instruction in the baseline;
- an `Insert` whose indices share storage with its result, and a parallel
  assignment of overlapping values that is too large for the stack buffer.

The runtime then keeps using the interpreter.

### Known differences from the interpreter

The runtime compiles a program on a worker thread while its runners
interpret, and each runner switches to the compiled code at the start of
an evaluation once the code is ready, so which evaluations run compiled
code depends on timing. That is sound only because both paths give the
same bits. `test_jit_bits` checks it over the whole corpus (TESTING.md).
The differential tests should allow for these:

- Tape underflow and a missing data pointer report the interpreter's text
  through `FN_REJECT`, so the exception is a `std::domain_error`, while the
  interpreter throws `std::logic_error`.
- Integer modulus by zero uses `FN_DIV_ZERO`, so its message is the one for
  division, not Stan's `modulus` message.
- The sign bit of a NaN that arithmetic produces depends on how the C++
  compiler arranged the expression (clang rewrites `t * -sin(x)` as
  `(-t) * sin(x)`). Compare NaNs by class, not by bits.

## Platform choices (Fable A3)

- **ISA.** `cranelift-codegen` builds with `x86` on x86_64 and `arm64` on
  aarch64, chosen by `cfg(target_arch)`, never with `host-arch`.
  `target_lexicon::Triple::host()` is the target that the crate was
  compiled for.
- **x86-64 baseline: SSE2.** The crate enables SSE3, SSSE3, SSE4.1 and
  SSE4.2 only when the running CPU has them, and it never enables AVX or
  FMA. Without SSE4.1, `floor`, `ceil` and `trunc` call `fns` instead of
  Cranelift's libcalls, which would be relocations.
- **No FMA by default.** Cranelift does not contract `fmul` and `fadd`, and
  the crate emits `fma` only for StanLIR's explicit `Fma` op on aarch64,
  where the instruction rounds exactly as `std::fma` does. 0A's runtime is
  built with `-ffp-contract=off`, so neither side fuses.
- **Stack probes and unwinding.** `enable_probestack = true` with the
  inline strategy, because an outline probe would be a libcall.
  `unwind_info = false` and `preserve_frame_pointers = true`; no exception
  ever unwinds through generated code.
- **No unwinding across the C boundary.** Every `extern "C"` function runs
  inside `catch_unwind`, with `panic = "unwind"`. A Rust bug therefore
  returns `STANLI_JIT_ERR_INTERNAL` (or `STANLI_JIT_EXEC_ERR_PANIC`) instead
  of ending an R or Python session. `STANLI_JIT_FLAG_TEST_PANIC` makes
  `stanli_jit_compile` panic on purpose, and the test checks that the
  prelinked archive catches it.
- **Executable memory** (`src/memory.rs`). One mapping per installed code
  buffer:

  | OS | Allocate | Make executable |
  | --- | --- | --- |
  | macOS arm64 | `mmap(RWX, MAP_JIT)` | `pthread_jit_write_protect_np(0)`, copy, `(1)`, `sys_icache_invalidate` |
  | macOS x86_64, Linux | `mmap(RW)` | copy, `mprotect(RX)`, plus `__clear_cache` on aarch64 |
  | Windows | `VirtualAlloc(RW)` | copy, `VirtualProtect(RX)`, `FlushInstructionCache` |

  `stanli_jit_available()` maps a page, writes a function that returns 42,
  and runs it. It caches the answer until the process forks.
- **Fork.** A `pthread_atfork` child handler advances an epoch.
  `stanli_jit_exec_run` compares the installation's epoch with the current
  one and returns `STANLI_JIT_EXEC_ERR_FORKED` after a fork. It compares
  the process id too only when registering the handler failed, because
  `getpid` is a system call on macOS. A raw `clone` that skips the atfork
  handlers is therefore not detected when the handler is registered. The child installs the `stanli_jit_code` again; it never unmaps
  the parent's mapping. The runtime's worker thread does not exist in a
  child, so a compile that the parent queued or was running is compiled
  again in the child, on the thread that runs the program.
  `stanli_jit_process_token` tells the child that the compile was not its
  own.
- **Caps.** `STANLI_JIT_MAX_IR_BYTES` bounds the input, and the crate
  refuses more than 256 MiB of generated code.

## Build and linking

CMake builds the crate when `STANLI_ENABLE_JIT` is on. That is the default
when `cargo` and `rustc` are on the `PATH`. On Windows the default also
needs MinGW GCC with GNU ld (see below), and for Emscripten it is always
off. The build runs `cargo build --release --locked`, with
`MACOSX_DEPLOYMENT_TARGET` passed through cargo's `[env]`, and it builds for
`STANLI_RUST_TARGET`, or the triple that matches `CMAKE_OSX_ARCHITECTURES`,
or `x86_64-pc-windows-gnu` on Windows.

CMake then **prelinks** the Rust archive (except on Windows, which renames
symbols instead; see below). `cc -r` turns it into one
relocatable object in which only the ten `stanli_jit_*` functions stay
global (`-exported_symbols_list` on macOS; one
`objcopy --keep-global-symbol` per function elsewhere). The object goes
into `libstanli_jit_prelinked.a`. Without this step the Rust archive's
`compiler_builtins` would supply C runtime helpers such as `__muldc3` to
the C++ runtime. That silently changes the implementation of complex
arithmetic, and we saw it happen on macOS arm64 before this step existed.

The imported target `stanli_jit` is linked into `stanli`,
`stanli_shared` and `stanli_test_runtime`, and the runtime objects compile
with `STANLI_HAS_JIT`. The entry points match the `stanli_*` patterns in
`tools/exported_symbols.{txt,map}`, so `stanli_shared` hides them: macOS
loads the archive with `-load_hidden`, and ELF links pass
`--exclude-libs`. On macOS arm64, `nm -gU libstanli.dylib` lists none of
the ten functions. The ELF flag has not been checked on Linux yet.

## Size (macOS arm64)

Before the SLR1 rewrite, a program that referenced the full API grew by
2.14 MB stripped and 0.85 MB under gzip -9 (one ISA, `opt-level = "s"`,
thin LTO). This has not been measured again since the rewrite.

## Windows (MSYS2 UCRT64)

The JIT builds with MSYS2 UCRT64 GCC and GNU binutils, and with either
rustup's `x86_64-pc-windows-gnu` toolchain (what CI installs) or MSYS2's
`mingw-w64-ucrt-x86_64-rust`. CMake picks the `x86_64-pc-windows-gnu`
triple itself, because rustup's default host on Windows is MSVC. The
default is OFF when the C compiler is not MinGW GCC or when this `rustc`
has no standard library for the triple; an explicit
`-DSTANLI_ENABLE_JIT=ON` with another compiler is an error. CLANG64 (lld,
`x86_64-pc-windows-gnullvm`) and MSVC are not built or tested.

Windows does not prelink. GNU ld's relocatable link (binutils 2.47) writes
a COFF object whose unwind table has wrong function ranges, so a Rust panic
finds no handler and ends the process; it also keeps the `.llvmbc`
sections, which makes the final image unloadable, and it breaks the
archive's DLL import stubs.
[`cmake/StanliJitCoffArchive.cmake`](../../cmake/StanliJitCoffArchive.cmake)
instead copies the archive, removes the import stub members and the
bitcode, and gives every global symbol except the ten `stanli_jit_*`
functions the prefix `__stanli_jit_rs_` (`objcopy --redefine-syms`). It
fails the build when any other global name is left. The renamed helpers
(`__muldc3` and the rest of `compiler_builtins`) cannot replace libgcc's,
and `stanli.dll` exports only what `tools/exported_symbols.def` lists. The
link libraries are `bcryptprimitives synchronization ntdll`.

What was checked on Windows 11 x86_64 (Rust 1.100.1 from rustup and 1.98.1
from MSYS2, GCC 16.2):

- The rustup standard library does not pull `msvcrt.dll` into a UCRT64
  link. The archive's undefined C symbols are `memcpy`, `memmove`,
  `memset`, `memcmp`, `trunc` and `atexit`, which UCRT has. CI's import
  check on the wheel's `stanli.dll` is the pass condition.
- Rust panics use GCC's SEH unwinder (`_GCC_specific_handler` from the
  static libgcc that the C++ runtime links), so the DLL has one unwinder.
  `test_stanli_jit` covers the panic that `stanli_jit_compile` catches.
- Every signature in generated code uses the ISA's default calling
  convention, which is `windows_fastcall` here; nothing names System V.
- Arbitrary Code Guard makes `VirtualProtect` fail; `stanli_jit_available`
  then returns 0 and installation returns
  `STANLI_JIT_EXEC_ERR_UNAVAILABLE`. Large frames rely on inline stack
  probes. The crate registers no unwind tables (`RtlAddFunctionTable`), so
  a crash dump will not unwind through JIT frames.
- A checkout with `core.autocrlf` gives `stanli_jit.h` CRLF line
  endings; `header.rs` accepts them.

The runtime's worker thread compiles in the background on Windows as
elsewhere; [docs/hacking.md](../../docs/hacking.md) says how it ends when
the DLL unloads.

## Not yet done

- Vendoring: `cargo vendor` output pinned in `deps/pins.env`, plus a
  `--offline` build. Today the build fetches crates.io (`--locked`).
- License notices for the new crates in `THIRD_PARTY_LICENSES.md`.
- Builds on x86_64 macOS and Linux aarch64: this list predates the CI jobs;
  check `wheels.yml` for what is built today.
- CI jobs (`dtolnay/rust-toolchain`, a JIT-off job).
- The pullback callouts (`FN_TABLE_PULLBACK`, `FN_UNARY_PULLBACK`, ...)
  take no frame, so a throw inside one (only possible for an opcode that
  the generator never emits) sets the adjoint to NaN instead of failing the
  sweep.
