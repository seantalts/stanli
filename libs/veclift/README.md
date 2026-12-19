# veclift

veclift is a small JIT compiler for numeric code, written in C++17 with no
dependencies. You build a function in its SSA IR, and veclift compiles it
to ARM64 (NEON) or x86-64 (SSE2, SSE4.1, or AVX2 with FMA) machine code and
installs the code in executable memory. It can also emit a WebAssembly
module with SIMD128 for a WebAssembly engine to run. A reference
interpreter defines what every program computes, and the tests hold each
backend to it bit for bit.

veclift is the native and browser JIT of [Stanli](https://github.com/seantalts/stanli),
a runtime for the Stan probabilistic programming language.

## Design

- **One IR for every vector width.** The types are `i32`, `i64`, `f64`, and
  the vector types `f64v`, `i64v` and `mv` (masks). A vector has W lanes of
  64 bits, where W is the target's width: 2 on ARM64 NEON, x86-64 SSE2 and
  SSE4.1, and WebAssembly SIMD128; 4 on x86-64 AVX2. You write a loop once
  and build it for the host's W.
- **Exact semantics.** Arithmetic is IEEE 754 binary64 with no
  contraction; a multiply-add is fused only when you write `fma`. The
  header of [`ir.hpp`](include/veclift/ir.hpp) states the rules, including
  the order in which a horizontal sum adds lanes. Every backend gives the
  same bits as the interpreter, except for NaN payloads.
- **SSA with block parameters.** Instructions are 16 bytes each in one
  flat array. Blocks take parameters in place of phi nodes. Memory accesses
  can carry alias classes and read-only or movable promises, which the
  optimizer uses to hoist loads and keep memory words in registers across
  loops.
- **Optimizer.** It does constant folding, algebraic identities that are
  exact under IEEE 754, value numbering scoped by dominators, store-to-load
  forwarding and dead code removal. Before register allocation, it puts
  loops in loop-closed SSA form: a value that code after a loop reads
  leaves the loop through a parameter of the exit block.
- **Register allocation.** A linear-scan allocator serves both native
  backends. When there are more values than registers, it chooses which
  values keep a register (and which get callee-saved ones) by solving a
  min-cost flow over the memory accesses that each choice saves, weighted
  by loop depth.
- **Calling conventions.** SysV and Win64 on x86-64; AAPCS64 and Apple's
  variant on ARM64. Either x86-64 convention can be generated on any host.
  Built with GCC or Clang, veclift can also run the other convention's code
  on an x86-64 host, so the tests run Win64 code on Linux and macOS.
- **Executable memory.** Code is never writable and executable at once
  (W^X): `MAP_JIT` with per-thread write protection on Apple ARM64,
  `mprotect` elsewhere on POSIX, and `VirtualProtect` with unwind
  registration on Windows. Each mapping records the `fork()` epoch that
  made it, so a child process does not run its parent's code by accident.
- **Safe to embed.** The library never writes to stdout or stderr, never
  calls `abort()` or `exit()`, and needs no runtime library beyond the C++
  standard library. Errors in the input or the platform (a function that
  fails `verify()`, a target that cannot encode it, executable memory that
  the process refuses) come back as `false` with a message; running out of
  memory throws `std::bad_alloc` as the standard containers do. On macOS, a
  process with the `com.apple.security.cs.jit-write-allowlist` entitlement
  cannot host veclift (see `exec.hpp`). It compiles as plain C++17 under the
  rules for CRAN packages.

## Performance

Stanli used [Cranelift](https://cranelift.dev) as its JIT before it
switched to veclift. These ratios compare the time of one gradient
evaluation with veclift to the time with Cranelift, on the 400 models of
Stanli's benchmark corpus (from posteriordb and other public collections),
timed in paired, interleaved rounds with Stanli's corpus benchmark harness.
A ratio below 1 means that veclift is faster. They measure veclift as
Stanli uses it, together with Stanli's frontend, and are not reproducible
from this repository alone.

| Platform | Geometric mean | Median |
| --- | --- | --- |
| Linux x86-64, AVX2 (W = 4) | 0.951 | 0.979 |
| macOS ARM64, NEON (W = 2) | 0.971 | 0.979 |

On Linux, no model was more than 20% slower with veclift.

Compiling is fast. On that corpus the median time to compile a model's
functions was about 1.1 ms, about 4.5 times less than Cranelift. The
included benchmark (`bench_veclift`) times each phase on synthetic
functions. These are medians in microseconds on an Apple M-series machine
(`a64-neon`); the `x64-avx2` rows time the same compiler emitting x86-64
code on that machine:

| Target | Instructions | Optimize | Register allocation | Emit | Total |
| --- | --- | --- | --- | --- | --- |
| a64-neon | 186 | 14 | 19 | 3 | 41 |
| a64-neon | 803 | 40 | 257 | 9 | 320 |
| a64-neon | 3,156 | 172 | 1,379 | 29 | 1,626 |
| x64-avx2 | 803 | 40 | 139 | 14 | 207 |

The library is small. A stripped ARM64 program that compiles and installs
code (the example below, built with clang -O3) is 339 KB. Stanli built
Cranelift and veclift side by side for a while; removing Cranelift shrank
its stripped shared library by 1.97 MB.

## Example

[`examples/dot.cpp`](examples/dot.cpp) builds a dot product for the host's
vector width, runs it, and checks it bit for bit against a C++ reference.
Built with Emscripten, it runs the same function as a WebAssembly module. A smaller
function:

```cpp
#include "veclift/codegen.hpp"
#include "veclift/exec.hpp"

using namespace veclift;

// double f(const double* x) { return fma(x[0], x[1], sqrt(x[2])); }
Function fn;
const Target t = Target::host();
Builder b(fn, t.lanes, Sig{Type::F64, {Type::I64}});
Value x = b.arg(0);
b.ret(b.fma(b.load(Type::F64, x, 0), b.load(Type::F64, x, 8),
            b.sqrt(b.load(Type::F64, x, 16))));

Code code;
ExecMem mem;
std::string err;
if (compile(fn, t, code, &err) && install(code, mem, &err)) {
  double r = entry_as<double (*)(const double*)>(mem)(data);
  release(mem);
}
```

## Using veclift in a CMake project

Every route gives the target `veclift::veclift`. The tests, benchmark,
example and install rules are on only when veclift is the top-level
project; set `VECLIFT_BUILD_TESTS`, `VECLIFT_BUILD_BENCHMARKS`,
`VECLIFT_BUILD_EXAMPLES` or `VECLIFT_INSTALL` to change that.

With FetchContent:

```cmake
include(FetchContent)
FetchContent_Declare(veclift
  GIT_REPOSITORY https://github.com/seantalts/veclift.git
  GIT_TAG main)
FetchContent_MakeAvailable(veclift)
target_link_libraries(my_app PRIVATE veclift::veclift)
```

From a copy of this directory in your source tree:

```cmake
add_subdirectory(third_party/veclift)
target_link_libraries(my_app PRIVATE veclift::veclift)
```

Installed:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix /opt/veclift
```

```cmake
find_package(veclift REQUIRED)   # with CMAKE_PREFIX_PATH=/opt/veclift
target_link_libraries(my_app PRIVATE veclift::veclift)
```

Without CMake, compile the ten files in `src/` as C++17 with `include/` on
the include path, and link a threads library on POSIX. With GCC or Clang,
add `-ffp-contract=off`, so that the compiler does not fuse the
constant folder's `a * b + c`.

## Files

| File | What it does |
| --- | --- |
| `include/veclift/ir.hpp` | The IR, the `Builder`, `verify()` and `dump()`. The header comment fixes the semantics. |
| `include/veclift/semantics.hpp` | The exact scalar rules, shared by the interpreter and the constant folder. |
| `include/veclift/interp.hpp` | `interp()`, the reference interpreter, for any vector width. |
| `include/veclift/target.hpp` | Targets (instruction set and calling convention), CPU detection, register files. |
| `include/veclift/codegen.hpp` | `compile()` and `optimize()`. |
| `include/veclift/exec.hpp` | `install()` and `release()`: executable memory, fork safety, Win64 unwind registration. |
| `include/veclift/wasm.hpp`, `src/emit_wasm.cpp` | `compile_wasm()`: WebAssembly modules (SIMD128, wasm32). |
| `src/opt.cpp` | The optimizer and the loop-closed SSA pass. |
| `src/regalloc.cpp` | The linear-scan register allocator. |
| `src/codegen.cpp` | Calling conventions, parallel moves, and calls to C helpers for rounding and FMA on targets without those instructions. |
| `src/a64_enc.hpp`, `src/emit_a64.cpp` | The ARM64 encoder and emitter. |
| `src/x64_enc.hpp`, `src/emit_x64.cpp` | The x86-64 encoder and emitter. |

## WebAssembly

`compile_wasm()` turns functions with W = 2 into one module that imports
`env.memory` and, when it calls, `env.table`; `wasm.hpp` states the
contract. Addresses stay I64 values in the IR on every target, and
WebAssembly uses their low 32 bits. A call goes through the table, and
`Sig::ptr_args` and `Sig::ptr_ret` (which `sig_of(&f)` sets from a C
prototype) mark the pointers that a wasm32 callee takes as i32. Each export
takes one more argument, the address of a scratch area for its allocas, so
that calls may nest.

Reducible control flow becomes nested `block`, `loop` and `if` over the
dominator tree (Ramsey, "Beyond Relooper", 2022). A function with an
irreducible cycle runs as a loop around a `br_table`. Locals take the place
of registers: each SSA value needs one, and values of one type whose live
ranges never overlap share one.

## Building and testing

```sh
cmake -S . -B build -G Ninja
cmake --build build
cd build && ctest --output-on-failure
```

- `test_veclift` runs about 1,700 unit cases. They cover every op on
  special values, all addressing forms, calls with stack arguments, large
  frames, fork safety, the verifier, and the Win64 unwind data, which the
  test decodes and checks against the prologue bytes.
- `fuzz_veclift --count N [--seed S]` generates random programs and runs
  each one in the interpreter and on every target that the machine can
  execute. The results must match bit for bit (NaN payloads aside), with
  the optimizer off, with it on, and with register allocation randomized.
  On x86-64, Win64 code runs on Linux and macOS through `ms_abi` calls.
- When CMake finds Node, both programs also compile every W = 2 program to
  WebAssembly (optimizer off, on, and through the dispatch loop) and run
  the modules in batches in one Node process (`tests/wasm_node.hpp`,
  `tests/wasm_run.cjs`). The call targets there are JavaScript functions
  in a table. `veclift_wasm_fuzz` runs 6,000 W = 2 programs. Set
  `VECLIFT_NODE` to use another Node.
- Two CMake options choose what the tests run besides the interpreter:
  `VECLIFT_TEST_NATIVE` (native code) and `VECLIFT_TEST_WASM`
  (WebAssembly under Node). Each one is `AUTO` (the default: on where the
  host, compiler and Node allow it), `ON` (configure fails where it cannot
  run) or `OFF`. A test that is configured to run native code or
  WebAssembly fails when it runs none, so a missing Node or target never
  passes as a skip. Configuring without Node does not register
  `veclift_wasm_fuzz`.
- Native calls in the tests go through an assembly trampoline
  (`tests/abi_call.hpp`). It fails a run when the generated code changes a
  callee-saved register.
- `bench_veclift` times each compile phase on functions of about 200, 800,
  3,000 and 25,000 instructions.
- `veclift_dot` is the example above. Built with Emscripten, it compiles
  the dot product to a WebAssembly module and runs it under Node.
- `tests/consumer/check.sh` installs veclift and builds a small project
  against it through `find_package`, `add_subdirectory` and FetchContent.
- Built with MSVC, the unit and fuzz tests compile and run, but they
  execute no native code: the checking trampoline is written in GNU
  assembler, so `VECLIFT_TEST_NATIVE` is off there (`ON` fails to
  configure). The MinGW-w64 build runs them natively on Windows.
- `veclift_example` is registered only where it can run: on a host that
  runs native code, or under Emscripten.

## License

BSD 3-Clause; see [LICENSE](LICENSE).
