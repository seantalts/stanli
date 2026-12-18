# microjit

microjit is a small SSA JIT core with no dependencies, written in C++17. It
compiles a function written in its own IR to ARM64 (NEON) or x86-64 (SSE2,
SSE4.1, or AVX2 with FMA) machine code and installs the code in executable
memory, or to a WebAssembly module with SIMD128 for a WebAssembly engine to
run. A reference interpreter defines what every program must compute, and
the tests hold each backend to it bit for bit.

## Pieces

| File | What it does |
| --- | --- |
| `include/microjit/ir.hpp` | The IR (16-byte instructions in one array), the `Builder`, `verify()` and `dump()`. The header comment fixes the semantics. |
| `include/microjit/semantics.hpp` | The exact scalar rules, shared by the interpreter and the constant folder. |
| `include/microjit/interp.hpp` | `interp()`, the reference interpreter, for any vector width. |
| `include/microjit/target.hpp` | Targets (instruction set tier and calling convention), CPU detection, register files. |
| `include/microjit/codegen.hpp` | `compile()` and `optimize()`. |
| `include/microjit/exec.hpp` | `install()` and `release()`: W^X executable memory, fork safety, Win64 unwind registration. |
| `src/opt.cpp` | Constant folding, IEEE-exact identities, value numbering, store-to-load forwarding, dead code removal; and, before register allocation, loop-closed SSA (a value that code after a loop reads leaves through a parameter of the exit block). |
| `src/regalloc.cpp` | Linear-scan register allocation, shared by both backends. Where values outnumber registers, the values that keep one (and those that get callee-saved ones) are the set that saves the most memory accesses, found as a min-cost flow. Hints give a loop's next values their header parameters' registers, so that back edges need no moves. |
| `src/codegen.cpp` | The calling conventions, parallel moves, and the lowering of rounding and FMA to C helpers on tiers without them. |
| `src/a64_enc.hpp`, `src/emit_a64.cpp` | ARM64 encoder and emitter (AAPCS64 and Apple's variant). |
| `src/x64_enc.hpp`, `src/emit_x64.cpp` | x86-64 encoder and emitter (SysV and Win64). |
| `include/microjit/wasm.hpp`, `src/emit_wasm.cpp` | `compile_wasm()`: WebAssembly modules (SIMD128, wasm32) with structured control flow and shared locals instead of registers. |

## Example

```cpp
#include "microjit/codegen.hpp"
#include "microjit/exec.hpp"

using namespace microjit;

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

The library never writes to stdout or stderr and never aborts. Every
error comes back as `false` with a message.

## WebAssembly

`compile_wasm()` turns functions with W = 2 into one module that imports
`env.memory` and, when it calls, `env.table`; `wasm.hpp` states the
contract. Addresses stay I64 values in the IR on every target and
WebAssembly uses their low 32 bits. A call goes through the table, and
`Sig::ptr_args` / `Sig::ptr_ret` (which `sig_of(&f)` sets from a C
prototype) mark the pointers that a wasm32 callee takes as i32. Each export
takes one more argument, the address of a scratch area for its allocas, so
calls may nest.

Reducible control flow becomes nested `block`, `loop` and `if` over the
dominator tree (Ramsey, "Beyond Relooper", 2022); a function with an
irreducible cycle runs as a loop around a `br_table`. Locals take the place
of registers: each SSA value needs one, and values of one type whose live
ranges never meet share it.

## Building and testing

The library builds standalone or as part of the main build:

```sh
cmake -S libs/microjit -B build-microjit -G Ninja
cmake --build build-microjit
ctest --test-dir build-microjit --output-on-failure
```

- `test_microjit` runs about 1,300 unit cases. They cover every op over
  special values, all addressing forms, calls with stack arguments, large
  frames, fork safety, the verifier, and the Win64 unwind data, which is
  decoded and checked against the prologue bytes.
- `fuzz_microjit --count N [--seed S]` generates random programs and runs
  each one in the interpreter and on every target that the machine can
  execute. The results must match bit for bit (NaN payloads aside), with
  the optimizer off, with it on, and with register allocation randomized.
  On x86-64, Win64 code runs on Linux and macOS through `ms_abi` calls.
- When CMake finds Node, both also compile every W = 2 program to
  WebAssembly (optimizer off, on, and through the dispatch loop) and run
  the modules in batches in one Node process (`tests/wasm_node.hpp`,
  `tests/wasm_run.cjs`), where the call targets are JavaScript functions
  behind a table. `microjit_wasm_fuzz` runs 6,000 W = 2 programs. Set
  `MICROJIT_NODE` to use another Node.
- Native calls go through a checking trampoline (`tests/abi_call.hpp`). It
  fails a run when the generated code breaks a callee-saved register.
- `bench_microjit` times each compile phase on functions of about 100, 500
  and 2,000 instructions.
