# Install size

stanli ships as a single self-contained shared library (`libstanli.so`,
`libstanli.dylib`, or `stanli.dll`) with no C++ toolchain dependency. Everything
needed to parse, compile, JIT, and sample a Stan model is bundled inside that
library.

## Native library size (`0.36.0` architecture)

Measured on local Release builds:

| Platform | Binary | Stripped | Gzipped | Notes |
| --- | --- | --- | --- | --- |
| Linux `x86_64` | `libstanli.so` | ~37 MB | ~13 MB | ~49 MB unstripped |
| macOS `arm64` | `libstanli.dylib` | ~26 MB | ~10 MB | Python wheel ~10 MB |

## What takes the space in `0.36.0`

With the StanLIR architecture in `0.36.0`, the bulk of the binary is no longer
combinatorial C++ density templates. Measured with
[`tools/binary_size.py`](../tools/binary_size.py) on an unstripped Linux
`x86_64` `libstanli.so` (~30.5 MB of attributed symbols):

| Component | Size | Share |
| --- | --- | --- |
| stanli runtime & StanLIR compiler (IR, AD, passes, bytecode VM) | ~6.2 MB | ~20% |
| Boost, `nlohmann/json`, NUTS/inference algorithms, C++ runtime | ~5.1 MB | ~17% |
| Remaining AOT C++ density & distribution kernels (matrix/CDF/scalar) | ~5.1 MB | ~17% |
| `unattributed` (Cranelift native JIT & Rust runtime*) | ~5.0 MB | ~16% |
| Eigen (out-of-line linear algebra) | ~4.4 MB | ~15% |
| Embedded `stanc3` (native OCaml compiler) | ~3.9 MB | ~13% |
| Stan Math & SUNDIALS (ODE/DAE/algebra solvers) | ~0.9 MB | ~3% |

*(Percentages are rounded to the nearest point and sum to ~101%. `*` `tools/binary_size.py` does not yet define a separate Cranelift bucket; inspecting `nm` directly shows ~2.9 MB of the `unattributed` bucket is Cranelift/JIT codegen and ~2.1 MB is Rust std/misc symbols.)*

Key architectural drivers behind that layout:

- **Unified Stan stdlib MIR:** Scalar and matrix densities live as plain Stan
  code in [`runtime/stdlib/`](../runtime/stdlib/) (111 `.stanfunctions` files),
  generated offline by
  [`tools/stdlib_emit/gen_stdlib_mir.py`](../tools/stdlib_emit/gen_stdlib_mir.py)
  into compact per-function Portable MIR programs (each bundled with its
  required helpers in `stdlib_mir.inc`) and embedded at build time—replacing
  combinatorial data/parameter and scalar/vector C++ template instantiations.
  Automatic `Stage::Data` `propto` pruning eliminates separate `propto` and full
  C++ template instantiations.
- **Embedded `stanc3` OCaml compiler:** Gives millisecond model parsing and
  typechecking without spawning an external compiler process. (Dead-code
  stripping cannot prune inside the OCaml object, and bytecode `stanc3` would
  make compilation ~8x slower, so native OCaml is kept.)
- **Cranelift native JIT:** Compiles lowered StanLIR programs directly to
  x86-64 and ARM64 machine code with SIMD vectorization.
- **Specialized C++ kernels and libraries:** SUNDIALS (ODE/DAE/algebra
  solvers), Eigen, Boost, fused GLM kernels, and special CDF kernels that
  remain outside the Stan stdlib, plus the NUTS/L-BFGS/Pathfinder/ADVI/Laplace
  algorithms.

## The browser build (`0.36.0`)

The browser build splits compiler and runtime so pages that ship precompiled
portable MIR do not need to download the compiler:

| Asset | Raw | Gzipped | Contents |
| --- | --- | --- | --- |
| `stanli.wasm` | ~15.2 MiB | ~3.8 MiB | WebAssembly runtime, StanLIR lowering pipeline, embedded stdlib MIR, and WASM SIMD128 JIT |
| `stanli-compiler.js` / `stanc.js` | ~2.8 MiB | ~410 KiB | `stanc3` plus stanli's OCaml MIR pipeline, compiled to JavaScript |

Historical notes on an earlier density-pack experiment (prior to the StanLIR
stdlib migration) are archived in
[density-pack.md](internal/archive/density-pack.md).

## Measuring binary size

[`tools/build_wheel.sh`](../tools/build_wheel.sh) runs
[`tools/binary_size.py`](../tools/binary_size.py) on the shared library
immediately before stripping it (on toolchains whose `nm` reports symbol sizes)
and writes the per-symbol breakdown to `docs/binary-size.md`.

Size attribution must run before stripping: the shipped shared library exports
only its C ABI symbols and has no static symbol table, so per-symbol sizes
cannot be reconstructed from a wheel or runtime tarball after release. To
measure a local build, run:

```sh
python3 tools/binary_size.py build-rel/libstanli.so --markdown
```
