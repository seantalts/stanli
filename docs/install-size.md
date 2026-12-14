# Install size

stanli ships as a single self-contained shared library (`libstanli.so`,
`libstanli.dylib`, or `stanli.dll`) with no C++ toolchain dependency. Everything
needed to parse, compile, JIT, and sample a Stan model is bundled inside that
library.

## What takes the space in `0.36.0`

With the StanLIR architecture in `0.36.0`, the bulk of the binary is no longer
combinatorial C++ density templates:

- **Unified Stan stdlib MIR:** Scalar and matrix densities live as plain Stan
  code in [`runtime/stdlib/`](../runtime/stdlib/) (111 `.stanfunctions` files),
  compiled once at build time into compact per-function Portable MIR programs
  (each bundled with its required helpers in `stdlib_mir.inc`) rather than
  pre-instantiated across every data/parameter and scalar/vector C++ template
  combination. Automatic `Stage::Data` `propto` pruning eliminates the need for
  separate `propto` and full C++ template instantiations.
- **Embedded `stanc3` OCaml compiler:** Gives millisecond model parsing and
  typechecking without spawning an external compiler process. (Dead-code
  stripping cannot prune inside the OCaml object, and bytecode stanc3 would
  make compilation ~8x slower, so native OCaml is kept.)
- **Cranelift native JIT:** Compiles lowered StanLIR programs directly to
  x86-64 and ARM64 machine code with SIMD vectorization.
- **Specialized C++ kernels and libraries:** SUNDIALS (ODE/DAE/algebra
  solvers), Eigen, Boost, fused GLM kernels, and special CDF kernels that
  remain outside the Stan stdlib, plus the NUTS/L-BFGS/Pathfinder/ADVI/Laplace
  algorithms.

## The browser build

The browser build splits compiler and runtime so pages that ship precompiled
portable MIR do not need to download the compiler:

- **`stanli-compiler.js`:** `stanc3` plus stanli's OCaml MIR pipeline,
  compiled to JavaScript.
- **`stanli.wasm`:** The WebAssembly runtime, including the StanLIR lowering
  pipeline, embedded stdlib MIR, and the WASM SIMD128 JIT.

Historical notes on an earlier density-pack experiment (prior to the StanLIR
stdlib migration) are archived in
[density-pack.md](internal/archive/density-pack.md).

## Measuring binary size

[`tools/build_wheel.sh`](../tools/build_wheel.sh) runs
[`tools/binary_size.py`](../tools/binary_size.py) on the shared library
immediately before stripping it, and CI publishes the per-symbol breakdown as
the `binary-size` artifact on the `manylinux` `x86_64` wheel build.

Size attribution must run before stripping: the shipped shared library exports
only its C ABI symbols and has no static symbol table, so per-symbol sizes
cannot be reconstructed from a wheel or runtime tarball after release. To
measure a local build, run:

```sh
python3 tools/binary_size.py build-rel/runtime/libstanli.so --markdown
```
