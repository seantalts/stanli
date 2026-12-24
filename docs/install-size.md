# Install size

stanli ships as a single self-contained shared library (`libstanli.so`,
`libstanli.dylib`, or `stanli.dll`) with no C++ toolchain dependency. Everything
needed to parse, compile, JIT, and sample a Stan model is bundled inside that
library.

## Native library size (`0.41.0`)

Measured on the `0.41.0` `manylinux_2_28_x86_64` wheel (`libstanli.so`, GCC)
and a local Release build on macOS `arm64` (`libstanli.dylib`, Apple Clang).
"Stripped" means `strip -x`, as in
[`tools/build_wheel.sh`](../tools/build_wheel.sh), and "Gzipped" is the
stripped library at gzip level 9. Sizes are in MB (10^6 bytes).

| Platform | Binary | Unstripped | Stripped | Gzipped | Stripped change since `0.38.0` |
| --- | --- | ---: | ---: | ---: | ---: |
| Linux `x86_64` (`manylinux` wheel) | `libstanli.so` | 30.1 MB | 24.2 MB | 9.3 MB | −8.0% (26.3 → 24.2 MB) |
| macOS `arm64` | `libstanli.dylib` | 22.9 MB | 18.4 MB | 7.7 MB | −9.6% (20.3 → 18.4 MB) |

Compared to `0.37.0`, stripped `libstanli.dylib` is 28.3% smaller
(`25.6 → 18.4 MB`) and the CRAN source tarball dropped from `4.05 MB` to
**`2.97 MB`** (`2.84 MiB`, using `LinkingTo: RcppEigen` with zero bundled Eigen
headers and zero `stan/math/rev/` includes across all runtime kernels).

## What takes the space (unstripped `0.41.0` breakdown)

With the StanLIR architecture and `veclift`, the bulk of the binary is neither
combinatorial C++ density templates nor a heavy compiler backend. Measured with
[`tools/binary_size.py`](../tools/binary_size.py) on the unstripped `0.41.0`
Linux `x86_64` `libstanli.so` (17.83 MB of attributed symbols in a 30.12 MB
library):

| Component | Size | Share |
| --- | ---: | ---: |
| stanli runtime & StanLIR compiler (IR, AD, passes, direct IR walker, JIT lowering) | 7.03 MB | 39.4% |
| Embedded `stanc3` (native OCaml compiler) | 3.38 MB | 18.9% |
| Boost, NUTS/WALNUTS/Pathfinder/inference algorithms, C++ runtime | 2.53 MB | 14.2% |
| Eigen (out-of-line linear algebra) | 1.82 MB | 10.2% |
| C++ density, CDF and RNG functions | 1.15 MB | 6.4% |
| `unattributed` (C ABI entry points, RapidJSON, misc helpers) | 0.83 MB | 4.7% |
| `veclift` JIT (SSA IR, optimizer, x86-64 / ARM64 / WASM SIMD128 emitters) | 0.58 MB | 3.3% |
| SUNDIALS (ODE/DAE/algebra solvers) | 0.27 MB | 1.5% |
| Stan Math & everything else | 0.24 MB | 1.3% |

Key architectural drivers behind that layout:

- **Unified Stan stdlib MIR:** Scalar and matrix densities live as plain Stan
  code in [`runtime/stdlib/`](../runtime/stdlib/) (<!--gen:stdlib_files-->131<!--/gen--> `.stanfunctions` files),
  generated offline by
  [`tools/stdlib_emit/gen_stdlib_mir.py`](../tools/stdlib_emit/gen_stdlib_mir.py)
  into LZ77-packed Portable MIR programs (`stdlib_mir.inc`, `121 KB` on disk)
  and embedded at build time—replacing combinatorial data/parameter and
  scalar/vector C++ template instantiations. Automatic `Stage::Data` `propto`
  pruning eliminates separate `propto` and full C++ template instantiations.
- **Embedded `stanc3` OCaml compiler:** Gives millisecond model parsing and
  typechecking without spawning an external compiler process. (Dead-code
  stripping cannot prune inside the OCaml object, and bytecode `stanc3` would
  make compilation ~8x slower, so native OCaml is kept.)
- **Pure-C++17 `veclift` JIT:** Compiles lowered StanLIR programs directly to
  x86-64 (SSE2 / SSE4.1 / AVX2+FMA, opt-in AVX-512), ARM64 (NEON), and
  WebAssembly SIMD128 machine code in `0.58 MB` with zero Rust dependency
  ([`libs/veclift`](../libs/veclift/README.md)).
- **Specialized C++ kernels and libraries:** SUNDIALS (ODE/DAE/algebra
  solvers), Eigen, Boost, fused GLM kernels, and special CDF kernels that
  remain outside the Stan stdlib, plus the NUTS/WALNUTS/L-BFGS/Pathfinder/ADVI/Laplace
  algorithms.

## The browser build (`0.41.0`)

The browser build splits compiler and runtime so pages that ship precompiled
portable MIR do not need to download the compiler:

| Asset | Raw | Gzipped | Contents |
| --- | ---: | ---: | --- |
| `stanli.wasm` | ~8.4 MiB | ~2.8 MiB | WebAssembly runtime, StanLIR lowering pipeline, LZ77-packed stdlib MIR, and `veclift` WASM SIMD128 JIT |
| `stanli-compiler.js` / `stanc.js` | ~2.65 MiB | ~376 KiB | `stanc3` plus stanli's OCaml MIR pipeline, compiled to JavaScript |

`stanli.wasm` is 16.8% smaller than in `0.38.0` (10,607,853 → 8,822,076 B;
gzipped 3,205,028 → 2,892,637 B), and 56.8% smaller than before StanLIR
(20,430,466 B). See
[interpreter-wasm-benchmarks.md](interpreter-wasm-benchmarks.md#wasm-binary-size-4ec1b9def).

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
