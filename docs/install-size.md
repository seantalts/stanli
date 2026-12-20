# Install size

stanli ships as a single self-contained shared library (`libstanli.so`,
`libstanli.dylib`, or `stanli.dll`) with no C++ toolchain dependency. Everything
needed to parse, compile, JIT, and sample a Stan model is bundled inside that
library.

## Native library size (`0.40.0`)

Measured on the `0.40.0` `manylinux_2_28_x86_64` wheel (`libstanli.so`, GCC)
and a local Release build on macOS `arm64` (`libstanli.dylib`, Apple Clang).
"Stripped" means `strip -x`, as in
[`tools/build_wheel.sh`](../tools/build_wheel.sh), and "Gzipped" is the
stripped library at gzip level 9. Sizes are in MB (10^6 bytes).

| Platform | Binary | Unstripped | Stripped | Gzipped | Stripped change since `0.38.0` |
| --- | --- | ---: | ---: | ---: | ---: |
| Linux `x86_64` (`manylinux` wheel) | `libstanli.so` | — | 22.4 MB | 8.8 MB | −14.9% (26.3 → 22.4 MB) |
| macOS `arm64` | `libstanli.dylib` | 21.5 MB | 17.1 MB | 7.2 MB | −15.9% (20.3 → 17.1 MB) |

Most of the reduction since `0.38.0` comes from completing the zero-`var`
runtime migration: every runtime kernel now uses pure-`double` analytic
pullbacks with zero `stan/math/rev/` includes, eliminating Stan Math's
reverse-mode autodiff templates and deleting `legacy.hpp`. Since `0.37.0`,
stripped `libstanli.dylib` is 33.4% smaller (`25.6 → 17.1 MB`) and the CRAN
source tarball dropped from `4.05 MB` to **`2.91 MB`** (also switching Eigen
to `LinkingTo: RcppEigen` with zero bundled Eigen headers).

## What takes the space (unstripped `0.38.0` breakdown)

This is the most recent unstripped Linux `x86_64` per-symbol breakdown captured
before the zero-`var` reduction completed (`0.40.0` stripped sizes are in the
table above). With the StanLIR architecture and `veclift`, the bulk of the
binary is neither combinatorial C++ density templates nor a heavy compiler
backend. Measured with [`tools/binary_size.py`](../tools/binary_size.py) on
that unstripped Linux `x86_64` `libstanli.so` (19.2 MiB of attributed symbols
in a 33.0 MiB library):

| Component | Size | Share |
| --- | ---: | ---: |
| stanli runtime & StanLIR compiler (IR, AD, passes, bytecode VM, JIT lowering) | 5.2 MiB | 27% |
| Embedded `stanc3` (native OCaml compiler) | 3.9 MiB | 20% |
| Eigen (out-of-line linear algebra) | 2.9 MiB | 15% |
| Boost, NUTS/inference algorithms, C++ runtime | 2.6 MiB | 14% |
| C++ density, CDF and RNG functions (Stan Math and the remaining stanli kernels) | 2.3 MiB | 12% |
| `unattributed` (C ABI entry points, RapidJSON, misc helpers) | 1.4 MiB | 7% |
| `veclift` JIT (SSA IR, optimizer, x86-64 / ARM64 / WASM SIMD128 emitters) | 0.3 MiB | 2% |
| Stan Math & SUNDIALS (ODE/DAE/algebra solvers) | 0.6 MiB | 3% |

*(Percentages are rounded to the nearest point.)*

Key architectural drivers behind that layout:

- **Unified Stan stdlib MIR:** Scalar and matrix densities live as plain Stan
  code in [`runtime/stdlib/`](../runtime/stdlib/) (120 `.stanfunctions` files),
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
  WebAssembly SIMD128 machine code in `0.32 MiB` with zero Rust dependency
  ([`libs/veclift`](../libs/veclift/README.md)).
- **Specialized C++ kernels and libraries:** SUNDIALS (ODE/DAE/algebra
  solvers), Eigen, Boost, fused GLM kernels, and special CDF kernels that
  remain outside the Stan stdlib, plus the NUTS/L-BFGS/Pathfinder/ADVI/Laplace
  algorithms.

## The browser build (`0.40.0`)

The browser build splits compiler and runtime so pages that ship precompiled
portable MIR do not need to download the compiler:

| Asset | Raw | Gzipped | Contents |
| --- | ---: | ---: | --- |
| `stanli.wasm` | ~7.4 MiB | ~2.5 MiB | WebAssembly runtime, StanLIR lowering pipeline, LZ77-packed stdlib MIR, and `veclift` WASM SIMD128 JIT |
| `stanli-compiler.js` / `stanc.js` | ~2.8 MiB | ~391 KiB | `stanc3` plus stanli's OCaml MIR pipeline, compiled to JavaScript |

`stanli.wasm` is 27.3% smaller than in `0.38.0` (10,607,853 → 7,713,810 B;
gzipped 3,205,028 → 2,659,217 B), and 62.2% smaller than before StanLIR
(20,430,466 B). See
[interpreter-wasm-benchmarks.md](interpreter-wasm-benchmarks.md#wasm-binary-size-9a021d748).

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
