# Install size

stanli ships as a single self-contained shared library (`libstanli.so`,
`libstanli.dylib`, or `stanli.dll`) with no C++ toolchain dependency. Everything
needed to parse, compile, JIT, and sample a Stan model is bundled inside that
library.

## Native library size (`0.38.0`)

Measured on local Release builds of the `v0.37.0` and `v0.38.0` tags. The
Linux builds use Clang, while the shipped manylinux wheels are built with GCC,
so a wheel's library differs somewhat in size. The macOS builds use Apple
Clang. "Stripped" means
`strip -x`, as in [`tools/build_wheel.sh`](../tools/build_wheel.sh), and
"Gzipped" is the stripped library at gzip level 9. Sizes are in MB
(10^6 bytes).

| Platform | Binary | Unstripped | Stripped | Gzipped | Stripped change since `0.37.0` |
| --- | --- | ---: | ---: | ---: | ---: |
| Linux `x86_64` | `libstanli.so` | 34.6 MB | 26.3 MB | 9.9 MB | −26.9% (35.9 → 26.3 MB) |
| macOS `arm64` | `libstanli.dylib` | 26.0 MB | 20.3 MB | 8.3 MB | −20.8% (25.6 → 20.3 MB) |

Most of the reduction comes from replacing the Rust/Cranelift JIT (`5.9 MiB` of
attributed symbols in `0.37.0`) with stanli's pure-C++17
[`veclift`](../libs/veclift/README.md) JIT (`0.32 MiB`, 18x smaller),
LZ77-packing `stdlib_mir.inc` (`1.88 MB → 121 KB`), and moving additional
densities (`multi_normal`, `dirichlet`, array `categorical`/ordered) and pure
`double` Wiener / single-instance quadrature out of templated C++.

## What takes the space in `0.38.0`

With the StanLIR architecture and `veclift`, the bulk of the binary is neither
combinatorial C++ density templates nor a heavy compiler backend. Measured with
[`tools/binary_size.py`](../tools/binary_size.py) on the unstripped Linux
`x86_64` `libstanli.so` above (19.2 MiB of attributed symbols in a 33.0 MiB
library):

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
  code in [`runtime/stdlib/`](../runtime/stdlib/) (`.stanfunctions` files),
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
  x86-64 (SSE2 / AVX2+FMA), ARM64 (NEON), and WebAssembly SIMD128 machine code
  in `0.32 MiB` with zero Rust dependency
  ([`libs/veclift`](../libs/veclift/README.md)).
- **Specialized C++ kernels and libraries:** SUNDIALS (ODE/DAE/algebra
  solvers), Eigen, Boost, fused GLM kernels, and special CDF kernels that
  remain outside the Stan stdlib, plus the NUTS/L-BFGS/Pathfinder/ADVI/Laplace
  algorithms.

## The browser build (`0.38.0`)

The browser build splits compiler and runtime so pages that ship precompiled
portable MIR do not need to download the compiler:

| Asset | Raw | Gzipped | Contents |
| --- | ---: | ---: | --- |
| `stanli.wasm` | ~10.1 MiB | ~3.1 MiB | WebAssembly runtime, StanLIR lowering pipeline, LZ77-packed stdlib MIR, and `veclift` WASM SIMD128 JIT |
| `stanli-compiler.js` / `stanc.js` | ~2.8 MiB | ~391 KiB | `stanc3` plus stanli's OCaml MIR pipeline, compiled to JavaScript |

`stanli.wasm` is 21.9% smaller than in `0.37.0` (13,576,444 → 10,607,853 B;
gzipped 3,452,098 → 3,205,028 B). See
[interpreter-wasm-benchmarks.md](interpreter-wasm-benchmarks.md#wasm-binary-size-ffb6ee3a9).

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
