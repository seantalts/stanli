# Install size

stanli ships as a single self-contained shared library (`libstanli.so`,
`libstanli.dylib`, or `stanli.dll`) with no C++ toolchain dependency. Everything
needed to parse, compile, JIT, and sample a Stan model is bundled inside that
library.

## Native library size (`0.37.0`)

Measured on local Release builds of the `v0.36.0` and `v0.37.0` tags. The
Linux builds use Clang, while the shipped manylinux wheels are built with GCC,
so a wheel's library differs somewhat in size. The macOS builds use Apple
Clang. "Stripped" means
`strip -x`, as in [`tools/build_wheel.sh`](../tools/build_wheel.sh), and
"Gzipped" is the stripped library at gzip level 9. Sizes are in MB
(10^6 bytes).

| Platform | Binary | Unstripped | Stripped | Gzipped | Stripped change since `0.36.0` |
| --- | --- | ---: | ---: | ---: | ---: |
| Linux `x86_64` | `libstanli.so` | 49.2 MB | 35.9 MB | 12.6 MB | −2.8% (36.9 → 35.9 MB) |
| macOS `arm64` | `libstanli.dylib` | 33.6 MB | 25.6 MB | 9.8 MB | −3.6% (26.6 → 25.6 MB) |

Most of the reduction comes from retiring the ahead-of-time (AOT) C++ density
kernels that the stdlib MIR now covers. The density and distribution bucket
below shrank from 5.39 MiB to 4.22 MiB between the two Linux builds.

## What takes the space in `0.37.0`

With the StanLIR architecture, the bulk of the binary is no longer
combinatorial C++ density templates. Measured with
[`tools/binary_size.py`](../tools/binary_size.py) on the unstripped Linux
`x86_64` `libstanli.so` above (27.3 MiB of attributed symbols in a 46.9 MiB
library):

| Component | Size | Share |
| --- | ---: | ---: |
| `unattributed` (the Cranelift JIT and Rust runtime of `0.37.0`*) | 5.9 MiB | 22% |
| stanli runtime & StanLIR compiler (IR, AD, passes, bytecode VM, JIT lowering) | 5.6 MiB | 20% |
| C++ density, CDF and RNG functions (Stan Math and the remaining stanli kernels) | 4.2 MiB | 15% |
| Boost, NUTS/inference algorithms, C++ runtime | 4.1 MiB | 15% |
| Embedded `stanc3` (native OCaml compiler) | 3.9 MiB | 14% |
| Eigen (out-of-line linear algebra) | 3.1 MiB | 11% |
| Stan Math & SUNDIALS (ODE/DAE/algebra solvers) | 0.6 MiB | 2% |

*(Percentages are rounded to the nearest point. `*` In `0.37.0`, most of the `unattributed` bucket was the Rust code of the Cranelift JIT. Later builds replace it with stanli's own JIT, which is C++ and has no Rust code, so this bucket does not describe the current library.)*

Key architectural drivers behind that layout:

- **Unified Stan stdlib MIR:** Scalar and matrix densities live as plain Stan
  code in [`runtime/stdlib/`](../runtime/stdlib/) (115 `.stanfunctions` files),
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
- **Native JIT:** Compiles lowered StanLIR programs directly to x86-64 and
  ARM64 machine code with SIMD vectorization. After `0.37.0`, stanli's own C++
  JIT ([`libs/microjit`](../libs/microjit/README.md)) has replaced the Cranelift
  JIT.
- **Specialized C++ kernels and libraries:** SUNDIALS (ODE/DAE/algebra
  solvers), Eigen, Boost, fused GLM kernels, and special CDF kernels that
  remain outside the Stan stdlib, plus the NUTS/L-BFGS/Pathfinder/ADVI/Laplace
  algorithms.

## The browser build (`0.37.0`)

The browser build splits compiler and runtime so pages that ship precompiled
portable MIR do not need to download the compiler:

| Asset | Raw | Gzipped | Contents |
| --- | --- | --- | --- |
| `stanli.wasm` | ~12.9 MiB | ~3.3 MiB | WebAssembly runtime, StanLIR lowering pipeline, embedded stdlib MIR, and WASM SIMD128 JIT |
| `stanli-compiler.js` / `stanc.js` | ~2.8 MiB | ~391 KiB | `stanc3` plus stanli's OCaml MIR pipeline, compiled to JavaScript |

`stanli.wasm` is 14.8% smaller than in `0.36.0` (15,940,669 → 13,576,444 B;
gzipped 4,004,301 → 3,452,098 B). See
[interpreter-wasm-benchmarks.md](interpreter-wasm-benchmarks.md#wasm-binary-size-f56b37071).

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
