# runtime/include/stanli

Every interface that crosses a translation-unit boundary lives here:
what the `runtime/src/` TUs share with each other, with the kernels,
and with the tools and tests. CMake exposes this directory only for
in-tree builds; `cmake --install` installs only [`capi.h`](capi.h)
into `${CMAKE_INSTALL_INCLUDEDIR}/stanli` (no internal runtime headers
or `veclift` headers are installed).

Three kinds of file, and the reason each is a header:

- **The stable surface.** [`capi.h`](capi.h) is the C ABI the Python,
  R, and wasm wrappers call. It is the only file installed publicly and
  the only file here with a compatibility promise; everything else is
  internal and moves freely.
- **Shared types and entry points.** The IR umbrella
  ([`stanlir.hpp`](stanlir.hpp)) re-exports the decomposed IR headers:
  [`stanlir_types.hpp`](stanlir_types.hpp) (core types, IDs, `Op`,
  `Region`, `FunctionRole`), [`stanlir_module.hpp`](stanlir_module.hpp)
  (`Module`, `Function`, `KernelSite`, adjoint/primal contracts),
  [`stanlir_kernels.hpp`](stanlir_kernels.hpp) (specialized kernel and
  reduction declarations), [`stanlir_frame.hpp`](stanlir_frame.hpp)
  (`TapeArena`, `IrFrame`), [`stanlir_builder.hpp`](stanlir_builder.hpp)
  (`Builder`), [`stanlir_ad.hpp`](stanlir_ad.hpp) (core pass and AD
  entry points), and [`stanlir_interp.hpp`](stanlir_interp.hpp)
  (`InterpRunner`, `SiteStorage`, JIT direct descriptors, and C
  trampolines). Alongside them live the kernel calling convention
  ([`kernel_types.hpp`](kernel_types.hpp): `KernelShape` and `KernelCtx`),
  a compiled model's program and its runner
  ([`stanlir_model_runner.hpp`](stanlir_model_runner.hpp)), the MIR types
  ([`mir.hpp`](mir.hpp)), and one small header per pass or subsystem
  ([`stanlir_passes.hpp`](stanlir_passes.hpp), [`nuts.hpp`](nuts.hpp), ...)
  declaring what its `.cpp` in `runtime/src/` defines.
- **Headers that generate code into multiple TUs.** The X-macro op tables
  ([`optable.hpp`](optable.hpp)) generate code into whichever TU
  includes them. Header-only is not a style choice for these; it is
  what lets one implementation serve every instantiation.

The per-file map with one line on each subsystem is in
[`docs/hacking.md`](../../../docs/hacking.md).
