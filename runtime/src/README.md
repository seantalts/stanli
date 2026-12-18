# runtime/src

The implementation: one `.cpp` per subsystem, compiled into the
library and included by nothing. Interfaces these files share with
each other or with the tools live in
[`runtime/include/stanli/`](../include/stanli/); kernel implementations
live in [`runtime/kernels/`](../kernels/).

The compiler is [`mir_decode.cpp`](mir_decode.cpp) (portable MIR in),
[`lower.cpp`](lower.cpp) (`compile_model`), the host in
[`lower_host.cpp`](lower_host.cpp) that prepares the data, and
[`lower_direct.cpp`](lower_direct.cpp), which lowers log_prob and
write_array to one StanLIR program each through
[`stanlir_lower_mir.cpp`](stanlir_lower_mir.cpp). The StanLIR passes are in
[`stanlir_passes.cpp`](stanlir_passes.cpp), reverse-mode AD in
[`stanlir_ad.cpp`](stanlir_ad.cpp). The how and why of each subsystem, with
recipes for common changes, is [`docs/hacking.md`](../../docs/hacking.md).

Everything else runs the result:
[`stanlir_model_runner.cpp`](stanlir_model_runner.cpp) evaluates a compiled
model through [`stanlir_runner.cpp`](stanlir_runner.cpp) (the interpreter in
[`stanlir_interp.cpp`](stanlir_interp.cpp), or the JIT's machine code through
[`stanlir_jit_runner.cpp`](stanlir_jit_runner.cpp)),
[`kernel_registry.cpp`](kernel_registry.cpp) holds the kernel table,
[`nuts.cpp`](nuts.cpp) samples with Stan's own NUTS,
[`algorithms.cpp`](algorithms.cpp) and
[`pathfinder_service.cpp`](pathfinder_service.cpp) run Stan's services for
fixed_param, Laplace, ADVI and single-path Pathfinder,
[`rng_draw.cpp`](rng_draw.cpp) holds the RNG draws that generated
quantities and transformed data share, and [`capi.cpp`](capi.cpp) wraps the whole
thing in the C ABI the language wrappers call.
