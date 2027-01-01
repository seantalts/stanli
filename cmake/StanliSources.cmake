# The source files of the stanli runtime, in one place. CMakeLists.txt
# includes this file, and tools/build_cran_tarball.py reads it to know what
# the R package compiles, so it holds nothing but set() lists: each entry is
# a repository path or ${NAME} of a list defined above it. A list that no
# other list names is compiled into the shared library (some only in some
# builds; see CMakeLists.txt), and the R package compiles all of them.

# The dense-matrix kernels: matrix_fns.cpp registers them all, and the others
# are its pieces (matrix_fns_impl.hpp, matrix_solve_impl.hpp). Most of them
# compile in unity bundles (see "Unity bundles" below). Each bundle and each
# single source must need no more than about 3 GB to compile under GCC -g -O2
# (the CRAN flags).
set(STANLI_MATRIX_KERNEL_SOURCES
  runtime/kernels/unity_matrix_factor.cpp
  runtime/kernels/matrix_mvn.cpp
  runtime/kernels/matrix_product.cpp
  runtime/kernels/matrix_spectral.cpp
  runtime/kernels/matrix_lyapunov.cpp
  runtime/kernels/complex_fft_solve.cpp
  runtime/kernels/complex_decomp.cpp
  runtime/kernels/unity_matrix_gp.cpp
  runtime/kernels/elementwise.cpp
  runtime/kernels/unity_matrix_glm.cpp
  runtime/kernels/unity_matrix_solve.cpp
  runtime/kernels/unity_matrix_solve_extra.cpp
  # The one copy of Eigen's dense double kernels (see stanli/eigen_instances.hpp),
  # listed here so that it compiles with the same options as the kernels above.
  runtime/kernels/eigen_instances.cpp)

# Unity bundles: a runtime/{kernels,src}/unity_*.cpp file #includes several
# sources that share most of their headers and template instantiations, so the
# compiler parses and generates that code once. This shortens the serial GCC
# -g -O2 build of the CRAN package. A bundle only groups sources that take the
# same per-source compile options in CMakeLists.txt (-falign-loops, -Oz,
# -Werror=switch-enum). Its members must not define the same name in an
# anonymous namespace: one member's overload could then take a call that
# another member meant for its own. A member with a namespace-scope
# using-directive goes last. stanlir_interp.cpp and stanlir_runner.cpp stay
# single, because GCC's -Wsubobject-linkage warns about their classes outside
# the main source file. stanlir_lower_mir.cpp and the pass sources
# (unity_stanlir_passes.cpp) must not share a bundle: overloads in the first
# would take calls in the second.
# Some hot sources stay single because GCC inlines less inside a bundle, and
# that made small models up to 9% slower on x86-64: stanlir_ad.cpp (Stan Math's
# scalar functions in its derivative rules), stanlir_model_runner.cpp (the
# Executor gradient path), fused_glm_gather.cpp and elementwise.cpp. So does
# matrix_mvn.cpp: next to matrix_factor.cpp and matrix_fns.cpp, GCC 13 called
# Eigen's LDLT::compute and DenseStorage::resize out of line from its
# densities, and brms_cosy and ch15_m15_7 ran about 3% more instructions per
# gradient (compiled alone it adds about 8 s to the serial GCC -g -O2 build).
# Before adding a hot kernel to a bundle, compare instructions per gradient on
# Linux GCC with perf stat.
# The heavier sources and bundles include stanli/eigen_instances.hpp first, so
# that Eigen's dense double kernels (solves, triangular and general matrix
# products, LU) compile once, in runtime/kernels/eigen_instances.cpp, instead
# of in each of them. The hot single sources above do not include it.
set(STANLI_RUNTIME_SOURCES
  runtime/src/unity_registries.cpp
  runtime/src/rng_draw.cpp
  runtime/src/unity_runtime_support.cpp
  runtime/src/sparse_factor.cpp
  runtime/src/stanlir_model_runner.cpp
  runtime/src/unity_mir.cpp
  runtime/src/unity_services.cpp
  runtime/src/unity_services_alg.cpp
  runtime/kernels/unity_probability.cpp
  runtime/kernels/unity_kernels_misc.cpp
  runtime/kernels/fused_glm_gather.cpp
  runtime/kernels/densities_cdf_a.cpp
  ${STANLI_MATRIX_KERNEL_SOURCES}
  runtime/kernels/unity_algebra.cpp
  runtime/kernels/unity_library_fns.cpp
  runtime/kernels/unity_library_matrix_exp.cpp
  runtime/kernels/unity_library_qr.cpp
  runtime/kernels/unity_library_ginv.cpp
  runtime/kernels/unity_ode.cpp
  runtime/kernels/unity_quadrature.cpp
  runtime/kernels/laplace_marginal.cpp
  runtime/kernels/fixed_nvector.cpp
  runtime/kernels/unity_constrain.cpp
  runtime/src/nuts.cpp
  runtime/src/diagnose.cpp
  runtime/src/walnuts.cpp
  runtime/src/pathfinder.cpp
  runtime/src/laplace.cpp)

# StanLIR IR, passes, verifier, AD, interpreter, JIT runner and MIR lowering
# live in their own object library so pure IR unit tests and StanLIR-only
# rebuilds do not compile heavy Stan Math kernel translation units.
set(STANLI_IR_SOURCES
  runtime/src/block_math.cpp
  runtime/src/unity_stanlir_build.cpp
  runtime/src/unity_stanlir_core.cpp
  runtime/src/unity_stanlir_run.cpp
  runtime/src/stanlir_ad.cpp
  runtime/src/stanlir_tangent.cpp
  runtime/src/unity_stanlir_passes.cpp
  runtime/src/stanlir_interp.cpp
  runtime/src/stanlir_runner.cpp
  runtime/src/stanlir_builder.cpp
  runtime/src/stanlir_stage.cpp
  runtime/src/stanlir_jit_runner.cpp
  runtime/src/jit_tier1.cpp
  runtime/src/jit_blas.cpp
  runtime/src/jit_fused_kernels.cpp
  runtime/src/jit_small_linalg.cpp
  runtime/src/cold_math.cpp)

# The JIT (runtime/src/jit_veclift.hpp): a StanLIR frontend in plain C++17
# over libs/veclift. Natively (STANLI_ENABLE_JIT) it generates ARM64 or
# x86-64 code; the Emscripten builds always have it, and there veclift
# emits a WebAssembly module (SIMD128) that the browser compiles.
set(STANLI_JIT_SOURCES
  runtime/src/jit_veclift.cpp
  runtime/src/jit_veclift_ops.cpp
  runtime/src/jit_veclift_vec.cpp
  runtime/src/jit_veclift_block.cpp
  runtime/src/jit_helpers.cpp)

# The BridgeStan C ABI, which only native builds have.
set(STANLI_BRIDGESTAN_SOURCES
  runtime/src/bridgestan_abi.cpp)

# The C ABI, which only the shared library compiles.
set(STANLI_CAPI_SOURCES
  runtime/src/capi.cpp
  runtime/src/function.cpp
  runtime/src/build_id.cpp)

# C sources, which CMakeLists.txt compiles into the sundials library.
set(STANLI_FIXED_NVECTOR_SOURCES
  runtime/kernels/fixed_nvector_n1.c
  runtime/kernels/fixed_nvector_n2.c
  runtime/kernels/fixed_nvector_n3.c
  runtime/kernels/fixed_nvector_n4.c
  runtime/kernels/fixed_nvector_n5.c
  runtime/kernels/fixed_nvector_n6.c
  runtime/kernels/fixed_nvector_n7.c
  runtime/kernels/fixed_nvector_n8.c
  runtime/kernels/fixed_nvector_n9.c
  runtime/kernels/fixed_nvector_n10.c
  runtime/kernels/fixed_nvector_n11.c
  runtime/kernels/fixed_nvector_n12.c
  runtime/kernels/fixed_nvector_n13.c
  runtime/kernels/fixed_nvector_n14.c
  runtime/kernels/fixed_nvector_n15.c
  runtime/kernels/fixed_nvector_n16.c)
