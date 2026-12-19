// One translation unit for several runtime sources. They share most of their
// headers and many template instantiations, so compiling them together parses
// those headers and generates that code once, which cuts the serial build time
// of the CRAN package (GCC -g -O2). CMake compiles this file instead of the
// sources below.
//
// Sources in one bundle must not define the same name in an anonymous
// namespace. A source with a namespace-scope using-directive goes last.

#include <stanli/eigen_instances.hpp>  // first: see the header

#include "rng_draw.cpp"            // NOLINT(bugprone-suspicious-include)
#include "builtin_registry.cpp"    // NOLINT(bugprone-suspicious-include)
#include "density_registry.cpp"    // NOLINT(bugprone-suspicious-include)
#include "function_registry.cpp"   // NOLINT(bugprone-suspicious-include)
#include "kernel_registry.cpp"     // NOLINT(bugprone-suspicious-include)
#include "execution_report.cpp"    // NOLINT(bugprone-suspicious-include)
#include "lower_host.cpp"          // NOLINT(bugprone-suspicious-include)
#include "lower_solver_hooks.cpp"  // NOLINT(bugprone-suspicious-include)
#include "higher_order_eval.cpp"   // NOLINT(bugprone-suspicious-include)
#include "callback_compile.cpp"    // NOLINT(bugprone-suspicious-include)
#include "mir_tuples.cpp"          // NOLINT(bugprone-suspicious-include)
#include "large_stack.cpp"         // NOLINT(bugprone-suspicious-include)
#include "whiten.cpp"              // NOLINT(bugprone-suspicious-include)
#include "sparse_factor.cpp"       // NOLINT(bugprone-suspicious-include)
#include "reduce_sum.cpp"          // NOLINT(bugprone-suspicious-include)
#include "stanlir_parfor.cpp"      // NOLINT(bugprone-suspicious-include)
#include "row_kernel.cpp"          // NOLINT(bugprone-suspicious-include)
#include "blas_threads.cpp"        // NOLINT(bugprone-suspicious-include)
#include "dense_blas.cpp"          // NOLINT(bugprone-suspicious-include)
#include "message_sink.cpp"        // NOLINT(bugprone-suspicious-include)
#include "executor_pool.cpp"       // NOLINT(bugprone-suspicious-include)
#include "data.cpp"                // NOLINT(bugprone-suspicious-include)
#include "data_var_context.cpp"    // NOLINT(bugprone-suspicious-include)
#include "parfor_loop.cpp"         // NOLINT(bugprone-suspicious-include)
