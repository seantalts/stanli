// One translation unit for the non-Stan-Math registry and runtime sources.
// Split from unity_registries.cpp so this bundle avoids pulling Stan Math,
// Boost Math, and dense Eigen kernel declarations, cutting peak GCC -g -O2 RSS.
// CMake compiles this file instead of the sources below.
//
// Sources in one bundle must not define the same name in an anonymous
// namespace. A source with a namespace-scope using-directive goes last.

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
