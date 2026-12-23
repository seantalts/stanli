/* The constants that the stanli runtime and the code that its JIT
 * (runtime/src/jit_veclift.hpp) generates share. Valid C11 and C++20; it
 * names no C++ type.
 *
 * The JIT compiles one post-AD StanLIR module into machine code with up to
 * five entry points. Every entry takes the runtime's per-activation IrFrame
 * and reaches its fields at their offsetof offsets, which the generator
 * reads from the C++ type itself.
 *
 * Errors never unwind through generated code. An entry returns 0, or 1
 * when the runtime call that failed has stored the C++ exception in the
 * frame; the runtime rethrows it after the entry returns. */
#ifndef STANLI_JIT_H
#define STANLI_JIT_H

#include <stddef.h>
#include <stdint.h>

/* STANLI_HAS_JIT: the build has the native JIT. CMake defines it with
 * STANLI_ENABLE_JIT. A build that cannot choose by architecture (the CRAN
 * package, whose Makevars cannot branch on it portably) defines
 * STANLI_JIT_IF_SUPPORTED instead, and this header then turns the JIT on
 * for the hosts whose executable memory libs/veclift/src/exec.cpp can map:
 * macOS and Linux on ARM64 or x86-64, and Windows on x86-64. Every other
 * host interprets.
 *
 * The interpreter and the JIT must give the same bits, and the JIT never
 * fuses a * b + c into one FMA. So the JIT is on only where the compiler
 * cannot fuse it either: with -ffp-contract=off, which the package's
 * configure confirms by defining STANLI_FP_CONTRACT_OFF, or on x86-64 for a
 * CPU without FMA3 or FMA4 (no -march that enables either).
 *
 * Clang's -fsanitize=undefined enables -fsanitize=function on Clang 17+,
 * which reads a type signature immediately before each indirect call target
 * and crashes on JIT-mapped pages. Disable the default CRAN JIT under Clang
 * UBSan so those builds cleanly run the interpreter. */
#if defined(__clang__) && defined(__SANITIZE_UNDEFINED__)
#define STANLI_CLANG_UBSAN 1
#elif defined(__clang__) && defined(__has_feature)
#if __has_feature(undefined_behavior_sanitizer) || \
    __has_feature(function_sanitizer)
#define STANLI_CLANG_UBSAN 1
#endif
#endif

#if defined(STANLI_JIT_IF_SUPPORTED) && !defined(STANLI_HAS_JIT) &&    \
    !defined(STANLI_CLANG_UBSAN) && !defined(__EMSCRIPTEN__) &&        \
    (((defined(__APPLE__) || defined(__linux__)) &&                    \
      (defined(__aarch64__) || defined(__x86_64__))) ||                \
     (defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64)))) && \
    (defined(STANLI_FP_CONTRACT_OFF) ||                                \
     ((defined(__x86_64__) || defined(_M_X64)) && !defined(__FMA__) && \
      !defined(__FMA4__)))
#define STANLI_HAS_JIT 1
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* The entry points of one compiled module. */
#define STANLI_JIT_ENTRY_FWD 0
#define STANLI_JIT_ENTRY_BWD 1
/* The Jacobian of the AD pair in entries FWD and BWD, compiled when the
 * runner asks for it (JitEntries::jacobian). */
#define STANLI_JIT_ENTRY_JACOBIAN 4
/* The entries that each run one function of the module: FWD, BWD, then
 * write_array (2) and the JVP (3). */
#define STANLI_JIT_FUNCTION_ENTRY_COUNT 4

/* Whether to compile at all. The decision depends only on the module, never
 * on timing, so two runs of one model take the same path. */
#define STANLI_JIT_DEFAULT_MIN_OPS 2000u
#define STANLI_JIT_MAX_IR_BYTES (16u * 1024u * 1024u)

/* What the Jacobian entry (and the interpreter's callback Jacobian) reads
 * and writes. inputs[p] holds the values of parameter p of the forward
 * function, in order. `results` receives the forward's results in order
 * (NULL: not written). For parameter p, element j of row r (the derivatives
 * of the r-th result element) goes to cols[p][r * row_stride[p] + j]; a
 * NULL cols[p] skips the parameter. A parameter without an adjoint cell
 * gets zeros. */
typedef struct stanli_jit_jacobian_io {
  const double* const* inputs;
  double* results;
  double* const* cols;
  const int64_t* row_stride;
} stanli_jit_jacobian_io;

/* The 64-lane block math callouts, indexed by stanli_jit_fn_id in the
 * table that stanli_jit_default_fns() returns. compile_block_prog reads
 * them (and the slopes of their pullbacks) for the lane loops that the
 * interpreter and the JIT share.
 * X(enum_suffix, wrapper, c_fn, kind, sub, arity, abi_type, req_aux0,
 *   vec_callout, adj_slope_fn_id, slope_only) */
#define STANLI_BLOCK_CALLOUT_LIST(X)                                           \
  X(BLOCK_LOG, jit_block_log, block_log, Unary, Log, 1,                        \
    stanli_jit_block_unary_fn, 0, 0, -1, 0)                                    \
  X(BLOCK_EXP, jit_block_exp, block_exp, Unary, Exp, 1,                        \
    stanli_jit_block_unary_fn, 0, 0, -1, 0)                                    \
  X(BLOCK_LOG1P, jit_block_log1p, block_log1p_unchecked, Unary, Log1p, 1,      \
    stanli_jit_block_unary_fn, 1, 0, -1, 0)                                    \
  X(BLOCK_POW, jit_block_pow, block_pow, Binary, Pow, 2,                       \
    stanli_jit_block_binary_fn, 0, 0, -1, 0)                                   \
  X(BLOCK_LOG1M, jit_block_log1m, block_log1m_unchecked, Unary, Log1m, 1,      \
    stanli_jit_block_unary_fn, 0, 0, -1, 0)                                    \
  X(BLOCK_LGAMMA, jit_block_lgamma, block_lgamma, Unary, Lgamma, 1,            \
    stanli_jit_block_unary_fn, 0, 1, STANLI_JIT_FN_BLOCK_DIGAMMA, 0)           \
  X(BLOCK_DIGAMMA, jit_block_digamma, block_digamma, Unary, Digamma, 1,        \
    stanli_jit_block_unary_fn, 0, 1, -1, 0)                                    \
  X(BLOCK_ERFC, jit_block_erfc, block_erfc, Unary, Erfc, 1,                    \
    stanli_jit_block_unary_fn, 0, 1, STANLI_JIT_FN_BLOCK_ERFC_SLOPE, 0)        \
  X(BLOCK_LOG1P_EXP, jit_block_log1p_exp, block_log1p_exp, Unary, Log1pExp, 1, \
    stanli_jit_block_unary_fn, 0, 1, STANLI_JIT_FN_BLOCK_INV_LOGIT, 0)         \
  X(BLOCK_INV_LOGIT, jit_block_inv_logit, block_inv_logit, Unary, InvLogit, 1, \
    stanli_jit_block_unary_fn, 0, 1, -1, 0)                                    \
  X(BLOCK_LBETA, jit_block_lbeta, block_lbeta, Binary, Lbeta, 2,               \
    stanli_jit_block_binary_fn, 0, 0, -1, 0)                                   \
  X(BLOCK_ERFC_SLOPE, jit_block_erfc_slope, block_erfc_slope, Unary, Erfc, 1,  \
    stanli_jit_block_unary_fn, 0, 0, -1, 1)                                    \
  X(BLOCK_EXPM1, jit_block_expm1, block_expm1, Unary, Expm1, 1,                \
    stanli_jit_block_unary_fn, 0, 1, STANLI_JIT_FN_BLOCK_EXP, 0)               \
  X(BLOCK_TANH, jit_block_tanh, block_tanh, Unary, Tanh, 1,                    \
    stanli_jit_block_unary_fn, 0, 1, STANLI_JIT_FN_BLOCK_TANH_SLOPE, 0)        \
  X(BLOCK_SINH, jit_block_sinh, block_sinh, Unary, Sinh, 1,                    \
    stanli_jit_block_unary_fn, 0, 1, STANLI_JIT_FN_BLOCK_COSH, 0)              \
  X(BLOCK_COSH, jit_block_cosh, block_cosh, Unary, Cosh, 1,                    \
    stanli_jit_block_unary_fn, 0, 1, STANLI_JIT_FN_BLOCK_SINH, 0)              \
  X(BLOCK_TANH_SLOPE, jit_block_tanh_slope, block_tanh_slope, Unary, Tanh, 1,  \
    stanli_jit_block_unary_fn, 0, 0, -1, 1)                                    \
  X(BLOCK_SIN, jit_block_sin, block_sin, Unary, Sin, 1,                        \
    stanli_jit_block_unary_fn, 0, 1, STANLI_JIT_FN_BLOCK_COS, 0)               \
  X(BLOCK_COS, jit_block_cos, block_cos, Unary, Cos, 1,                        \
    stanli_jit_block_unary_fn, 0, 1, STANLI_JIT_FN_BLOCK_COS_SLOPE, 0)         \
  X(BLOCK_COS_SLOPE, jit_block_cos_slope, block_cos_slope, Unary, Cos, 1,      \
    stanli_jit_block_unary_fn, 0, 0, -1, 1)                                    \
  X(BLOCK_TAN, jit_block_tan, block_tan, Unary, Tan, 1,                        \
    stanli_jit_block_unary_fn, 0, 1, -1, 0)                                    \
  X(BLOCK_ATAN, jit_block_atan, block_atan, Unary, Atan, 1,                    \
    stanli_jit_block_unary_fn, 0, 1, -1, 0)                                    \
  X(BLOCK_ASIN, jit_block_asin, block_asin, Unary, Asin, 1,                    \
    stanli_jit_block_unary_fn, 0, 1, -1, 0)                                    \
  X(BLOCK_ACOS, jit_block_acos, block_acos, Unary, Acos, 1,                    \
    stanli_jit_block_unary_fn, 0, 1, -1, 0)                                    \
  X(BLOCK_ATAN2, jit_block_atan2, block_atan2, Binary, Atan2, 2,               \
    stanli_jit_block_binary_fn, 0, 0, -1, 0)                                   \
  X(BLOCK_ERF, jit_block_erf, block_erf, Unary, Erf, 1,                        \
    stanli_jit_block_unary_fn, 0, 1, STANLI_JIT_FN_BLOCK_ERF_SLOPE, 0)         \
  X(BLOCK_ERF_SLOPE, jit_block_erf_slope, block_erf_slope, Unary, Erf, 1,      \
    stanli_jit_block_unary_fn, 0, 0, -1, 1)                                    \
  X(BLOCK_LOG_SUM_EXP, jit_block_log_sum_exp, block_log_sum_exp, Binary,       \
    LogSumExp, 2, stanli_jit_block_binary_fn, 0, 0, -1, 0)                     \
  X(BLOCK_LOG_DIFF_EXP, jit_block_log_diff_exp, block_log_diff_exp, Binary,    \
    LogDiffExp, 2, stanli_jit_block_binary_fn, 0, 0, -1, 0)                    \
  X(BLOCK_MULTIPLY_LOG, jit_block_multiply_log, block_multiply_log, Binary,    \
    MultiplyLog, 2, stanli_jit_block_binary_fn, 0, 0, -1, 0)                   \
  X(BLOCK_LOG_MIX, jit_block_log_mix, block_log_mix, Ternary, LogMix, 3,       \
    stanli_jit_block_ternary_fn, 0, 0, -1, 0)                                  \
  X(BLOCK_LOGIT, jit_block_logit, block_logit, Unary, Logit, 1,                \
    stanli_jit_block_unary_fn, 0, 1, -1, 0)                                    \
  X(BLOCK_HYPOT, jit_block_hypot, block_hypot, Binary, Hypot, 2,               \
    stanli_jit_block_binary_fn, 0, 0, -1, 0)                                   \
  X(BLOCK_PHI, jit_block_phi, block_phi, Unary, Table, 1,                      \
    stanli_jit_block_unary_fn, 0, 1, -1, 0)                                    \
  X(BLOCK_INV_PHI, jit_block_inv_phi, block_inv_phi, Unary, Table, 1,          \
    stanli_jit_block_unary_fn, 0, 1, -1, 0)

typedef enum stanli_jit_fn_id {
#define STANLI_JIT_FN_ENUM_ENTRY(suffix, ...) STANLI_JIT_FN_##suffix,
  STANLI_BLOCK_CALLOUT_LIST(STANLI_JIT_FN_ENUM_ENTRY)
#undef STANLI_JIT_FN_ENUM_ENTRY
      STANLI_JIT_FN_COUNT
} stanli_jit_fn_id;

/* Log1m, LogSumExp, LogDiffExp, MultiplyLog and LogMix, whose values and
 * partials the runtime computes through Stan Math. */
typedef enum stanli_jit_special_id {
  STANLI_JIT_SPECIAL_LOG1M = 0,
  STANLI_JIT_SPECIAL_LOG_SUM_EXP = 1,
  STANLI_JIT_SPECIAL_LOG_DIFF_EXP = 2,
  STANLI_JIT_SPECIAL_MULTIPLY_LOG = 3,
  STANLI_JIT_SPECIAL_LOG_MIX = 4
} stanli_jit_special_id;

/* 64-lane block math callouts: out[k] = f(in[k]) or f(a[k], b[k]) for
 * k in [0, nb). None of them throws. */
typedef void (*stanli_jit_block_unary_fn)(const double* in, double* out,
                                          int32_t nb);
typedef void (*stanli_jit_block_binary_fn)(const double* a, const double* b,
                                           double* out, int32_t nb);
typedef void (*stanli_jit_block_ternary_fn)(const double* a, const double* b,
                                            const double* c, double* out,
                                            int32_t nb);

#if defined(__clang__)
#define STANLI_NO_SANITIZE_FUNCTION __attribute__((no_sanitize("function")))
#else
#define STANLI_NO_SANITIZE_FUNCTION
#endif

#ifdef __cplusplus
}

namespace stanli {
/* Clang's -fsanitize=function reads a type signature before each indirect call
 * target. JIT-emitted machine code has none, so route calls to JIT entries
 * through this helper. */
template <class F, class... Args>
STANLI_NO_SANITIZE_FUNCTION inline decltype(auto) call_jit(F fn,
                                                           Args&&... args) {
  return fn(static_cast<Args&&>(args)...);
}
}  // namespace stanli
#endif

#endif
