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
 * CPU without FMA3 or FMA4 (no -march that enables either). */
#if defined(STANLI_JIT_IF_SUPPORTED) && !defined(STANLI_HAS_JIT) &&    \
    !defined(__EMSCRIPTEN__) &&                                        \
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

/* Reserved kernel site opcodes (KernelSite::opcode). Generated
 * code may compute these runtime kernels inline and call the kernel only
 * when the inline checks fail; a generator that does not know them calls
 * the kernel.
 *   TABLE_READ: forward (cursor) -> out[len]. KernelCtx::udata points to
 *     { const double* data; int64_t size; }. When cursor >= 0 and
 *     (int64_t)cursor <= size - len, out = data[cursor, cursor + len).
 *   LOOP_BOUNDS: forward (lo, hi) -> (lo, hi). When both are integers in
 *     int32_t's range, the outputs are the inputs. */
/*   NOEXCEPT: forward and backward are noexcept (never throw, no scratch,
 *     no dynamic lengths, no state). Generated code calls
 *     site_fns[2 * site + backward](ctx) directly without jit_call_kernel.
 *   DIRECT_COMP: like NOEXCEPT, and for a kCompensated backward call with a
 *     single active input whose cell has a compensation cell, generated code
 *     passes that compensation buffer directly in ctx.scratch instead of
 *     folding through a temporary buffer.
 *   RANGED_DOT: OP_DOT (variant 0 or kDotEigen, no scratch, no state, no
 *     unit seed) of two runtime ranges: dyn_lengths 0x83 (kDynamicRange of
 *     inputs 0 and 1), dyn_extent_in 2, so input 2 + 2j is range j's lo and
 *     3 + 2j its hi. The lowering has checked both ranges and that their
 *     lengths match. The forward is dot_value(a + lo_a - 1, b + lo_b - 1,
 *     n, variant), n 0 for empty ranges. The backward adds out_adj * b[k]
 *     to a's adjoint at lo_a - 1 + k for every k, and then out_adj * a[k]
 *     to b's, each where the site's adjoint mask and a cell allow; a
 *     kCompensated call adds each term to a cell of its own as one folded
 *     term. Generated code may compute both inline. */
#define STANLI_JIT_SITE_TABLE_READ 0xFFFFu
#define STANLI_JIT_SITE_LOOP_BOUNDS 0xFFFEu
#define STANLI_JIT_SITE_NOEXCEPT 0xFFFDu
#define STANLI_JIT_SITE_DIRECT_COMP 0xFFFCu
#define STANLI_JIT_SITE_RANGED_DOT 0xFFFBu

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
 * interpreter and the JIT share. tools/ir_schema/ops.py (BLOCK_CALLOUTS)
 * lists the same ids. */
typedef enum stanli_jit_fn_id {
  STANLI_JIT_FN_BLOCK_LOG = 0,   /* stanli_jit_block_unary_fn */
  STANLI_JIT_FN_BLOCK_EXP,       /* stanli_jit_block_unary_fn */
  STANLI_JIT_FN_BLOCK_LOG1P,     /* stanli_jit_block_unary_fn */
  STANLI_JIT_FN_BLOCK_POW,       /* stanli_jit_block_binary_fn */
  STANLI_JIT_FN_BLOCK_LOG1M,     /* stanli_jit_block_unary_fn */
  STANLI_JIT_FN_BLOCK_LGAMMA,    /* stanli_jit_block_unary_fn */
  STANLI_JIT_FN_BLOCK_DIGAMMA,   /* stanli_jit_block_unary_fn */
  STANLI_JIT_FN_BLOCK_ERFC,      /* stanli_jit_block_unary_fn */
  STANLI_JIT_FN_BLOCK_LOG1P_EXP, /* stanli_jit_block_unary_fn */
  STANLI_JIT_FN_BLOCK_INV_LOGIT, /* stanli_jit_block_unary_fn */
  STANLI_JIT_FN_BLOCK_LBETA,     /* stanli_jit_block_binary_fn */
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

#ifdef __cplusplus
}
#endif

#endif
