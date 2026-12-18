/* The C ABI between the stanli runtime and the code that its JIT
 * (runtime/src/jit_microjit.hpp) generates. Valid C11 and C++20; it names
 * no C++ type.
 *
 * The JIT compiles one post-AD StanLIR module into machine code with up to
 * five entry points. Every entry takes one stanli_jit_frame, the runtime's
 * per-activation IrFrame, and reaches its fields through the offsets of a
 * stanli_jit_frame_offsets (make_frame_offsets), so the code generator
 * never hardcodes C++ layout.
 *
 * Errors never unwind through generated code. An entry returns
 * STANLI_JIT_OK (0) or STANLI_JIT_ERR_RUNTIME (1); on 1 the runtime callout
 * that failed has stored the C++ exception in the frame, and the runtime
 * rethrows it after the entry returns. */
#ifndef STANLI_JIT_H
#define STANLI_JIT_H

#include <stddef.h>
#include <stdint.h>

/* STANLI_HAS_JIT: the build has the native JIT. CMake defines it with
 * STANLI_ENABLE_JIT. A build that cannot choose by architecture (the CRAN
 * package, whose Makevars cannot branch on it portably) defines
 * STANLI_JIT_IF_SUPPORTED instead, and this header then turns the JIT on
 * for the hosts whose executable memory libs/microjit/src/exec.cpp can map:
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

/* What an entry point returns. */
#define STANLI_JIT_OK 0
#define STANLI_JIT_ERR_RUNTIME 1

/* The entry points of one compiled module. */
#define STANLI_JIT_ENTRY_FWD 0
#define STANLI_JIT_ENTRY_BWD 1
#define STANLI_JIT_ENTRY_WRITE_ARRAY 2
#define STANLI_JIT_ENTRY_JVP 3
/* The Jacobian of the AD pair in entries FWD and BWD, compiled when the
 * runner asks for it (JitEntries::jacobian). */
#define STANLI_JIT_ENTRY_JACOBIAN 4
#define STANLI_JIT_ENTRY_COUNT 5
/* The entries that each run one function of the module: FWD through JVP. */
#define STANLI_JIT_FUNCTION_ENTRY_COUNT 4

/* Whether to compile at all. The decision depends only on the module, never
 * on timing, so two runs of one model take the same path. */
#define STANLI_JIT_DEFAULT_MIN_OPS 2000u
#define STANLI_JIT_MAX_IR_BYTES (16u * 1024u * 1024u)

/* The runtime's per-activation frame (stanli::ir::IrFrame). Opaque here. */
typedef struct stanli_jit_frame stanli_jit_frame;

/* A generated entry: STANLI_JIT_OK, or STANLI_JIT_ERR_RUNTIME with the
 * exception stored in the frame. */
typedef int32_t (*stanli_jit_entry)(stanli_jit_frame* frame);

/* Byte offsets of the IrFrame fields that generated code reads or writes,
 * and of the KernelCtx fields it fills before a kernel call, from the
 * compiled runtime (make_frame_offsets); every field is a uint32_t, so the
 * struct has no padding. */
typedef struct stanli_jit_frame_offsets {
  uint32_t frame_size;
  uint32_t vals;
  uint32_t n_vals;
  uint32_t adj;
  uint32_t n_adj;
  uint32_t data;
  uint32_t pool;
  uint32_t tape_f64;
  uint32_t tape_f64_top;
  uint32_t tape_f64_cap;
  uint32_t tape_f64_cursor;
  uint32_t tape_bits;
  uint32_t tape_bit_top;
  uint32_t tape_bit_cap;
  uint32_t tape_bit_cursor;
  uint32_t tape_trips;
  uint32_t tape_trip_top;
  uint32_t tape_trip_cap;
  uint32_t tape_trip_cursor;
  uint32_t ctxs;
  uint32_t n_ctxs;
  uint32_t fns;
  uint32_t site_fns;
  uint32_t eval_state;
  uint32_t lp;
  uint32_t lp_adj;
  uint32_t mode;
  uint32_t reverse_ready;
  uint32_t multi_sweep;
  uint32_t states; /* KernelState* per site */
  uint32_t module; /* const stanli::ir::Module*, for message templates */
  uint32_t ctx_size;
  uint32_t ctx_in;
  uint32_t ctx_n_in;
  uint32_t ctx_out;
  uint32_t ctx_variant;
  uint32_t ctx_scratch;
  uint32_t ctx_idata;
  uint32_t ctx_n_idata;
  uint32_t ctx_udata;
  uint32_t ctx_eval_state;
  uint32_t ctx_state; /* KernelCtx::state */
  uint32_t ctx_out2;
  uint32_t ctx_in_adj;
  uint32_t ctx_out_adj;
  uint32_t ctx_out_adj_vec;
  uint32_t ctx_out2_adj;
  uint32_t ctx_unit_seed;
  uint32_t desc_size;         /* sizeof(Desc): {double* data; int64_t len;} */
  uint32_t scratch_alignment; /* in doubles */
  uint32_t ctx_bound; /* uint64_t: functions whose bound contexts are filled */
  uint32_t lp_comp;   /* double: compensation of kCompensated TargetAdds */
} stanli_jit_frame_offsets;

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

/* Runtime callouts. IrFrame::fns points to a table of STANLI_JIT_FN_COUNT
 * function pointers in this order; stanli_jit_default_fns() returns the
 * runtime's own table. None of them throws. */
typedef enum stanli_jit_fn_id {
  STANLI_JIT_FN_CALL_KERNEL = 0, /* stanli_jit_call_kernel_fn */
  STANLI_JIT_FN_TAPE_GROW = 1,   /* stanli_jit_tape_grow_fn */
  STANLI_JIT_FN_REJECT = 2,      /* stanli_jit_message_fn */
  STANLI_JIT_FN_DIV_ZERO = 3,    /* stanli_jit_div_zero_fn */
  STANLI_JIT_FN_INDEX_ERR = 4,   /* stanli_jit_index_err_fn */
  /* stanli_jit_unary_fn, except POW (stanli_jit_binary_fn) */
  STANLI_JIT_FN_EXP,
  STANLI_JIT_FN_LOG,
  STANLI_JIT_FN_LOG1P,
  STANLI_JIT_FN_EXPM1,
  STANLI_JIT_FN_SIN,
  STANLI_JIT_FN_COS,
  STANLI_JIT_FN_TAN,
  STANLI_JIT_FN_POW,
  STANLI_JIT_FN_LGAMMA,
  STANLI_JIT_FN_ERF,
  STANLI_JIT_FN_ERFC,
  STANLI_JIT_FN_FLOOR,
  STANLI_JIT_FN_CEIL,
  STANLI_JIT_FN_TRUNC,
  STANLI_JIT_FN_ROUND,
  STANLI_JIT_FN_TANH,
  STANLI_JIT_FN_SINH,
  STANLI_JIT_FN_COSH,
  STANLI_JIT_FN_ATAN,
  STANLI_JIT_FN_ASIN,
  STANLI_JIT_FN_ACOS,
  /* Log1m, LogSumExp, LogDiffExp, MultiplyLog, LogMix: values and partials
   * through Stan Math, selected by stanli_jit_special_id. */
  STANLI_JIT_FN_SPECIAL_VALUE,    /* stanli_jit_special_value_fn */
  STANLI_JIT_FN_SPECIAL_PULLBACK, /* stanli_jit_special_pullback_fn */
  /* Reject/FatalError/Print of a message with a template (Module::
   * message_specs): renders the operand values the way Stan prints them. */
  STANLI_JIT_FN_MESSAGE_SPEC, /* stanli_jit_message_spec_fn */
  /* A kernel call of a site with KernelSite::dyn_lengths: applies
   * apply_dynamic_length to the context first, and on a forward zeroes the
   * output's tail past the live length. */
  STANLI_JIT_FN_CALL_KERNEL_DYN, /* stanli_jit_call_kernel_dyn_fn */
  /* The failure of OpKind::CheckIndex (Stan's 1-based index rule). */
  STANLI_JIT_FN_CHECK_INDEX, /* stanli_jit_check_index_fn */
  /* The interpreter's own unary_value, unary_pullback, binary_value and
   * binary_pullback, for ops whose bits the generator must not compute
   * differently (Stan Math functions and table rows). */
  STANLI_JIT_FN_UNARY_VALUE,     /* stanli_jit_unary_value_fn */
  STANLI_JIT_FN_UNARY_PULLBACK,  /* stanli_jit_unary_pullback_fn */
  STANLI_JIT_FN_BINARY_VALUE,    /* stanli_jit_binary_value_fn */
  STANLI_JIT_FN_BINARY_PULLBACK, /* stanli_jit_binary_pullback_fn */
  /* OpKind::DotRun's value and one side of its pullback (AdjMode::DotRule):
   * the interpreter's dot_value and dot_pullback. */
  STANLI_JIT_FN_DOT_VALUE,    /* stanli_jit_dot_value_fn */
  STANLI_JIT_FN_DOT_PULLBACK, /* stanli_jit_dot_pullback_fn */
  /* Bulk moves over long unpromoted values, which the interpreter makes
   * element by element with the same results. */
  STANLI_JIT_FN_BULK_ZERO,    /* stanli_jit_bulk_zero_fn */
  STANLI_JIT_FN_BULK_COPY,    /* stanli_jit_bulk_copy_fn */
  STANLI_JIT_FN_BULK_FILL,    /* stanli_jit_bulk_fill_fn */
  STANLI_JIT_FN_BULK_ADD_ADJ, /* stanli_jit_bulk_add_adj_fn */
  /* Gather and scatter-add through an index vector, with the checks of
   * the interpreter's indices; on a bad index they stop and return its
   * position, and generated code raises the interpreter's error. */
  STANLI_JIT_FN_BULK_GATHER,      /* stanli_jit_bulk_index_fn */
  STANLI_JIT_FN_BULK_SCATTER_ADD, /* stanli_jit_bulk_index_fn */
  /* 64-lane block math callouts for FOR_BLOCK SIMD lowering. */
  STANLI_JIT_FN_BLOCK_LOG,       /* stanli_jit_block_unary_fn */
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

/* Runs a kernel (`ctx` is a KernelCtx*, `fn` a void (*)(KernelCtx&)). A
 * kernel reads and writes memory only through `ctx`: the call never changes
 * the frame's tapes, and on failure it stores the exception in the frame. */
typedef int32_t (*stanli_jit_call_kernel_fn)(void* ctx, const void* fn,
                                             stanli_jit_frame* frame);
/* Grows tape stack `which` (0 f64, 1 bits, 2 trips) to hold `need` items. */
typedef int32_t (*stanli_jit_tape_grow_fn)(stanli_jit_frame* frame,
                                           int32_t which, int64_t need);
/* Reject (stores a std::domain_error, returns 1) a message of `len` bytes. */
typedef int32_t (*stanli_jit_message_fn)(stanli_jit_frame* frame,
                                         const char* text, size_t len);
/* Stores the error of an integer division by zero; returns 1. */
typedef int32_t (*stanli_jit_div_zero_fn)(stanli_jit_frame* frame);
/* Stores an index-out-of-range error for 0-based `index` into `size`
 * elements; returns 1. */
typedef int32_t (*stanli_jit_index_err_fn)(stanli_jit_frame* frame,
                                           int64_t index, int64_t size);
typedef double (*stanli_jit_unary_fn)(double x);
typedef enum stanli_jit_special_id {
  STANLI_JIT_SPECIAL_LOG1M = 0,
  STANLI_JIT_SPECIAL_LOG_SUM_EXP = 1,
  STANLI_JIT_SPECIAL_LOG_DIFF_EXP = 2,
  STANLI_JIT_SPECIAL_MULTIPLY_LOG = 3,
  STANLI_JIT_SPECIAL_LOG_MIX = 4
} stanli_jit_special_id;
typedef int32_t (*stanli_jit_special_value_fn)(stanli_jit_frame* frame,
                                               uint32_t id, double a, double b,
                                               double c, double* y);
/* Adds the partials times `seed` into adj[0..2] (operand order). */
typedef void (*stanli_jit_special_pullback_fn)(uint32_t id, double a, double b,
                                               double c, double y, double seed,
                                               double* adj);
/* Reject, FatalError or Print (kind 0 print, 1 reject, 2 fatal error) of
 * message `message`, with operand k's lens[k] values at values[k]: the text
 * and the exception class are the interpreter's, with or without a
 * template (Module::message_specs). Returns 0 (print) or 1 with the
 * exception stored. */
typedef int32_t (*stanli_jit_message_spec_fn)(stanli_jit_frame* frame,
                                              int32_t kind, uint32_t message,
                                              uint32_t n_values,
                                              const double* const* values,
                                              const int64_t* lens);
/* `dyn`: bits 0..7 KernelSite::dyn_lengths, bits 8..15 dyn_extent_in,
 * bit 16 set for a forward call. */
typedef int32_t (*stanli_jit_call_kernel_dyn_fn)(void* ctx, const void* fn,
                                                 stanli_jit_frame* frame,
                                                 uint32_t dyn,
                                                 int64_t capacity);
/* Stores the error of CheckIndex for index `raw` against `size` (`sub` is
 * the op's sub: a message index plus one, or 0); returns 1. */
typedef int32_t (*stanli_jit_check_index_fn)(stanli_jit_frame* frame,
                                             double raw, int64_t size,
                                             uint32_t sub);
/* `op` is UnaryOp in bits 0..15 and the op's table opcode in 16..31 (the
 * AdjAccum aux encoding). */
typedef int32_t (*stanli_jit_unary_value_fn)(stanli_jit_frame* frame,
                                             uint32_t op, double x, double* y);
typedef double (*stanli_jit_unary_pullback_fn)(uint32_t op, double x, double y,
                                               double seed, double acc);
typedef int32_t (*stanli_jit_binary_value_fn)(stanli_jit_frame* frame,
                                              uint32_t op, double a, double b,
                                              double* y);
/* Adds the partials into adj[0] and adj[1]. */
typedef void (*stanli_jit_binary_pullback_fn)(uint32_t op, uint32_t law,
                                              double a, double b, double y,
                                              double seed, double* adj);
typedef double (*stanli_jit_binary_fn)(double x, double y);
/* OP_DOT's value for a[0, n) and b[0, n) and its variant. */
typedef double (*stanli_jit_dot_value_fn)(const double* a, const double* b,
                                          int64_t n, uint32_t variant);
/* adj[k] += 0.0 + seed * x[k] for k in [0, n). */
typedef void (*stanli_jit_dot_pullback_fn)(double* adj, const double* x,
                                           int64_t n, double seed);
/* dst[k] = +0.0 for k in [0, n). */
typedef void (*stanli_jit_bulk_zero_fn)(double* dst, int64_t n);
/* dst[k] = src[k] for k in [0, n); the ranges do not overlap. */
typedef void (*stanli_jit_bulk_copy_fn)(double* dst, const double* src,
                                        int64_t n);
/* dst[k] = val for k in [0, n). */
typedef void (*stanli_jit_bulk_fill_fn)(double* dst, double val, int64_t n);
/* dst[k] += src[k] for k in [0, n); the ranges do not overlap. */
typedef void (*stanli_jit_bulk_add_adj_fn)(double* dst, const double* src,
                                           int64_t n);
/* For k in [0, n) in order, with i = idx[k] an integer in [0, size):
 * BULK_GATHER sets dst[k] = src[i] (src holds size elements) and
 * BULK_SCATTER_ADD adds dst[i] += src[k] (dst holds size elements).
 * Returns n, or the first k whose idx[k] is not such an integer, after
 * doing elements [0, k). No two of the ranges overlap. */
typedef int64_t (*stanli_jit_bulk_index_fn)(double* dst, const double* src,
                                            int64_t size, const double* idx,
                                            int64_t n);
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
