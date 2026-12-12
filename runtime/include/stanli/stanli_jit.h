/* The C ABI between the stanli runtime and the native code generator
 * (rust/stanli_jit). Valid C11 and C++20; it names no C++ type.
 *
 * The runtime serializes one post-AD StanLIR module into an SLR1 buffer
 * (stanlir.hpp, serialize_slr1) and passes it to stanli_jit_compile, which
 * returns position-independent machine code with up to five entry points.
 * Every entry takes one stanli_jit_frame, the runtime's per-activation
 * IrFrame. The frame's field offsets travel in the SLR1 header as a
 * stanli_jit_frame_offsets, so the generator never hardcodes C++ layout.
 *
 * Errors never unwind through generated code. An entry returns
 * STANLI_JIT_OK (0) or STANLI_JIT_ERR_RUNTIME (1); on 1 the runtime callout
 * that failed has stored the C++ exception in the frame, and the runtime
 * rethrows it after the entry returns. */
#ifndef STANLI_JIT_H
#define STANLI_JIT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STANLI_JIT_ABI_VERSION 7u
/* "SLR1" read as a little-endian uint32_t. */
#define STANLI_SLR1_MAGIC 0x31524C53u
#define STANLI_SLR1_VERSION 4u

/* Reserved kernel site opcodes (the SLR1 site record's opcode). Generated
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
 *     folding through a temporary buffer. */
#define STANLI_JIT_SITE_TABLE_READ 0xFFFFu
#define STANLI_JIT_SITE_LOOP_BOUNDS 0xFFFEu
#define STANLI_JIT_SITE_NOEXCEPT 0xFFFDu
#define STANLI_JIT_SITE_DIRECT_COMP 0xFFFCu

/* stanli_jit_options.flags */
#define STANLI_JIT_FLAG_FAST_MODE (1u << 0)
#define STANLI_JIT_FLAG_VECTORIZE (1u << 1)
#define STANLI_JIT_FLAG_VERIFY_IR (1u << 2)

/* Status codes. An entry point returns only OK or ERR_RUNTIME. */
#define STANLI_JIT_OK 0
#define STANLI_JIT_ERR_RUNTIME 1
#define STANLI_JIT_ERR_BAD_ABI 2
#define STANLI_JIT_ERR_BAD_IR 3
#define STANLI_JIT_ERR_TOO_LARGE 4
#define STANLI_JIT_ERR_RELOC 5
#define STANLI_JIT_ERR_UNSUPPORTED 6
#define STANLI_JIT_ERR_INTERNAL 7

/* Indices of stanli_jit_code.entry_offset. */
#define STANLI_JIT_ENTRY_FWD 0
#define STANLI_JIT_ENTRY_BWD 1
#define STANLI_JIT_ENTRY_WRITE_ARRAY 2
#define STANLI_JIT_ENTRY_JVP 3
/* ABI 3: the Jacobian of the AD pair in entries FWD and BWD
 * (stanli_jit_jacobian_fn), compiled when the SLR1 buffer asks for it. */
#define STANLI_JIT_ENTRY_JACOBIAN 4
#define STANLI_JIT_ENTRY_COUNT 5
/* The functions that the SLR1 header names: entries FWD through JVP. */
#define STANLI_SLR1_ENTRY_COUNT 4

/* Whether to compile at all. The decision depends only on the module, never
 * on timing, so two runs of one model take the same path. */
#define STANLI_JIT_DEFAULT_MIN_OPS 2000u
#define STANLI_JIT_MAX_IR_BYTES (16u * 1024u * 1024u)

/* Numbers of the StanLIR program that the runtime and the generator must
 * agree on. The runtime defines its constants from these, and the generator
 * reads this header when it is built (rust/stanli_jit/src/header.rs), so
 * neither holds a copy.
 *   OP_COMPENSATED: the Op::flags bit kCompensated. */
#define STANLI_SLR1_OP_COMPENSATED (1u << 5)

typedef struct stanli_jit_options {
  uint32_t abi_version; /* STANLI_JIT_ABI_VERSION */
  uint32_t flags;       /* STANLI_JIT_FLAG_* */
  uint32_t opt_level;   /* 0 = none, 1 = speed, 2 = speed and size */
  uint32_t reserved;    /* zero */
} stanli_jit_options;

typedef struct stanli_jit_policy {
  uint64_t min_ops;      /* compile modules of at least this many ops */
  uint64_t max_ir_bytes; /* never compile an SLR1 buffer larger than this */
  /* Nonzero: the developer switches are read once per process, not per
   * evaluation, so a switch cannot change the path mid-run. */
  int32_t deterministic_switch_eval;
  int32_t force_interp; /* nonzero: always use the interpreter */
} stanli_jit_policy;

/* Machine code from one compile. `code` holds every entry; entry k starts at
 * code + entry_offset[k] for k < n_entries. `unwind` is the platform unwind
 * table for the code (may be empty). Release with stanli_jit_code_free. */
typedef struct stanli_jit_code {
  uint8_t* code;
  size_t code_len;
  uint32_t n_entries;
  uint32_t reserved;
  uint64_t entry_offset[STANLI_JIT_ENTRY_COUNT];
  uint8_t* unwind;
  size_t unwind_len;
} stanli_jit_code;

/* The runtime's per-activation frame (stanli::ir::IrFrame). Opaque here. */
typedef struct stanli_jit_frame stanli_jit_frame;

/* A generated entry: STANLI_JIT_OK, or STANLI_JIT_ERR_RUNTIME with the
 * exception stored in the frame. */
typedef int32_t (*stanli_jit_entry)(stanli_jit_frame* frame);

/* Byte offsets of the IrFrame fields that generated code reads or writes,
 * and of the KernelCtx fields it fills before a kernel call. Written into
 * the SLR1 header from the compiled runtime; every field is a uint32_t, so
 * the struct has no padding. */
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
  uint32_t states; /* KernelState* per site (ABI 2) */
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
  uint32_t ctx_state; /* KernelCtx::state (ABI 2) */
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
  STANLI_JIT_FN_PRINT = 3,       /* stanli_jit_message_fn */
  STANLI_JIT_FN_DIV_ZERO = 4,    /* stanli_jit_div_zero_fn */
  STANLI_JIT_FN_INDEX_ERR = 5,   /* stanli_jit_index_err_fn */
  /* stanli_jit_unary_fn, except POW (stanli_jit_binary_fn) */
  STANLI_JIT_FN_EXP,
  STANLI_JIT_FN_LOG,
  STANLI_JIT_FN_LOG1P,
  STANLI_JIT_FN_EXPM1,
  STANLI_JIT_FN_SIN,
  STANLI_JIT_FN_COS,
  STANLI_JIT_FN_TAN,
  STANLI_JIT_FN_SQRT,
  STANLI_JIT_FN_POW,
  STANLI_JIT_FN_LGAMMA,
  STANLI_JIT_FN_ERF,
  STANLI_JIT_FN_ERFC,
  STANLI_JIT_FN_FLOOR,
  STANLI_JIT_FN_CEIL,
  STANLI_JIT_FN_TRUNC,
  STANLI_JIT_FN_ROUND,
  STANLI_JIT_FN_FABS,
  STANLI_JIT_FN_TANH,
  STANLI_JIT_FN_SINH,
  STANLI_JIT_FN_COSH,
  STANLI_JIT_FN_ATAN,
  STANLI_JIT_FN_ASIN,
  STANLI_JIT_FN_ACOS,
  /* ABI 2. UnaryOp::Table: the value and pullback of a row of
   * STANLI_SCALAR_UNARY_LIST, selected by its graph opcode. */
  STANLI_JIT_FN_TABLE_VALUE,    /* stanli_jit_table_value_fn */
  STANLI_JIT_FN_TABLE_PULLBACK, /* stanli_jit_table_pullback_fn */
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
  /* 64-lane block math callouts for FOR_BLOCK SIMD lowering (ABI 6-7). */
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
/* Reject (stores a std::domain_error, returns 1) or print (appends to the
 * frame's print sink, returns 0) a message of `len` bytes. */
typedef int32_t (*stanli_jit_message_fn)(stanli_jit_frame* frame,
                                         const char* text, size_t len);
/* Stores the error of an integer division by zero; returns 1. */
typedef int32_t (*stanli_jit_div_zero_fn)(stanli_jit_frame* frame);
/* Stores an index-out-of-range error for 0-based `index` into `size`
 * elements; returns 1. */
typedef int32_t (*stanli_jit_index_err_fn)(stanli_jit_frame* frame,
                                           int64_t index, int64_t size);
typedef double (*stanli_jit_unary_fn)(double x);
/* Value callouts that may fail return 0 with the result in *y, or 1 with
 * the exception stored in the frame (the interpreter's throw). */
typedef int32_t (*stanli_jit_table_value_fn)(stanli_jit_frame* frame,
                                             uint32_t opcode, double x,
                                             double* y);
/* Returns acc plus the row's pullback (acc unchanged for a disconnected
 * row; NaN where the row assigns NaN). */
typedef double (*stanli_jit_table_pullback_fn)(uint32_t opcode, double x,
                                               double y, double seed,
                                               double acc);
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
/* 64-lane block math callouts (ABI 6): out[k] = f(in[k]) or f(a[k], b[k]) for
 * k in [0, nb). None of them throws. */
typedef void (*stanli_jit_block_unary_fn)(const double* in, double* out,
                                          int32_t nb);
typedef void (*stanli_jit_block_binary_fn)(const double* a, const double* b,
                                           double* out, int32_t nb);

/* Compiles an SLR1 buffer. Returns a STANLI_JIT_* status and writes a
 * NUL-terminated message into err (when err_len > 0) on failure. */
int32_t stanli_jit_compile(const uint8_t* slr, size_t slr_len,
                           const stanli_jit_options* opt, stanli_jit_code* out,
                           char* err, size_t err_len);
void stanli_jit_code_free(stanli_jit_code* code);
const char* stanli_jit_version(void);

#ifdef __cplusplus
}
#endif

#endif
