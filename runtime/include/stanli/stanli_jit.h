/* The C ABI between the stanli runtime and the native code generator
 * (rust/stanli_jit). Valid C11 and C++20; it names no C++ type.
 *
 * The runtime serializes one post-AD StanLIR module into an SLR1 buffer
 * (stanlir.hpp, serialize_slr1) and passes it to stanli_jit_compile, which
 * returns position-independent machine code with up to four entry points.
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

#define STANLI_JIT_ABI_VERSION 2u
/* "SLR1" read as a little-endian uint32_t. */
#define STANLI_SLR1_MAGIC 0x31524C53u
#define STANLI_SLR1_VERSION 2u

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
#define STANLI_JIT_ENTRY_COUNT 4

/* Whether to compile at all. The decision depends only on the module, never
 * on timing, so two runs of one model take the same path. */
#define STANLI_JIT_DEFAULT_MIN_OPS 2000u
#define STANLI_JIT_MAX_IR_BYTES (16u * 1024u * 1024u)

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
  uint32_t reserved;
} stanli_jit_frame_offsets;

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
  STANLI_JIT_FN_COUNT
} stanli_jit_fn_id;

/* Runs a kernel (`ctx` is a KernelCtx*, `fn` a void (*)(KernelCtx&)). */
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
typedef double (*stanli_jit_table_value_fn)(uint32_t opcode, double x);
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
typedef double (*stanli_jit_special_value_fn)(uint32_t id, double a, double b,
                                              double c);
/* Adds the partials times `seed` into adj[0..2] (operand order). */
typedef void (*stanli_jit_special_pullback_fn)(uint32_t id, double a, double b,
                                               double c, double y, double seed,
                                               double* adj);
/* kind: 0 print, 1 reject, 2 fatal error. values[k] points at operand k's
 * n_values elements. Returns 0 (print) or 1 with the exception stored. */
typedef int32_t (*stanli_jit_message_spec_fn)(stanli_jit_frame* frame,
                                              int32_t kind, uint32_t message,
                                              uint32_t n_values,
                                              const double* const* values);
typedef double (*stanli_jit_binary_fn)(double x, double y);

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
