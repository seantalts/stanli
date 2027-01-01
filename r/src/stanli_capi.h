/* stanli C ABI: the versioned boundary language bindings speak to.
 * Exception-free; every entry returns an error code or null on failure and
 * writes a message into the caller's buffer. One stanli_model per (model,
 * data) pair.
 *
 * Threads. Different stanli_model handles are independent: calls on
 * different handles may run at the same time on different threads,
 * construction and compilation included (the embedded compiler runs one
 * compilation at a time by itself). One handle is NOT safe for concurrent
 * use. A call that evaluates the model (stanli_grad, stanli_log_prob_batch,
 * stanli_hessian, stanli_constrain, stanli_wa_row, stanli_wa_seed,
 * stanli_unconstrain_inits, the samplers, optimize, stanli_laplace_whiten and
 * the other algorithms) uses the handle's own executors and its stanli_wa_seed
 * stream, so at most one such call may run on a handle at a time, and none
 * while stanli_model_free runs. Calls that only read what construction fixed
 * (counts, names, variables, layouts, messages, stanli_resume_size,
 * stanli_model_has_print) may run at any time while the handle lives. A
 * call's callbacks (progress, poll, log) run on the calling thread during the
 * call and must not evaluate the same handle. A sampling call runs its chains
 * on threads of its own; that is internal to the call. To evaluate one model on
 * several threads at once, build one handle per thread, or use the BridgeStan
 * facade, whose handles lend each call an executor of its own.
 *
 * Indexed accessors (name i of n, message i of n, ...) answer an index
 * outside [0, n) with null for a string, 0 for a count or dimension, -1 for
 * a size, and STANLI_COMPILER_MESSAGE_NONE for a message kind. */
#ifndef STANLI_CAPI_H
#define STANLI_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct stanli_model stanli_model;

/* The layout version of this ABI. Bump it whenever an existing struct
 * gains, loses or reorders a field, or an existing function changes
 * signature or is removed. Adding a NEW function does not need a bump: a
 * binding that does not know about it never looks it up, and one that does gets
 * a named dlsym failure rather than a misread.
 *
 * This exists because the Python wheel ships its library inside the
 * package while the R package downloads one -- so on R, the binding and
 * the runtime are separately versioned artifacts and can drift. Reading
 * an opts struct at the wrong offsets is silent: sampling would succeed
 * from the wrong seed with the wrong step size. A binding must compare
 * this against the value it was compiled against before calling
 * anything, and refuse on a mismatch. */
#define STANLI_ABI_VERSION 11
int stanli_abi_version(void);

/* 1 if this build embeds stanc3, else 0. */
int stanli_has_embedded_stanc(void);

/* Model construction options. Call stanli_model_opts_init before setting
 * fields: struct_size sizeof(stanli_model_opts), seed 1, threads_per_chain
 * STANLI_THREADS_PER_CHAIN_AUTO, execution_report 0, parallel_write_array
 * STANLI_PARALLEL_WA_AUTO, parallel_blas 0.
 *
 * seed is the model-construction seed: RNG calls in transformed data draw from
 * create_rng(seed, 0) once, when the model is built, exactly as CmdStan's
 * generated constructor does, so the same seed reproduces the same transformed
 * data. Generated-quantities draws are separate; see stanli_wa_seed.
 *
 * threads_per_chain is STANLI_THREADS_PER_CHAIN_AUTO (0, the default) or
 * positive; >1 requires stanli_thread_safe(). Eligible reduce_sum calls
 * compile to parallel loops over fixed chunks, with a persistent worker team
 * owned by this handle. Sampling clones get their own teams. One thread runs
 * the same reduce_sum chunks serially (bit-identical across all thread
 * counts). Ineligible calls stay serial.
 *
 * Automatic loop outlining (OP_PAR_FOR, both plain and data-segmented) is
 * enabled for STANLI_THREADS_PER_CHAIN_AUTO and threads_per_chain > 1, and
 * skipped when threads_per_chain is explicitly pinned to 1 so loops run
 * inline without child-program compilation or chunk copy/merge overhead.
 * Draws are bit-identical across AUTO and all threads_per_chain > 1; pinned
 * threads_per_chain == 1 agrees to floating-point tolerance on log density
 * and gradients (sampling the same posterior, though chaotic NUTS
 * trajectories can diverge).
 *
 * STANLI_THREADS_PER_CHAIN_AUTO builds with loop outlining enabled and a
 * single thread. Then stanli_sample gives each chain spare threads only when
 * all of these hold: the build has threads, the model has a long log_prob loop
 * that stanli split into fixed chunks, STAN_NUM_THREADS is not set in the
 * environment, and the chains that run at once (with those of other sampling
 * calls in the process) are fewer than the performance cores, which on Linux
 * also count the CPU mask and the cgroup CPU quota. Each chain then gets at
 * most performance cores / chains running at once (and at most 8) threads,
 * which only those loops use, and a loop uses them only after its first timed
 * runs on the chain's own thread take at least 50 microseconds. The chunks do
 * not depend on the number of threads, so AUTO draws are the same bits whether
 * spare threads are used or not. Set 1 to keep every chain on one thread and
 * skip automatic loop outlining.
 *
 * execution_report 1 emits the execution manifest, then the host's
 * write_array selection, through the diagnostic sink while the model is
 * built.
 *
 * parallel_write_array says where write_array is lowered while the model is
 * built: AUTO on a second thread when the build has threads and the model has
 * enough to lower on both sides, OFF on the calling thread after log_prob,
 * FORCE on a second thread whenever the build has threads. Results are the
 * same either way.
 *
 * parallel_blas 1 lets this model's accelerated dense operations (in a macOS
 * build with STANLI_ACCELERATE, on macOS 15 or later) use Accelerate's own
 * threads while the chains that run in parallel leave cores free: twice the
 * number of parallel chains at most the number of performance cores. A
 * single gradient outside a sampler counts as one chain. Results can then
 * differ from those with it off by rounding: in our tests the threaded
 * matrix products, symmetric products, Cholesky factorization and inverse
 * from a Cholesky factor did, by up to about 6e-15 times the largest entry
 * of the result. Whether a call uses threads depends on how many chains
 * run in parallel, so results can also change with that number. 0, the
 * default, runs every such operation on the calling thread alone, with the
 * same result in every run. Accepted everywhere; it does nothing where no
 * operation is accelerated. */
typedef enum {
  STANLI_PARALLEL_WA_AUTO = 0,
  STANLI_PARALLEL_WA_OFF = 1,
  STANLI_PARALLEL_WA_FORCE = 2
} stanli_parallel_wa;
#define STANLI_THREADS_PER_CHAIN_AUTO 0
typedef struct {
  size_t struct_size;
  uint32_t seed;
  int threads_per_chain;
  int execution_report;
  int parallel_write_array; /* a stanli_parallel_wa */
  int parallel_blas;
} stanli_model_opts;
void stanli_model_opts_init(stanli_model_opts* o);

/* Unified callback table passed to long-running algorithms. Call
 * stanli_run_callbacks_init before setting fields. Any unused callback pointer
 * may be null.
 *
 * poll: asked on the calling thread about every 100 ms; nonzero stops the run
 *   and sets *interrupted = 1 when interrupted is non-null.
 * progress: completed NUTS/WALNUTS transitions selected by refresh (on calling
 *   thread).
 * log: service log lines (level 0 info, 1 warning, 2 error; on calling thread).
 * draw: per-stored-draw streaming callback for NUTS (may run on worker thread).
 * step: per-transition callback for single-chain WALNUTS.
 * path: per-L-BFGS-iterate callback for Pathfinder.
 * interrupted: optional out-flag set to 1 when poll stops the run, else 0. */
typedef int (*stanli_sample_poll_cb)(void* user);
typedef void (*stanli_sample_progress_cb)(int32_t chain_id, int64_t iteration,
                                          int64_t total, int32_t warmup,
                                          int64_t n_divergent,
                                          int64_t n_max_treedepth, void* user);
typedef void (*stanli_log_cb)(int32_t level, const char* text, void* user);
typedef void (*stanli_sample_draw_cb)(int32_t chain_index, int64_t stored_index,
                                      const double* q, const double* stats,
                                      const double* wa_values, int64_t n_wa,
                                      const char* wa_error, void* user);
typedef void (*stanli_draw_cb)(int32_t i, int32_t warmup, void* user);
typedef void (*stanli_path_cb)(int32_t iter, double lp, void* user);

typedef struct {
  size_t struct_size;
  stanli_sample_poll_cb poll;
  void* poll_user;
  stanli_sample_progress_cb progress;
  void* progress_user;
  stanli_log_cb log;
  void* log_user;
  stanli_sample_draw_cb draw;
  void* draw_user;
  stanli_draw_cb step;
  void* step_user;
  stanli_path_cb path;
  void* path_user;
  int* interrupted;
} stanli_run_callbacks;
void stanli_run_callbacks_init(stanli_run_callbacks* cb);

/* Compile stanli portable MIR (the STANLI6 text that stanli-compile, the
 * embedded compiler, stanli_compile_stan and the JavaScript compiler write)
 * against JSON data (CmdStan conventions). Any other text, including stock
 * stanc's --debug-optimized-mir S-expressions, fails with a message that
 * names those compilers. Returns null on failure with a message in err. A null
 * opts means the defaults. Construction cannot be interrupted: it takes no poll
 * callback, and a large model can take seconds or more to prepare. */
stanli_model* stanli_model_new_with_opts(const char* mir_text,
                                         const char* data_json,
                                         const stanli_model_opts* opts,
                                         char* err, size_t err_len);

/* Like stanli_model_new_with_opts but takes Stan source code directly,
 * compiled by the embedded stanc3 (in-process; no subprocess). `filename`
 * names the source file in compiler messages (null: default label). The
 * compiler's messages are kept on the model; see
 * stanli_model_n_compiler_messages. Fails with a message if this build does
 * not embed stanc. */
stanli_model* stanli_model_new_from_stan(const char* stan_code,
                                         const char* filename,
                                         const char* data_json,
                                         const stanli_model_opts* opts,
                                         char* err, size_t err_len);

/* What the compiler says besides the MIR: a warning from stanc3. Value 1
 * was a notice that O1 had been skipped; no release after 0.30.1 reports
 * it. */
typedef enum {
  STANLI_COMPILER_MESSAGE_NONE = -1, /* the index was out of range */
  STANLI_COMPILER_WARNING = 0
} stanli_compiler_message_kind;

/* One compilation of Stan source, with the source file named in compiler
 * messages (null: the compiler's default label). When `model_only` is nonzero,
 * the compiler may remove functions unreachable from the model blocks (which
 * standalone functions would need). Directories in include_paths are searched
 * in order for #include directives. A failure of any kind is reported through
 * stanli_compilation_error; the result is null only when out of memory. Free
 * with stanli_compilation_free. */
typedef struct stanli_compilation stanli_compilation;
stanli_compilation* stanli_compile_stan(const char* stan_code,
                                        const char* filename,
                                        const char* const* include_paths,
                                        size_t include_path_count,
                                        int model_only);
/* The MIR, or null when compilation failed. */
const char* stanli_compilation_mir(const stanli_compilation* c);
/* The error, or null when compilation succeeded. */
const char* stanli_compilation_error(const stanli_compilation* c);
/* Message i, for 0 <= i < stanli_compilation_n_messages(c). */
int64_t stanli_compilation_n_messages(const stanli_compilation* c);
stanli_compiler_message_kind stanli_compilation_message_kind(
    const stanli_compilation* c, int64_t i);
const char* stanli_compilation_message(const stanli_compilation* c, int64_t i);
void stanli_compilation_free(stanli_compilation* c);

/* The data block's declarations, read from MIR before any data, so that a
 * host can write each value the way its declaration needs. Variable i has a
 * name and a type, and each type has a kind, its extents and, for a tuple,
 * the types of its parts. A type's extents are those of the arrays around
 * it, then its own (one for a vector, two for a matrix); a tuple's are those
 * of the arrays of tuples around it, and each part's extents start after
 * them. An extent that depends on data is -1, and so is the extent of a
 * complex vector or matrix inside an array, which the MIR does not keep. A
 * constrained type has the kind it is stored as, so simplex[3] is a vector.
 * Returns null with a message in err when the MIR cannot be read. Strings are
 * owned by the result; free it with stanli_data_declarations_free. Out-of-range
 * indices return -1, STANLI_TYPE_NONE, 0 parts or null. */
typedef enum {
  STANLI_TYPE_NONE = -1,
  STANLI_TYPE_INT = 0,
  STANLI_TYPE_REAL = 1,
  STANLI_TYPE_COMPLEX = 2,
  STANLI_TYPE_VECTOR = 3,
  STANLI_TYPE_ROW_VECTOR = 4,
  STANLI_TYPE_MATRIX = 5,
  STANLI_TYPE_COMPLEX_VECTOR = 6,
  STANLI_TYPE_COMPLEX_ROW_VECTOR = 7,
  STANLI_TYPE_COMPLEX_MATRIX = 8,
  STANLI_TYPE_TUPLE = 9
} stanli_type_kind;
typedef struct stanli_data_declarations stanli_data_declarations;
stanli_data_declarations* stanli_data_declarations_new(const char* mir,
                                                       char* err,
                                                       size_t err_len);
/* The parameters block's declarations, read with the same accessors. A
 * parameter's type is the one it is stored as, so cholesky_factor_corr[3]
 * is a 3 x 3 matrix. Transformed parameters and generated quantities are
 * not included. */
stanli_data_declarations* stanli_parameter_declarations_new(const char* mir,
                                                            char* err,
                                                            size_t err_len);
void stanli_data_declarations_free(stanli_data_declarations* d);
int64_t stanli_data_declarations_n(const stanli_data_declarations* d);
const char* stanli_data_declaration_name(const stanli_data_declarations* d,
                                         int64_t i);
int64_t stanli_data_declaration_type(const stanli_data_declarations* d,
                                     int64_t i);
stanli_type_kind stanli_type_kind_of(const stanli_data_declarations* d,
                                     int64_t type);
/* The number of extents that come from arrays: all of a tuple's. */
int64_t stanli_type_n_array_dims(const stanli_data_declarations* d,
                                 int64_t type);
int64_t stanli_type_n_dims(const stanli_data_declarations* d, int64_t type);
int64_t stanli_type_dim(const stanli_data_declarations* d, int64_t type,
                        int64_t k);
int64_t stanli_type_n_parts(const stanli_data_declarations* d, int64_t type);
int64_t stanli_type_part(const stanli_data_declarations* d, int64_t type,
                         int64_t k);

/* Frees a string this library returned ownership of. */
void stanli_string_free(char* p);

/* Where the model's text output goes: print() statements, the sampler's
 * "Chain [n]" notices and warnings. By default each line is written to
 * stdout as it is emitted, from whichever thread emitted it. A host that
 * prints through its own console (R, Python) cannot do that from a sampler
 * thread, so it calls stanli_capture_messages(1) once and then collects the
 * text on its own thread with stanli_take_messages: every line emitted since
 * the last call, each followed by a newline, in emission order, or null when
 * there is none. The result is freed with stanli_string_free. Collect after
 * every call into the library, on error paths too, and periodically from a
 * long call's poll callback; nothing is dropped, but text waits until taken.
 * The setting is process-wide. */
void stanli_capture_messages(int enable);
char* stanli_take_messages(void);

/* Thread-scoped message queue for hosts that run independent calls on
 * multiple threads or share this runtime with BridgeStan. When a queue is
 * installed on the calling thread with stanli_set_thread_message_queue,
 * every print() and sampler notice emitted by that thread -- and by any
 * worker threads spawned during its call (multi-chain sampling, reduce_sum,
 * parallel loops) -- is appended to that queue instead of the process-wide
 * capture buffer, print callback, or stdout.
 *
 * stanli_set_thread_message_queue returns the previously installed queue
 * (null when none) so callers can nest scopes and restore on exit. Pass
 * null to uninstall. A queue must outlive every call that uses it (restore
 * the previous queue before freeing). stanli_message_queue_take returns all
 * queued lines since the last take, each followed by a newline, or null
 * when empty; free the result with stanli_string_free. */
typedef struct stanli_message_queue stanli_message_queue;
stanli_message_queue* stanli_message_queue_new(void);
void stanli_message_queue_free(stanli_message_queue* q);
char* stanli_message_queue_take(stanli_message_queue* q);
stanli_message_queue* stanli_set_thread_message_queue(stanli_message_queue* q);

/* Identifies this runtime binary: source revision plus the build choices
 * that change what that source produces. Callers caching artifacts beside
 * a particular library (a compiled MIR, a manifest) key them on this and
 * refuse a mismatch. Static storage; do not free. */
const char* stanli_build_id(void);

/* The data argument a BridgeStan client passes to bs_model_construct to
 * get this model from this runtime: the object in data_json (null means no
 * data) with a "__stanli" member holding stanli_build_id(), mir and name.
 * When m is non-null and whitened (stanli_model_whiten), the "__stanli"
 * manifest also carries a "whiten" object encoding the whitening transform so
 * bs_model_construct reproduces the whitened model bitwise. Pass m == NULL for
 * an unwhitened program. Returns null with a message in err when data_json is
 * not a JSON object; on success free the string with stanli_string_free. */
char* stanli_model_bridgestan_data(const stanli_model* m, const char* data_json,
                                   const char* mir, const char* name, char* err,
                                   size_t err_len);

/* 1 if the model's log_prob program (including transformed parameters and
 * transitively called user functions) contains any print() operation, else 0.
 * Excludes transformed data, generated quantities, unused user functions, and
 * string literals. */
int stanli_model_has_print(const stanli_model* m);

/* Retained native reduction count, and the reasons graph lowering kept
 * reduce_sum calls serial, one per refusal. Diagnostics cover graph
 * lowering, not calls inside opaque runtime regions. Strings are owned by
 * the model. */
int stanli_reduce_sum_count(const stanli_model* m);
int64_t stanli_n_reduce_sum_fallbacks(const stanli_model* m);
const char* stanli_reduce_sum_fallback(const stanli_model* m, int64_t i);

/* Runs of outlined parallel loops in this process since it started, for
 * tests and diagnostics; any pointer may be null. team: runs on a team.
 * serial: runs on the chain's own thread, except the runs of a loop that
 * chose to stay serial on a chain with threads_per_chain on auto. auto_probe:
 * of serial, the runs that such a chain timed before its loop chose.
 * auto_declined: choices by a loop on such a chain to stay serial. */
void stanli_parfor_dispatch_counts(int64_t* team, int64_t* serial,
                                   int64_t* auto_probe, int64_t* auto_declined);

/* The threads, counting its own, that stanli_sample gives each chain with
 * threads_per_chain on auto when `concurrent_chains` chains run at once and
 * STAN_NUM_THREADS is not set: from the performance cores that this process
 * may use, as the runtime counts them. 1 means no spare threads. For tests
 * and diagnostics. */
int stanli_auto_threads_per_chain(int concurrent_chains);

void stanli_model_free(stanli_model* m);

int64_t stanli_n_unconstrained(const stanli_model* m);

/* Starting values on the CONSTRAINED scale, turned into the n_unconstrained
 * free values the samplers and stanli_grad read.
 *
 * `inits_json` is a CmdStan-style JSON object naming parameters. When
 * `fallback_q` is null, every declared parameter must be supplied (except
 * zero-size ones). When `fallback_q` is non-null, any omitted parameter (or
 * tuple leaf in nested JSON form) copies its unconstrained coordinates from
 * `fallback_q[0..fallback_len)` and constrains lazily on first read; both
 * `fallback_len` and `out_len` must equal `stanli_n_unconstrained(m)`.
 *
 * Writes n_unconstrained doubles to `out_q` (`out_len` must equal
 * `stanli_n_unconstrained(m)`). Returns 0 on success, or nonzero with a
 * message in `err`. */
int stanli_unconstrain_inits(stanli_model* m, const char* inits_json,
                             const double* fallback_q, size_t fallback_len,
                             double* out_q, size_t out_len, char* err,
                             size_t err_len);

/* Why an evaluation failed. REJECTED is a std::domain_error, which is how
 * Stan's reject() and its argument checks refuse a point: CmdStan's samplers
 * reject the proposal and its initialization tries another point. FAILED is
 * any other error in evaluating the model, such as an index out of range;
 * CmdStan stops initialization at once on these. A FAILED evaluation from
 * fatal_error(), or from a construct that stanli cannot evaluate at run time
 * (a zero-size local that a branch on parameters left empty), also ends
 * sampling, optimization and the other algorithms with its message, as
 * fatal_error() does in Stan. INTERNAL_ERROR is a failed
 * check inside stanli itself, which is a bug worth reporting. */
typedef enum {
  STANLI_EVAL_OK = 0,
  STANLI_EVAL_REJECTED = 1,
  STANLI_EVAL_FAILED = 2,
  STANLI_EVAL_INTERNAL_ERROR = 3
} stanli_eval_status;

/* log_prob (propto=true; Jacobian included when `jacobian` is nonzero) and its
 * gradient at unconstrained q[n]. grad may be null for value-only. Returns a
 * stanli_eval_status and, unless it is STANLI_EVAL_OK, writes the evaluation's
 * message into err (when non-null) and sets *lp to -inf. err is not touched on
 * success. */
int stanli_grad(stanli_model* m, const double* q, int jacobian, double* lp,
                double* grad, char* err, size_t err_len);

/* The log density at many unconstrained points in one call, optionally on
 * several threads. Each value is the one that stanli_grad_err returns
 * without a gradient at the same point, bit for bit, whatever n_threads is.
 * (With parallel_blas on, results can still differ by rounding, as that
 * option describes.)
 *
 * q holds n_draws points of n = stanli_n_unconstrained(m) values each, one
 * after another: point d is q[d * n] to q[d * n + n - 1]. In C that is a
 * row-major n_draws x n matrix, and in R or Fortran an n x n_draws matrix
 * with one point per column. lp receives n_draws values.
 *
 * jacobian nonzero gives stanli_grad's density, with the Jacobian of the
 * parameter transforms. jacobian 0 leaves the Jacobian out, as CmdStan's
 * jacobian = false does; a model with Jacobian terms then compiles its log
 * density without them on the first call that asks, as stanli_optimize
 * does, and keeps that program for later calls.
 *
 * n_threads 1 or less evaluates every point on the calling thread. A larger
 * value uses that many threads, the calling thread among them, but never
 * more threads than points, and only one in a build without threads
 * (stanli_thread_safe() == 0). Each thread beyond the first evaluates on a
 * copy of the model's executor that the call makes and frees. When the
 * model runs loops on a team of threads_per_chain threads, each copy gets a
 * team of its own, as each sampling chain does. The call never forks.
 *
 * status may be null. Otherwise it receives n_draws stanli_eval_status
 * values, one per point. A point that fails has lp -inf. A failed point
 * does not stop the others.
 *
 * Returns STANLI_EVAL_OK when every point evaluated. Otherwise returns the
 * status of the lowest-numbered point that failed and writes that point's
 * message into err, so the answer does not depend on which thread got there
 * first. err is not touched on success. Arguments that cannot be used (a
 * null m, a negative n_draws, a null lp with n_draws > 0, a null q with
 * n_draws > 0 and n > 0, or an n_draws so large that n_draws * n doubles,
 * n_draws doubles or n_draws ints would not fit in size_t or ptrdiff_t)
 * return STANLI_EVAL_FAILED with a message and write nothing else. When the
 * call cannot evaluate at all (the model cannot compile its density without the
 * Jacobian, say), it returns that error's status with its message, and every
 * point fails with that status. n_draws 0 returns STANLI_EVAL_OK and writes
 * nothing. */
int stanli_log_prob_batch(stanli_model* m, const double* q, int64_t n_draws,
                          int jacobian, int n_threads, double* lp, int* status,
                          char* err, size_t err_len);

/* The log density of stanli_grad, its gradient, and the n_unconstrained by
 * n_unconstrained Hessian at unconstrained q[n]. The Hessian is symmetric, so
 * row- and column-major agree. `grad` may be null.
 *
 * The Hessian is Stan Math's finite_diff_hessian_auto, the routine
 * laplace_sample uses. It takes central differences of the gradient with a
 * step chosen per coordinate, so it costs 1 + 2n gradient evaluations and its
 * error is that of a finite difference. Besides the caller's buffers it needs
 * only O(n) memory: it keeps one pair of gradients at a time.
 *
 * Returns 0 when every point evaluated, or nonzero on error. A non-null
 * `callbacks` may supply `poll` (asked on the calling thread about every
 * 100 ms, and once before the first gradient) and `interrupted` (set to 1
 * when poll stopped the call, returning 0 with unspecified outputs). */
int stanli_hessian(stanli_model* m, const double* q, double* lp, double* grad,
                   double* hessian, const stanli_run_callbacks* callbacks,
                   char* err, size_t err_len);

/* EXPERIMENTAL. A new model over whitened coordinates z, with
 *     q = q_hat + P^T L^{-T} z,   (P v)[i] = v[perm[i]],
 * where q is `inner`'s unconstrained vector and L is a lower triangular
 * Cholesky factor with P Q P^T = L L^T for some precision Q (typically the
 * negative Hessian at q_hat). The new model's log density is the inner one at
 * q(z) plus the constant log|det dq/dz| = -log|det L| (with
 * stanli_model_whiten, also minus the sum of log|c[j]|), so it is a
 * density over z with the inner model's normalizing constant. The constant
 * is included with either jacobian setting. Every entry point that takes
 * the unconstrained vector (stanli_grad, stanli_hessian, the samplers,
 * stanli_optimize, ...) works on z unchanged.
 *
 * What comes OUT stays in the inner model's terms: constrained names, output
 * rows (stanli_constrain, stanli_wa_row, sampler draws) are the inner model's
 * parameters, transformed parameters and generated quantities at q(z).
 * stanli_unconstrain_inits returns the z that corresponds to the given
 * constrained values. Unconstrained inits, modes and Hessians the caller
 * passes in or reads back are in z.
 *
 * L is given in compressed sparse column form: col_ptr[n + 1], and row_idx and
 * values of length nnz. Each column must begin with its (nonzero) diagonal
 * entry, followed by strictly increasing row indices below it. perm[n] must be
 * a permutation of 0..n-1. n must equal stanli_n_unconstrained(inner).
 *
 * With k > 0, inserts the factor C = diag(c) + tril(W B^T, -1) of a
 * diagonal-plus-low-rank matrix: q = q_hat + P^T L^{-T} C^{-T} z. c has n
 * entries; b and w are n by k, row-major. With k = 0, c, b and w may be null.
 *
 * The arrays are copied. The result does not refer to `inner`, which can be
 * freed independently. Whitening an already-whitened model is refused.
 * Returns null with a message in `err` on invalid input. Free the result with
 * stanli_model_free. */
stanli_model* stanli_model_whiten(const stanli_model* inner,
                                  const double* q_hat, int64_t n,
                                  const int64_t* perm, const int64_t* col_ptr,
                                  const int64_t* row_idx, const double* values,
                                  int64_t nnz, int64_t k, const double* c,
                                  const double* b, const double* w, char* err,
                                  size_t err_len);

/* EXPERIMENTAL. Sparse LDL^T of a symmetric matrix A, given as the lower
 * triangle in compressed sparse column form (entries above the diagonal are
 * ignored). With perm null the ordering is approximate minimum degree;
 * otherwise perm[n] is used as given. With (P v)[i] = v[perm[i]]:
 *     P A P^T = L diag(d) L^T,
 * L unit lower triangular with each column's diagonal entry first. d may have
 * negative entries when A is indefinite; there is no pivoting. Returns null
 * with a message in `err` on invalid input or a zero pivot. Free with
 * stanli_sparse_factor_free. */
typedef struct stanli_sparse_factor stanli_sparse_factor;
stanli_sparse_factor* stanli_sparse_factor_new(
    int64_t n, const int64_t* col_ptr, const int64_t* row_idx,
    const double* values, const int64_t* perm, char* err, size_t err_len);
/* Entries stored in L, diagonal included. */
int64_t stanli_sparse_factor_nnz(const stanli_sparse_factor* f);
/* Number of negative d entries and the sum of log|d|, i.e. log|det A|. */
void stanli_sparse_factor_stats(const stanli_sparse_factor* f,
                                int64_t* n_negative, double* log_abs_det);
/* perm[n], col_ptr[n + 1], row_idx[nnz], values[nnz] and d[n]. */
void stanli_sparse_factor_get(const stanli_sparse_factor* f, int64_t* perm,
                              int64_t* col_ptr, int64_t* row_idx,
                              double* values, double* d);
/* For u, an n by k column-major matrix in A's own ordering, writes the
 * arguments of stanli_model_whiten (c[n], b[n * k], w[n * k]) for
 * A + u u^T, with W0 = L^{-1} P u. Returns nonzero with a message when
 * A + u u^T is not positive definite. */
int stanli_sparse_factor_lowrank(const stanli_sparse_factor* f, int64_t k,
                                 const double* u, double* c, double* b,
                                 double* w, char* err, size_t err_len);
void stanli_sparse_factor_free(stanli_sparse_factor* f);

/* EXPERIMENTAL. The Laplace whitening builder: everything that
 * stanli_model_whiten needs to whiten a model with random effects u
 * (the `latent` block of the unconstrained vector) and hyperparameters theta
 * (the rest).
 *
 * 1. From q_start, the sparsity pattern of the Hessian block over u: entries
 *    above pattern_tolerance relative to sqrt(|H_ii| |H_jj|). By default it
 *    comes from gradient differences along random groups of coordinates,
 *    checked against three random central differences; if the check fails
 *    the builder warns and uses the dense Hessian (stanli_hessian), which is
 *    also what dense_pattern asks for.
 * 2. The theta that maximizes log p(theta, u_hat(theta)) - log det(-H_uu) / 2,
 *    with u_hat from an inner L-BFGS (inner_iter iterations), H_uu from
 *    central differences along a colouring of the pattern, and theta from an
 *    outer L-BFGS (max_outer iterations) on forward differences.
 * 3. Q, the negative Hessian there (coloured, or dense with dense_hessian),
 *    without the entries below threshold relative to sqrt(Q_ii Q_jj).
 * 4. A sparse LDL^T of Q under an approximate minimum degree order. When Q
 *    is not positive definite: REPAIR_ABS replaces each eigenvalue below clip
 *    times the largest absolute eigenvalue by its absolute value, floored at
 *    that level, as a low-rank correction found by a Lanczos search;
 *    REPAIR_ABS_DENSE does the same densely; REPAIR_CLIP raises each
 *    eigenvalue below clip times the largest to that level, densely. Either
 *    way the result carries a warning.
 *
 * The random numbers of step 1 come from `seed`. */
typedef enum {
  STANLI_WHITEN_REPAIR_ABS = 0,
  STANLI_WHITEN_REPAIR_ABS_DENSE = 1,
  STANLI_WHITEN_REPAIR_CLIP = 2
} stanli_whiten_repair;
typedef struct {
  size_t struct_size;
  uint32_t seed;
  int max_outer;
  int inner_iter;
  double pattern_tolerance;
  double threshold;
  int repair; /* a stanli_whiten_repair */
  double clip;
  int dense_pattern;
  int dense_hessian;
  int keep_precision; /* keep Q (repaired) for stanli_whitening_get_precision */
} stanli_laplace_whiten_opts;
/* seed 1, max_outer 60, inner_iter 2000, tolerances 1e-6, REPAIR_ABS, clip
 * 1e-8 (the conventional clip for REPAIR_CLIP is 1e-3), the rest 0. In
 * stanli_laplace_whiten, a negative clip selects the repair-dependent default
 * (1e-3 for STANLI_WHITEN_REPAIR_CLIP, 1e-8 otherwise). */
void stanli_laplace_whiten_opts_init(stanli_laplace_whiten_opts* o);

/* Resolves parameter names (or `@latent`-annotated parameters when n_names is
 * 0) to sorted 0-based indices into the model's unconstrained vector. Rejects
 * already-whitened models, duplicate names, missing `@latent` annotations, and
 * non-parameters (distinguishing transformed parameters and generated
 * quantities, including tuple slots such as `tp:1`, from data/undeclared
 * names). `out_idx` may be null to validate and query `*out_len`; otherwise it
 * must hold at least `stanli_n_unconstrained(m)` entries. Returns 0 on success
 * or nonzero with a message in `err`. */
int stanli_resolve_latent_indices(const stanli_model* m, int64_t n_names,
                                  const char* const* names, int64_t* out_idx,
                                  int64_t* out_len, char* err, size_t err_len);

/* Runs the builder from the unconstrained q_start[n], with latent[n_latent]
 * the increasing 0-based index of u. A null opts means the defaults.
 * Returns null with a message in `err` on invalid input or failure, and null
 * with *interrupted set to 1 when `poll` (asked as stanli_hessian_with_poll
 * asks it) stopped the call. `poll` and `interrupted` may be null. Free the
 * result with stanli_whitening_free. */
typedef struct stanli_whitening stanli_whitening;
typedef struct stanli_whitening stanli_laplace;
stanli_whitening* stanli_laplace_whiten(stanli_model* m, const double* q_start,
                                        int64_t n_latent, const int64_t* latent,
                                        const stanli_laplace_whiten_opts* opts,
                                        const stanli_run_callbacks* callbacks,
                                        char* err, size_t err_len);

typedef struct {
  size_t struct_size;
  int64_t n;
  int64_t n_latent;
  int64_t n_theta;
  int64_t nnz;  /* entries of L */
  int64_t rank; /* columns of the low-rank correction; 0 for none */
  int64_t n_clipped;
  /* min_eigenvalue and max_eigenvalue hold the extreme eigenvalues of Q when
   * it was not positive definite, and are 0 otherwise. */
  int has_spectrum;
  double min_eigenvalue;
  double max_eigenvalue;
  int64_t n_colors; /* of the final Hessian's colouring; n when dense */
  int64_t pattern_gradients;
  int64_t marginal_gradients;
  int64_t final_gradients;
  int64_t outer_iterations;
  int64_t outer_evaluations;
  int pattern_fallback; /* the probe failed; the pattern is the dense one */
  int has_precision;
} stanli_whitening_report;
void stanli_whitening_report_init(stanli_whitening_report* r);
void stanli_whitening_get_report(const stanli_whitening* r,
                                 stanli_whitening_report* out);
/* The arguments of stanli_model_whiten: q_hat[n], perm[n],
 * col_ptr[n + 1], row_idx[nnz], values[nnz], and c[n], b[n * rank] and
 * w[n * rank] (row-major). When rank is 0, c, b and w are not written and
 * may be null, and the whitening is stanli_model_whiten's. */
void stanli_whitening_get_spec(const stanli_whitening* r, double* q_hat,
                               int64_t* perm, int64_t* col_ptr,
                               int64_t* row_idx, double* values, double* c,
                               double* b, double* w);
/* theta_start[n_theta] and theta_hat[n_theta]. */
void stanli_whitening_get_theta(const stanli_whitening* r, double* theta_start,
                                double* theta_hat);
/* How the outer L-BFGS stopped; empty when there is no theta. */
const char* stanli_whitening_outer_message(const stanli_whitening* r);
/* Warnings for the caller to show: the probe fell back, or eigenvalues were
 * repaired. */
int64_t stanli_whitening_n_warnings(const stanli_whitening* r);
const char* stanli_whitening_warning(const stanli_whitening* r, int64_t i);
/* The repaired Q as n * n doubles, when keep_precision was set. Returns
 * nonzero, writing nothing, otherwise. */
int stanli_whitening_get_precision(const stanli_whitening* r, double* out);
void stanli_whitening_free(stanli_whitening* r);

/* ---- multi-chain sampling ------------------------------------------------
 *
 * Everything below packs draws CHAIN-MAJOR: draw i of chain c, column j
 * lives at draws[(c * n_draws + i) * n_cols + j]. That is the layout
 * numpy reshapes to (chains, draws, cols) for free, and the layout the
 * diagnostics read. */

typedef struct {
  size_t struct_size;
  uint32_t seed;
  int chains;   /* number of chains */
  int chain_id; /* id of the FIRST chain; chain c uses chain_id + c,
                 * which is how CmdStan turns one seed into per-chain
                 * streams. Matching it means a matched seed gives a
                 * matched stream per chain. */
  int warmup;
  int samples; /* transitions, not stored rows: with thin > 1 a run
                * stores samples/thin of them, as CmdStan does */
  int thin;
  double delta; /* target acceptance statistic */
  int max_depth;
  int save_warmup;     /* store warmup draws ahead of the sampling draws */
  double init_radius;  /* uniform(-r, r) on the unconstrained scale; 0
                        * starts at the origin (CmdStan's `init=0`) */
  const double* inits; /* chains * n_unconstrained on the UNCONSTRAINED
                        * scale, or null for random inits. */
  int num_threads;     /* honoured only when stanli_thread_safe(); see there */
  /* Continue earlier chains instead of starting new ones: one resume record
   * per chain (resume_in[c], resume_in_len[c] bytes), as an earlier run wrote
   * them to resume_out. Null starts fresh. See stanli_resume_size. */
  const uint8_t* const* resume_in;
  const size_t* resume_in_len;
  /* chains * stanli_resume_size(m) bytes receiving each chain's record after
   * the run, chain c at c * stanli_resume_size(m); null writes none. */
  uint8_t* resume_out;
  int refresh;        /* progress interval; 0 disables progress callbacks */
  int compute_values; /* when values is null and callbacks->draw is set,
                       * nonzero evaluates write_array into scratch */
  int log_messages;   /* nonzero emits "Chain [id]" notices to message sink */
  int allow_relaxed;  /* nonzero accepts 0 < delta < 1 and warmup == 0 with
                       * adapt_engaged (CLI init_stepsize behavior) */
} stanli_sample_opts;

/* Fill with CmdStan's defaults: seed 1, 4 chains from id 1, 1000 warmup,
 * 1000 samples, thin 1, delta 0.8, max_depth 10, no saved warmup, init
 * radius 2, random inits, one thread, no resume records.
 *
 * ALWAYS call this before setting fields. A zeroed struct is not the
 * defaults: it asks for an init radius of 0, which is a different and
 * perfectly valid request, so the mistake would sample successfully from
 * the wrong starting point rather than fail. */
void stanli_sample_opts_init(stanli_sample_opts* o);

/* ARGUMENT CHECKS. Each options struct has a _check function, and its entry
 * point applies it first and fails with the same message, so a binding that
 * sizes buffers from the options can call the check before allocating and
 * need not repeat the rules. The rules are CmdStan's: chain_id >= 0 (CmdStan
 * accepts id 0), counts that CmdStan requires to be positive >= 1, its
 * tolerances and step sizes finite and > 0. CmdStan accepts a negative init
 * radius and then hangs drawing from it; stanli requires a finite radius
 * >= 0. A check returns 0 when every rule holds, else 1 with one message
 * naming the first field that breaks one, in one of these forms:
 *   "<field> must be an integer >= <n>"
 *   "<field> must be a finite number > 0"
 *   "init_radius must be a finite number >= 0"
 *   "chain_id + chains - 1 must not exceed 2147483647"
 * or a sentence for a rule of its own (delta's range, an enum's values).
 *
 * stanli_sample_opts_check: chains >= 1, warmup >= 0, samples >= 0,
 * thin >= 1, delta >= 0.1 and < 1, max_depth >= 1, init_radius, chain_id. */
int stanli_sample_opts_check(const stanli_sample_opts* o, char* err,
                             size_t err_len);

/* Stored rows per chain under these options. This is what `draws` and
 * `stats` must be sized against, and it is not `samples` whenever thin
 * or save_warmup is set, or when resume_in continues a thinned run (rows
 * are kept where the whole run's transition count is a multiple of thin). */
int64_t stanli_n_stored_draws(const stanli_sample_opts* o);

/* 1 when this build can run chains in real threads. stan-math's autodiff
 * stack is a plain static unless STAN_THREADS is defined, in which case
 * it is thread_local; the kernels and nested solver programs build NESTED
 * var tapes on it, so without STAN_THREADS two chains in two threads
 * would quietly corrupt each other. When this is 0, num_threads is
 * clamped to 1 rather than honoured -- a slow answer instead of a wrong
 * one. */
int stanli_thread_safe(void);

/* 1 when models built now may run large dense operations through
 * Accelerate: a macOS build with STANLI_ACCELERATE, on macOS 15 or later,
 * without the developer switch STANLI_NO_ACCELERATE. 0 otherwise, and then
 * parallel_blas changes nothing. */
int stanli_accelerated_kernels(void);

/* Per-chain facts that are not properties of one stored draw. Counts cover
 * every post-warmup transition even when thinning drops rows. */
typedef struct {
  size_t struct_size;
  double warmup_seconds;
  double sampling_seconds;
  int64_t n_divergent;
  int64_t n_max_treedepth;
  int64_t n_grad_evals;
  double setup_seconds;
} stanli_sample_report;
void stanli_sample_report_init(stanli_sample_report* r);

/* Metric kinds for stanli_metric_opts::metric, as CmdStan's unit_e, diag_e and
 * dense_e. */
enum {
  STANLI_METRIC_UNIT = 0,
  STANLI_METRIC_DIAG = 1,
  STANLI_METRIC_DENSE = 2
};

/* Metric and step size controls for stanli_sample_multi_metric.
 *
 * `inv_metric` is the starting inverse metric: null for the identity, else
 * chain-major with n_unconstrained values per chain for DIAG or
 * n_unconstrained^2 for DENSE; UNIT takes none. `step_size` is CmdStan's
 * `stepsize`. With `adapt_engaged` zero no adaptation runs and the metric and
 * step size stay as given.
 *
 * With `adapt_engaged` nonzero and `adapt_metric` zero, warmup adapts only the
 * step size, by dual averaging as Stan does, and the inverse metric stays as
 * supplied (the identity when `inv_metric` is null), so `adapted_inv_metric`
 * equals the input bitwise. `adapt_metric` has no effect with
 * STANLI_METRIC_UNIT, which never adapts a metric, or with `adapt_engaged`
 * zero.
 *
 * `adapted_step_size`, when non-null, receives one step size per chain and
 * `adapted_inv_metric`, when non-null, the metric each chain holds after
 * warmup in the layout of `inv_metric` (nothing for UNIT). Both are filled
 * only for chains that ran. */
typedef struct {
  size_t struct_size;
  int metric;
  const double* inv_metric;
  double step_size;
  int adapt_engaged;
  int adapt_metric;
  double* adapted_step_size;
  double* adapted_inv_metric;
} stanli_metric_opts;

/* Fill with diag, identity, step size 1, adaptation engaged for the step size
 * and the metric, no outputs. */
void stanli_metric_opts_init(stanli_metric_opts* o);

/* Dual-averaging and HMC adaptation controls (CmdStan defaults). Call
 * stanli_adapt_opts_init before setting fields: gamma 0.05, kappa 0.75,
 * t0 10.0, init_buffer 75, term_buffer 50, window 25, stepsize_jitter 0.0. */
typedef struct {
  size_t struct_size;
  double gamma;
  double kappa;
  double t0;
  int init_buffer;
  int term_buffer;
  int window;
  double stepsize_jitter;
} stanli_adapt_opts;
void stanli_adapt_opts_init(stanli_adapt_opts* o);
/* gamma, kappa, t0 finite and > 0; init_buffer, term_buffer >= 0;
 * window >= 1; stepsize_jitter finite and in [0, 1]. */
int stanli_adapt_opts_check(const stanli_adapt_opts* o, char* err,
                            size_t err_len);

/* Read-only threading diagnostics for a constructed model. Strings are owned
 * by the model (empty string when unset). */
typedef struct {
  size_t struct_size;
  int32_t threads_per_chain;
  int32_t threads_auto;
  int64_t reduce_sum_count;
  int64_t row_chunk_count;
  int64_t parfor_count;
  int32_t stan_num_threads_pinned;
  const char* reduce_sum_notice;
} stanli_model_threading_info;
void stanli_model_threading_info_init(stanli_model_threading_info* out);
void stanli_model_get_threading_info(const stanli_model* m,
                                     stanli_model_threading_info* out);

/* Everything stanli_sample checks before it starts, apart from the values in
 * the inverse metric and resume records. A null metric means the defaults. */
int stanli_sample_check(const stanli_sample_opts* o,
                        const stanli_metric_opts* metric, char* err,
                        size_t err_len);

/* Run opts->chains NUTS chains. `draws`, `stats`, and `values` are
 * chain-major and each may be null. `metric`, `adapt`, `callbacks`, and
 * `reports` may each be null. When `reports` is non-null, each element must
 * have its `struct_size` initialized (e.g. via stanli_sample_report_init).
 *
 * Returns 0 when every chain succeeded (including when interrupted via
 * callbacks->poll, which sets *callbacks->interrupted = 1), the number of
 * failed chains (> 0) on partial failure, or -1 if the run could not start. */
int stanli_sample(stanli_model* m, const stanli_sample_opts* opts,
                  const stanli_metric_opts* metric,
                  const stanli_adapt_opts* adapt, double* draws, double* stats,
                  double* values, const stanli_run_callbacks* callbacks,
                  stanli_sample_report* reports, char* err, size_t err_len);

/* Bytes in one chain's resume record for this model.
 *
 * Every NUTS run of stanli_sample_multi_metric can write one record per chain
 * (stanli_sample_opts::resume_out). A record is opaque and versioned. It holds
 * what continuing the chain needs: the position after its last transition,
 * the RNG state after that transition's generated quantities, the step size,
 * the number of post-warmup transitions so far, and a hash of the model and
 * its data. Passing the records back as resume_in, with warmup 0 and each
 * chain's inverse metric (the adapted_inv_metric of the earlier run) as
 * stanli_metric_opts::inv_metric, continues every chain exactly: 1000 samples
 * then 1000 more give the draws, sampler columns and generated quantities of
 * one run of 2000.
 *
 * A continued run skips initialization and adaptation, ignores seed, inits
 * radius, step_size and adapt_engaged, and numbers its progress from the
 * earlier transitions ("1001 / 2000"). It fails with a message when warmup is
 * not 0, inits is set, a record has the wrong length or version, the records
 * disagree on their transition count, or a record comes from a different
 * model or data. */
size_t stanli_resume_size(const stanli_model* m);

/* The seven sampler columns, in order: lp__, accept_stat__, stepsize__,
 * treedepth__, n_leapfrog__, divergent__, energy__. */
#define STANLI_N_SAMPLER_COLS 7
const char* stanli_sampler_column_name(int i);
int stanli_n_sampler_columns(void);

/* ---- summaries and convergence diagnostics -------------------------------
 *
 * These operate on a caller-supplied draw buffer rather than on the
 * model, because the draws worth summarizing are usually the CSV columns
 * (constrained parameters, transformed parameters, generated quantities)
 * that stanli_wa_row produces, not the unconstrained ones the sampler
 * returns. */

/* Per-column summary statistics, in this order. */
enum {
  STANLI_STAT_MEAN = 0,
  STANLI_STAT_MCSE_MEAN,
  STANLI_STAT_SD,
  STANLI_STAT_MCSE_SD,
  STANLI_STAT_Q5,
  STANLI_STAT_Q50,
  STANLI_STAT_Q95,
  STANLI_STAT_ESS_BULK,
  STANLI_STAT_ESS_TAIL,
  STANLI_STAT_RHAT,
  STANLI_N_SUMMARY_STATS
};

/* "mean", "mcse_mean", "sd", "mcse_sd", "q5", "q50", "q95", "ess_bulk",
 * "ess_tail", "r_hat": the name of STANLI_STAT_* value i, for bindings that
 * cannot read this enum. */
const char* stanli_summary_stat_name(int i);
int stanli_n_summary_stats(void);

/* Writes n_cols * STANLI_N_SUMMARY_STATS doubles into out: for each
 * column, the statistics above in that order. R-hat is rank-normalized
 * split-R-hat and ESS is the bulk/tail pair, both from Vehtari et al.
 * 2021 via stan's own estimators -- the numbers stansummary prints.
 * A constant column yields NaN for R-hat and ESS, which is the honest
 * answer rather than a pass. Returns 0 on success. */
int stanli_summary_stats(const double* draws, int64_t n_chains, int64_t n_draws,
                         int64_t n_cols, double* out);

/* Writes n_chains E-BFMI values (Betancourt's energy Bayesian fraction of
 * missing information) into out. `stats` is chain-major (n_chains, n_draws,
 * STANLI_N_SAMPLER_COLS). Undefined chains yield NaN. Returns 0 on success. */
int stanli_ebfmi(const double* stats, int64_t n_chains, int64_t n_draws,
                 double* out);

/* Formats a summary table matching stanli::format_summary(). `names` holds
 * n_cols C strings and `stats` is row-major (n_cols, STANLI_N_SUMMARY_STATS).
 * Writes at most out_len bytes including the NUL terminator and returns the
 * byte count needed (including NUL), or 0 on bad arguments. */
int64_t stanli_format_summary(const char* const* names, const double* stats,
                              int64_t n_cols, char* out, size_t out_len);

/* Convergence diagnostics as prose: divergences, treedepth saturation,
 * E-BFMI, R-hat, and bulk/tail ESS, each either confirmed or reported
 * with the number that failed and what to do about it. `stats` is the
 * sampler columns in the same chain-major packing, STANLI_N_SAMPLER_COLS
 * wide, or null to run only the R-hat/ESS half. `names`, when non-null,
 * must hold n_cols entries and is what lets a complaint name the
 * parameter that failed.
 *
 * One pass gives both the text and its verdict as numbers. `n_failed` and
 * `n_unavailable`, when non-null, receive how many checks failed and how
 * many could not be computed (too few draws, say). `out`, when non-null,
 * receives at most out_len bytes of the text including the terminator.
 * Returns the number of bytes the full text needs, so a caller that gets
 * back more than out_len can retry with a bigger buffer, or 0 on bad
 * arguments, in which case nothing is written. */
int64_t stanli_diagnose_report(const double* draws, int64_t n_chains,
                               int64_t n_draws, int64_t n_cols,
                               const char* const* names, const double* stats,
                               int max_depth, int* n_failed, int* n_unavailable,
                               char* out, size_t out_len);

/* The warnings to print after a stanli_sample run: divergent transitions,
 * transitions that hit the maximum treedepth, and chains whose E-BFMI is below
 * 0.3, in CmdStanR's wording. Writes at most out_len bytes including the
 * terminator and returns the number of bytes the full text needs, 1 when
 * nothing is wrong, 0 on bad arguments. */
int64_t stanli_sampling_warnings(const stanli_sample_opts* opts,
                                 const stanli_sample_report* reports,
                                 const double* stats, char* out,
                                 size_t out_len);

/* ---- optimization --------------------------------------------------------
 *
 * L-BFGS, the same one CmdStan's `optimize` runs, over the same gradient
 * the sampler uses. */

typedef struct {
  size_t struct_size;
  uint32_t seed;
  int chain_id;
  int iter;
  int jacobian; /* 1 includes the change-of-variables Jacobian, making
                 * this the posterior MODE of the unconstrained parameters;
                 * 0 leaves it out, making it the penalized maximum
                 * likelihood. CmdStan defaults it off;
                 * stanli_optimize_opts_init sets 1. The first run with 0
                 * compiles the model's log density again without the Jacobian,
                 * once per model, when the model has any Jacobian term. */
  double init_alpha;
  double tol_obj;
  double tol_rel_obj;
  double tol_grad;
  double tol_rel_grad;
  double tol_param;
  int history_size;
  double init_radius;
  const double* init; /* unconstrained, or null for a random start */
} stanli_optimize_opts;

/* CmdStan's defaults, except jacobian = 1. Call before setting fields. */
void stanli_optimize_opts_init(stanli_optimize_opts* o);
int stanli_optimize_opts_check(const stanli_optimize_opts* o, char* err,
                               size_t err_len);

/* Writes the mode to `unconstrained` (n_unconstrained doubles) and, when
 * `values` is non-null, every CSV column there (stanli_n_output_columns). *lp
 * receives the log density at the mode. Returns 0 when converged, nonzero
 * otherwise with a message in err. When `callbacks` asks to stop via `poll`,
 * returns 0 with *callbacks->interrupted set to 1. */
int stanli_optimize(stanli_model* m, const stanli_optimize_opts* opts,
                    double* unconstrained, double* values, double* lp,
                    const stanli_run_callbacks* callbacks, char* err,
                    size_t err_len);

/* Constrained view: flattened parameter values for one unconstrained q.
 * n_constrained gives the output length; names are "mu", "theta.1", ... */
int64_t stanli_n_constrained(const stanli_model* m);
const char* stanli_constrained_name(const stanli_model* m, int64_t i);

/* The unconstrained vector as declared parameters, in declaration order:
 * block i is stanli_param_block_size(m, i) consecutive entries and belongs to
 * the parameter stanli_param_block_name(m, i). A simplex of K entries is one
 * block of K - 1. A whitened model reports no blocks, because its vector is
 * not in the declared parameters' terms. */
int64_t stanli_n_param_blocks(const stanli_model* m);
const char* stanli_param_block_name(const stanli_model* m, int64_t i);
int64_t stanli_param_block_size(const stanli_model* m, int64_t i);
int stanli_constrain(stanli_model* m, const double* q, double* out);

/* WALNUTS (within-orbit adaptive step-length NUTS, arXiv:2506.18746)
 * multi-chain sampler. Call stanli_walnuts_opts_init before setting fields:
 * seed 1, chains 1, chain_id 1, warmup 1000, samples 1000, max_error 0
 * (runtime default 2.0), init_radius 2, random starts, 1 thread, refresh 0.
 *
 * `draws`, `stats`, and `values` are chain-major and each may be null.
 * `chain_seconds`, when non-null, receives `opts->chains` per-chain wall
 * times (warmup + sampling, in seconds). `callbacks` may be null.
 * `callbacks->step`, when non-null and `opts->chains == 1`, fires after each
 * transition (rows [0, i] already written into `draws` / `stats` / `values`
 * post-warmup). `callbacks->progress`, when non-null and `opts->refresh > 0`,
 * fires on the calling thread at CmdStan refresh intervals.
 * `callbacks->poll`, when non-null, stops the run and sets
 * `*callbacks->interrupted = 1`.
 *
 * Returns 0 when every chain succeeded (including when interrupted via
 * callbacks->poll), the number of failed chains (> 0) on chain failure, or
 * -1 if the run could not start. */
typedef struct {
  size_t struct_size;
  uint32_t seed;
  int chains;   /* number of chains (default 1) */
  int chain_id; /* id of the first chain; chain c uses chain_id + c */
  int warmup;
  int samples;
  double max_error; /* 0 uses the runtime default (2.0); negative values fail */
  double init_radius; /* uniform(-r, r) on the unconstrained scale */
  const double* init; /* chains * n_unconstrained, or null for random starts */
  int num_threads;    /* honoured only when stanli_thread_safe(); default 1 */
  int refresh;        /* progress interval; 0 disables progress callbacks */
} stanli_walnuts_opts;
void stanli_walnuts_opts_init(stanli_walnuts_opts* o);
int stanli_walnuts_opts_check(const stanli_walnuts_opts* o, char* err,
                              size_t err_len);
int stanli_sample_walnuts(stanli_model* m, const stanli_walnuts_opts* opts,
                          double* draws, double* stats, double* values,
                          double* chain_seconds,
                          const stanli_run_callbacks* callbacks, char* err,
                          size_t err_len);

/* Optional WALNUTS outputs passed via stanli_sample_walnuts_ex(), kept in a
 * separate sized struct so stanli_walnuts_opts and stanli_walnuts_opts_init()
 * remain frozen at their legacy ABI size and layout. */
typedef struct {
  size_t struct_size;
  double* inv_metric;       /* chains * n_unconstrained diagonal, or null */
  double* warmup_seconds;   /* chains, or null */
  double* sampling_seconds; /* chains, or null */
  double* walnuts_stats; /* chains * samples * 2: rev_fail__, max_halvings__ */
} stanli_walnuts_outputs;
void stanli_walnuts_outputs_init(stanli_walnuts_outputs* o);
int stanli_sample_walnuts_ex(stanli_model* m, const stanli_walnuts_opts* opts,
                             double* draws, double* stats, double* values,
                             double* chain_seconds,
                             const stanli_walnuts_outputs* outputs,
                             const stanli_run_callbacks* callbacks, char* err,
                             size_t err_len);

/* Options for single-path Pathfinder initialization of NUTS/WALNUTS chains.
 * Defaults come from stanli::PathfinderConfig (1000, 25, 5, 2.0). */
typedef struct {
  size_t struct_size;
  int num_iterations;
  int num_elbo_draws;
  int history_size;
  double init_radius;
} stanli_pathfinder_init_opts;
void stanli_pathfinder_init_opts_init(stanli_pathfinder_init_opts* o);
/* Returns 0 when valid, or 1 with a diagnostic message in `err`. */
int stanli_pathfinder_init_opts_check(const stanli_pathfinder_init_opts* o,
                                      char* err, size_t err_len);

/* Generate one unconstrained starting point per chain from a single-path
 * Pathfinder approximation. `opts` null uses stanli_pathfinder_init_opts_init
 * defaults. `callbacks` may supply `path`, `poll`, and `interrupted`. */
int stanli_pathfinder_inits(stanli_model* m, uint32_t seed, int chain_id,
                            int chains, const stanli_pathfinder_init_opts* opts,
                            double* inits,
                            const stanli_run_callbacks* callbacks, char* err,
                            size_t err_len);

/* Run single-path Pathfinder with CmdStan defaults and write the mean of its
 * finite unconstrained draws into `mean_out` (length n_unconstrained).
 * `num_draws` 0 uses stanli_pathfinder_start_draws(n_unconstrained). */
int stanli_pathfinder_mean(stanli_model* m, uint32_t seed, int chain_id,
                           int num_draws, double* mean_out,
                           const stanli_run_callbacks* callbacks, char* err,
                           size_t err_len);

/* The draw count that stanli_pathfinder_mean uses for num_draws 0 on a model
 * with n_unconstrained parameters. */
int stanli_pathfinder_start_draws(int64_t n_unconstrained);

/* ---- fixed_param, Laplace, Pathfinder, ADVI -------------------------------
 *
 * Stan's own services for its other inference algorithms. They share a
 * contract that differs from the entry points above in one way that matters:
 *
 * DRAWS COME BACK CONSTRAINED. Each row is every CSV column of the model, in
 * CmdStan's order: stanli_n_output_columns(m) doubles, named by
 * stanli_output_column_name. The services draw generated quantities from their
 * own generator between their other draws, so the rows are written as the
 * run goes; that is what makes a seed name the run it names in CmdStan. The
 * model's stanli_wa_seed stream is not touched.
 *
 * Starting points are UNCONSTRAINED, as everywhere else, and a null pointer
 * means a uniform draw within init_radius.
 *
 * `log`, when non-null, receives each line the service logs, on the calling
 * thread: level 0 is information (ADVI's convergence table, progress), 1 a
 * warning (Pathfinder's Pareto k, ADVI stopping at its iteration limit), 2
 * an error. `poll`, when non-null, is
 * asked on the calling thread about every 100 ms; a nonzero answer abandons
 * the run, which then returns 0 with *interrupted set to 1 and nothing
 * usable in the output buffers. `interrupted` may be null.
 *
 * Each returns 0 on success and nonzero with a message in err otherwise.
 * Call the _init function before setting fields: a zeroed struct is not the
 * defaults. */
typedef struct {
  size_t struct_size;
  uint32_t seed;
  int chains;
  int chain_id;
  int samples; /* iterations; ceil(samples / thin) rows are stored */
  int thin;
  double init_radius;
  const double* inits; /* chains * n_unconstrained, or null */
  int refresh;         /* log progress every `refresh` iterations; 0 = never */
} stanli_fixed_param_opts;

/* seed 1, 4 chains from id 1, 1000 samples, thin 1, radius 2, no progress. */
void stanli_fixed_param_opts_init(stanli_fixed_param_opts* o);
int stanli_fixed_param_opts_check(const stanli_fixed_param_opts* o, char* err,
                                  size_t err_len);
int64_t stanli_fixed_param_n_draws(const stanli_fixed_param_opts* o);
int stanli_fixed_param(stanli_model* m, const stanli_fixed_param_opts* opts,
                       double* values, double* seconds,
                       const stanli_run_callbacks* callbacks, char* err,
                       size_t err_len);

/* Draws from the normal approximation at a mode, whose covariance is the
 * inverse of the negative Hessian there: stan::services::laplace_sample. */
typedef struct {
  size_t struct_size;
  uint32_t seed;
  int draws;
  int jacobian;     /* as stanli_optimize_opts.jacobian; the mode should come
                     * from an optimize run with the same setting */
  int calculate_lp; /* 0 leaves lp as NaN and saves an evaluation per draw */
  int refresh;
} stanli_laplace_opts;

/* seed 1, 1000 draws, jacobian 1, calculate_lp 1, no progress. */
void stanli_laplace_opts_init(stanli_laplace_opts* o);
int stanli_laplace_opts_check(const stanli_laplace_opts* o, char* err,
                              size_t err_len);
int stanli_laplace_sample(stanli_model* m, const stanli_laplace_opts* opts,
                          const double* mode, double* values, double* lp,
                          double* lp_approx,
                          const stanli_run_callbacks* callbacks, char* err,
                          size_t err_len);

/* Single-path and multi-path Pathfinder with constrained rows. */
typedef struct {
  size_t struct_size;
  uint32_t seed;
  int chain_id;
  int num_paths;      /* >= 1 */
  int num_draws;      /* draws taken from each path's approximation */
  int num_psis_draws; /* resampled draws when num_paths > 1 and psis_resample */
  int num_elbo_draws;
  int max_lbfgs_iters;
  int history_size;
  double init_alpha;
  double tol_obj;
  double tol_rel_obj;
  double tol_grad;
  double tol_rel_grad;
  double tol_param;
  double init_radius;
  const double* inits; /* n_unconstrained, or null */
  int psis_resample;   /* multi-path PSIS resampling toggle */
  int calculate_lp;    /* 0 leaves lp as NaN beyond the first
                        * num_elbo_draws draws, which Stan has scored */
  int refresh;
} stanli_pathfinder_opts;

void stanli_pathfinder_opts_init(stanli_pathfinder_opts* o);
int stanli_pathfinder_opts_check(const stanli_pathfinder_opts* o, char* err,
                                 size_t err_len);
int64_t stanli_pathfinder_max_draws(const stanli_pathfinder_opts* o);
/* Optional `summary` receives STANLI_N_PATHFINDER_SUMMARY doubles indexed by
 * the STANLI_PATHFINDER_* constants below. `callbacks->path` receives each
 * recorded L-BFGS iterate (iter, lp) when non-null. */
#define STANLI_PATHFINDER_KHAT 0
#define STANLI_PATHFINDER_SELECTED_ITER 1
#define STANLI_PATHFINDER_SELECTED_ELBO 2
#define STANLI_PATHFINDER_ELAPSED_MS 3
#define STANLI_N_PATHFINDER_SUMMARY 4
int stanli_pathfinder(stanli_model* m, const stanli_pathfinder_opts* opts,
                      double* values, double* lp, double* lp_approx,
                      double* path, int64_t* n_draws, double* summary,
                      const stanli_run_callbacks* callbacks, char* err,
                      size_t err_len);

/* ADVI: stan::services::experimental::advi::meanfield or fullrank. */
#define STANLI_ADVI_MEANFIELD 0
#define STANLI_ADVI_FULLRANK 1
typedef struct {
  size_t struct_size;
  uint32_t seed;
  int chain_id;
  int algorithm; /* STANLI_ADVI_MEANFIELD or STANLI_ADVI_FULLRANK */
  int iter;      /* maximum iterations */
  int grad_samples;
  int elbo_samples;
  double eta;
  int adapt_engaged;
  int adapt_iter;
  double tol_rel_obj;
  int eval_elbo;
  int output_samples;
  double init_radius;
  const double* init; /* n_unconstrained, or null */
} stanli_variational_opts;

void stanli_variational_opts_init(stanli_variational_opts* o);
int stanli_variational_opts_check(const stanli_variational_opts* o, char* err,
                                  size_t err_len);
int stanli_variational(stanli_model* m, const stanli_variational_opts* opts,
                       double* mean, double* values, double* lp,
                       double* lp_approx, const stanli_run_callbacks* callbacks,
                       char* err, size_t err_len);

/* write_array: every CSV column CmdStan would emit for one draw --
 * constrained parameters, transformed parameters, generated quantities,
 * in CmdStan's column order. n_columns is 0 when the model has no
 * generate_quantities section (use stanli_constrain then). RNG calls in
 * generated quantities draw from one stream; seed it per chain with
 * stanli_wa_seed_chain before the first row. stanli_wa_seed is the
 * backward-compatible direct-write-array convention with chain 0. wa_row
 * evaluates at unconstrained q and writes n_columns doubles; returns 0 on
 * success. */
int64_t stanli_wa_n_columns(const stanli_model* m);
/* The row every entry point writes (`values` of the samplers and optimize,
 * the rows of fixed_param, Laplace, Pathfinder and ADVI): the write_array
 * columns when stanli_wa_n_columns is positive, the constrained parameters
 * otherwise. Use these instead of choosing between the two. */
int64_t stanli_n_output_columns(const stanli_model* m);
const char* stanli_output_column_name(const stanli_model* m, int64_t i);
/* Index of the first generated-quantity column in the write_array output.
 * It equals n_columns when there are no generated quantities in that output.
 * Returns 0 when write_array is unavailable. */
int64_t stanli_wa_n_generated_start(const stanli_model* m);
const char* stanli_wa_column_name(const stanli_model* m, int64_t i);
void stanli_wa_seed(stanli_model* m, uint32_t seed, uint32_t chain);
int stanli_wa_row(stanli_model* m, const double* q, double* out);
/* The compiler's messages for a model built from Stan source, as
 * stanli_compilation_message* report them; none for a model built from MIR.
 * i must satisfy 0 <= i < stanli_model_n_compiler_messages(m). Strings are
 * owned by the model. */
int64_t stanli_model_n_compiler_messages(const stanli_model* m);
stanli_compiler_message_kind stanli_model_compiler_message_kind(
    const stanli_model* m, int64_t i);
const char* stanli_model_compiler_message(const stanli_model* m, int64_t i);

/* The declared variables behind a set of output columns, in column order.
 * Variable i covers the product of its dims consecutive columns, first index
 * fastest (CmdStan's order); a scalar has no dims and one column. `set` is
 * STANLI_CONSTRAINED_COLUMNS (stanli_constrained_name),
 * STANLI_WRITE_ARRAY_COLUMNS (stanli_wa_column_name) or STANLI_OUTPUT_COLUMNS
 * (stanli_output_column_name). Strings are owned by the model; out-of-range
 * indices return 0 or null. */
#define STANLI_CONSTRAINED_COLUMNS 0
#define STANLI_WRITE_ARRAY_COLUMNS 1
#define STANLI_OUTPUT_COLUMNS 2
int64_t stanli_n_variables(const stanli_model* m, int set);
const char* stanli_variable_name(const stanli_model* m, int set, int64_t i);
int64_t stanli_variable_n_dims(const stanli_model* m, int set, int64_t i);
int64_t stanli_variable_dim(const stanli_model* m, int set, int64_t i,
                            int64_t k);
/* The declaration annotations on variable i, by name without the `@` and in
 * source order (`@latent` is "latent"). Only parameters appear in
 * STANLI_CONSTRAINED_COLUMNS; STANLI_WRITE_ARRAY_COLUMNS also lists
 * transformed parameters and generated quantities. Strings are owned by the
 * model; out-of-range indices return 0 or null. */
int64_t stanli_variable_n_annotations(const stanli_model* m, int set,
                                      int64_t i);
const char* stanli_variable_annotation(const stanli_model* m, int set,
                                       int64_t i, int64_t k);

/* The layout of every struct this header declares, for bindings whose copy
 * of the structs can differ from the runtime's (R's C glue compiles against
 * the copy of this header in its own release, Python declares ctypes
 * structures). Entry i names a struct and one of its fields; a binding
 * compares each field it mirrors, and each struct's size, at load and refuses
 * to run on any difference. Static storage. */
typedef struct {
  const char* type;
  const char* field;
  size_t offset;
  size_t size;
  size_t type_size;
} stanli_field_layout;
int64_t stanli_n_field_layouts(void);
const stanli_field_layout* stanli_field_layouts(void);
/* 1 if transformed data drew from the construction seed, so this model is a
 * function of that seed: a binding that runs everything under one seed the
 * way CmdStan does rebuilds with the run seed when this is set, and never
 * otherwise. Generated-quantities draws do not count. */
int stanli_transformed_data_rng(const stanli_model* m);
/* 1 if the model's transformed data (or any user function it may call) can
 * draw from the construction seed, 0 if not, and -1 on error (with a message
 * in err). Generated-quantities draws do not count. */
int stanli_mir_has_transformed_data_rng(const char* mir, char* err,
                                        size_t err_len);

#ifdef __cplusplus
}
#endif

#endif
