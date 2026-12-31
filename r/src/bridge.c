/* R <-> stanli C ABI.
 *
 * The package comes in two builds. The R package in r/ does not contain the
 * runtime: it is dlopen'd at runtime from STANLI_RUNTIME or a bundled
 * inst/runtime/ directory, and every entry point is resolved by name. That is
 * why this file has no stan-math in it and compiles in seconds. The CRAN source
 * package compiles the runtime into this library as well (with the JIT on ARM64
 * and x86-64) and defines STANLI_BUILTIN_RUNTIME; then the entry points can
 * also be bound directly to it, so the package works offline out of the box. A
 * runtime that STANLI_RUNTIME names still takes precedence there; R/install.R
 * decides.
 *
 * Nothing here is callable until stanli_bridge_load() or
 * stanli_bridge_load_builtin() has succeeded, so every wrapper checks and
 * errors with a message naming the missing piece rather than dereferencing
 * null.
 */
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <R.h>
#include <Rinternals.h>

/* A copy of runtime/include/stanli/capi.h, because the package builds from
 * r/ alone. tools/check_r_capi_copy.sh fails CI when the two differ. Every
 * function pointer below takes its type from this header. */
#include "stanli_capi.h"

/* The four dynamic-loading calls this file makes, on both families.
 * Windows has no dlfcn.h -- R's own installer spells it LoadLibrary --
 * and the R side already knew to go looking for stanli.dll, so without
 * this the package did not compile on the one platform its runtime
 * filename was written for. */
#ifdef _WIN32
#include <windows.h>
static void* dl_open(const char* path) { return (void*)LoadLibraryA(path); }
static void* dl_sym(void* h, const char* name) {
  /* Through uintptr_t: GetProcAddress returns a function pointer, and
   * converting one straight to void* is what -Wcast-function-type
   * exists to complain about. */
  return (void*)(uintptr_t)GetProcAddress((HMODULE)h, name);
}
static void dl_close(void* h) { FreeLibrary((HMODULE)h); }
static const char* dl_error(void) {
  static char buf[512];
  const DWORD e = GetLastError();
  const DWORD n =
      FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                     NULL, e, 0, buf, (DWORD)sizeof buf - 1, NULL);
  if (n == 0)
    snprintf(buf, sizeof buf, "could not load the library (error %lu)",
             (unsigned long)e);
  return buf;
}
#else
#include <dlfcn.h>
static void* dl_open(const char* path) {
  return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}
static void* dl_sym(void* h, const char* name) { return dlsym(h, name); }
static void dl_close(void* h) { dlclose(h); }
static const char* dl_error(void) {
  const char* e = dlerror();
  return e != NULL ? e : "unknown error";
}
#endif

/* An external runtime library may be older than the package when the package
 * comes from a commit newer than the runtime (#570). */
#define OLDER_RUNTIME_ADVICE                                                 \
  "This happens when the R package is installed from a GitHub commit newer " \
  "than the latest stanli release. Install the released package with "       \
  "install.packages(\"stanli\", repos = "                                    \
  "\"https://seantalts.r-universe.dev\"), or build the runtime from source " \
  "and set STANLI_RUNTIME to it."

static void* g_lib = NULL;
/* The file g_lib was loaded from, as R passed it. It lives in C rather than
 * in the R namespace, which can be loaded again while this library stays. */
static char* g_lib_path = NULL;

/* Which runtime the p_* pointers call. The CRAN package compiles the runtime
 * into this library (STANLI_BUILTIN_RUNTIME) and calls it directly; the
 * other builds, and a runtime named by STANLI_RUNTIME, go through dlopen. The
 * choice is made once per session: a model made by one runtime must be freed by
 * the same one. */
enum { RUNTIME_NONE, RUNTIME_BUILTIN, RUNTIME_EXTERNAL };
static int g_mode = RUNTIME_NONE;

/* Every entry point the R side uses. A runtime must have the REQUIRED ones
 * to load. Older runtimes lack the OPTIONAL ones, and the calls that need
 * one say so: the data declarations (without them, data is written without
 * its declarations), stanli_log_prob_batch (one point at a time on this
 * thread), and the experimental Laplace whitening. */
#define STANLI_ENTRY_POINTS(REQUIRED, OPTIONAL) \
  REQUIRED(abi_version)                         \
  REQUIRED(n_field_layouts)                     \
  REQUIRED(field_layouts)                       \
  REQUIRED(model_opts_init)                     \
  REQUIRED(model_new_with_opts)                 \
  REQUIRED(run_callbacks_init)                  \
  REQUIRED(compile_stan)                        \
  OPTIONAL(data_declarations_new)               \
  OPTIONAL(parameter_declarations_new)          \
  OPTIONAL(data_declarations_free)              \
  OPTIONAL(data_declarations_n)                 \
  OPTIONAL(data_declaration_name)               \
  OPTIONAL(data_declaration_type)               \
  OPTIONAL(type_kind_of)                        \
  OPTIONAL(type_n_dims)                         \
  OPTIONAL(type_dim)                            \
  OPTIONAL(type_n_parts)                        \
  OPTIONAL(type_part)                           \
  REQUIRED(compilation_mir)                     \
  REQUIRED(compilation_error)                   \
  REQUIRED(compilation_n_messages)              \
  REQUIRED(compilation_message_kind)            \
  REQUIRED(compilation_message)                 \
  REQUIRED(compilation_free)                    \
  REQUIRED(n_variables)                         \
  REQUIRED(variable_name)                       \
  REQUIRED(variable_n_dims)                     \
  REQUIRED(variable_dim)                        \
  REQUIRED(n_sampler_columns)                   \
  REQUIRED(n_summary_stats)                     \
  REQUIRED(summary_stat_name)                   \
  REQUIRED(reduce_sum_count)                    \
  REQUIRED(n_reduce_sum_fallbacks)              \
  REQUIRED(reduce_sum_fallback)                 \
  REQUIRED(model_free)                          \
  REQUIRED(has_embedded_stanc)                  \
  REQUIRED(string_free)                         \
  REQUIRED(capture_messages)                    \
  REQUIRED(take_messages)                       \
  REQUIRED(thread_safe)                         \
  REQUIRED(resume_size)                         \
  REQUIRED(build_id)                            \
  REQUIRED(model_bridgestan_data)               \
  REQUIRED(n_unconstrained)                     \
  REQUIRED(grad)                                \
  OPTIONAL(log_prob_batch)                      \
  REQUIRED(hessian)                             \
  OPTIONAL(model_whiten)                        \
  OPTIONAL(laplace_whiten_opts_init)            \
  OPTIONAL(resolve_latent_indices)              \
  OPTIONAL(laplace_whiten)                      \
  OPTIONAL(whitening_report_init)               \
  OPTIONAL(whitening_get_report)                \
  OPTIONAL(whitening_get_spec)                  \
  OPTIONAL(whitening_get_theta)                 \
  OPTIONAL(whitening_outer_message)             \
  OPTIONAL(whitening_n_warnings)                \
  OPTIONAL(whitening_warning)                   \
  OPTIONAL(whitening_free)                      \
  OPTIONAL(n_param_blocks)                      \
  OPTIONAL(param_block_name)                    \
  OPTIONAL(param_block_size)                    \
  OPTIONAL(variable_n_annotations)              \
  OPTIONAL(variable_annotation)                 \
  REQUIRED(unconstrain_inits)                   \
  REQUIRED(constrain)                           \
  REQUIRED(sample_opts_init)                    \
  REQUIRED(sample_report_init)                  \
  REQUIRED(metric_opts_init)                    \
  REQUIRED(n_stored_draws)                      \
  REQUIRED(sample_opts_check)                   \
  REQUIRED(sample)                              \
  REQUIRED(walnuts_opts_init)                   \
  REQUIRED(sample_walnuts)                      \
  OPTIONAL(walnuts_outputs_init)                \
  OPTIONAL(sample_walnuts_ex)                   \
  REQUIRED(pathfinder_init_opts_init)           \
  REQUIRED(pathfinder_init_opts_check)          \
  REQUIRED(pathfinder_inits)                    \
  REQUIRED(pathfinder_mean)                     \
  REQUIRED(pathfinder_start_draws)              \
  REQUIRED(sampler_column_name)                 \
  REQUIRED(summary_stats)                       \
  REQUIRED(diagnose_report)                     \
  REQUIRED(sampling_warnings)                   \
  REQUIRED(wa_n_columns)                        \
  REQUIRED(n_output_columns)                    \
  REQUIRED(wa_row)                              \
  REQUIRED(transformed_data_rng)                \
  REQUIRED(mir_has_transformed_data_rng)        \
  REQUIRED(optimize_opts_init)                  \
  REQUIRED(optimize)                            \
  REQUIRED(fixed_param_opts_init)               \
  REQUIRED(fixed_param_opts_check)              \
  REQUIRED(fixed_param_n_draws)                 \
  REQUIRED(fixed_param)                         \
  REQUIRED(laplace_opts_init)                   \
  REQUIRED(laplace_opts_check)                  \
  REQUIRED(laplace_sample)                      \
  REQUIRED(pathfinder_opts_init)                \
  REQUIRED(pathfinder_opts_check)               \
  REQUIRED(pathfinder_max_draws)                \
  REQUIRED(pathfinder)                          \
  REQUIRED(variational_opts_init)               \
  REQUIRED(variational_opts_check)              \
  REQUIRED(variational)

#define DECLARE(name) static __typeof__(stanli_##name)* p_##name;
STANLI_ENTRY_POINTS(DECLARE, DECLARE)
#undef DECLARE

#define CLEAR(name) p_##name = NULL;
static void unbind_all(void){STANLI_ENTRY_POINTS(CLEAR, CLEAR)}
#undef CLEAR

/* The structs of stanli_capi.h against the runtime's own layout table.
 * Returns the name of the first struct that differs, or NULL. */
#define LAYOUT(T, f) {#T, #f, offsetof(T, f), sizeof(((T*)0)->f), sizeof(T)}
static const stanli_field_layout k_layouts[] = {
  LAYOUT(stanli_sample_opts, struct_size),
  LAYOUT(stanli_sample_opts, seed),
  LAYOUT(stanli_sample_opts, chains),
  LAYOUT(stanli_sample_opts, chain_id),
  LAYOUT(stanli_sample_opts, warmup),
  LAYOUT(stanli_sample_opts, samples),
  LAYOUT(stanli_sample_opts, thin),
  LAYOUT(stanli_sample_opts, delta),
  LAYOUT(stanli_sample_opts, max_depth),
  LAYOUT(stanli_sample_opts, save_warmup),
  LAYOUT(stanli_sample_opts, init_radius),
  LAYOUT(stanli_sample_opts, inits),
  LAYOUT(stanli_sample_opts, num_threads),
  LAYOUT(stanli_sample_opts, resume_in),
  LAYOUT(stanli_sample_opts, resume_in_len),
  LAYOUT(stanli_sample_opts, resume_out),
  LAYOUT(stanli_sample_opts, refresh),
  LAYOUT(stanli_sample_opts, compute_values),
  LAYOUT(stanli_sample_opts, log_messages),
  LAYOUT(stanli_sample_opts, allow_relaxed),
  LAYOUT(stanli_sample_report, struct_size),
  LAYOUT(stanli_sample_report, warmup_seconds),
  LAYOUT(stanli_sample_report, sampling_seconds),
  LAYOUT(stanli_sample_report, n_divergent),
  LAYOUT(stanli_sample_report, n_max_treedepth),
  LAYOUT(stanli_sample_report, n_grad_evals),
  LAYOUT(stanli_sample_report, setup_seconds),
  LAYOUT(stanli_metric_opts, struct_size),
  LAYOUT(stanli_metric_opts, metric),
  LAYOUT(stanli_metric_opts, inv_metric),
  LAYOUT(stanli_metric_opts, step_size),
  LAYOUT(stanli_metric_opts, adapt_engaged),
  LAYOUT(stanli_metric_opts, adapt_metric),
  LAYOUT(stanli_metric_opts, adapted_step_size),
  LAYOUT(stanli_metric_opts, adapted_inv_metric),
  LAYOUT(stanli_run_callbacks, struct_size),
  LAYOUT(stanli_run_callbacks, poll),
  LAYOUT(stanli_run_callbacks, poll_user),
  LAYOUT(stanli_run_callbacks, progress),
  LAYOUT(stanli_run_callbacks, progress_user),
  LAYOUT(stanli_run_callbacks, log),
  LAYOUT(stanli_run_callbacks, log_user),
  LAYOUT(stanli_run_callbacks, draw),
  LAYOUT(stanli_run_callbacks, draw_user),
  LAYOUT(stanli_run_callbacks, step),
  LAYOUT(stanli_run_callbacks, step_user),
  LAYOUT(stanli_run_callbacks, path),
  LAYOUT(stanli_run_callbacks, path_user),
  LAYOUT(stanli_run_callbacks, interrupted),
  LAYOUT(stanli_walnuts_opts, struct_size),
  LAYOUT(stanli_walnuts_opts, seed),
  LAYOUT(stanli_walnuts_opts, chains),
  LAYOUT(stanli_walnuts_opts, chain_id),
  LAYOUT(stanli_walnuts_opts, warmup),
  LAYOUT(stanli_walnuts_opts, samples),
  LAYOUT(stanli_walnuts_opts, max_error),
  LAYOUT(stanli_walnuts_opts, init_radius),
  LAYOUT(stanli_walnuts_opts, init),
  LAYOUT(stanli_walnuts_opts, num_threads),
  LAYOUT(stanli_walnuts_opts, refresh),
  LAYOUT(stanli_optimize_opts, struct_size),
  LAYOUT(stanli_optimize_opts, seed),
  LAYOUT(stanli_optimize_opts, chain_id),
  LAYOUT(stanli_optimize_opts, iter),
  LAYOUT(stanli_optimize_opts, jacobian),
  LAYOUT(stanli_optimize_opts, init_alpha),
  LAYOUT(stanli_optimize_opts, tol_obj),
  LAYOUT(stanli_optimize_opts, tol_rel_obj),
  LAYOUT(stanli_optimize_opts, tol_grad),
  LAYOUT(stanli_optimize_opts, tol_rel_grad),
  LAYOUT(stanli_optimize_opts, tol_param),
  LAYOUT(stanli_optimize_opts, history_size),
  LAYOUT(stanli_optimize_opts, init_radius),
  LAYOUT(stanli_optimize_opts, init),
  LAYOUT(stanli_fixed_param_opts, struct_size),
  LAYOUT(stanli_fixed_param_opts, seed),
  LAYOUT(stanli_fixed_param_opts, chains),
  LAYOUT(stanli_fixed_param_opts, chain_id),
  LAYOUT(stanli_fixed_param_opts, samples),
  LAYOUT(stanli_fixed_param_opts, thin),
  LAYOUT(stanli_fixed_param_opts, init_radius),
  LAYOUT(stanli_fixed_param_opts, inits),
  LAYOUT(stanli_fixed_param_opts, refresh),
  LAYOUT(stanli_laplace_opts, struct_size),
  LAYOUT(stanli_laplace_opts, seed),
  LAYOUT(stanli_laplace_opts, draws),
  LAYOUT(stanli_laplace_opts, jacobian),
  LAYOUT(stanli_laplace_opts, calculate_lp),
  LAYOUT(stanli_laplace_opts, refresh),
  LAYOUT(stanli_pathfinder_opts, struct_size),
  LAYOUT(stanli_pathfinder_opts, seed),
  LAYOUT(stanli_pathfinder_opts, chain_id),
  LAYOUT(stanli_pathfinder_opts, num_paths),
  LAYOUT(stanli_pathfinder_opts, num_draws),
  LAYOUT(stanli_pathfinder_opts, num_psis_draws),
  LAYOUT(stanli_pathfinder_opts, num_elbo_draws),
  LAYOUT(stanli_pathfinder_opts, max_lbfgs_iters),
  LAYOUT(stanli_pathfinder_opts, history_size),
  LAYOUT(stanli_pathfinder_opts, init_alpha),
  LAYOUT(stanli_pathfinder_opts, tol_obj),
  LAYOUT(stanli_pathfinder_opts, tol_rel_obj),
  LAYOUT(stanli_pathfinder_opts, tol_grad),
  LAYOUT(stanli_pathfinder_opts, tol_rel_grad),
  LAYOUT(stanli_pathfinder_opts, tol_param),
  LAYOUT(stanli_pathfinder_opts, init_radius),
  LAYOUT(stanli_pathfinder_opts, inits),
  LAYOUT(stanli_pathfinder_opts, psis_resample),
  LAYOUT(stanli_pathfinder_opts, calculate_lp),
  LAYOUT(stanli_pathfinder_opts, refresh),
  LAYOUT(stanli_variational_opts, struct_size),
  LAYOUT(stanli_variational_opts, seed),
  LAYOUT(stanli_variational_opts, chain_id),
  LAYOUT(stanli_variational_opts, algorithm),
  LAYOUT(stanli_variational_opts, iter),
  LAYOUT(stanli_variational_opts, grad_samples),
  LAYOUT(stanli_variational_opts, elbo_samples),
  LAYOUT(stanli_variational_opts, eta),
  LAYOUT(stanli_variational_opts, adapt_engaged),
  LAYOUT(stanli_variational_opts, adapt_iter),
  LAYOUT(stanli_variational_opts, tol_rel_obj),
  LAYOUT(stanli_variational_opts, eval_elbo),
  LAYOUT(stanli_variational_opts, output_samples),
  LAYOUT(stanli_variational_opts, init_radius),
  LAYOUT(stanli_variational_opts, init),
  LAYOUT(stanli_pathfinder_init_opts, struct_size),
  LAYOUT(stanli_pathfinder_init_opts, num_iterations),
  LAYOUT(stanli_pathfinder_init_opts, num_elbo_draws),
  LAYOUT(stanli_pathfinder_init_opts, history_size),
  LAYOUT(stanli_pathfinder_init_opts, init_radius),
  LAYOUT(stanli_model_opts, struct_size),
  LAYOUT(stanli_model_opts, seed),
  LAYOUT(stanli_model_opts, threads_per_chain),
  LAYOUT(stanli_model_opts, execution_report),
  LAYOUT(stanli_model_opts, parallel_write_array),
  LAYOUT(stanli_model_opts, parallel_blas),
};
static const stanli_field_layout k_walnuts_out_layouts[] = {
    LAYOUT(stanli_walnuts_outputs, struct_size),
    LAYOUT(stanli_walnuts_outputs, inv_metric),
    LAYOUT(stanli_walnuts_outputs, warmup_seconds),
    LAYOUT(stanli_walnuts_outputs, sampling_seconds),
    LAYOUT(stanli_walnuts_outputs, walnuts_stats),
};
#undef LAYOUT

static const char* layout_mismatch(void) {
  const stanli_field_layout* runtime = p_field_layouts();
  const int64_t n = p_n_field_layouts();
  for (size_t i = 0; i < sizeof k_layouts / sizeof k_layouts[0]; ++i) {
    const stanli_field_layout* ours = &k_layouts[i];
    const char* type = ours->type;
    int found = 0;
    for (int64_t j = 0; j < n && !found; ++j) {
      if (strcmp(runtime[j].type, type) != 0 ||
          strcmp(runtime[j].field, ours->field) != 0)
        continue;
      found = runtime[j].offset == ours->offset &&
              runtime[j].size == ours->size &&
              runtime[j].type_size == ours->type_size;
    }
    if (!found) return type;
  }
  if (p_sample_walnuts_ex != NULL) {
    for (size_t i = 0;
         i < sizeof k_walnuts_out_layouts / sizeof k_walnuts_out_layouts[0];
         ++i) {
      const stanli_field_layout* ours = &k_walnuts_out_layouts[i];
      const char* type = ours->type;
      int found = 0;
      for (int64_t j = 0; j < n && !found; ++j) {
        if (strcmp(runtime[j].type, type) != 0 ||
            strcmp(runtime[j].field, ours->field) != 0)
          continue;
        found = runtime[j].offset == ours->offset &&
                runtime[j].size == ours->size &&
                runtime[j].type_size == ours->type_size;
      }
      if (!found) return type;
    }
  }
  return NULL;
}

/* Undoes a failed dlopen load completely, so that nothing points into the
 * library and the built-in runtime can still be bound. */
static SEXP load_failed(const char* msg) {
  SEXP out = PROTECT(mkString(msg));
  unbind_all();
  dl_close(g_lib);
  g_lib = NULL;
  UNPROTECT(1);
  return out;
}

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(void (*)(void)) == sizeof(void*),
               "POSIX/Windows dynamic loading expects function and object "
               "pointers to have equal size");
#else
typedef char stanli_fn_ptr_size_check_[(sizeof(void (*)(void)) == sizeof(void*))
                                           ? 1
                                           : -1];
#endif

#define BIND_REQUIRED(name)                                                  \
  {                                                                          \
    void* stanli_sym_ = dl_sym(g_lib, "stanli_" #name);                      \
    memcpy(&p_##name, &stanli_sym_, sizeof p_##name);                        \
    if (p_##name == NULL)                                                    \
      return load_failed("missing symbol in stanli library: stanli_" #name); \
  }

#define BIND_OPTIONAL(name)                             \
  {                                                     \
    void* stanli_sym_ = dl_sym(g_lib, "stanli_" #name); \
    memcpy(&p_##name, &stanli_sym_, sizeof p_##name);   \
  }

/* Loads the runtime at `path` with dlopen. Returns "" on success, else the
 * reason, with nothing bound. */
SEXP stanli_bridge_load(SEXP path) {
  if (g_mode == RUNTIME_EXTERNAL) return mkString("");
  if (g_mode == RUNTIME_BUILTIN)
    return mkString(
        "this session already uses the built-in runtime; restart R to load "
        "another");
  g_lib = dl_open(CHAR(STRING_ELT(path, 0)));
  if (g_lib == NULL) return mkString(dl_error());

  /* Before anything else. The runtime and this package are released
   * separately, so the runtime's structs can differ from the ones in
   * stanli_capi.h. If a field moved, every call would still succeed and
   * read the wrong offsets. Refuse instead. */
  BIND_REQUIRED(abi_version)
  if (p_abi_version() != STANLI_ABI_VERSION) {
    char msg[768];
    snprintf(msg, sizeof msg,
             "this stanli runtime speaks ABI version %d, but the R package "
             "was built against %d. %s",
             p_abi_version(), STANLI_ABI_VERSION,
             p_abi_version() < STANLI_ABI_VERSION
                 ? OLDER_RUNTIME_ADVICE
                 : "The runtime is newer than the package; update the "
                   "stanli R package.");
    return load_failed(msg);
  }
  BIND_REQUIRED(n_field_layouts)
  BIND_REQUIRED(field_layouts)
  STANLI_ENTRY_POINTS(BIND_REQUIRED, BIND_OPTIONAL) {
    const char* bad = layout_mismatch();
    if (bad != NULL) {
      char msg[768];
      snprintf(msg, sizeof msg,
               "this stanli runtime lays out %s differently from the R "
               "package's copy. " OLDER_RUNTIME_ADVICE,
               bad);
      return load_failed(msg);
    }
  }
  {
    const char* p = CHAR(STRING_ELT(path, 0));
    g_lib_path = malloc(strlen(p) + 1);
    if (g_lib_path != NULL) memcpy(g_lib_path, p, strlen(p) + 1);
  }
  g_mode = RUNTIME_EXTERNAL;
  p_capture_messages(1);
  return mkString("");
}

#undef BIND_REQUIRED
#undef BIND_OPTIONAL

/* Binds the runtime compiled into this library. Its C API has hidden
 * visibility, so it is called directly rather than looked up by name. */
SEXP stanli_bridge_load_builtin(void) {
#ifdef STANLI_BUILTIN_RUNTIME
  if (g_mode == RUNTIME_EXTERNAL)
    return mkString(
        "this session already uses a stanli runtime loaded from "
        "a file");
  if (g_mode == RUNTIME_NONE) {
#define BIND_BUILTIN(name) p_##name = &stanli_##name;
    STANLI_ENTRY_POINTS(BIND_BUILTIN, BIND_BUILTIN)
#undef BIND_BUILTIN
    g_mode = RUNTIME_BUILTIN;
    p_capture_messages(1);
  }
  return mkString("");
#else
  return mkString("this build of the stanli package has no built-in runtime");
#endif
}

SEXP stanli_bridge_loaded(void) {
  return ScalarLogical(g_mode != RUNTIME_NONE);
}

/* list(mode = "none", "builtin" or "external", builtin = whether this
 * library has a built-in runtime, path = the file loaded in external mode,
 * else NA). */
SEXP stanli_bridge_info(void) {
  const char* names[] = {"mode", "builtin", "path", ""};
  SEXP out = PROTECT(mkNamed(VECSXP, names));
  SET_VECTOR_ELT(out, 0,
                 mkString(g_mode == RUNTIME_BUILTIN    ? "builtin"
                          : g_mode == RUNTIME_EXTERNAL ? "external"
                                                       : "none"));
#ifdef STANLI_BUILTIN_RUNTIME
  SET_VECTOR_ELT(out, 1, ScalarLogical(1));
#else
  SET_VECTOR_ELT(out, 1, ScalarLogical(0));
#endif
  SET_VECTOR_ELT(out, 2,
                 g_mode == RUNTIME_EXTERNAL && g_lib_path != NULL
                     ? mkString(g_lib_path)
                     : ScalarString(NA_STRING));
  UNPROTECT(1);
  return out;
}

static void require_loaded(void) {
  if (g_mode == RUNTIME_NONE)
    error(
        "the stanli runtime is not loaded; set STANLI_RUNTIME to a locally "
        "built library (or install from CRAN or R-universe), then restart or "
        "call stanli:::load_runtime()");
}

/* The model handle is an external pointer with a finalizer, so a model
 * that goes out of scope in R frees its arenas rather than leaking them
 * until the session ends. */
static void model_finalizer(SEXP ext) {
  stanli_model* m = R_ExternalPtrAddr(ext);
  if (m != NULL) {
    p_model_free(m);
    R_ClearExternalPtr(ext);
  }
}

static stanli_model* model_ptr(SEXP ext) {
  stanli_model* m = R_ExternalPtrAddr(ext);
  if (m == NULL) error("stanli model handle is no longer valid");
  return m;
}

static const char* file_label(SEXP file) {
  if (file == R_NilValue || XLENGTH(file) != 1) return NULL;
  return Rf_translateCharUTF8(STRING_ELT(file, 0));
}

/* The runtime queues what the model prints and what the sampler reports,
 * because only this thread may call R's console API. Every entry point
 * drains the queue as soon as the native call returns, before any error()
 * can unwind, and the sampler callbacks drain it as they run so the text
 * keeps its order. */
static int messages_shown = 1;

typedef struct {
  char* text;
  size_t len;
  char* copy;
} flush_msg_ctx;

static SEXP copy_message_body(void* data) {
  flush_msg_ctx* ctx = (flush_msg_ctx*)data;
  ctx->copy = R_alloc(ctx->len + 1, 1);
  memcpy(ctx->copy, ctx->text, ctx->len + 1);
  return R_NilValue;
}

static void free_message_text_cleanup(void* data) {
  flush_msg_ctx* ctx = (flush_msg_ctx*)data;
  if (ctx->text != NULL) {
    p_string_free(ctx->text);
    ctx->text = NULL;
  }
}

static void flush_messages(void) {
  char* text = p_take_messages();
  if (text == NULL) return;
  if (!messages_shown) {
    p_string_free(text);
    return;
  }
  const void* vmax = vmaxget();
  flush_msg_ctx ctx = {text, strlen(text), NULL};
  R_ExecWithCleanup(copy_message_body, &ctx, free_message_text_cleanup, &ctx);
  Rprintf("%s", ctx.copy);
  vmaxset(vmax);
}

static void flush_messages_cb(void* unused) {
  (void)unused;
  flush_messages();
}

typedef struct {
  stanli_model* m;
} owned_model_ctx;

static SEXP wrap_model_body(void* data) {
  owned_model_ctx* ctx = (owned_model_ctx*)data;
  flush_messages();
  SEXP ext = PROTECT(R_MakeExternalPtr(ctx->m, R_NilValue, R_NilValue));
  R_RegisterCFinalizerEx(ext, model_finalizer, TRUE);
  ctx->m = NULL;
  UNPROTECT(1);
  return ext;
}

static void wrap_model_cleanup(void* data) {
  owned_model_ctx* ctx = (owned_model_ctx*)data;
  if (ctx->m != NULL) {
    p_model_free(ctx->m);
    ctx->m = NULL;
  }
}

SEXP stanli_r_model_new(SEXP mir, SEXP data_json, SEXP seed,
                        SEXP threads_per_chain, SEXP parallel_blas) {
  require_loaded();
  char err[8192];
  err[0] = '\0';
  const char* text = CHAR(STRING_ELT(mir, 0));
  const char* data = CHAR(STRING_ELT(data_json, 0));
  const uint32_t construction_seed = (uint32_t)asReal(seed);
  const int threads = asInteger(threads_per_chain);
  if (threads < 1) error("threads_per_chain must be positive");
  stanli_model_opts opts;
  p_model_opts_init(&opts);
  opts.seed = construction_seed;
  opts.threads_per_chain = threads;
  opts.parallel_blas = asLogical(parallel_blas) == TRUE;
  stanli_model* m = p_model_new_with_opts(text, data, &opts, err, sizeof err);
  if (m == NULL) {
    flush_messages();
    error("%s", err[0] ? err : "stanli: model compilation failed");
  }
  owned_model_ctx ctx = {m};
  return R_ExecWithCleanup(wrap_model_body, &ctx, wrap_model_cleanup, &ctx);
}

SEXP stanli_r_reduce_sum_count(SEXP m) {
  require_loaded();
  return ScalarInteger(p_reduce_sum_count(model_ptr(m)));
}
SEXP stanli_r_reduce_sum_fallbacks(SEXP m) {
  require_loaded();
  const stanli_model* mm = model_ptr(m);
  const int64_t n = p_n_reduce_sum_fallbacks(mm);
  SEXP out = PROTECT(allocVector(STRSXP, (R_xlen_t)n));
  for (int64_t i = 0; i < n; ++i)
    SET_STRING_ELT(out, (R_xlen_t)i,
                   mkCharCE(p_reduce_sum_fallback(mm, i), CE_UTF8));
  UNPROTECT(1);
  return out;
}

/* list(kind = character, text = character) with room for n messages, which
 * set_compiler_message fills in. kind is "warning" for
 * STANLI_COMPILER_WARNING, else "other". */
static SEXP compiler_messages(int64_t n) {
  const char* names[] = {"kind", "text", ""};
  SEXP out = PROTECT(mkNamed(VECSXP, names));
  SET_VECTOR_ELT(out, 0, allocVector(STRSXP, (R_xlen_t)n));
  SET_VECTOR_ELT(out, 1, allocVector(STRSXP, (R_xlen_t)n));
  UNPROTECT(1);
  return out;
}

static void set_compiler_message(SEXP out, int64_t i,
                                 stanli_compiler_message_kind kind,
                                 const char* text) {
  SET_STRING_ELT(VECTOR_ELT(out, 0), (R_xlen_t)i,
                 mkChar(kind == STANLI_COMPILER_WARNING ? "warning" : "other"));
  SET_STRING_ELT(VECTOR_ELT(out, 1), (R_xlen_t)i, mkCharCE(text, CE_UTF8));
}

/* list(name = character, dims = list of integer vectors): the constrained
 * parameters when `parameters` is TRUE, else the output columns. */
SEXP stanli_r_variables(SEXP m, SEXP parameters) {
  require_loaded();
  const stanli_model* mm = model_ptr(m);
  const int set = asLogical(parameters) == TRUE ? 0 : 2;
  const int64_t n = p_n_variables(mm, set);
  SEXP names = PROTECT(allocVector(STRSXP, (R_xlen_t)n));
  SEXP dims = PROTECT(allocVector(VECSXP, (R_xlen_t)n));
  for (int64_t i = 0; i < n; ++i) {
    SET_STRING_ELT(names, (R_xlen_t)i,
                   mkCharCE(p_variable_name(mm, set, i), CE_UTF8));
    const int64_t nd = p_variable_n_dims(mm, set, i);
    SEXP d = PROTECT(allocVector(INTSXP, (R_xlen_t)nd));
    for (int64_t k = 0; k < nd; ++k)
      INTEGER(d)[k] = (int)p_variable_dim(mm, set, i, k);
    SET_VECTOR_ELT(dims, (R_xlen_t)i, d);
    UNPROTECT(1);
  }
  const char* fields[] = {"name", "dims", ""};
  SEXP out = PROTECT(mkNamed(VECSXP, fields));
  SET_VECTOR_ELT(out, 0, names);
  SET_VECTOR_ELT(out, 1, dims);
  UNPROTECT(3);
  return out;
}

SEXP stanli_r_has_embedded_stanc(void) {
  require_loaded();
  return ScalarLogical(p_has_embedded_stanc());
}

typedef struct {
  stanli_compilation* c;
  const char* mir;
} owned_compilation_ctx;

static SEXP stan_to_mir_body(void* data) {
  owned_compilation_ctx* ctx = (owned_compilation_ctx*)data;
  flush_messages();
  SEXP result = PROTECT(ScalarString(mkCharCE(ctx->mir, CE_UTF8)));
  const int64_t n_messages = p_compilation_n_messages(ctx->c);
  SEXP messages = PROTECT(compiler_messages(n_messages));
  for (int64_t i = 0; i < n_messages; ++i)
    set_compiler_message(messages, i, p_compilation_message_kind(ctx->c, i),
                         p_compilation_message(ctx->c, i));
  setAttrib(result, install("messages"), messages);
  UNPROTECT(2);
  return result;
}

static void stan_to_mir_cleanup(void* data) {
  owned_compilation_ctx* ctx = (owned_compilation_ctx*)data;
  if (ctx->c != NULL) {
    p_compilation_free(ctx->c);
    ctx->c = NULL;
  }
}

SEXP stanli_r_stan_to_mir(SEXP code, SEXP include_paths, SEXP file,
                          SEXP model_only) {
  require_loaded();
  const size_t count = (size_t)XLENGTH(include_paths);
  const char** paths = (const char**)R_alloc(count, sizeof(char*));
  for (size_t i = 0; i < count; ++i)
    paths[i] = Rf_translateCharUTF8(STRING_ELT(include_paths, i));
  stanli_compilation* c = p_compile_stan(
      Rf_translateCharUTF8(STRING_ELT(code, 0)), file_label(file), paths, count,
      asLogical(model_only) == TRUE);
  if (c == NULL) {
    flush_messages();
    error("stanli: out of memory compiling Stan source");
  }
  const char* mir = p_compilation_mir(c);
  if (mir == NULL) {
    const char* e = p_compilation_error(c);
    char err[8192];
    snprintf(err, sizeof err, "%s",
             e && e[0] ? e : "Stan source compilation failed");
    p_compilation_free(c);
    flush_messages();
    error("%s", err);
  }
  owned_compilation_ctx ctx = {c, mir};
  return R_ExecWithCleanup(stan_to_mir_body, &ctx, stan_to_mir_cleanup, &ctx);
}
/* One declared type as cmdstanr's model$variables() gives it: `type` is
 * the kind's name, or for a tuple a list of its parts' declarations, and
 * `dimensions` is the number of extents. `dims` holds the extents, NA for
 * one that depends on data. */
static const char* const kind_names[] = {
    "int",           "real",   "complex",        "vector",
    "row_vector",    "matrix", "complex_vector", "complex_row_vector",
    "complex_matrix"};

static SEXP declared_type(const stanli_data_declarations* d, int64_t type) {
  const stanli_type_kind kind = p_type_kind_of(d, type);
  const int64_t n_dims = p_type_n_dims(d, type);
  const char* fields[] = {"type", "dimensions", "dims", ""};
  SEXP out = PROTECT(mkNamed(VECSXP, fields));
  if (kind == STANLI_TYPE_TUPLE) {
    const int64_t n = p_type_n_parts(d, type);
    SEXP parts = PROTECT(allocVector(VECSXP, (R_xlen_t)n));
    for (int64_t k = 0; k < n; ++k)
      SET_VECTOR_ELT(parts, (R_xlen_t)k,
                     declared_type(d, p_type_part(d, type, k)));
    SET_VECTOR_ELT(out, 0, parts);
    UNPROTECT(1);
  } else if (kind >= STANLI_TYPE_INT && kind <= STANLI_TYPE_COMPLEX_MATRIX) {
    SET_VECTOR_ELT(out, 0, mkString(kind_names[kind]));
  } else {
    UNPROTECT(1);
    error("stanli: a data declaration has an unknown type");
  }
  SET_VECTOR_ELT(out, 1, ScalarInteger((int)n_dims));
  SEXP dims = PROTECT(allocVector(INTSXP, (R_xlen_t)n_dims));
  for (int64_t k = 0; k < n_dims; ++k) {
    const int64_t extent = p_type_dim(d, type, k);
    INTEGER(dims)[k] = extent < 0 ? NA_INTEGER : (int)extent;
  }
  SET_VECTOR_ELT(out, 2, dims);
  UNPROTECT(2);
  return out;
}

typedef struct {
  stanli_data_declarations* d;
} owned_decls_ctx;

static SEXP declarations_body(void* data) {
  owned_decls_ctx* ctx = (owned_decls_ctx*)data;
  stanli_data_declarations* d = ctx->d;
  const int64_t n = p_data_declarations_n(d);
  SEXP out = PROTECT(allocVector(VECSXP, (R_xlen_t)n));
  SEXP names = PROTECT(allocVector(STRSXP, (R_xlen_t)n));
  for (int64_t i = 0; i < n; ++i) {
    SET_STRING_ELT(names, (R_xlen_t)i,
                   mkCharCE(p_data_declaration_name(d, i), CE_UTF8));
    SET_VECTOR_ELT(out, (R_xlen_t)i,
                   declared_type(d, p_data_declaration_type(d, i)));
  }
  setAttrib(out, R_NamesSymbol, names);
  UNPROTECT(2);
  return out;
}

static void declarations_cleanup(void* data) {
  owned_decls_ctx* ctx = (owned_decls_ctx*)data;
  if (ctx->d != NULL) {
    p_data_declarations_free(ctx->d);
    ctx->d = NULL;
  }
}

/* A block's declarations, by name, or NULL for a runtime without them. */
static SEXP declarations(SEXP mir,
                         __typeof__(stanli_data_declarations_new)* make) {
  require_loaded();
  if (make == NULL || p_data_declarations_n == NULL) return R_NilValue;
  char err[8192];
  err[0] = '\0';
  stanli_data_declarations* d = make(CHAR(STRING_ELT(mir, 0)), err, sizeof err);
  if (d == NULL) error("%s", err[0] ? err : "stanli: cannot read the MIR");
  owned_decls_ctx ctx = {d};
  return R_ExecWithCleanup(declarations_body, &ctx, declarations_cleanup, &ctx);
}

SEXP stanli_r_data_declarations(SEXP mir) {
  return declarations(mir, p_data_declarations_new);
}

SEXP stanli_r_parameter_declarations(SEXP mir) {
  return declarations(mir, p_parameter_declarations_new);
}

SEXP stanli_r_thread_safe(void) {
  require_loaded();
  return ScalarLogical(p_thread_safe());
}
SEXP stanli_r_build_id(void) {
  require_loaded();
  return ScalarString(mkCharCE(p_build_id(), CE_UTF8));
}
typedef struct {
  char* text;
  size_t len;
} owned_utf8_string;

static SEXP owned_utf8_to_sexp_body(void* data) {
  const owned_utf8_string* s = (const owned_utf8_string*)data;
  return ScalarString(mkCharLenCE(s->text, (int)s->len, CE_UTF8));
}

static void owned_utf8_cleanup(void* data) {
  owned_utf8_string* s = (owned_utf8_string*)data;
  if (s->text != NULL) {
    p_string_free(s->text);
    s->text = NULL;
  }
}

static SEXP take_owned_utf8(char* text) {
  const size_t len = strlen(text);
  if (len > (size_t)INT_MAX) {
    p_string_free(text);
    error("bridgestan_data payload exceeds R's maximum string length");
  }
  owned_utf8_string s = {text, len};
  return R_ExecWithCleanup(owned_utf8_to_sexp_body, &s, owned_utf8_cleanup, &s);
}

SEXP stanli_r_model_bridgestan_data(SEXP m, SEXP data, SEXP mir, SEXP name,
                                    SEXP is_whitened) {
  require_loaded();
  char err[8192] = {0};
  const char* data_s = Rf_translateCharUTF8(STRING_ELT(data, 0));
  const char* mir_s = Rf_translateCharUTF8(STRING_ELT(mir, 0));
  const char* name_s = Rf_translateCharUTF8(STRING_ELT(name, 0));
  (void)is_whitened;
  char* payload = p_model_bridgestan_data(model_ptr(m), data_s, mir_s, name_s,
                                          err, sizeof err);
  if (payload == NULL) error("%s", err[0] ? err : "bridgestan_data failed");
  return take_owned_utf8(payload);
}

SEXP stanli_r_n_unconstrained(SEXP m) {
  require_loaded();
  return ScalarInteger((int)p_n_unconstrained(model_ptr(m)));
}

/* Read-only validity check for handles serialized through saveRDS(). */
SEXP stanli_r_model_alive(SEXP m) {
  return ScalarLogical(TYPEOF(m) == EXTPTRSXP && R_ExternalPtrAddr(m) != NULL);
}

/* RStan constrain_pars includes transformed parameters and generated
 * quantities. Use the existing model's write-array path and RNG stream. */
SEXP stanli_r_write_array(SEXP m, SEXP q) {
  require_loaded();
  stanli_model* mm = model_ptr(m);
  const int64_t n = p_n_unconstrained(mm);
  if (TYPEOF(q) != REALSXP || XLENGTH(q) != n)
    error("upars must contain %lld unconstrained values", (long long)n);
  SEXP out = PROTECT(allocVector(REALSXP, (R_xlen_t)p_n_output_columns(mm)));
  const int rc = p_wa_n_columns(mm) > 0 ? p_wa_row(mm, REAL(q), REAL(out))
                                        : p_constrain(mm, REAL(q), REAL(out));
  flush_messages();
  if (rc != 0) {
    UNPROTECT(1);
    error(
        "constrain_pars failed while evaluating parameter transforms, "
        "transformed parameters, or generated quantities");
  }
  UNPROTECT(1);
  return out;
}

/* An error for a failed stanli_grad, by its stanli_eval_status. */
static void eval_error(int status, const char* message) {
  const char* what =
      status == STANLI_EVAL_REJECTED ? "the log density rejected this point"
      : status == STANLI_EVAL_INTERNAL_ERROR
          ? "log density evaluation failed inside stanli at this point (this "
            "is a bug in stanli; please report it)"
          : "log density evaluation failed at this point";
  error("%s: %s", what, message);
}

/* Value-only evaluation avoids a reverse pass; gradient evaluation reuses
 * the existing bridge routine and its domain-error handling below. */
SEXP stanli_r_log_prob(SEXP m, SEXP q) {
  require_loaded();
  stanli_model* mm = model_ptr(m);
  const int64_t n = p_n_unconstrained(mm);
  if (TYPEOF(q) != REALSXP || XLENGTH(q) != n)
    error("upars must contain %lld unconstrained values", (long long)n);
  double lp = 0;
  char err[4096];
  const int status = p_grad(mm, REAL(q), 1, &lp, NULL, err, sizeof err);
  flush_messages();
  if (status != 0) eval_error(status, err);
  return ScalarReal(lp);
}

/* The log density at the columns of q, an n_unconstrained x n_draws matrix,
 * on `threads` native threads (never a fork). Returns list(lp, status,
 * message): a failed point has lp -Inf and its stanli_eval_status, and
 * message is that of the lowest-numbered failure, or "". A runtime without
 * stanli_log_prob_batch evaluates the points one at a time on this thread,
 * and only with the Jacobian. */
SEXP stanli_r_log_prob_batch(SEXP m, SEXP q, SEXP jacobian, SEXP threads) {
  require_loaded();
  stanli_model* mm = model_ptr(m);
  const int64_t n = p_n_unconstrained(mm);
  if (TYPEOF(q) != REALSXP) error("the points must be a double matrix");
  if (n == 0 ? XLENGTH(q) != 0 : XLENGTH(q) % n != 0)
    error("each point must have %lld unconstrained values", (long long)n);
  const int use_jacobian = asLogical(jacobian);
  if (use_jacobian == NA_LOGICAL) error("jacobian must be TRUE or FALSE");
  const int n_threads = asInteger(threads);
  if (n_threads == NA_INTEGER) error("cores must be a count");
  R_xlen_t n_draws = 0;
  if (n > 0) {
    n_draws = XLENGTH(q) / n;
  } else {
    SEXP dim = getAttrib(q, R_DimSymbol);
    if (TYPEOF(dim) == INTSXP && XLENGTH(dim) == 2) n_draws = INTEGER(dim)[1];
  }
  SEXP lp = PROTECT(allocVector(REALSXP, n_draws));
  SEXP status = PROTECT(allocVector(INTSXP, n_draws));
  char err[4096];
  err[0] = '\0';
  int rc = STANLI_EVAL_OK;
  if (p_log_prob_batch != NULL) {
    rc =
        p_log_prob_batch(mm, REAL(q), (int64_t)n_draws, use_jacobian, n_threads,
                         REAL(lp), INTEGER(status), err, sizeof err);
  } else {
    if (!use_jacobian) {
      UNPROTECT(2);
      error(
          "jacobian = FALSE needs a newer stanli runtime; run "
          "stanli::install_stanli() to update it");
    }
    char why[4096];
    for (R_xlen_t d = 0; d < n_draws; ++d) {
      const int s =
          p_grad(mm, REAL(q) + d * n, 1, REAL(lp) + d, NULL, why, sizeof why);
      INTEGER(status)[d] = s;
      if (s != STANLI_EVAL_OK && rc == STANLI_EVAL_OK) {
        rc = s;
        snprintf(err, sizeof err, "%s", why);
      }
    }
  }
  flush_messages();
  if (rc == STANLI_EVAL_OK) err[0] = '\0';
  SEXP out = PROTECT(allocVector(VECSXP, 3));
  SET_VECTOR_ELT(out, 0, lp);
  SET_VECTOR_ELT(out, 1, status);
  SET_VECTOR_ELT(out, 2, mkString(err));
  SEXP names = PROTECT(allocVector(STRSXP, 3));
  SET_STRING_ELT(names, 0, mkChar("lp"));
  SET_STRING_ELT(names, 1, mkChar("status"));
  SET_STRING_ELT(names, 2, mkChar("message"));
  setAttrib(out, R_NamesSymbol, names);
  UNPROTECT(4);
  return out;
}

SEXP stanli_r_transformed_data_rng(SEXP m) {
  require_loaded();
  return ScalarLogical(p_transformed_data_rng(model_ptr(m)));
}

SEXP stanli_r_mir_has_transformed_data_rng(SEXP mir) {
  require_loaded();
  if (TYPEOF(mir) != STRSXP || LENGTH(mir) != 1 ||
      STRING_ELT(mir, 0) == NA_STRING)
    error("mir must be a single string");
  char err[8192];
  err[0] = '\0';
  const int found =
      p_mir_has_transformed_data_rng(CHAR(STRING_ELT(mir, 0)), err, sizeof err);
  if (found < 0) error("%s", err[0] ? err : "stanli: invalid MIR");
  return ScalarLogical(found != 0);
}

SEXP stanli_r_unconstrain_inits(SEXP m, SEXP json) {
  require_loaded();
  stanli_model* mm = model_ptr(m);
  const int64_t n = p_n_unconstrained(mm);
  SEXP q = PROTECT(allocVector(REALSXP, (R_xlen_t)n));
  char err[4096];
  err[0] = '\0';
  const int rc =
      p_unconstrain_inits(mm, CHAR(STRING_ELT(json, 0)), NULL, 0,
                          n > 0 ? REAL(q) : NULL, (size_t)n, err, sizeof err);
  flush_messages();
  if (rc != 0) {
    UNPROTECT(1);
    error("%s", err);
  }
  UNPROTECT(1);
  return q;
}

SEXP stanli_r_unconstrain_inits_partial(SEXP m, SEXP json, SEXP fallback_q) {
  require_loaded();
  stanli_model* mm = model_ptr(m);
  const int64_t n = p_n_unconstrained(mm);
  if (TYPEOF(fallback_q) != REALSXP)
    error("fallback_q must be a double vector");
  const size_t fb_len = (size_t)XLENGTH(fallback_q);
  SEXP q = PROTECT(allocVector(REALSXP, (R_xlen_t)n));
  char err[4096];
  err[0] = '\0';
  const int rc = p_unconstrain_inits(
      mm, CHAR(STRING_ELT(json, 0)), fb_len > 0 ? REAL(fallback_q) : NULL,
      fb_len, n > 0 ? REAL(q) : NULL, (size_t)n, err, sizeof err);
  flush_messages();
  if (rc != 0) {
    UNPROTECT(1);
    error("%s", err);
  }
  UNPROTECT(1);
  return q;
}

SEXP stanli_r_grad(SEXP m, SEXP q, SEXP jacobian) {
  require_loaded();
  stanli_model* mm = model_ptr(m);
  const int64_t n = p_n_unconstrained(mm);
  if (XLENGTH(q) != n)
    error("q has %lld elements, model has %lld unconstrained parameters",
          (long long)XLENGTH(q), (long long)n);
  const int use_jacobian = asLogical(jacobian);
  if (use_jacobian == NA_LOGICAL) error("jacobian must be TRUE or FALSE");
  SEXP grad = PROTECT(allocVector(REALSXP, (R_xlen_t)n));
  double lp = 0;
  char err[4096];
  const int status = p_grad(mm, REAL(q), use_jacobian == TRUE, &lp, REAL(grad),
                            err, sizeof err);
  flush_messages();
  if (status != 0) {
    UNPROTECT(1);
    eval_error(status, err);
  }
  SEXP out = PROTECT(allocVector(VECSXP, 2));
  SET_VECTOR_ELT(out, 0, ScalarReal(lp));
  SET_VECTOR_ELT(out, 1, grad);
  SEXP nm = PROTECT(allocVector(STRSXP, 2));
  SET_STRING_ELT(nm, 0, mkChar("lp"));
  SET_STRING_ELT(nm, 1, mkChar("grad"));
  setAttrib(out, R_NamesSymbol, nm);
  UNPROTECT(3);
  return out;
}

/* The condition that stopped the last poll, kept until interrupted_result()
 * takes it or the next call that polls clears it. */
static SEXP poll_condition = NULL;
/* Set when R_ToplevelExec catches an unwind during a callback (e.g. Rprintf or
 * flush_messages), because the interrupt may already have been consumed before
 * the next poll runs. */
static int poll_aborted = 0;

static void poll_reset(void) {
  if (poll_condition != NULL) R_ReleaseObject(poll_condition);
  poll_condition = NULL;
  poll_aborted = 0;
}

static void run_toplevel_checked(void (*fn)(void*), void* arg) {
  if (poll_aborted) return;
  if (!R_ToplevelExec(fn, arg)) poll_aborted = 1;
}

static SEXP run_interrupt_check(void* unused) {
  (void)unused;
  R_CheckUserInterrupt();
  return R_NilValue;
}

static SEXP keep_condition(SEXP cond, void* stopped) {
  poll_reset();
  R_PreserveObject(cond);
  poll_condition = cond;
  *(int*)stopped = 1;
  return R_NilValue;
}

/* R_CheckUserInterrupt raises a user interrupt, and also R errors such as a
 * setTimeLimit() limit. Either is caught here, unprinted, and kept so the R
 * side can raise it again once the runtime has returned. */
static void check_interrupt(void* stopped) {
  SEXP conds = PROTECT(allocVector(STRSXP, 2));
  SET_STRING_ELT(conds, 0, mkChar("error"));
  SET_STRING_ELT(conds, 1, mkChar("interrupt"));
  R_tryCatch(run_interrupt_check, NULL, conds, keep_condition, stopped, NULL,
             NULL);
  UNPROTECT(1);
}

/* 1 when R wants the call stopped. Nothing may longjmp through the
 * runtime's C++ frames, so R_ToplevelExec catches any other unwind too. */
static int poll_stop(void) {
  if (poll_aborted) return 1;
  int stopped = 0;
  if (!R_ToplevelExec(check_interrupt, &stopped)) {
    poll_aborted = 1;
    stopped = 1;
  }
  return stopped;
}

static int sample_poll(void* user) {
  (void)user;
  run_toplevel_checked(flush_messages_cb, NULL);
  return poll_stop();
}

/* What a stopped call returns; algorithm_interrupt() in R raises the
 * condition it holds, or an interrupt when it holds none. */
static SEXP interrupted_result(void) {
  const char* names[] = {"interrupted", "condition", ""};
  SEXP out = PROTECT(mkNamed(VECSXP, names));
  SET_VECTOR_ELT(out, 0, ScalarLogical(1));
  if (poll_condition != NULL) SET_VECTOR_ELT(out, 1, poll_condition);
  poll_reset();
  UNPROTECT(1);
  return out;
}

SEXP stanli_r_hessian(SEXP m, SEXP q) {
  require_loaded();
  poll_reset();
  stanli_model* mm = model_ptr(m);
  const int64_t n = p_n_unconstrained(mm);
  if (TYPEOF(q) != REALSXP || XLENGTH(q) != n)
    error("q has %lld elements, model has %lld unconstrained parameters",
          (long long)XLENGTH(q), (long long)n);
  SEXP grad = PROTECT(allocVector(REALSXP, (R_xlen_t)n));
  SEXP hess = PROTECT(allocMatrix(REALSXP, (int)n, (int)n));
  double lp = 0;
  char err[4096];
  err[0] = '\0';
  int interrupted = 0;
  stanli_run_callbacks cb;
  p_run_callbacks_init(&cb);
  cb.poll = sample_poll;
  cb.interrupted = &interrupted;
  const int rc =
      p_hessian(mm, REAL(q), &lp, REAL(grad), REAL(hess), &cb, err, sizeof err);
  flush_messages();
  if (rc != 0) {
    UNPROTECT(2);
    error("Hessian evaluation failed at this point: %s", err);
  }
  if (interrupted || poll_aborted) {
    UNPROTECT(2);
    return interrupted_result();
  }
  SEXP out = PROTECT(allocVector(VECSXP, 3));
  SET_VECTOR_ELT(out, 0, ScalarReal(lp));
  SET_VECTOR_ELT(out, 1, grad);
  SET_VECTOR_ELT(out, 2, hess);
  SEXP nm = PROTECT(allocVector(STRSXP, 3));
  SET_STRING_ELT(nm, 0, mkChar("lp"));
  SET_STRING_ELT(nm, 1, mkChar("grad"));
  SET_STRING_ELT(nm, 2, mkChar("hessian"));
  setAttrib(out, R_NamesSymbol, nm);
  UNPROTECT(4);
  return out;
}

static void require_whiten(void) {
  require_loaded();
  if (p_model_whiten == NULL || p_n_param_blocks == NULL ||
      p_param_block_name == NULL || p_param_block_size == NULL ||
      p_variable_n_annotations == NULL || p_variable_annotation == NULL)
    error(
        "this stanli runtime has no Laplace whitening. " OLDER_RUNTIME_ADVICE);
}

static void require_laplace_whiten(void) {
  require_whiten();
  if (p_laplace_whiten_opts_init == NULL || p_laplace_whiten == NULL ||
      p_whitening_report_init == NULL || p_whitening_get_report == NULL ||
      p_whitening_get_spec == NULL || p_whitening_get_theta == NULL ||
      p_whitening_outer_message == NULL || p_whitening_n_warnings == NULL ||
      p_whitening_warning == NULL || p_whitening_free == NULL)
    error(
        "this stanli runtime has no laplace_whiten "
        "builder. " OLDER_RUNTIME_ADVICE);
}

/* R numbers (or integers) holding whole numbers, as the runtime's int64
 * index arrays. */
static int64_t* index_array(SEXP x, const char* what) {
  SEXP d = PROTECT(coerceVector(x, REALSXP));
  const R_xlen_t len = XLENGTH(d);
  int64_t* out =
      (int64_t*)R_alloc((size_t)(len > 0 ? len : 1), sizeof(int64_t));
  for (R_xlen_t i = 0; i < len; ++i) {
    const double v = REAL(d)[i];
    if (!(v >= 0 && v < 9007199254740992.0 && v == floor(v))) {
      UNPROTECT(1);
      error("%s must hold non-negative whole numbers", what);
    }
    out[i] = (int64_t)v;
  }
  UNPROTECT(1);
  return out;
}

/* The low-rank part is NULL, or c with b and w as n * k row-major vectors. */
SEXP stanli_r_model_whiten(SEXP m, SEXP q_hat, SEXP perm, SEXP col_ptr,
                           SEXP row_idx, SEXP values, SEXP lowrank_c,
                           SEXP lowrank_b, SEXP lowrank_w) {
  require_whiten();
  const stanli_model* inner = model_ptr(m);
  const int64_t n = p_n_unconstrained(inner);
  if (TYPEOF(q_hat) != REALSXP || XLENGTH(q_hat) != n)
    error(
        "q_hat has %lld elements, the model has %lld unconstrained "
        "parameters",
        (long long)XLENGTH(q_hat), (long long)n);
  if (XLENGTH(perm) != n)
    error("perm has %lld elements, expected %lld", (long long)XLENGTH(perm),
          (long long)n);
  if (TYPEOF(values) != REALSXP || XLENGTH(row_idx) != XLENGTH(values) ||
      XLENGTH(col_ptr) != n + 1)
    error("L is not a %lld by %lld lower triangular CSC matrix", (long long)n,
          (long long)n);
  const int64_t* perm_i = index_array(perm, "perm");
  const int64_t* col_i = index_array(col_ptr, "the column pointers of L");
  const int64_t* row_i = index_array(row_idx, "the row indices of L");
  int64_t k = 0;
  const double* c = NULL;
  const double* b = NULL;
  const double* w = NULL;
  if (lowrank_c != R_NilValue) {
    if (TYPEOF(lowrank_c) != REALSXP || XLENGTH(lowrank_c) != n ||
        TYPEOF(lowrank_b) != REALSXP || TYPEOF(lowrank_w) != REALSXP ||
        XLENGTH(lowrank_b) != XLENGTH(lowrank_w) ||
        XLENGTH(lowrank_b) % n != 0 || XLENGTH(lowrank_b) == 0)
      error("lowrank must hold c of length %lld and b and w of n * k numbers",
            (long long)n);
    k = XLENGTH(lowrank_b) / n;
    c = REAL(lowrank_c);
    b = REAL(lowrank_b);
    w = REAL(lowrank_w);
  }
  char err[4096];
  err[0] = '\0';
  stanli_model* out =
      p_model_whiten(inner, REAL(q_hat), n, perm_i, col_i, row_i, REAL(values),
                     (int64_t)XLENGTH(values), k, c, b, w, err, sizeof err);
  flush_messages();
  if (out == NULL) error("%s", err[0] ? err : "stanli: whitening failed");
  SEXP ext = PROTECT(R_MakeExternalPtr(out, R_NilValue, R_NilValue));
  R_RegisterCFinalizerEx(ext, model_finalizer, TRUE);
  UNPROTECT(1);
  return ext;
}

/* list(name = character, annotations = list of character) for the declared
 * parameters. */
SEXP stanli_r_parameter_annotations(SEXP m) {
  require_whiten();
  const stanli_model* mm = model_ptr(m);
  const int64_t n = p_n_variables(mm, 0);
  SEXP names = PROTECT(allocVector(STRSXP, (R_xlen_t)n));
  SEXP notes = PROTECT(allocVector(VECSXP, (R_xlen_t)n));
  for (int64_t i = 0; i < n; ++i) {
    SET_STRING_ELT(names, (R_xlen_t)i,
                   mkCharCE(p_variable_name(mm, 0, i), CE_UTF8));
    const int64_t count = p_variable_n_annotations(mm, 0, i);
    SEXP v = PROTECT(allocVector(STRSXP, (R_xlen_t)count));
    for (int64_t k = 0; k < count; ++k)
      SET_STRING_ELT(v, (R_xlen_t)k,
                     mkCharCE(p_variable_annotation(mm, 0, i, k), CE_UTF8));
    SET_VECTOR_ELT(notes, (R_xlen_t)i, v);
    UNPROTECT(1);
  }
  const char* fields[] = {"name", "annotations", ""};
  SEXP out = PROTECT(mkNamed(VECSXP, fields));
  SET_VECTOR_ELT(out, 0, names);
  SET_VECTOR_ELT(out, 1, notes);
  UNPROTECT(3);
  return out;
}

static SEXP real_vector(R_xlen_t n, const double* x) {
  SEXP out = allocVector(REALSXP, n);
  if (n > 0) memcpy(REAL(out), x, (size_t)n * sizeof(double));
  return out;
}

static SEXP index_vector(R_xlen_t n, const int64_t* x) {
  SEXP out = allocVector(REALSXP, n);
  for (R_xlen_t i = 0; i < n; ++i) REAL(out)[i] = (double)x[i];
  return out;
}

static char* copy_text(const char* s) {
  const size_t len = strlen(s);
  char* out = (char*)R_alloc(len + 1, 1);
  memcpy(out, s, len + 1);
  return out;
}

static uint32_t check_uint32_seed(SEXP s, const char* name) {
  if ((!isReal(s) && !isInteger(s)) || XLENGTH(s) != 1)
    error("%s must be a single finite integer in [0, %u]", name, UINT32_MAX);
  double v;
  if (isInteger(s)) {
    const int iv = INTEGER(s)[0];
    if (iv == NA_INTEGER)
      error("%s must be a single finite integer in [0, %u]", name, UINT32_MAX);
    v = (double)iv;
  } else {
    v = REAL(s)[0];
  }
  if (!R_FINITE(v) || v < 0.0 || v > (double)UINT32_MAX || floor(v) != v)
    error("%s must be a single finite integer in [0, %u]", name, UINT32_MAX);
  return (uint32_t)v;
}

/* Validate that `optlist` is a named VECSXP containing exactly `expected`
 * (in any order, rejecting unnamed/empty/NA/duplicate/unexpected/missing
 * names) and return a new VECSXP holding each value in `expected` order.
 * VECTOR_ELT on an ALTREP list can allocate a fresh element that `optlist`
 * does not retain, so the result owns every element. The caller protects the
 * result until its last use of any element, including pointers from REAL(). */
static SEXP extract_named_options(SEXP optlist, const char* context,
                                  const char* const* expected,
                                  R_xlen_t n_expected) {
  if (TYPEOF(optlist) != VECSXP)
    error("%s: options must be a named list", context);
  const R_xlen_t n = XLENGTH(optlist);
  /* Protect before any further call: getAttrib can return a fresh object
   * (for example on an ALTREP list), and error() unwinds the protect stack. */
  SEXP names = PROTECT(getAttrib(optlist, R_NamesSymbol));
  if (TYPEOF(names) != STRSXP || XLENGTH(names) != n)
    error("%s: options must be a named list", context);
  SEXP resolved = PROTECT(allocVector(VECSXP, n_expected));
  int* seen =
      (int*)R_alloc((size_t)(n_expected > 0 ? n_expected : 1), sizeof(int));
  for (R_xlen_t j = 0; j < n_expected; ++j) seen[j] = 0;
  for (R_xlen_t i = 0; i < n; ++i) {
    SEXP nm = STRING_ELT(names, i);
    if (nm == NA_STRING)
      error("%s: option name at index %lld is NA", context, (long long)(i + 1));
    const char* key = CHAR(nm);
    if (key[0] == '\0')
      error("%s: option name at index %lld is empty", context,
            (long long)(i + 1));
    R_xlen_t match = -1;
    for (R_xlen_t j = 0; j < n_expected; ++j) {
      if (strcmp(key, expected[j]) == 0) {
        match = j;
        break;
      }
    }
    if (match < 0) error("%s: unexpected option '%s'", context, key);
    if (seen[match]) error("%s: duplicate option '%s'", context, key);
    seen[match] = 1;
    SET_VECTOR_ELT(resolved, match, VECTOR_ELT(optlist, i));
  }
  for (R_xlen_t j = 0; j < n_expected; ++j) {
    if (!seen[j])
      error("%s: missing required option '%s'", context, expected[j]);
  }
  UNPROTECT(2);
  return resolved;
}

SEXP stanli_r_resolve_latent_indices(SEXP m, SEXP latent) {
  require_loaded();
  if (p_resolve_latent_indices == NULL)
    error(
        "this stanli runtime has no laplace_whiten "
        "builder. " OLDER_RUNTIME_ADVICE);
  const stanli_model* mm = model_ptr(m);
  int64_t n_names = 0;
  const char** names = NULL;
  if (latent != R_NilValue) {
    if (TYPEOF(latent) != STRSXP || XLENGTH(latent) == 0)
      error("latent must be a character vector of parameter names");
    n_names = (int64_t)XLENGTH(latent);
    names = (const char**)R_alloc((size_t)n_names, sizeof(const char*));
    for (int64_t i = 0; i < n_names; ++i) {
      SEXP el = STRING_ELT(latent, (R_xlen_t)i);
      if (el == NA_STRING)
        error("latent must be a character vector of parameter names");
      names[i] = translateCharUTF8(el);
    }
  }
  const int64_t n = p_n_unconstrained(mm);
  int64_t* idx = (int64_t*)R_alloc((size_t)(n > 0 ? n : 1), sizeof(int64_t));
  int64_t out_len = 0;
  char err[4096];
  err[0] = '\0';
  if (p_resolve_latent_indices(mm, n_names, names, idx, &out_len, err,
                               sizeof err) != 0)
    error("%s", err[0] ? err : "invalid latent specification");
  SEXP out = allocVector(INTSXP, (R_xlen_t)out_len);
  for (int64_t i = 0; i < out_len; ++i) INTEGER(out)[i] = (int)(idx[i] + 1);
  return out;
}

/* stanli_laplace_whiten. options is a named list of {seed, max_outer,
 * inner_iter, pattern_tolerance, threshold, repair, clip, dense_pattern,
 * dense_hessian}, and latent the 0-based index. The result's index vectors
 * are 0-based, and b and w are n * rank row-major vectors. */
SEXP stanli_r_laplace_whiten(SEXP m, SEXP q_start, SEXP latent, SEXP options) {
  require_laplace_whiten();
  poll_reset();
  stanli_model* mm = model_ptr(m);
  const int64_t n = p_n_unconstrained(mm);
  if (TYPEOF(q_start) != REALSXP || XLENGTH(q_start) != n)
    error("the starting point must be a numeric vector of length %lld",
          (long long)n);
  const int64_t* iu = index_array(latent, "the latent index");
  static const char* const keys[] = {
      "seed",   "max_outer", "inner_iter",    "pattern_tolerance", "threshold",
      "repair", "clip",      "dense_pattern", "dense_hessian"};
  SEXP opt_fields = PROTECT(
      extract_named_options(options, "stanli_r_laplace_whiten", keys,
                            (R_xlen_t)(sizeof(keys) / sizeof(keys[0]))));
  stanli_laplace_whiten_opts o;
  p_laplace_whiten_opts_init(&o);
  o.seed = check_uint32_seed(VECTOR_ELT(opt_fields, 0), "seed");
  o.max_outer = asInteger(VECTOR_ELT(opt_fields, 1));
  o.inner_iter = asInteger(VECTOR_ELT(opt_fields, 2));
  o.pattern_tolerance = asReal(VECTOR_ELT(opt_fields, 3));
  o.threshold = asReal(VECTOR_ELT(opt_fields, 4));
  o.repair = asInteger(VECTOR_ELT(opt_fields, 5));
  o.clip = asReal(VECTOR_ELT(opt_fields, 6));
  o.dense_pattern = asLogical(VECTOR_ELT(opt_fields, 7));
  o.dense_hessian = asLogical(VECTOR_ELT(opt_fields, 8));
  UNPROTECT(1);
  char err[4096];
  err[0] = '\0';
  int interrupted = 0;
  stanli_run_callbacks cb;
  p_run_callbacks_init(&cb);
  cb.poll = sample_poll;
  cb.interrupted = &interrupted;
  stanli_whitening* r =
      p_laplace_whiten(mm, REAL(q_start), (int64_t)XLENGTH(latent), iu, &o, &cb,
                       err, sizeof err);
  flush_messages();
  if (interrupted || poll_aborted) return interrupted_result();
  if (r == NULL) error("laplace_whiten: %s", err[0] ? err : "unknown error");

  /* Copy everything out before any R allocation, which could jump past the
   * free. */
  stanli_whitening_report rep;
  p_whitening_report_init(&rep);
  p_whitening_get_report(r, &rep);
  const int64_t k = rep.rank;
  double* q_hat = (double*)R_alloc((size_t)n, sizeof(double));
  int64_t* perm = (int64_t*)R_alloc((size_t)n, sizeof(int64_t));
  int64_t* col = (int64_t*)R_alloc((size_t)n + 1, sizeof(int64_t));
  int64_t* row = (int64_t*)R_alloc((size_t)rep.nnz, sizeof(int64_t));
  double* values = (double*)R_alloc((size_t)rep.nnz, sizeof(double));
  double* c = (double*)R_alloc((size_t)n, sizeof(double));
  double* b = (double*)R_alloc((size_t)(n * k + 1), sizeof(double));
  double* w = (double*)R_alloc((size_t)(n * k + 1), sizeof(double));
  double* theta_start =
      (double*)R_alloc((size_t)rep.n_theta + 1, sizeof(double));
  double* theta_hat = (double*)R_alloc((size_t)rep.n_theta + 1, sizeof(double));
  p_whitening_get_spec(r, q_hat, perm, col, row, values, c, b, w);
  p_whitening_get_theta(r, theta_start, theta_hat);
  const char* message = copy_text(p_whitening_outer_message(r));
  const int64_t n_warnings = p_whitening_n_warnings(r);
  const char** warnings =
      (const char**)R_alloc((size_t)n_warnings + 1, sizeof(char*));
  for (int64_t i = 0; i < n_warnings; ++i)
    warnings[i] = copy_text(p_whitening_warning(r, i));
  p_whitening_free(r);

  const char* fields[] = {"q_hat",
                          "perm",
                          "col_ptr",
                          "row_idx",
                          "values",
                          "c",
                          "b",
                          "w",
                          "theta_start",
                          "theta_hat",
                          "rank",
                          "n_clipped",
                          "has_spectrum",
                          "min_eigenvalue",
                          "max_eigenvalue",
                          "n_colours",
                          "pattern_gradients",
                          "marginal_gradients",
                          "final_gradients",
                          "outer_iterations",
                          "outer_evaluations",
                          "outer_message",
                          "warnings",
                          ""};
  SEXP out = PROTECT(mkNamed(VECSXP, fields));
  SET_VECTOR_ELT(out, 0, real_vector(n, q_hat));
  SET_VECTOR_ELT(out, 1, index_vector(n, perm));
  SET_VECTOR_ELT(out, 2, index_vector(n + 1, col));
  SET_VECTOR_ELT(out, 3, index_vector(rep.nnz, row));
  SET_VECTOR_ELT(out, 4, real_vector(rep.nnz, values));
  SET_VECTOR_ELT(out, 5, real_vector(k ? n : 0, c));
  SET_VECTOR_ELT(out, 6, real_vector(n * k, b));
  SET_VECTOR_ELT(out, 7, real_vector(n * k, w));
  SET_VECTOR_ELT(out, 8, real_vector(rep.n_theta, theta_start));
  SET_VECTOR_ELT(out, 9, real_vector(rep.n_theta, theta_hat));
  SET_VECTOR_ELT(out, 10, ScalarInteger((int)k));
  SET_VECTOR_ELT(out, 11, ScalarInteger((int)rep.n_clipped));
  SET_VECTOR_ELT(out, 12, ScalarLogical(rep.has_spectrum != 0));
  SET_VECTOR_ELT(out, 13, ScalarReal(rep.min_eigenvalue));
  SET_VECTOR_ELT(out, 14, ScalarReal(rep.max_eigenvalue));
  SET_VECTOR_ELT(out, 15, ScalarInteger((int)rep.n_colors));
  SET_VECTOR_ELT(out, 16, ScalarInteger((int)rep.pattern_gradients));
  SET_VECTOR_ELT(out, 17, ScalarInteger((int)rep.marginal_gradients));
  SET_VECTOR_ELT(out, 18, ScalarInteger((int)rep.final_gradients));
  SET_VECTOR_ELT(out, 19, ScalarInteger((int)rep.outer_iterations));
  SET_VECTOR_ELT(out, 20, ScalarInteger((int)rep.outer_evaluations));
  SET_VECTOR_ELT(out, 21, mkString(message));
  SEXP warn = allocVector(STRSXP, (R_xlen_t)n_warnings);
  SET_VECTOR_ELT(out, 22, warn);
  for (int64_t i = 0; i < n_warnings; ++i)
    SET_STRING_ELT(warn, (R_xlen_t)i, mkChar(warnings[i]));
  UNPROTECT(1);
  return out;
}

static void fill_sample_opts(stanli_sample_opts* o, SEXP l) {
  static const char* const keys[] = {
      "seed",        "chains",      "warmup",    "samples",
      "thin",        "delta",       "max_depth", "save_warmup",
      "init_radius", "num_threads", "chain_id"};
  SEXP fields = PROTECT(extract_named_options(
      l, "sample options", keys, (R_xlen_t)(sizeof(keys) / sizeof(keys[0]))));
  p_sample_opts_init(o);
  o->seed = (uint32_t)asInteger(VECTOR_ELT(fields, 0));
  o->chains = asInteger(VECTOR_ELT(fields, 1));
  o->warmup = asInteger(VECTOR_ELT(fields, 2));
  o->samples = asInteger(VECTOR_ELT(fields, 3));
  o->thin = asInteger(VECTOR_ELT(fields, 4));
  o->delta = asReal(VECTOR_ELT(fields, 5));
  o->max_depth = asInteger(VECTOR_ELT(fields, 6));
  o->save_warmup = asLogical(VECTOR_ELT(fields, 7));
  o->init_radius = asReal(VECTOR_ELT(fields, 8));
  o->num_threads = asInteger(VECTOR_ELT(fields, 9));
  o->chain_id = asInteger(VECTOR_ELT(fields, 10));
  UNPROTECT(1);
}

typedef struct {
  int32_t chain_id;
  int64_t iteration;
  int64_t total;
  int32_t warmup;
  int64_t n_divergent;
  int64_t n_max_treedepth;
  int max_depth;
} sample_progress_ctx;

static void sample_progress_cb(void* arg) {
  const sample_progress_ctx* c = (const sample_progress_ctx*)arg;
  flush_messages();
  const int pct = c->total > 0 ? (int)(100 * c->iteration / c->total) : 100;
  Rprintf("Chain [%d] Iteration: %4lld / %lld [%3d%%]  (%s)", c->chain_id,
          (long long)c->iteration, (long long)c->total, pct,
          c->warmup ? "Warmup" : "Sampling");
  if (c->n_divergent > 0)
    Rprintf("  %lld divergent", (long long)c->n_divergent);
  if (c->n_max_treedepth > 0)
    Rprintf("%s%lld at max treedepth (%d)", c->n_divergent > 0 ? ", " : "  ",
            (long long)c->n_max_treedepth, c->max_depth);
  Rprintf("\n");
}

/* The runtime guarantees this is called on the thread that entered
 * stanli_r_sample, even when chains themselves run on worker threads. R's
 * console API is not thread-safe, so keep this callback deliberately tiny and
 * never call user R code from it. Rprintf checks for interrupts, so run the
 * flush and print under R_ToplevelExec so nothing longjmps through C++. */
static void sample_progress(int32_t chain_id, int64_t iteration, int64_t total,
                            int32_t warmup, int64_t n_divergent,
                            int64_t n_max_treedepth, void* user) {
  const int max_depth = *(const int*)user;
  sample_progress_ctx ctx = {chain_id,    iteration,       total,    warmup,
                             n_divergent, n_max_treedepth, max_depth};
  run_toplevel_checked(sample_progress_cb, &ctx);
}

static void print_sample_reports(const stanli_sample_opts* o, int64_t nchain,
                                 const stanli_sample_report* reports,
                                 const double* stats) {
  const int first_chain = o->chain_id > 0 ? o->chain_id : 1;
  for (int64_t c = 0; c < nchain; ++c) {
    const stanli_sample_report* r = reports + c;
    Rprintf("\nChain [%d] Elapsed Time: %.3f seconds (Warm-up)\n",
            first_chain + (int)c, r->warmup_seconds);
    Rprintf("                  %.3f seconds (Sampling)\n", r->sampling_seconds);
    Rprintf("                  %.3f seconds (Total)\n",
            r->warmup_seconds + r->sampling_seconds);
  }

  const int64_t need = p_sampling_warnings(o, reports, stats, NULL, 0);
  if (need > 1) {
    char* text = R_alloc((size_t)need, 1);
    p_sampling_warnings(o, reports, stats, text, (size_t)need);
    Rprintf("\n%s", text);
  }
}

static int coerce_pathfinder_init_int(SEXP val, const char* name) {
  if ((!isInteger(val) && !isReal(val)) || XLENGTH(val) != 1)
    error("pathfinder_init %s must be a positive integer", name);
  if (isInteger(val)) {
    const int iv = INTEGER(val)[0];
    if (iv == NA_INTEGER)
      error("pathfinder_init %s must be a positive integer", name);
    return iv;
  }
  const double v = REAL(val)[0];
  if (!R_FINITE(v) || floor(v) != v || v < (double)INT_MIN ||
      v > (double)INT_MAX)
    error("pathfinder_init %s must be a positive integer", name);
  return (int)v;
}

SEXP stanli_r_pathfinder_init_options(SEXP options) {
  require_loaded();
  if (p_pathfinder_init_opts_init == NULL ||
      p_pathfinder_init_opts_check == NULL)
    error(
        "this stanli runtime does not support pathfinder_init "
        "options. " OLDER_RUNTIME_ADVICE);
  if (TYPEOF(options) != VECSXP)
    error("pathfinder_init must be a named list of options");
  static const char* const keys[] = {"num_iterations", "num_elbo_draws",
                                     "history_size", "init_radius"};
  const R_xlen_t n_keys = (R_xlen_t)(sizeof(keys) / sizeof(keys[0]));
  stanli_pathfinder_init_opts o;
  p_pathfinder_init_opts_init(&o);
  const R_xlen_t n = XLENGTH(options);
  if (n > 0) {
    SEXP names = PROTECT(getAttrib(options, R_NamesSymbol));
    if (TYPEOF(names) != STRSXP || XLENGTH(names) != n) {
      UNPROTECT(1);
      error("pathfinder_init must be a named list of options");
    }
    int seen[4] = {0, 0, 0, 0};
    for (R_xlen_t i = 0; i < n; ++i) {
      SEXP nm = STRING_ELT(names, i);
      const char* key = nm == NA_STRING ? "" : CHAR(nm);
      if (key[0] == '\0') {
        UNPROTECT(1);
        error("pathfinder_init must be a named list of options");
      }
      R_xlen_t match = -1;
      for (R_xlen_t j = 0; j < n_keys; ++j) {
        if (strcmp(key, keys[j]) == 0) {
          match = j;
          break;
        }
      }
      if (match < 0) {
        UNPROTECT(1);
        error("unknown pathfinder_init option: %s", key);
      }
      if (seen[match]) {
        UNPROTECT(1);
        error("pathfinder_init must be a named list of options");
      }
      seen[match] = 1;
      SEXP val = VECTOR_ELT(options, i);
      if (match == 0)
        o.num_iterations = coerce_pathfinder_init_int(val, keys[0]);
      else if (match == 1)
        o.num_elbo_draws = coerce_pathfinder_init_int(val, keys[1]);
      else if (match == 2)
        o.history_size = coerce_pathfinder_init_int(val, keys[2]);
      else {
        if ((!isReal(val) && !isInteger(val)) || XLENGTH(val) != 1) {
          UNPROTECT(1);
          error("pathfinder_init init_radius must be finite and nonnegative");
        }
        o.init_radius = asReal(val);
      }
    }
    UNPROTECT(1);
  }
  char err[256];
  err[0] = '\0';
  if (p_pathfinder_init_opts_check(&o, err, sizeof err) != 0)
    error("pathfinder_init: %s", err[0] ? err : "invalid options");
  const char* out_names[] = {"num_iterations", "num_elbo_draws", "history_size",
                             "init_radius", ""};
  SEXP out = PROTECT(mkNamed(VECSXP, out_names));
  SET_VECTOR_ELT(out, 0, ScalarInteger(o.num_iterations));
  SET_VECTOR_ELT(out, 1, ScalarInteger(o.num_elbo_draws));
  SET_VECTOR_ELT(out, 2, ScalarInteger(o.history_size));
  SET_VECTOR_ELT(out, 3, ScalarReal(o.init_radius));
  UNPROTECT(1);
  return out;
}

static size_t checked_mul_size(size_t a, size_t b, const char* what) {
  if (a > 0 && b > SIZE_MAX / a)
    error("stanli: %s size overflows addressable memory", what);
  return a * b;
}

static size_t checked_draw_count(int64_t chains, int64_t rows, int64_t cols,
                                 const char* what) {
  if (chains < 0 || rows < 0 || cols < 0)
    error("stanli: negative %s dimension", what);
  if ((uint64_t)chains > SIZE_MAX || (uint64_t)rows > SIZE_MAX ||
      (uint64_t)cols > SIZE_MAX)
    error("stanli: %s size overflows addressable memory", what);
  const size_t n1 = checked_mul_size((size_t)chains, (size_t)rows, what);
  const size_t n2 = checked_mul_size(n1, (size_t)cols, what);
  if (n2 > (size_t)R_XLEN_T_MAX)
    error("stanli: %s exceeds maximum R vector length", what);
  if (n2 > SIZE_MAX / sizeof(double))
    error("stanli: %s byte size overflows addressable memory", what);
  return n2;
}

SEXP stanli_r_pathfinder_inits(SEXP m, SEXP seed, SEXP chains, SEXP options,
                               SEXP chain_id) {
  require_loaded();
  poll_reset();
  stanli_model* mm = model_ptr(m);
  const int nchain = asInteger(chains);
  if (nchain <= 0) error("chains must be positive");
  const int64_t n = p_n_unconstrained(mm);
  const size_t raw_len = checked_draw_count(nchain, n, 1, "pathfinder_inits");
  double* raw = (double*)R_alloc(raw_len > 0 ? raw_len : 1, sizeof(double));
  char err[4096];
  err[0] = '\0';
  int interrupted = 0;
  static const char* const keys[] = {"num_iterations", "num_elbo_draws",
                                     "history_size", "init_radius"};
  SEXP fields = PROTECT(
      extract_named_options(options, "stanli_r_pathfinder_inits", keys,
                            (R_xlen_t)(sizeof(keys) / sizeof(keys[0]))));
  stanli_pathfinder_init_opts po;
  p_pathfinder_init_opts_init(&po);
  po.num_iterations = asInteger(VECTOR_ELT(fields, 0));
  po.num_elbo_draws = asInteger(VECTOR_ELT(fields, 1));
  po.history_size = asInteger(VECTOR_ELT(fields, 2));
  po.init_radius = asReal(VECTOR_ELT(fields, 3));
  UNPROTECT(1);
  stanli_run_callbacks cb;
  p_run_callbacks_init(&cb);
  cb.poll = sample_poll;
  cb.interrupted = &interrupted;
  const int rc =
      p_pathfinder_inits(mm, (uint32_t)asInteger(seed), asInteger(chain_id),
                         nchain, &po, raw, &cb, err, sizeof err);
  flush_messages();
  if (rc != 0)
    error("Pathfinder initialization failed: %s",
          err[0] ? err : "unknown error");
  if (interrupted || poll_aborted) return interrupted_result();

  /* Return an ordinary chains-by-parameters R matrix. R owns columns, while
   * the C ABI owns chain-major rows, so transpose the memory layout here. */
  if (n > INT_MAX || nchain > INT_MAX)
    error("stanli: pathfinder_inits matrix dimension exceeds INT_MAX");
  SEXP out = PROTECT(allocMatrix(REALSXP, nchain, (int)n));
  for (int c = 0; c < nchain; ++c)
    for (int64_t j = 0; j < n; ++j)
      REAL(out)[c + (int64_t)nchain * j] = raw[(int64_t)c * n + j];
  UNPROTECT(1);
  return out;
}

SEXP stanli_r_pathfinder_mean(SEXP m, SEXP seed, SEXP num_draws,
                              SEXP chain_id) {
  require_loaded();
  poll_reset();
  stanli_model* mm = model_ptr(m);
  int ndraw = asInteger(num_draws);
  /* 0 lets the runtime choose the count (laplace_whiten's default). */
  if (ndraw == NA_INTEGER || ndraw < 0)
    error("num_draws must be 0 (the default) or positive");
  const int64_t n = p_n_unconstrained(mm);
  const uint32_t u_seed = check_uint32_seed(seed, "seed");
  const int cid = asInteger(chain_id);
  char err[4096];
  err[0] = '\0';
  int interrupted = 0;
  stanli_run_callbacks cb;
  p_run_callbacks_init(&cb);
  cb.poll = sample_poll;
  cb.interrupted = &interrupted;
  SEXP out = PROTECT(allocVector(REALSXP, (R_xlen_t)n));
  const int rc = p_pathfinder_mean(
      mm, u_seed, cid, ndraw, n > 0 ? REAL(out) : NULL, &cb, err, sizeof err);
  flush_messages();
  if (rc != 0) {
    UNPROTECT(1);
    error("Pathfinder failed: %s", err[0] ? err : "unknown error");
  }
  if (interrupted || poll_aborted) {
    UNPROTECT(1);
    return interrupted_result();
  }
  UNPROTECT(1);
  return out;
}

static void check_sample_opts(const stanli_sample_opts* o) {
  char err[512];
  err[0] = '\0';
  if (p_sample_opts_check(o, err, sizeof err) != 0)
    error("%s", err[0] ? err : "invalid sampling options");
}

SEXP stanli_r_check_sample_options(SEXP optlist) {
  require_loaded();
  stanli_sample_opts o;
  fill_sample_opts(&o, optlist);
  check_sample_opts(&o);
  return R_NilValue;
}

static const int* parse_keep_cols(SEXP keep_cols, int64_t ncol,
                                  int64_t* n_keep_out) {
  if (keep_cols == R_NilValue) {
    *n_keep_out = ncol;
    return NULL;
  }
  if (TYPEOF(keep_cols) != INTSXP)
    error("keep_cols must be an integer vector or NULL");
  const R_xlen_t n = XLENGTH(keep_cols);
  const int* in = INTEGER(keep_cols);
  int* out = (int*)R_alloc((size_t)(n > 0 ? n : 1), sizeof(int));
  for (R_xlen_t i = 0; i < n; ++i) {
    const int v = in[i];
    if (v == NA_INTEGER) error("keep_cols must not contain NA");
    if (v < 1 || (int64_t)v > ncol)
      error("keep_cols index %d out of range [1, %lld]", v, (long long)ncol);
    out[i] = v - 1;
  }
  *n_keep_out = (int64_t)n;
  return out;
}

static SEXP transpose_draws_3d_buf(const double* src, int64_t nchain,
                                   int64_t rows, int64_t ncol,
                                   const int* col_idx, int64_t n_keep) {
  const int64_t out_cols = col_idx != NULL ? n_keep : ncol;
  if (rows > INT_MAX || nchain > INT_MAX || out_cols > INT_MAX)
    error("stanli: draw array dimension exceeds INT_MAX");
  (void)checked_draw_count(nchain, rows, out_cols, "draw array");
  SEXP arr =
      PROTECT(alloc3DArray(REALSXP, (int)rows, (int)nchain, (int)out_cols));
  double* dst = REAL(arr);
  const int64_t rc = rows * nchain;
  if (col_idx == NULL) {
    for (int64_t c = 0; c < nchain; ++c) {
      const double* chain_src = src + c * rows * ncol;
      for (int64_t d = 0; d < rows; ++d) {
        const double* row_src = chain_src + d * ncol;
        const int64_t base = d + c * rows;
        for (int64_t k = 0; k < ncol; ++k) dst[base + k * rc] = row_src[k];
      }
    }
  } else {
    for (int64_t c = 0; c < nchain; ++c) {
      const double* chain_src = src + c * rows * ncol;
      for (int64_t d = 0; d < rows; ++d) {
        const double* row_src = chain_src + d * ncol;
        const int64_t base = d + c * rows;
        for (int64_t k = 0; k < n_keep; ++k)
          dst[base + k * rc] = row_src[col_idx[k]];
      }
    }
  }
  UNPROTECT(1);
  return arr;
}

static void malloc_buf_finalizer(SEXP ext) {
  void* p = R_ExternalPtrAddr(ext);
  if (p != NULL) {
    free(p);
    R_ClearExternalPtr(ext);
  }
}

static SEXP alloc_owned_buf(size_t count, size_t elem_size, void** out_ptr) {
  SEXP ext = PROTECT(R_MakeExternalPtr(NULL, R_NilValue, R_NilValue));
  R_RegisterCFinalizerEx(ext, malloc_buf_finalizer, TRUE);
  void* p = malloc((count > 0 ? count : 1) * elem_size);
  if (p == NULL) error("stanli: out of memory allocating draw buffers");
  R_SetExternalPtrAddr(ext, p);
  *out_ptr = p;
  UNPROTECT(1);
  return ext;
}

static void release_malloc_buf(SEXP ext) { malloc_buf_finalizer(ext); }

static SEXP transpose_draws_3d_owner(SEXP owner, int64_t nchain, int64_t rows,
                                     int64_t ncol, const int* col_idx,
                                     int64_t n_keep) {
  const double* src = (const double*)R_ExternalPtrAddr(owner);
  SEXP arr = transpose_draws_3d_buf(src, nchain, rows, ncol, col_idx, n_keep);
  release_malloc_buf(owner);
  return arr;
}

static double* try_transpose_3d_to_packed(const double* src, int64_t nchain,
                                          int64_t rows, int64_t ncol) {
  if (nchain < 0 || rows < 0 || ncol < 0) return NULL;
  if ((uint64_t)nchain > SIZE_MAX || (uint64_t)rows > SIZE_MAX ||
      (uint64_t)ncol > SIZE_MAX)
    return NULL;
  if ((size_t)nchain > 0 && (size_t)rows > SIZE_MAX / (size_t)nchain)
    return NULL;
  const size_t rc_sz = (size_t)nchain * (size_t)rows;
  if (rc_sz > 0 && (size_t)ncol > SIZE_MAX / rc_sz) return NULL;
  const size_t total = rc_sz * (size_t)ncol;
  if (total > SIZE_MAX / sizeof(double)) return NULL;
  double* dst = (double*)malloc((total > 0 ? total : 1) * sizeof(double));
  if (dst == NULL) return NULL;
  const int64_t rc = rows * nchain;
  const int64_t kBlock = 32;
  for (int64_t c = 0; c < nchain; ++c) {
    double* chain_dst = dst + c * rows * ncol;
    const double* chain_src = src + c * rows;
    for (int64_t kb = 0; kb < ncol; kb += kBlock) {
      const int64_t ke = kb + kBlock < ncol ? kb + kBlock : ncol;
      for (int64_t db = 0; db < rows; db += kBlock) {
        const int64_t de = db + kBlock < rows ? db + kBlock : rows;
        for (int64_t k = kb; k < ke; ++k) {
          const double* col_src = chain_src + k * rc;
          for (int64_t d = db; d < de; ++d)
            chain_dst[d * ncol + k] = col_src[d];
        }
      }
    }
  }
  return dst;
}

static double* transpose_3d_to_packed(const double* src, int64_t nchain,
                                      int64_t rows, int64_t ncol) {
  double* dst = try_transpose_3d_to_packed(src, nchain, rows, ncol);
  if (dst == NULL) error("stanli: out of memory");
  return dst;
}

/* `resume` is NULL for a fresh run, else a list of one raw resume record per
 * chain, as an earlier run returned them. */
SEXP stanli_r_sample(SEXP m, SEXP optlist, SEXP inits, SEXP refresh,
                     SEXP metric_list, SEXP resume, SEXP show_messages,
                     SEXP keep_cols) {
  require_loaded();
  poll_reset();
  stanli_model* mm = model_ptr(m);
  stanli_sample_opts o;
  fill_sample_opts(&o, optlist);
  check_sample_opts(&o);
  if (XLENGTH(inits) > 0) o.inits = REAL(inits);
  const int refresh_rate = asInteger(refresh);
  const int64_t nchain = o.chains;
  if (resume != R_NilValue) {
    if (TYPEOF(resume) != VECSXP || XLENGTH(resume) != nchain)
      error("resume must be a list with one record per chain");
    const uint8_t** ptrs =
        (const uint8_t**)R_alloc((size_t)nchain, sizeof(*ptrs));
    size_t* lens = (size_t*)R_alloc((size_t)nchain, sizeof(*lens));
    for (int64_t c = 0; c < nchain; ++c) {
      SEXP record = VECTOR_ELT(resume, c);
      if (TYPEOF(record) != RAWSXP) error("resume records must be raw vectors");
      ptrs[c] = RAW(record);
      lens[c] = (size_t)XLENGTH(record);
    }
    o.resume_in = ptrs;
    o.resume_in_len = lens;
  }
  const size_t record_size = p_resume_size(mm);
  const size_t resume_bytes =
      checked_mul_size((size_t)nchain, record_size, "resume buffer");
  uint8_t* resume_out =
      (uint8_t*)R_alloc(resume_bytes > 0 ? resume_bytes : 1, sizeof(uint8_t));
  o.resume_out = resume_out;

  const int64_t n = p_n_unconstrained(mm);
  const int64_t rows = p_n_stored_draws(&o);
  const int64_t ncol = p_n_output_columns(mm);
  int64_t n_keep = ncol;
  const int* col_idx = parse_keep_cols(keep_cols, ncol, &n_keep);
  stanli_sample_report* reports =
      (stanli_sample_report*)R_alloc((size_t)nchain, sizeof(*reports));
  for (int64_t c = 0; c < nchain; ++c) p_sample_report_init(&reports[c]);

  char err[4096];
  err[0] = '\0';

  static const char* const metric_keys[] = {"metric", "inv_metric", "step_size",
                                            "adapt_engaged", "adapt_metric"};
  /* mo.inv_metric points into an element of metric_fields, so it stays
   * protected until the function returns; every UNPROTECT below counts it. */
  SEXP metric_fields = PROTECT(extract_named_options(
      metric_list, "stanli_r_sample metric options", metric_keys,
      (R_xlen_t)(sizeof(metric_keys) / sizeof(metric_keys[0]))));
  stanli_metric_opts mo;
  p_metric_opts_init(&mo);
  mo.metric = asInteger(VECTOR_ELT(metric_fields, 0));
  SEXP inv_metric_in = VECTOR_ELT(metric_fields, 1);
  mo.inv_metric = XLENGTH(inv_metric_in) > 0 ? REAL(inv_metric_in) : NULL;
  mo.step_size = asReal(VECTOR_ELT(metric_fields, 2));
  mo.adapt_engaged = asLogical(VECTOR_ELT(metric_fields, 3));
  mo.adapt_metric = asLogical(VECTOR_ELT(metric_fields, 4));
  if (mo.metric == 2 && n > 0 && n > INT64_MAX / n)
    error("stanli: dense metric size overflows int64_t");
  const int64_t metric_len = mo.metric == 0 ? 0 : mo.metric == 2 ? n * n : n;
  const size_t adapted_inv_len =
      checked_draw_count(nchain, metric_len, 1, "inv_metric");
  if (XLENGTH(inv_metric_in) > 0 &&
      (size_t)XLENGTH(inv_metric_in) != adapted_inv_len) {
    error("inv_metric must hold %llu values",
          (unsigned long long)adapted_inv_len);
  }
  SEXP adapted_step = PROTECT(allocVector(REALSXP, (R_xlen_t)nchain));
  SEXP adapted_inv = PROTECT(allocVector(REALSXP, (R_xlen_t)adapted_inv_len));
  for (int64_t c = 0; c < nchain; ++c) REAL(adapted_step)[c] = NA_REAL;
  for (size_t i = 0; i < adapted_inv_len; ++i) REAL(adapted_inv)[i] = NA_REAL;
  mo.adapted_step_size = REAL(adapted_step);
  mo.adapted_inv_metric = metric_len > 0 ? REAL(adapted_inv) : NULL;

  const int64_t n_sampler_cols = p_n_sampler_columns();
  const size_t raw_len = checked_draw_count(nchain, rows, n, "raw draws");
  const size_t stats_len =
      checked_draw_count(nchain, rows, n_sampler_cols, "sampler stats");
  const size_t vals_len = checked_draw_count(nchain, rows, ncol, "draws");
  double* raw_buf = NULL;
  SEXP raw_owner =
      PROTECT(alloc_owned_buf(raw_len, sizeof(double), (void**)&raw_buf));
  double* stats_buf = NULL;
  SEXP stats_owner =
      PROTECT(alloc_owned_buf(stats_len, sizeof(double), (void**)&stats_buf));
  double* vals_buf = NULL;
  SEXP vals_owner =
      PROTECT(alloc_owned_buf(vals_len, sizeof(double), (void**)&vals_buf));

  int interrupted = 0;
  o.refresh = refresh_rate;
  o.log_messages = 1;
  stanli_run_callbacks cb;
  p_run_callbacks_init(&cb);
  cb.poll = sample_poll;
  cb.progress = refresh_rate > 0 ? sample_progress : NULL;
  cb.progress_user = &o.max_depth;
  cb.interrupted = &interrupted;
  messages_shown = asLogical(show_messages) == TRUE;
  const int failed = p_sample(mm, &o, &mo, NULL, raw_buf, stats_buf, vals_buf,
                              &cb, reports, err, sizeof err);
  flush_messages();
  messages_shown = 1;
  if (failed < 0) {
    release_malloc_buf(raw_owner);
    release_malloc_buf(stats_owner);
    release_malloc_buf(vals_owner);
    UNPROTECT(6);
    error("%s", err[0] ? err : "stanli: sampling could not start");
  }
  if (failed) {
    release_malloc_buf(raw_owner);
    release_malloc_buf(stats_owner);
    release_malloc_buf(vals_owner);
    UNPROTECT(6);
    error("%d of %d chains failed; first: %s", failed, (int)nchain,
          err[0] ? err : "(no message)");
  }
  if (interrupted || poll_aborted) {
    release_malloc_buf(raw_owner);
    release_malloc_buf(stats_owner);
    release_malloc_buf(vals_owner);
    UNPROTECT(6);
    return interrupted_result();
  }
  if (refresh_rate > 0) print_sample_reports(&o, nchain, reports, stats_buf);

  /* Transpose one array at a time and free its C buffer immediately so R
   * never holds both the packed and permuted layouts simultaneously. */
  SEXP vals = PROTECT(transpose_draws_3d_owner(vals_owner, nchain, rows, ncol,
                                               col_idx, n_keep));
  SEXP stats = PROTECT(transpose_draws_3d_owner(
      stats_owner, nchain, rows, n_sampler_cols, NULL, n_sampler_cols));
  SEXP raw =
      PROTECT(transpose_draws_3d_owner(raw_owner, nchain, rows, n, NULL, n));

  SEXP warmup_seconds = PROTECT(allocVector(REALSXP, (R_xlen_t)nchain));
  SEXP sampling_seconds = PROTECT(allocVector(REALSXP, (R_xlen_t)nchain));
  SEXP n_divergent = PROTECT(allocVector(REALSXP, (R_xlen_t)nchain));
  SEXP n_max_treedepth = PROTECT(allocVector(REALSXP, (R_xlen_t)nchain));
  double* warmup_out = REAL(warmup_seconds);
  double* sampling_out = REAL(sampling_seconds);
  double* divergent_out = REAL(n_divergent);
  double* treedepth_out = REAL(n_max_treedepth);
  for (int64_t c = 0; c < nchain; ++c) {
    warmup_out[c] = reports[c].warmup_seconds;
    sampling_out[c] = reports[c].sampling_seconds;
    divergent_out[c] = (double)reports[c].n_divergent;
    treedepth_out[c] = (double)reports[c].n_max_treedepth;
  }

  SEXP records = PROTECT(allocVector(VECSXP, (R_xlen_t)nchain));
  for (int64_t c = 0; c < nchain; ++c) {
    SEXP record = allocVector(RAWSXP, (R_xlen_t)record_size);
    SET_VECTOR_ELT(records, c, record);
    memcpy(RAW(record), resume_out + (size_t)c * record_size, record_size);
  }

  SEXP out = PROTECT(allocVector(VECSXP, 12));
  SET_VECTOR_ELT(out, 0, vals);
  SET_VECTOR_ELT(out, 1, stats);
  SET_VECTOR_ELT(out, 2, ScalarInteger((int)nchain));
  SET_VECTOR_ELT(out, 3, ScalarInteger((int)rows));
  SET_VECTOR_ELT(out, 4, raw);
  SET_VECTOR_ELT(out, 5, warmup_seconds);
  SET_VECTOR_ELT(out, 6, sampling_seconds);
  SET_VECTOR_ELT(out, 7, n_divergent);
  SET_VECTOR_ELT(out, 8, n_max_treedepth);
  SET_VECTOR_ELT(out, 9, adapted_step);
  SET_VECTOR_ELT(out, 10, adapted_inv);
  SET_VECTOR_ELT(out, 11, records);
  SEXP nm = PROTECT(allocVector(STRSXP, 12));
  SET_STRING_ELT(nm, 0, mkChar("values"));
  SET_STRING_ELT(nm, 1, mkChar("stats"));
  SET_STRING_ELT(nm, 2, mkChar("chains"));
  SET_STRING_ELT(nm, 3, mkChar("draws"));
  SET_STRING_ELT(nm, 4, mkChar("unconstrained"));
  SET_STRING_ELT(nm, 5, mkChar("warmup_seconds"));
  SET_STRING_ELT(nm, 6, mkChar("sampling_seconds"));
  SET_STRING_ELT(nm, 7, mkChar("n_divergent"));
  SET_STRING_ELT(nm, 8, mkChar("n_max_treedepth"));
  SET_STRING_ELT(nm, 9, mkChar("step_size"));
  SET_STRING_ELT(nm, 10, mkChar("inv_metric"));
  SET_STRING_ELT(nm, 11, mkChar("resume"));
  setAttrib(out, R_NamesSymbol, nm);
  UNPROTECT(16);
  return out;
}

SEXP stanli_r_sampler_columns(void) {
  require_loaded();
  const int n = p_n_sampler_columns();
  SEXP out = PROTECT(allocVector(STRSXP, n));
  for (int i = 0; i < n; ++i)
    SET_STRING_ELT(out, i, mkChar(p_sampler_column_name(i)));
  UNPROTECT(1);
  return out;
}

SEXP stanli_r_summary(SEXP draws, SEXP dims) {
  require_loaded();
  const int64_t nchain = INTEGER(dims)[0];
  const int64_t ndraw = INTEGER(dims)[1];
  const int64_t ncol = INTEGER(dims)[2];
  const int n_stats = p_n_summary_stats();
  double* packed = transpose_3d_to_packed(REAL(draws), nchain, ndraw, ncol);
  SEXP out = PROTECT(allocMatrix(REALSXP, n_stats, (int)ncol));
  const int rc = p_summary_stats(packed, nchain, ndraw, ncol, REAL(out));
  free(packed);
  if (rc != 0) {
    UNPROTECT(1);
    error("stanli: summary failed");
  }
  SEXP names = PROTECT(allocVector(STRSXP, n_stats));
  for (int i = 0; i < n_stats; ++i)
    SET_STRING_ELT(names, i, mkChar(p_summary_stat_name(i)));
  SEXP dimnames = PROTECT(allocVector(VECSXP, 2));
  SET_VECTOR_ELT(dimnames, 0, names);
  setAttrib(out, R_DimNamesSymbol, dimnames);
  UNPROTECT(3);
  return out;
}

SEXP stanli_r_diagnose(SEXP draws, SEXP dims, SEXP names, SEXP stats,
                       SEXP max_depth) {
  require_loaded();
  const int64_t nchain = INTEGER(dims)[0];
  const int64_t ndraw = INTEGER(dims)[1];
  const int64_t ncol = INTEGER(dims)[2];
  if (XLENGTH(names) < ncol)
    error("stanli: names length (%lld) is less than column count (%lld)",
          (long long)XLENGTH(names), (long long)ncol);
  const char** nm = (const char**)R_alloc((size_t)ncol, sizeof(const char*));
  for (int64_t i = 0; i < ncol; ++i) nm[i] = CHAR(STRING_ELT(names, i));
  const int64_t n_sampler_cols = p_n_sampler_columns();
  double* packed_draws =
      try_transpose_3d_to_packed(REAL(draws), nchain, ndraw, ncol);
  if (packed_draws == NULL) error("stanli: out of memory");
  double* packed_stats =
      try_transpose_3d_to_packed(REAL(stats), nchain, ndraw, n_sampler_cols);
  if (packed_stats == NULL) {
    free(packed_draws);
    error("stanli: out of memory");
  }
  const int depth = asInteger(max_depth);
  size_t cap = 65536;
  char* buf = (char*)malloc(cap);
  if (buf == NULL) {
    free(packed_draws);
    free(packed_stats);
    error("stanli: out of memory");
  }
  buf[0] = '\0';
  const int64_t need =
      p_diagnose_report(packed_draws, nchain, ndraw, ncol, nm, packed_stats,
                        depth, NULL, NULL, buf, cap);
  if (need > (int64_t)cap) {
    char* grown = (char*)realloc(buf, (size_t)need);
    if (grown == NULL) {
      free(buf);
      free(packed_draws);
      free(packed_stats);
      error("stanli: out of memory");
    }
    buf = grown;
    p_diagnose_report(packed_draws, nchain, ndraw, ncol, nm, packed_stats,
                      depth, NULL, NULL, buf, (size_t)need);
  }
  free(packed_draws);
  free(packed_stats);
  SEXP out = PROTECT(mkString(buf));
  free(buf);
  UNPROTECT(1);
  return out;
}

SEXP stanli_r_optimize(SEXP m, SEXP optlist, SEXP init) {
  require_loaded();
  poll_reset();
  stanli_model* mm = model_ptr(m);
  static const char* const keys[] = {"seed", "iter", "jacobian", "init_radius"};
  SEXP fields = PROTECT(
      extract_named_options(optlist, "stanli_r_optimize", keys,
                            (R_xlen_t)(sizeof(keys) / sizeof(keys[0]))));
  stanli_optimize_opts o;
  p_optimize_opts_init(&o);
  o.seed = (uint32_t)asInteger(VECTOR_ELT(fields, 0));
  o.iter = asInteger(VECTOR_ELT(fields, 1));
  o.jacobian = asLogical(VECTOR_ELT(fields, 2));
  o.init_radius = asReal(VECTOR_ELT(fields, 3));
  UNPROTECT(1);
  const int64_t n = p_n_unconstrained(mm);
  const int64_t ncol = p_n_output_columns(mm);
  if (XLENGTH(init) > 0) {
    if (!isReal(init) || XLENGTH(init) != (R_xlen_t)n)
      error("init must be a double vector of length %lld", (long long)n);
    o.init = REAL(init);
  }
  SEXP q = PROTECT(allocVector(REALSXP, (R_xlen_t)n));
  SEXP vals = PROTECT(allocVector(REALSXP, (R_xlen_t)ncol));
  double lp = 0;
  char err[4096];
  err[0] = '\0';
  int interrupted = 0;
  stanli_run_callbacks cb;
  p_run_callbacks_init(&cb);
  cb.poll = sample_poll;
  cb.interrupted = &interrupted;
  const int rc =
      p_optimize(mm, &o, REAL(q), REAL(vals), &lp, &cb, err, sizeof err);
  flush_messages();
  if (rc != 0) {
    UNPROTECT(2);
    error("optimize failed: %s", err[0] ? err : "(no message)");
  }
  if (interrupted || poll_aborted) {
    UNPROTECT(2);
    return interrupted_result();
  }
  SEXP out = PROTECT(allocVector(VECSXP, 3));
  SET_VECTOR_ELT(out, 0, vals);
  SET_VECTOR_ELT(out, 1, q);
  SET_VECTOR_ELT(out, 2, ScalarReal(lp));
  SEXP nm = PROTECT(allocVector(STRSXP, 3));
  SET_STRING_ELT(nm, 0, mkChar("values"));
  SET_STRING_ELT(nm, 1, mkChar("unconstrained"));
  SET_STRING_ELT(nm, 2, mkChar("lp"));
  setAttrib(out, R_NamesSymbol, nm);
  UNPROTECT(4);
  return out;
}

/* ---- fixed_param, Laplace, Pathfinder, ADVI ------------------------------ */

/* What a run said. The runtime calls back on the thread that entered it, so
 * printing is safe. Information is printed when the caller asked for
 * progress; warnings and errors are kept for an R warning. */
typedef struct {
  int verbose;
  size_t used;
  char notes[8192];
} run_log;

static void log_keep(run_log* log, const char* text) {
  const size_t len = strlen(text);
  if (log->used + len + 2 >= sizeof log->notes) return;
  if (log->used > 0) log->notes[log->used++] = '\n';
  memcpy(log->notes + log->used, text, len);
  log->used += len;
  log->notes[log->used] = '\0';
}

typedef struct {
  int print;
  const char* text;
} run_logger_ctx;

static void run_logger_cb(void* arg) {
  const run_logger_ctx* c = (const run_logger_ctx*)arg;
  flush_messages();
  if (c->print) Rprintf("%s\n", c->text);
}

static void run_logger(int32_t level, const char* text, void* user) {
  run_log* log = (run_log*)user;
  if (level >= 1) log_keep(log, text);
  run_logger_ctx ctx = {log->verbose && level == 0, text};
  run_toplevel_checked(run_logger_cb, &ctx);
}

static void run_log_init(run_log* log, int verbose) {
  log->verbose = verbose;
  log->used = 0;
  log->notes[0] = '\0';
}

/* A named list from parallel arrays; `values` are already protected by the
 * caller, and stay so until it returns. */
static SEXP named_list(int n, const char** names, SEXP* values) {
  SEXP out = PROTECT(allocVector(VECSXP, n));
  SEXP nm = PROTECT(allocVector(STRSXP, n));
  for (int i = 0; i < n; ++i) {
    SET_VECTOR_ELT(out, i, values[i]);
    SET_STRING_ELT(nm, i, mkChar(names[i]));
  }
  setAttrib(out, R_NamesSymbol, nm);
  UNPROTECT(2);
  return out;
}

/* Raises the message of an options check that failed. Called before the
 * options size any buffer. */
static void check_opts(int failed, const char* err) {
  if (failed) error("%s", err[0] ? err : "invalid options");
}

/* optlist: seed, chains, samples, thin, init_radius, refresh, chain_id. */
SEXP stanli_r_fixed_param(SEXP m, SEXP optlist, SEXP inits, SEXP keep_cols,
                          SEXP show_messages) {
  require_loaded();
  poll_reset();
  stanli_model* mm = model_ptr(m);
  static const char* const keys[] = {"seed",    "chains",      "samples",
                                     "thin",    "init_radius", "refresh",
                                     "chain_id"};
  SEXP fields = PROTECT(
      extract_named_options(optlist, "stanli_r_fixed_param", keys,
                            (R_xlen_t)(sizeof(keys) / sizeof(keys[0]))));
  stanli_fixed_param_opts o;
  p_fixed_param_opts_init(&o);
  o.seed = (uint32_t)asInteger(VECTOR_ELT(fields, 0));
  o.chains = asInteger(VECTOR_ELT(fields, 1));
  o.samples = asInteger(VECTOR_ELT(fields, 2));
  o.thin = asInteger(VECTOR_ELT(fields, 3));
  o.init_radius = asReal(VECTOR_ELT(fields, 4));
  o.refresh = asInteger(VECTOR_ELT(fields, 5));
  o.chain_id = asInteger(VECTOR_ELT(fields, 6));
  UNPROTECT(1);
  if (XLENGTH(inits) > 0) o.inits = REAL(inits);
  char err[4096];
  err[0] = '\0';
  check_opts(p_fixed_param_opts_check(&o, err, sizeof err), err);

  const int64_t rows = p_fixed_param_n_draws(&o);
  const int64_t width = p_n_output_columns(mm);
  int64_t n_keep = width;
  const int* col_idx = parse_keep_cols(keep_cols, width, &n_keep);
  const size_t vals_len =
      checked_draw_count(o.chains, rows, width, "fixed_param draws");
  double* vals_buf =
      (double*)R_alloc(vals_len > 0 ? vals_len : 1, sizeof(double));
  run_log log;
  run_log_init(&log, o.refresh > 0);
  int interrupted = 0;
  stanli_run_callbacks cb;
  p_run_callbacks_init(&cb);
  cb.log = run_logger;
  cb.log_user = &log;
  cb.poll = sample_poll;
  cb.interrupted = &interrupted;
  SEXP seconds = PROTECT(allocVector(REALSXP, (R_xlen_t)o.chains));
  messages_shown = asLogical(show_messages) == TRUE;
  const int rc =
      p_fixed_param(mm, &o, vals_buf, REAL(seconds), &cb, err, sizeof err);
  flush_messages();
  messages_shown = 1;
  if (rc != 0) {
    UNPROTECT(1);
    error("fixed_param failed: %s", err[0] ? err : "(no message)");
  }
  if (interrupted || poll_aborted) {
    UNPROTECT(1);
    return interrupted_result();
  }
  SEXP vals = PROTECT(
      transpose_draws_3d_buf(vals_buf, o.chains, rows, width, col_idx, n_keep));
  SEXP values[5];
  values[0] = vals;
  values[1] = PROTECT(ScalarInteger(o.chains));
  if (rows > INT_MAX) error("stanli: fixed_param draw count exceeds INT_MAX");
  values[2] = PROTECT(ScalarInteger((int)rows));
  values[3] = PROTECT(mkString(log.notes));
  values[4] = seconds;
  const char* names[] = {"values", "chains", "draws", "notes", "seconds"};
  SEXP out = named_list(5, names, values);
  UNPROTECT(5);
  return out;
}

/* Multi-chain WALNUTS with parallel chains, C-side 3D draw assembly, and
 * main-thread progress and cooperative polling.
 * optlist: seed, chains, warmup, samples, max_error, refresh, chain_id,
 * init_radius, num_threads. `inits` is empty for random starts, or
 * chains * n doubles. */
SEXP stanli_r_walnuts(SEXP m, SEXP optlist, SEXP inits, SEXP keep_cols) {
  require_loaded();
  poll_reset();
  stanli_model* mm = model_ptr(m);
  static const char* const keys[] = {"seed",     "chains",      "warmup",
                                     "samples",  "max_error",   "refresh",
                                     "chain_id", "init_radius", "num_threads"};
  SEXP fields = PROTECT(
      extract_named_options(optlist, "stanli_r_walnuts", keys,
                            (R_xlen_t)(sizeof(keys) / sizeof(keys[0]))));
  const uint32_t seed = (uint32_t)asInteger(VECTOR_ELT(fields, 0));
  const int32_t nchain = asInteger(VECTOR_ELT(fields, 1));
  const int32_t warmup = asInteger(VECTOR_ELT(fields, 2));
  const int32_t samples = asInteger(VECTOR_ELT(fields, 3));
  const double max_error = asReal(VECTOR_ELT(fields, 4));
  const int32_t refresh = asInteger(VECTOR_ELT(fields, 5));
  const int32_t first_chain = asInteger(VECTOR_ELT(fields, 6));
  const double init_radius = asReal(VECTOR_ELT(fields, 7));
  const int32_t num_threads = asInteger(VECTOR_ELT(fields, 8));
  UNPROTECT(1);
  if (nchain < 1 || warmup < 0 || samples < 1 || num_threads < 1)
    error(
        "chains, samples and num_threads must be positive and warmup "
        "nonnegative");

  const int64_t n = p_n_unconstrained(mm);
  const int has_inits = XLENGTH(inits) > 0;
  if (has_inits && XLENGTH(inits) != (R_xlen_t)nchain * (R_xlen_t)n)
    error("inits must hold %lld values", (long long)nchain * (long long)n);
  const int64_t width = p_n_output_columns(mm);
  int64_t n_keep = width;
  const int* col_idx = parse_keep_cols(keep_cols, width, &n_keep);
  const int ncols = p_n_sampler_columns();
  const int total_scols = ncols + 2;

  const size_t raw_len = checked_draw_count(nchain, samples, n, "walnuts raw");
  const size_t vals_len =
      checked_draw_count(nchain, samples, width, "walnuts draws");
  const size_t stats_len =
      checked_draw_count(nchain, samples, ncols, "walnuts stats");
  const size_t extra_len =
      checked_draw_count(nchain, samples, 2, "walnuts extra stats");
  const size_t metric_len =
      checked_draw_count(nchain, n, 1, "walnuts inv_metric");
  double* raw_buf = (double*)R_alloc(raw_len > 0 ? raw_len : 1, sizeof(double));
  double* vals_buf =
      (double*)R_alloc(vals_len > 0 ? vals_len : 1, sizeof(double));
  double* stats_buf =
      (double*)R_alloc(stats_len > 0 ? stats_len : 1, sizeof(double));
  double* extra_buf =
      (double*)R_alloc(extra_len > 0 ? extra_len : 1, sizeof(double));
  for (size_t i = 0; i < extra_len; ++i) extra_buf[i] = NA_REAL;

  SEXP sampler =
      PROTECT(alloc3DArray(REALSXP, (int)samples, (int)nchain, total_scols));
  double* samp_out = REAL(sampler);
  const R_xlen_t plane = (R_xlen_t)samples * (R_xlen_t)nchain;
  SEXP seconds = PROTECT(allocVector(REALSXP, (R_xlen_t)nchain));
  SEXP warmup_seconds = PROTECT(allocVector(REALSXP, (R_xlen_t)nchain));
  SEXP sampling_seconds = PROTECT(allocVector(REALSXP, (R_xlen_t)nchain));
  SEXP inv_metric = PROTECT(allocVector(REALSXP, (R_xlen_t)metric_len));
  for (int32_t c = 0; c < nchain; ++c) {
    REAL(warmup_seconds)[c] = NA_REAL;
    REAL(sampling_seconds)[c] = NA_REAL;
  }
  for (size_t i = 0; i < metric_len; ++i) REAL(inv_metric)[i] = NA_REAL;

  stanli_walnuts_opts wo;
  p_walnuts_opts_init(&wo);
  wo.seed = seed;
  wo.chains = nchain;
  wo.chain_id = first_chain;
  wo.warmup = warmup;
  wo.samples = samples;
  wo.max_error = max_error;
  wo.init_radius = init_radius;
  wo.init = has_inits ? REAL(inits) : NULL;
  wo.num_threads = num_threads;
  wo.refresh = refresh;
  int interrupted = 0;
  int max_depth = 10;
  stanli_run_callbacks cb;
  p_run_callbacks_init(&cb);
  if (refresh > 0) {
    cb.progress = sample_progress;
    cb.progress_user = &max_depth;
  }
  cb.poll = sample_poll;
  cb.interrupted = &interrupted;

  char err[4096];
  err[0] = '\0';
  int rc;
  if (p_sample_walnuts_ex != NULL && p_walnuts_outputs_init != NULL) {
    stanli_walnuts_outputs wout;
    p_walnuts_outputs_init(&wout);
    wout.inv_metric = metric_len > 0 ? REAL(inv_metric) : NULL;
    wout.warmup_seconds = REAL(warmup_seconds);
    wout.sampling_seconds = REAL(sampling_seconds);
    wout.walnuts_stats = extra_len > 0 ? extra_buf : NULL;
    rc = p_sample_walnuts_ex(mm, &wo, raw_buf, stats_buf, vals_buf,
                             REAL(seconds), &wout, &cb, err, sizeof err);
  } else {
    rc = p_sample_walnuts(mm, &wo, raw_buf, stats_buf, vals_buf, REAL(seconds),
                          &cb, err, sizeof err);
  }
  flush_messages();
  if (rc != 0) {
    UNPROTECT(5);
    error("WALNUTS failed: %s", err[0] ? err : "(no message)");
  }
  if (interrupted || poll_aborted) {
    UNPROTECT(5);
    return interrupted_result();
  }

  for (int32_t ch = 0; ch < nchain; ++ch) {
    const R_xlen_t col_off = (R_xlen_t)ch * (R_xlen_t)samples;
    const double* chain_stats =
        stats_buf + (size_t)ch * (size_t)samples * (size_t)ncols;
    const double* chain_extra = extra_buf + (size_t)ch * (size_t)samples * 2;
    for (int64_t s = 0; s < samples; ++s) {
      for (int k = 0; k < ncols; ++k)
        samp_out[(R_xlen_t)k * plane + col_off + s] =
            chain_stats[s * ncols + k];
      samp_out[(R_xlen_t)ncols * plane + col_off + s] = chain_extra[s * 2 + 0];
      samp_out[(R_xlen_t)(ncols + 1) * plane + col_off + s] =
          chain_extra[s * 2 + 1];
    }
  }

  SEXP draws = PROTECT(transpose_draws_3d_buf(vals_buf, nchain, samples, width,
                                              col_idx, n_keep));
  SEXP raw =
      PROTECT(transpose_draws_3d_buf(raw_buf, nchain, samples, n, NULL, n));
  SEXP values[7] = {draws,          sampler,          raw,       seconds,
                    warmup_seconds, sampling_seconds, inv_metric};
  const char* names[] = {"draws",     "sampler",        "unconstrained",
                         "seconds",   "warmup_seconds", "sampling_seconds",
                         "inv_metric"};
  SEXP out = named_list(7, names, values);
  UNPROTECT(7);
  return out;
}

/* optlist: seed, draws, jacobian, calculate_lp, refresh. */
SEXP stanli_r_laplace(SEXP m, SEXP optlist, SEXP mode) {
  require_loaded();
  poll_reset();
  stanli_model* mm = model_ptr(m);
  static const char* const keys[] = {"seed", "draws", "jacobian",
                                     "calculate_lp", "refresh"};
  SEXP fields = PROTECT(
      extract_named_options(optlist, "stanli_r_laplace", keys,
                            (R_xlen_t)(sizeof(keys) / sizeof(keys[0]))));
  stanli_laplace_opts o;
  p_laplace_opts_init(&o);
  o.seed = (uint32_t)asInteger(VECTOR_ELT(fields, 0));
  o.draws = asInteger(VECTOR_ELT(fields, 1));
  o.jacobian = asLogical(VECTOR_ELT(fields, 2));
  o.calculate_lp = asLogical(VECTOR_ELT(fields, 3));
  o.refresh = asInteger(VECTOR_ELT(fields, 4));
  UNPROTECT(1);
  char err[4096];
  err[0] = '\0';
  check_opts(p_laplace_opts_check(&o, err, sizeof err), err);
  if (XLENGTH(mode) != (R_xlen_t)p_n_unconstrained(mm))
    error("mode must hold %lld unconstrained values",
          (long long)p_n_unconstrained(mm));

  const int64_t width = p_n_output_columns(mm);
  const size_t vals_len = (size_t)(o.draws * width);
  double* vals_buf =
      (double*)R_alloc(vals_len > 0 ? vals_len : 1, sizeof(double));
  SEXP values[4];
  values[1] = PROTECT(allocVector(REALSXP, (R_xlen_t)o.draws));
  values[2] = PROTECT(allocVector(REALSXP, (R_xlen_t)o.draws));
  run_log log;
  run_log_init(&log, o.refresh > 0);
  int interrupted = 0;
  stanli_run_callbacks cb;
  p_run_callbacks_init(&cb);
  cb.log = run_logger;
  cb.log_user = &log;
  cb.poll = sample_poll;
  cb.interrupted = &interrupted;
  const int rc = p_laplace_sample(mm, &o, REAL(mode), vals_buf, REAL(values[1]),
                                  REAL(values[2]), &cb, err, sizeof err);
  flush_messages();
  if (rc != 0) {
    UNPROTECT(2);
    error("laplace failed: %s", err[0] ? err : "(no message)");
  }
  if (interrupted || poll_aborted) {
    UNPROTECT(2);
    return interrupted_result();
  }
  values[0] =
      PROTECT(transpose_draws_3d_buf(vals_buf, 1, o.draws, width, NULL, width));
  values[3] = PROTECT(mkString(log.notes));
  const char* names[] = {"values", "lp", "lp_approx", "notes"};
  SEXP out = named_list(4, names, values);
  UNPROTECT(4);
  return out;
}

/* optlist: seed, num_paths, num_draws, num_psis_draws, num_elbo_draws,
 * max_lbfgs_iters, history_size, init_alpha, tol_obj, tol_rel_obj, tol_grad,
 * tol_rel_grad, tol_param, init_radius, psis_resample, calculate_lp,
 * refresh. */
SEXP stanli_r_pathfinder(SEXP m, SEXP optlist, SEXP inits) {
  require_loaded();
  poll_reset();
  stanli_model* mm = model_ptr(m);
  static const char* const keys[] = {
      "seed",           "num_paths",       "num_draws",     "num_psis_draws",
      "num_elbo_draws", "max_lbfgs_iters", "history_size",  "init_alpha",
      "tol_obj",        "tol_rel_obj",     "tol_grad",      "tol_rel_grad",
      "tol_param",      "init_radius",     "psis_resample", "calculate_lp",
      "refresh"};
  SEXP fields = PROTECT(
      extract_named_options(optlist, "stanli_r_pathfinder", keys,
                            (R_xlen_t)(sizeof(keys) / sizeof(keys[0]))));
  stanli_pathfinder_opts o;
  p_pathfinder_opts_init(&o);
  o.seed = (uint32_t)asInteger(VECTOR_ELT(fields, 0));
  o.num_paths = asInteger(VECTOR_ELT(fields, 1));
  o.num_draws = asInteger(VECTOR_ELT(fields, 2));
  o.num_psis_draws = asInteger(VECTOR_ELT(fields, 3));
  o.num_elbo_draws = asInteger(VECTOR_ELT(fields, 4));
  o.max_lbfgs_iters = asInteger(VECTOR_ELT(fields, 5));
  o.history_size = asInteger(VECTOR_ELT(fields, 6));
  o.init_alpha = asReal(VECTOR_ELT(fields, 7));
  o.tol_obj = asReal(VECTOR_ELT(fields, 8));
  o.tol_rel_obj = asReal(VECTOR_ELT(fields, 9));
  o.tol_grad = asReal(VECTOR_ELT(fields, 10));
  o.tol_rel_grad = asReal(VECTOR_ELT(fields, 11));
  o.tol_param = asReal(VECTOR_ELT(fields, 12));
  o.init_radius = asReal(VECTOR_ELT(fields, 13));
  o.psis_resample = asLogical(VECTOR_ELT(fields, 14));
  o.calculate_lp = asLogical(VECTOR_ELT(fields, 15));
  o.refresh = asInteger(VECTOR_ELT(fields, 16));
  UNPROTECT(1);
  if (XLENGTH(inits) > 0) o.inits = REAL(inits);
  char err[4096];
  err[0] = '\0';
  check_opts(p_pathfinder_opts_check(&o, err, sizeof err), err);

  /* Zero for the options that pass the check and overflow the draw count. */
  const int64_t cap = p_pathfinder_max_draws(&o);
  if (cap < 1) error("invalid pathfinder draw count");
  const int64_t width = p_n_output_columns(mm);
  if (width < 0 || (uint64_t)cap > (uint64_t)SIZE_MAX / sizeof(double) ||
      (width > 0 &&
       ((uint64_t)cap > (uint64_t)INT64_MAX / (uint64_t)width ||
        (uint64_t)cap > (uint64_t)SIZE_MAX / (uint64_t)width ||
        (uint64_t)cap * (uint64_t)width > (uint64_t)SIZE_MAX / sizeof(double))))
    error("pathfinder output buffer overflows size_t");
  double* raw = width > 0
                    ? (double*)R_alloc((size_t)(cap * width), sizeof(double))
                    : NULL;
  double* lp = (double*)R_alloc((size_t)cap, sizeof(double));
  double* lp_approx = (double*)R_alloc((size_t)cap, sizeof(double));
  double* path = (double*)R_alloc((size_t)cap, sizeof(double));
  run_log log;
  run_log_init(&log, o.refresh > 0);
  int interrupted = 0;
  int64_t rows = 0;
  stanli_run_callbacks cb;
  p_run_callbacks_init(&cb);
  cb.log = run_logger;
  cb.log_user = &log;
  cb.poll = sample_poll;
  cb.interrupted = &interrupted;
  const int rc = p_pathfinder(mm, &o, raw, lp, lp_approx, path, &rows, NULL,
                              &cb, err, sizeof err);
  flush_messages();
  if (rc != 0) error("pathfinder failed: %s", err[0] ? err : "(no message)");
  if (interrupted || poll_aborted) return interrupted_result();

  /* The row count is only known now; transpose directly to (draw, 1, var). */
  SEXP values[5];
  values[0] = PROTECT(transpose_draws_3d_buf(raw, 1, rows, width, NULL, width));
  values[1] = PROTECT(allocVector(REALSXP, (R_xlen_t)rows));
  values[2] = PROTECT(allocVector(REALSXP, (R_xlen_t)rows));
  values[3] = PROTECT(allocVector(REALSXP, (R_xlen_t)rows));
  if (rows > 0) {
    memcpy(REAL(values[1]), lp, sizeof(double) * (size_t)rows);
    memcpy(REAL(values[2]), lp_approx, sizeof(double) * (size_t)rows);
    memcpy(REAL(values[3]), path, sizeof(double) * (size_t)rows);
  }
  values[4] = PROTECT(mkString(log.notes));
  const char* names[] = {"values", "lp", "lp_approx", "path", "notes"};
  SEXP out = named_list(5, names, values);
  UNPROTECT(5);
  return out;
}

/* optlist: seed, fullrank, iter, grad_samples, elbo_samples, eta,
 * adapt_engaged, adapt_iter, tol_rel_obj, eval_elbo, output_samples,
 * init_radius, refresh. */
SEXP stanli_r_variational(SEXP m, SEXP optlist, SEXP init) {
  require_loaded();
  poll_reset();
  stanli_model* mm = model_ptr(m);
  static const char* const keys[] = {
      "seed",         "fullrank",  "iter",           "grad_samples",
      "elbo_samples", "eta",       "adapt_engaged",  "adapt_iter",
      "tol_rel_obj",  "eval_elbo", "output_samples", "init_radius",
      "refresh"};
  SEXP fields = PROTECT(
      extract_named_options(optlist, "stanli_r_variational", keys,
                            (R_xlen_t)(sizeof(keys) / sizeof(keys[0]))));
  stanli_variational_opts o;
  p_variational_opts_init(&o);
  o.seed = (uint32_t)asInteger(VECTOR_ELT(fields, 0));
  o.algorithm = asLogical(VECTOR_ELT(fields, 1)) ? 1 : 0;
  o.iter = asInteger(VECTOR_ELT(fields, 2));
  o.grad_samples = asInteger(VECTOR_ELT(fields, 3));
  o.elbo_samples = asInteger(VECTOR_ELT(fields, 4));
  o.eta = asReal(VECTOR_ELT(fields, 5));
  o.adapt_engaged = asLogical(VECTOR_ELT(fields, 6));
  o.adapt_iter = asInteger(VECTOR_ELT(fields, 7));
  o.tol_rel_obj = asReal(VECTOR_ELT(fields, 8));
  o.eval_elbo = asInteger(VECTOR_ELT(fields, 9));
  o.output_samples = asInteger(VECTOR_ELT(fields, 10));
  o.init_radius = asReal(VECTOR_ELT(fields, 11));
  const int refresh = asInteger(VECTOR_ELT(fields, 12));
  UNPROTECT(1);
  if (XLENGTH(init) > 0) o.init = REAL(init);
  char err[4096];
  err[0] = '\0';
  check_opts(p_variational_opts_check(&o, err, sizeof err), err);

  const int64_t width = p_n_output_columns(mm);
  const size_t vals_len = (size_t)(o.output_samples * width);
  double* vals_buf =
      (double*)R_alloc(vals_len > 0 ? vals_len : 1, sizeof(double));
  SEXP values[5];
  values[0] = PROTECT(allocVector(REALSXP, (R_xlen_t)width));
  values[2] = PROTECT(allocVector(REALSXP, (R_xlen_t)o.output_samples));
  values[3] = PROTECT(allocVector(REALSXP, (R_xlen_t)o.output_samples));
  run_log log;
  run_log_init(&log, refresh > 0);
  int interrupted = 0;
  stanli_run_callbacks cb;
  p_run_callbacks_init(&cb);
  cb.log = run_logger;
  cb.log_user = &log;
  cb.poll = sample_poll;
  cb.interrupted = &interrupted;
  const int rc =
      p_variational(mm, &o, REAL(values[0]), vals_buf, REAL(values[2]),
                    REAL(values[3]), &cb, err, sizeof err);
  flush_messages();
  if (rc != 0) {
    UNPROTECT(3);
    error("variational inference failed: %s", err[0] ? err : "(no message)");
  }
  if (interrupted || poll_aborted) {
    UNPROTECT(3);
    return interrupted_result();
  }
  values[1] = PROTECT(transpose_draws_3d_buf(vals_buf, 1, o.output_samples,
                                             width, NULL, width));
  values[4] = PROTECT(mkString(log.notes));
  const char* names[] = {"mean", "values", "lp", "lp_approx", "notes"};
  SEXP out = named_list(5, names, values);
  UNPROTECT(5);
  return out;
}

/* ---- C-level Stan JSON serializer (issue #657) -------------------------- */

typedef struct {
  char* data;
  size_t len;
  size_t cap;
} JsonBuf;

static void json_fail(JsonBuf* b, const char* fmt, ...) {
  char msg[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof msg, fmt, ap);
  va_end(ap);
  free(b->data);
  b->data = NULL;
  error("%s", msg);
}

static void json_reserve(JsonBuf* b, size_t extra) {
  if (extra > SIZE_MAX - b->len - 1) json_fail(b, "JSON output is too large");
  const size_t need = b->len + extra + 1;
  if (need <= b->cap) return;
  size_t cap = b->cap > 0 ? b->cap : 256;
  while (cap < need) {
    if (cap > SIZE_MAX / 2) {
      cap = need;
      break;
    }
    cap *= 2;
  }
  char* next = (char*)realloc(b->data, cap);
  if (next == NULL) json_fail(b, "out of memory serializing JSON");
  b->data = next;
  b->cap = cap;
}

static void json_putc(JsonBuf* b, char c) {
  json_reserve(b, 1);
  b->data[b->len++] = c;
}

static void json_putn(JsonBuf* b, const char* s, size_t n) {
  json_reserve(b, n);
  memcpy(b->data + b->len, s, n);
  b->len += n;
}

static void json_put_escaped_str(JsonBuf* b, const char* s) {
  json_putc(b, '"');
  for (const unsigned char* p = (const unsigned char*)s; *p != '\0'; ++p) {
    const unsigned char c = *p;
    switch (c) {
      case '"':
        json_putn(b, "\\\"", 2);
        break;
      case '\\':
        json_putn(b, "\\\\", 2);
        break;
      case '\b':
        json_putn(b, "\\b", 2);
        break;
      case '\f':
        json_putn(b, "\\f", 2);
        break;
      case '\n':
        json_putn(b, "\\n", 2);
        break;
      case '\r':
        json_putn(b, "\\r", 2);
        break;
      case '\t':
        json_putn(b, "\\t", 2);
        break;
      default:
        if (c < 0x20) {
          char esc[7];
          snprintf(esc, sizeof esc, "\\u%04x", (unsigned)c);
          json_putn(b, esc, 6);
        } else {
          json_putc(b, (char)c);
        }
        break;
    }
  }
  json_putc(b, '"');
}

static void json_na_error(JsonBuf* b, const char* top_var) {
  if (top_var != NULL)
    json_fail(b, "Variable '%s' has NA values.", top_var);
  else
    json_fail(b, "data cannot contain NA");
}

static void json_put_real(JsonBuf* b, double v, const char* top_var) {
  if (ISNAN(v)) {
    if (R_IsNA(v)) json_na_error(b, top_var);
    json_putn(b, "\"NaN\"", 5);
    return;
  }
  if (!R_FINITE(v)) {
    if (v > 0)
      json_putn(b, "\"Infinity\"", 10);
    else
      json_putn(b, "\"-Infinity\"", 11);
    return;
  }
  char num[64];
  const int n = snprintf(num, sizeof num, "%.17g", v);
  if (n <= 0 || (size_t)n >= sizeof num)
    json_fail(b, "failed to format double");
  /* Normalize locale-dependent decimal comma (e.g. de_DE LC_NUMERIC). */
  for (int i = 0; i < n; ++i)
    if (num[i] == ',') num[i] = '.';
  json_putn(b, num, (size_t)n);
}

static void json_put_int(JsonBuf* b, int v, const char* top_var) {
  if (v == NA_INTEGER) json_na_error(b, top_var);
  char num[32];
  const int n = snprintf(num, sizeof num, "%d", v);
  json_putn(b, num, (size_t)n);
}

static void json_put_logical(JsonBuf* b, int v, const char* top_var) {
  if (v == NA_LOGICAL) json_na_error(b, top_var);
  json_putc(b, v ? '1' : '0');
}

static void json_put_str_elt(JsonBuf* b, SEXP ch, const char* top_var) {
  if (ch == NA_STRING) json_na_error(b, top_var);
  json_put_escaped_str(b, translateCharUTF8(ch));
}

static void json_put_complex(JsonBuf* b, Rcomplex z, const char* top_var) {
  if (R_IsNA(z.r) || R_IsNA(z.i)) json_na_error(b, top_var);
  json_putc(b, '[');
  json_put_real(b, z.r, top_var);
  json_putn(b, ", ", 2);
  json_put_real(b, z.i, top_var);
  json_putc(b, ']');
}

static void json_put_atomic_at(JsonBuf* b, SEXP x, R_xlen_t idx,
                               const char* top_var) {
  switch (TYPEOF(x)) {
    case REALSXP:
      json_put_real(b, REAL(x)[idx], top_var);
      break;
    case INTSXP:
      json_put_int(b, INTEGER(x)[idx], top_var);
      break;
    case LGLSXP:
      json_put_logical(b, LOGICAL(x)[idx], top_var);
      break;
    case STRSXP:
      json_put_str_elt(b, STRING_ELT(x, idx), top_var);
      break;
    case CPLXSXP:
      json_put_complex(b, COMPLEX(x)[idx], top_var);
      break;
    default:
      json_fail(b, "unsupported type in Stan data JSON");
  }
}

static void json_write_nd(JsonBuf* b, SEXP x, const int* dims,
                          const R_xlen_t* strides, int rank, int level,
                          R_xlen_t offset, const char* top_var) {
  json_putc(b, '[');
  const int n = dims[level];
  const R_xlen_t st = strides[level];
  if (level + 1 == rank) {
    for (int i = 0; i < n; ++i) {
      if (i > 0) json_putn(b, ", ", 2);
      json_put_atomic_at(b, x, offset + (R_xlen_t)i * st, top_var);
    }
  } else {
    for (int i = 0; i < n; ++i) {
      if (i > 0) json_putn(b, ", ", 2);
      json_write_nd(b, x, dims, strides, rank, level + 1,
                    offset + (R_xlen_t)i * st, top_var);
    }
  }
  json_putc(b, ']');
}

/* Whether a VECSXP's names are a permutation of "1", "2", ..., "n". */
static int is_tuple_names(SEXP x) {
  const R_xlen_t n = XLENGTH(x);
  if (n <= 0) return 0;
  SEXP nms = getAttrib(x, R_NamesSymbol);
  if (TYPEOF(nms) != STRSXP || XLENGTH(nms) != n) return 0;
  unsigned char* seen = (unsigned char*)calloc((size_t)n, 1);
  if (seen == NULL) return 0;
  int ok = 1;
  for (R_xlen_t i = 0; i < n; ++i) {
    SEXP ch = STRING_ELT(nms, i);
    if (ch == NA_STRING) {
      ok = 0;
      break;
    }
    const char* s = CHAR(ch);
    if (s[0] < '1' || s[0] > '9') {
      ok = 0;
      break;
    }
    R_xlen_t v = 0;
    for (const char* p = s; *p != '\0'; ++p) {
      if (*p < '0' || *p > '9') {
        ok = 0;
        break;
      }
      v = v * 10 + (*p - '0');
      if (v > n) {
        ok = 0;
        break;
      }
    }
    if (!ok || v < 1 || v > n || seen[v - 1]) {
      ok = 0;
      break;
    }
    seen[v - 1] = 1;
  }
  free(seen);
  return ok;
}

static void json_write_value(JsonBuf* b, SEXP x, const char* top_var);

static void json_write_object(JsonBuf* b, SEXP x, int is_top) {
  const R_xlen_t n = XLENGTH(x);
  SEXP nms = getAttrib(x, R_NamesSymbol);
  if (n > 0 && (TYPEOF(nms) != STRSXP || XLENGTH(nms) != n))
    json_fail(b, "a list with names must name every element");
  for (R_xlen_t i = 0; i < n; ++i) {
    SEXP ch = STRING_ELT(nms, i);
    if (ch == NA_STRING || CHAR(ch)[0] == '\0')
      json_fail(b, "a list with names must name every element");
  }
  json_putc(b, '{');
  for (R_xlen_t i = 0; i < n; ++i) {
    if (i > 0) json_putn(b, ", ", 2);
    const char* key = translateCharUTF8(STRING_ELT(nms, i));
    json_put_escaped_str(b, key);
    json_putn(b, ": ", 2);
    json_write_value(b, VECTOR_ELT(x, i), is_top ? key : NULL);
  }
  json_putc(b, '}');
}

static void json_write_value(JsonBuf* b, SEXP x, const char* top_var) {
  if (TYPEOF(x) == VECSXP) {
    if (is_tuple_names(x)) {
      const R_xlen_t n = XLENGTH(x);
      SEXP nms = getAttrib(x, R_NamesSymbol);
      json_putc(b, '{');
      for (R_xlen_t i = 0; i < n; ++i) {
        if (i > 0) json_putn(b, ", ", 2);
        json_put_escaped_str(b, CHAR(STRING_ELT(nms, i)));
        json_putn(b, ": ", 2);
        json_write_value(b, VECTOR_ELT(x, i), top_var);
      }
      json_putc(b, '}');
      return;
    }
    const R_xlen_t n = XLENGTH(x);
    json_putc(b, '[');
    for (R_xlen_t i = 0; i < n; ++i) {
      if (i > 0) json_putn(b, ", ", 2);
      json_write_value(b, VECTOR_ELT(x, i), top_var);
    }
    json_putc(b, ']');
    return;
  }
  SEXP dim = getAttrib(x, R_DimSymbol);
  if (dim == R_NilValue) {
    const R_xlen_t n = XLENGTH(x);
    if (n == 1) {
      json_put_atomic_at(b, x, 0, top_var);
      return;
    }
    json_putc(b, '[');
    for (R_xlen_t i = 0; i < n; ++i) {
      if (i > 0) json_putn(b, ", ", 2);
      json_put_atomic_at(b, x, i, top_var);
    }
    json_putc(b, ']');
    return;
  }
  if (TYPEOF(dim) != INTSXP) json_fail(b, "invalid dim attribute");
  const int rank = (int)XLENGTH(dim);
  if (rank <= 0) {
    json_putn(b, "[]", 2);
    return;
  }
  const int* dims = INTEGER(dim);
  const R_xlen_t total_len = XLENGTH(x);
  int has_zero = 0;
  for (int k = 0; k < rank; ++k) {
    if (dims[k] < 0) json_fail(b, "invalid negative dim attribute");
    if (dims[k] == 0) has_zero = 1;
  }
  if (has_zero) {
    if (total_len != 0)
      json_fail(b, "dim product does not match vector length");
  } else {
    R_xlen_t prod = 1;
    for (int k = 0; k < rank; ++k) {
      if ((R_xlen_t)dims[k] > total_len / prod)
        json_fail(b, "dim product exceeds vector length");
      prod *= (R_xlen_t)dims[k];
    }
    if (prod != total_len)
      json_fail(b, "dim product does not match vector length");
  }
  R_xlen_t stack_strides[16];
  R_xlen_t* strides = rank <= 16
                          ? stack_strides
                          : (R_xlen_t*)R_alloc((size_t)rank, sizeof(R_xlen_t));
  strides[0] = 1;
  for (int k = 1; k < rank; ++k)
    strides[k] = strides[k - 1] * (R_xlen_t)dims[k - 1];
  json_write_nd(b, x, dims, strides, rank, 0, 0, top_var);
}

SEXP stanli_r_to_json(SEXP x) {
  JsonBuf b = {NULL, 0, 0};
  if (TYPEOF(x) == VECSXP) {
    SEXP nms = getAttrib(x, R_NamesSymbol);
    if (XLENGTH(x) == 0 || nms != R_NilValue) {
      json_write_object(&b, x, 1);
    } else {
      json_fail(&b, "a data list must have names for every element");
    }
  } else {
    json_write_value(&b, x, NULL);
  }
  if (b.len > (size_t)INT_MAX)
    json_fail(&b, "JSON output exceeds R string length limit");
  json_putc(&b, '\0');
  SEXP out = PROTECT(mkCharLenCE(b.data, (int)(b.len - 1), CE_UTF8));
  free(b.data);
  SEXP res = PROTECT(ScalarString(out));
  UNPROTECT(2);
  return res;
}
