/* Routine registration. R CMD check requires it, and it is what makes
 * .Call("stanli_r_sample", ...) resolve without a symbol search. */
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <stdint.h>

extern SEXP stanli_bridge_load(SEXP);
extern SEXP stanli_bridge_loaded(void);
extern SEXP stanli_bridge_load_builtin(void);
extern SEXP stanli_bridge_info(void);
static SEXP stanli_bridge_schema_id(void);
extern SEXP stanli_r_model_new(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
extern SEXP stanli_r_variables(SEXP, SEXP);
extern SEXP stanli_r_reduce_sum_count(SEXP);
extern SEXP stanli_r_reduce_sum_fallbacks(SEXP);
extern SEXP stanli_r_has_embedded_stanc(void);
extern SEXP stanli_r_stan_to_mir(SEXP, SEXP, SEXP, SEXP);
extern SEXP stanli_r_data_declarations(SEXP);
extern SEXP stanli_r_parameter_declarations(SEXP);
extern SEXP stanli_r_exact_lp(void);
extern SEXP stanli_r_thread_safe(void);
extern SEXP stanli_r_build_id(void);
extern SEXP stanli_r_model_bridgestan_data(SEXP, SEXP, SEXP, SEXP, SEXP);
extern SEXP stanli_r_n_unconstrained(SEXP);
extern SEXP stanli_r_warnings(SEXP);
extern SEXP stanli_r_transformed_data_rng(SEXP);
extern SEXP stanli_r_mir_has_transformed_data_rng(SEXP);
extern SEXP stanli_r_grad(SEXP, SEXP);
extern SEXP stanli_r_hessian(SEXP, SEXP);
extern SEXP stanli_r_model_whiten(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP,
                                  SEXP, SEXP);
extern SEXP stanli_r_param_blocks(SEXP);
extern SEXP stanli_r_parameter_annotations(SEXP);
extern SEXP stanli_r_resolve_latent_indices(SEXP, SEXP);
extern SEXP stanli_r_laplace_whiten(SEXP, SEXP, SEXP, SEXP);
extern SEXP stanli_r_unconstrain_inits(SEXP, SEXP);
extern SEXP stanli_r_unconstrain_inits_partial(SEXP, SEXP, SEXP);
extern SEXP stanli_r_pathfinder_init_options(SEXP);
extern SEXP stanli_r_pathfinder_inits(SEXP, SEXP, SEXP, SEXP, SEXP);
extern SEXP stanli_r_pathfinder_mean(SEXP, SEXP, SEXP, SEXP);
extern SEXP stanli_r_check_sample_options(SEXP);
extern SEXP stanli_r_sample(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
extern SEXP stanli_r_sampler_columns(void);
extern SEXP stanli_r_summary(SEXP, SEXP);
extern SEXP stanli_r_diagnose(SEXP, SEXP, SEXP, SEXP, SEXP);
extern SEXP stanli_r_optimize(SEXP, SEXP, SEXP);
extern SEXP stanli_r_model_alive(SEXP);
extern SEXP stanli_r_write_array(SEXP, SEXP);
extern SEXP stanli_r_log_prob(SEXP, SEXP);
extern SEXP stanli_r_log_prob_batch(SEXP, SEXP, SEXP, SEXP);
extern SEXP stanli_r_fixed_param(SEXP, SEXP, SEXP, SEXP);
extern SEXP stanli_r_walnuts(SEXP, SEXP, SEXP);
extern SEXP stanli_r_laplace(SEXP, SEXP, SEXP);
extern SEXP stanli_r_pathfinder(SEXP, SEXP, SEXP);
extern SEXP stanli_r_variational(SEXP, SEXP, SEXP);
extern SEXP stanli_r_to_json(SEXP);

static const R_CallMethodDef CallEntries[] = {
    {"stanli_bridge_load", (DL_FUNC)&stanli_bridge_load, 1},
    {"stanli_bridge_loaded", (DL_FUNC)&stanli_bridge_loaded, 0},
    {"stanli_bridge_load_builtin", (DL_FUNC)&stanli_bridge_load_builtin, 0},
    {"stanli_bridge_info", (DL_FUNC)&stanli_bridge_info, 0},
    {"stanli_bridge_schema_id", (DL_FUNC)&stanli_bridge_schema_id, 0},
    {"stanli_r_model_new", (DL_FUNC)&stanli_r_model_new, 6},
    {"stanli_r_variables", (DL_FUNC)&stanli_r_variables, 2},
    {"stanli_r_reduce_sum_count", (DL_FUNC)&stanli_r_reduce_sum_count, 1},
    {"stanli_r_reduce_sum_fallbacks", (DL_FUNC)&stanli_r_reduce_sum_fallbacks,
     1},
    {"stanli_r_has_embedded_stanc", (DL_FUNC)&stanli_r_has_embedded_stanc, 0},
    {"stanli_r_stan_to_mir", (DL_FUNC)&stanli_r_stan_to_mir, 4},
    {"stanli_r_data_declarations", (DL_FUNC)&stanli_r_data_declarations, 1},
    {"stanli_r_parameter_declarations",
     (DL_FUNC)&stanli_r_parameter_declarations, 1},
    {"stanli_r_exact_lp", (DL_FUNC)&stanli_r_exact_lp, 0},
    {"stanli_r_thread_safe", (DL_FUNC)&stanli_r_thread_safe, 0},
    {"stanli_r_build_id", (DL_FUNC)&stanli_r_build_id, 0},
    {"stanli_r_model_bridgestan_data", (DL_FUNC)&stanli_r_model_bridgestan_data,
     5},
    {"stanli_r_n_unconstrained", (DL_FUNC)&stanli_r_n_unconstrained, 1},
    {"stanli_r_warnings", (DL_FUNC)&stanli_r_warnings, 1},
    {"stanli_r_transformed_data_rng", (DL_FUNC)&stanli_r_transformed_data_rng,
     1},
    {"stanli_r_mir_has_transformed_data_rng",
     (DL_FUNC)&stanli_r_mir_has_transformed_data_rng, 1},
    {"stanli_r_grad", (DL_FUNC)&stanli_r_grad, 2},
    {"stanli_r_hessian", (DL_FUNC)&stanli_r_hessian, 2},
    {"stanli_r_model_whiten", (DL_FUNC)&stanli_r_model_whiten, 9},
    {"stanli_r_param_blocks", (DL_FUNC)&stanli_r_param_blocks, 1},
    {"stanli_r_parameter_annotations", (DL_FUNC)&stanli_r_parameter_annotations,
     1},
    {"stanli_r_resolve_latent_indices",
     (DL_FUNC)&stanli_r_resolve_latent_indices, 2},
    {"stanli_r_laplace_whiten", (DL_FUNC)&stanli_r_laplace_whiten, 4},
    {"stanli_r_unconstrain_inits", (DL_FUNC)&stanli_r_unconstrain_inits, 2},
    {"stanli_r_unconstrain_inits_partial",
     (DL_FUNC)&stanli_r_unconstrain_inits_partial, 3},
    {"stanli_r_pathfinder_init_options",
     (DL_FUNC)&stanli_r_pathfinder_init_options, 1},
    {"stanli_r_pathfinder_inits", (DL_FUNC)&stanli_r_pathfinder_inits, 5},
    {"stanli_r_pathfinder_mean", (DL_FUNC)&stanli_r_pathfinder_mean, 4},
    {"stanli_r_check_sample_options", (DL_FUNC)&stanli_r_check_sample_options,
     1},
    {"stanli_r_sample", (DL_FUNC)&stanli_r_sample, 8},
    {"stanli_r_sampler_columns", (DL_FUNC)&stanli_r_sampler_columns, 0},
    {"stanli_r_summary", (DL_FUNC)&stanli_r_summary, 2},
    {"stanli_r_diagnose", (DL_FUNC)&stanli_r_diagnose, 5},
    {"stanli_r_optimize", (DL_FUNC)&stanli_r_optimize, 3},
    {"stanli_r_model_alive", (DL_FUNC)&stanli_r_model_alive, 1},
    {"stanli_r_write_array", (DL_FUNC)&stanli_r_write_array, 2},
    {"stanli_r_log_prob", (DL_FUNC)&stanli_r_log_prob, 2},
    {"stanli_r_log_prob_batch", (DL_FUNC)&stanli_r_log_prob_batch, 4},
    {"stanli_r_fixed_param", (DL_FUNC)&stanli_r_fixed_param, 4},
    {"stanli_r_walnuts", (DL_FUNC)&stanli_r_walnuts, 3},
    {"stanli_r_laplace", (DL_FUNC)&stanli_r_laplace, 3},
    {"stanli_r_pathfinder", (DL_FUNC)&stanli_r_pathfinder, 3},
    {"stanli_r_variational", (DL_FUNC)&stanli_r_variational, 3},
    {"stanli_r_to_json", (DL_FUNC)&stanli_r_to_json, 1},
    {NULL, NULL, 0}};

static void fnv1a_byte(uint64_t* h, unsigned char b) {
  *h ^= (uint64_t)b;
  *h *= UINT64_C(1099511628211);
}

static SEXP stanli_bridge_schema_id(void) {
  uint64_t h = UINT64_C(14695981039346656037);
  for (size_t i = 0; CallEntries[i].name != NULL; ++i) {
    const unsigned char* p = (const unsigned char*)CallEntries[i].name;
    while (*p != '\0') fnv1a_byte(&h, *p++);
    fnv1a_byte(&h, 0);
    uint32_t arity = (uint32_t)CallEntries[i].numArgs;
    fnv1a_byte(&h, (unsigned char)(arity & 0xffU));
    fnv1a_byte(&h, (unsigned char)((arity >> 8) & 0xffU));
    fnv1a_byte(&h, (unsigned char)((arity >> 16) & 0xffU));
    fnv1a_byte(&h, (unsigned char)((arity >> 24) & 0xffU));
  }
  static const char hex[] = "0123456789abcdef";
  char out[17];
  for (int i = 15; i >= 0; --i) {
    out[i] = hex[h & 0xfU];
    h >>= 4;
  }
  out[16] = '\0';
  return mkString(out);
}

void R_init_stanli(DllInfo* dll) {
  R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
}
