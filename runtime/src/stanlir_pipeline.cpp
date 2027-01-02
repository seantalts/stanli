// The canonical pass schedule of a whole-model program (stanlir_passes.hpp:
// run_model_pipeline). Lowering (stanlir_lower_mir.cpp) builds the plain
// function; this file decides which passes run on it and in what order;
// finish_program then differentiates it (build_reverse_ad) and lowers it to
// core ops (lower_to_core).
//
// The phases, in order:
//
//   1. Normalize     the function as lowered ("lower").
//   2. Prep-Data     loops over data become tables built at preparation.
//   3. Scalar/Loop   rerolling, the fixed point of run_stanlir_passes, the
//                    density sums, the repeated design rows
//                    (stanlir_unique_row.hpp) and the GLM and dot fusions.
//   4. Stdlib-Inline vectorized stdlib densities become StanLIR loops, and
//                    the passes that the inlined loops expose run again.
//   4b. Small-Matrix matrix kernels of at most 6 x 6 become scalar ops
//                    (stanlir_small_matrix.hpp).
//   4c. SROA         a short vector that a loop carries becomes one carried
//                    scalar per element (stanlir_pass_sroa.cpp).
//   5. Loop cleanup  elementwise fusion and the hoists that need the fused
//                    loops; then whole-container gathers become kernels.
//                    A product of a sparse data matrix carries the matrix
//                    in compressed form.
//   6. ParFor        a long log_prob loop becomes a parallel kernel call.
//   7. AD and core   finish_program: build_reverse_ad, lower_to_core.
//
// Stdlib inlining runs after the scalar fixed point, not before it: the
// fixed point sees one CallKernel per density, which the reroll and fusion
// passes match, and the inlined loops then get the cleanup that they need.
//
// Each stage reports its name to ModelPasses::after_stage (--dump-passes).
// A stage that changes nothing reports nothing when its pass says so. The
// names are part of the dump format: keep them stable.
#include <stanli/ablate_pass.hpp>
#include <stanli/parfor_loop.hpp>
#include <stanli/stanlir_fuse_glm.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_unique_row.hpp>
#include <stanli/stanlir_small_matrix.hpp>
#include <stanli/stanlir_verify.hpp>
#include "stanlir_passes_internal.hpp"

#include <cstdint>

namespace stanli {
namespace ir {

namespace pass_detail {
int memo_distinct_loop_ops(Module& m, uint32_t fn_idx);
}  // namespace pass_detail

namespace {

class ModelPipeline {
 public:
  ModelPipeline(Module& m, uint32_t fn, const ModelPasses& passes)
      : m_(m),
        fn_(fn),
        passes_(passes),
        ablate_(passes.ablate_passes | ablate_passes_from_env()) {
    if (ablate(AblatePass::Algebra)) {
      opt_.const_fold = false;
      opt_.licm = false;
      opt_.cse = false;
      opt_.store_forward = false;
    }
    if (ablate(AblatePass::BlockLoops)) opt_.block_loops = false;
  }

  void run(bool forward_only, bool outline_parfor) {
    stage("lower");
    if (!forward_only) prep_data();
    // A forward-only program runs once per draw, which does not repay the
    // preparation time and code size of copying loops.
    opt_.unswitch = !forward_only;
    if (forward_only) {
      pass_detail::run_stanlir_passes_cached(m_, fn_, cache_, opt_);
      stage("stanlir_passes");
      if (!ablate(AblatePass::InlineStdlib)) {
        pass_inline_stdlib_densities(m_, fn_, opt_);
        stage("inline_stdlib_densities");
      }
      small_matrix();
      pass_fuse_run_dots(m_, fn_, false);
      stage("fuse_run_dots");
      sparse_data_products();
      if (pass_lower_elementwise_kernels(m_, fn_) > 0)
        stage("lower_elementwise_kernels");
      return;
    }
    scalar_and_loop();
    const int n_inlined = stdlib_inline();
    small_matrix();
    sroa();
    loop_cleanup(n_inlined);
    if (pass_lower_elementwise_kernels(m_, fn_) > 0)
      stage("lower_elementwise_kernels");
    if (outline_parfor) pass_outline_parfor_loops(m_, fn_);
  }

 private:
  bool ablate(AblatePass p) const noexcept {
    return ablate_enabled(ablate_, p);
  }

  void stage(const char* name) {
    assert_function_valid(m_, FuncId{fn_}, IrStage::High, name);
    if (passes_.after_stage) passes_.after_stage(name, m_, fn_);
  }

  bool hoist_and_spec() {
    if (ablate(AblatePass::LoopDataHoist)) return false;
    pass_detail::StagedLoopEvalOptions sopt;
    sopt.hoist_and_spec = true;
    return pass_detail::run_staged_loop_partial_eval(m_, fn_, opt_, sopt,
                                                     &prep_budget_)
               .hoist_and_spec_rewrites > 0;
  }

  bool partition_data_selects() {
    if (ablate(AblatePass::PartitionSelects)) return false;
    pass_detail::StagedLoopEvalOptions sopt;
    sopt.partition_selects = true;
    return pass_detail::run_staged_loop_partial_eval(m_, fn_, opt_, sopt,
                                                     &prep_budget_)
               .partition_rewrites > 0;
  }

  bool fold_loop_target_terms() {
    if (ablate(AblatePass::FoldTargetTerms)) return false;
    pass_detail::StagedLoopEvalOptions sopt;
    sopt.fold_target_terms = true;
    sopt.fold_carried_add_inv = true;
    sopt.fold_bool_or = true;
    return pass_detail::run_staged_loop_partial_eval(m_, fn_, opt_, sopt,
                                                     &prep_budget_)
               .target_fold_rewrites > 0;
  }

  void prove_no_throw_pass() {
    pass_detail::prove_no_throw(m_, fn_, cache_, nullptr);
  }

  // 2. Prep-Data.
  void prep_data() {
    // Prune unread pass-through loop carries (and any dead body ops that
    // referenced them) before prep analyses so StageMap and Recorder do not
    // see dead gradient carries on pure data loops.
    if (!ablate(AblatePass::LoopDataTables) ||
        !ablate(AblatePass::LoopDataHoist)) {
      if (pass_detail::prune_carried_and_dce(m_, fn_, cache_, nullptr) > 0)
        assert_function_valid(m_, FuncId{fn_}, IrStage::High,
                              "prep_prune_carried");
    }
    // Prove domain safety (e.g. OP_LCHOOSE / BinaryOp::Lbeta under dominating
    // guards) before hoist_and_spec removes passing data-only checks.
    prove_no_throw_pass();
    if (!ablate(AblatePass::LoopDataTables)) {
      pass_detail::loop_data_tables_with_budget(m_, fn_, opt_, {}, nullptr,
                                                &prep_budget_);
      cache_.invalidate();
      stage("loop_data_tables");
    }
    if (hoist_and_spec()) {
      cache_.invalidate();
      stage("loop_data_hoist_and_spec");
      if (!ablate(AblatePass::LoopDataTables)) {
        pass_detail::loop_data_tables_with_budget(m_, fn_, opt_, {}, nullptr,
                                                  &prep_budget_);
        cache_.invalidate();
        stage("loop_data_tables_post_hoist");
      }
    }
  }

  // 3. Scalar/Loop fixed point.
  void scalar_and_loop() {
    // An unrolled loop of scalar density calls becomes one vector call
    // before the other passes merge or hoist parts of its trips.
    if (!ablate(AblatePass::RerollDensities)) {
      pass_reroll_densities(m_, fn_);
      cache_.invalidate();
      stage("reroll_densities");
    }
    run_stanlir_passes_cached_step();
    stage("stanlir_passes");
    if (fold_loop_target_terms()) {
      cache_.invalidate();
      stage("fold_loop_target_terms");
    }
    // An unrolled loop of scalar density calls adds its terms as the vector
    // call that the graph engine rerolled it into did.
    if (!ablate(AblatePass::RerollDensities)) {
      pass_sum_density_runs(m_, fn_);
      cache_.invalidate();
      stage("sum_density_runs");
    }
    // Before the GLM fusion, which then sees the whole-container ops of a
    // vectorized loop (mu[n] += r[J[n]] * Z[n]) as it sees those that the
    // compiler vectorized.
    // Lower loop-local short-K log_sum_exp loops (K >= 3, e.g. ldaK5) into
    // scalar 64-lane kForBlock loops before vectorize_for_interp turns them
    // into multi-pass OP_GATHER + Concat + OP_REDUCE_ROWS. Leave K == 2 for
    // the vectorized short_lse_rows kernel (faster and matches Stan Math
    // log_sum_exp accuracy on ldaK2).
    if (!ablate(AblatePass::VectorizeLoops) &&
        pass_detail_lower_local_short_lse_loops(m_, fn_, opt_,
                                                /*min_k=*/3) > 0) {
      cache_.invalidate();
      stage("local_short_lse_pre_vec");
    }
    if (passes_.vectorize_for_interp && !ablate(AblatePass::VectorizeLoops)) {
      pass_vectorize_for_interp(m_, fn_, nullptr, opt_.block_loops);
      cache_.invalidate();
      stage("vectorize_for_interp");
      // Vectorization can expose binomial_lpmf(n, N, inv_logit(eta)) patterns
      // that were still loops when run_stanlir_passes ran.
      if (opt_.const_fold &&
          pass_detail::rewrite_binomial_inv_logit(m_, fn_, &cache_) > 0) {
        cache_.invalidate();
        stage("rewrite_binomial_inv_logit");
      }
    }
    // Before the GLM fusion, which would take the GLM calls that this
    // collapses, and before stdlib inlining, which turns the densities into
    // loops.
    if (passes_.unique_rows && !ablate(AblatePass::UniqueRows) &&
        pass_unique_rows(m_, fn_, passes_.unique_row_stats) > 0) {
      cache_.invalidate();
      stage("unique_rows");
    }
    // The rows that pass_reroll_densities and the loop vectorizer batch from
    // the trips of a rating scale or partial credit model.
    const FuseGlmOptions glm = fuse_glm_options_from_env();
    if (glm.enabled && !ablate(AblatePass::FusedGlm)) {
      pass_fuse_categorical_glm(m_, fn_);
      pass_fuse_glm_gather(m_, fn_, glm);
      cache_.invalidate();
      stage("fuse_categorical_glm");
      stage("fuse_glm_gather");
    }
    pass_fuse_run_dots(m_, fn_, true);
    cache_.invalidate();
    stage("fuse_run_dots");
    if (!ablate(AblatePass::RowPanel) &&
        m_.functions[fn_].role == FunctionRole::LogProb &&
        pass_detail_row_panel_tile(m_, fn_) > 0) {
      cache_.invalidate();
      pass_detail::dce_and_cleanup(m_, fn_, cache_);
      stage("row_panel_tile");
    }
  }

  // 4. Stdlib-Inline. Returns the number of densities inlined.
  int stdlib_inline() {
    if (ablate(AblatePass::InlineStdlib)) return 0;
    const int n_inlined = pass_inline_stdlib_densities(m_, fn_, opt_);
    cache_.invalidate();
    stage("inline_stdlib_densities");
    if (n_inlined == 0) return 0;
    // Run prove_no_throw before hoist_and_spec drops passing data-only checks
    // so dominating check_* guards clear kMayThrow on OP_LCHOOSE/Lbeta.
    prove_no_throw_pass();
    if (hoist_and_spec()) {
      cache_.invalidate();
      stage("loop_data_hoist_and_spec_post_stdlib");
    }
    const int post_licm_changes =
        ablate(AblatePass::Algebra)
            ? 0
            : pass_detail::const_fold_and_licm(m_, fn_, cache_, opt_);
    // The inlined loops select on conditions that LICM has just moved out
    // of them, such as a range of a scalar parameter (von_mises_lpdf's
    // kappa >= 7.75). run_stanlir_passes unswitched the loops that existed
    // before inlining; these ones get the same treatment, so that each
    // copy runs only the arm that its condition takes.
    if (opt_.unswitch && pass_unswitch_loops(m_, fn_, opt_, nullptr) > 0) {
      if (opt_.cse) pass_cse(m_, fn_, opt_);
      cache_.invalidate();
      pass_detail::dce_and_cleanup(m_, fn_, cache_);
      stage("unswitch_post_stdlib");
    }
    if (opt_.target_sums && m_.functions[fn_].role == FunctionRole::LogProb &&
        pass_sink_target_add_twosum(m_, fn_) > 0) {
      cache_.invalidate();
      pass_detail::dce_and_cleanup(m_, fn_, cache_);
      stage("sink_target_add_twosum");
    }
    if (post_licm_changes > 0) pass_detail::dce_and_cleanup(m_, fn_, cache_);
    stage("licm_post_stdlib_hoist");
    if (partition_data_selects()) {
      stage("partition_data_select_loops");
      if (opt_.cse) pass_cse(m_, fn_, opt_);
      cache_.invalidate();
      pass_detail::dce_and_cleanup(m_, fn_, cache_);
      stage("cse_post_partition");
    }
    return n_inlined;
  }

  // 4b. Small-Matrix. After the fixed point, whose fusions match the kernel
  // calls, and before the loop cleanup, which hoists the scalars.
  void small_matrix() {
    if (!ablate(AblatePass::SmallMatrix) &&
        pass_inline_small_matrix(m_, fn_, opt_) > 0) {
      cache_.invalidate();
      stage("inline_small_matrix");
    }
  }

  // 4c. SROA: a short vector that a trial loop carries becomes one carried
  // scalar per element (stanlir_pass_sroa.cpp). After the fixed point and
  // the GLM fusions, which match the categorical_logit calls that it
  // inlines, and before the loop cleanup.
  void sroa() {
    if (!ablate(AblatePass::Sroa) &&
        pass_detail::sroa_small_vectors(m_, fn_, cache_, opt_) > 0)
      stage("sroa_small_vectors");
  }

  // 5. Loop cleanup.
  void loop_cleanup(int n_inlined) {
    const int n_fused = pass_fuse_loops(m_, fn_, opt_, kFuseAll);
    if (n_fused > 0) {
      cache_.invalidate();
      stage("fuse_elementwise_into_loops");
    }
    if ((n_inlined > 0 || n_fused > 0) && fold_loop_target_terms()) {
      stage("fold_loop_target_terms_post_stdlib");
      cache_.invalidate();
      pass_detail::dce_and_cleanup(m_, fn_, cache_);
    }
    if (pass_guard_inv_target_loops(m_, fn_) > 0) {
      stage("guard_inv_target_loops");
      cache_.invalidate();
      pass_detail::dce_and_cleanup(m_, fn_, cache_);
    }
    if (!ablate(AblatePass::HoistInvDiv) &&
        pass_hoist_loop_inv_div(m_, fn_) > 0) {
      stage("hoist_loop_inv_div");
      cache_.invalidate();
      pass_detail::dce_and_cleanup(m_, fn_, cache_);
    }
    if (!ablate(AblatePass::HoistUnaryGather) &&
        pass_hoist_unary_past_gather(m_, fn_) > 0) {
      cache_.invalidate();
      stage("hoist_unary_past_gather");
    }
    if (!ablate(AblatePass::LoopDataHoist) &&
        pass_detail::memo_distinct_loop_ops(m_, fn_) > 0) {
      cache_.invalidate();
      pass_detail::dce_and_cleanup(m_, fn_, cache_);
      stage("memo_distinct_loop_ops");
    }
    if (pass_lower_pow_int(m_, fn_) > 0) {
      cache_.invalidate();
      pass_detail::dce_and_cleanup(m_, fn_, cache_);
      stage("lower_pow_int");
    }
    pass_gather_kernels(m_, fn_);
    stage("gather_kernels");
    sparse_data_products();
  }

  void sparse_data_products() {
    if (!ablate(AblatePass::SparseMv) && pass_sparse_data_products(m_, fn_) > 0)
      stage("sparse_data_products");
  }

  void run_stanlir_passes_cached_step() {
    pass_detail::run_stanlir_passes_cached(m_, fn_, cache_, opt_);
  }

  Module& m_;
  const uint32_t fn_;
  const ModelPasses& passes_;
  const uint32_t ablate_;
  PassOptions opt_;
  pass_detail::PrepEvalBudget prep_budget_;
  pass_detail::AnalysisCache cache_{m_, fn_};
};

}  // namespace

void run_model_pipeline(Module& m, uint32_t fn_idx, const ModelPasses& passes,
                        bool forward_only, bool outline_parfor) {
  if (!passes.enabled) return;
  ModelPipeline(m, fn_idx, passes).run(forward_only, outline_parfor);
}

}  // namespace ir
}  // namespace stanli
