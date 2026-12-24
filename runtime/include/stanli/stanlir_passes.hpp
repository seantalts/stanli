// Compile-time optimization passes on StanLIR, run on one function before
// build_reverse_ad.
//
// Every pass works on the whole function, including the regions of For,
// While and If ops, and keeps Stan's semantics: an op with kEffect or
// kMayThrow is removed only when a proof shows that it cannot run or cannot
// throw, kStaticVar is never changed on a surviving value, and a value keeps
// its ValueId and Type when its defining op is rewritten.
//
// Floating point. No pass keeps the sign of a zero result (x + 0 -> x may
// turn -0.0 into +0.0). A pass may fuse a * b + c into an FMA, scale a
// repeated target term and reassociate adjoint sums: merging, forwarding
// or hoisting parameter-dependent values changes the order in which their
// adjoints are summed, which can move a gradient by an ULP or two (the
// default tier, TESTING.md).
#ifndef STANLI_STANLIR_PASSES_HPP
#define STANLI_STANLIR_PASSES_HPP

#include <stanli/stanlir.hpp>

#include <cstdint>
#include <utility>
#include <functional>
#include <vector>

namespace stanli {
namespace ir {

struct PassOptions {
  bool const_fold = true;
  bool licm = true;
  // Loop unswitching (pass_unswitch_loops).
  bool unswitch = true;
  bool cse = true;
  bool eigen_share = true;
  bool target_sums = true;
  bool gp_cov_fusion = true;
  bool store_forward = true;
  bool vectorize_for_interp = false;
  // With vectorize_for_interp: leave a log density's loop for the block
  // engines when they run it faster than its whole-container form
  // (loop_runs_better_in_blocks). Tests of the vectorizer's own mechanics
  // turn it off so that it takes every loop it can.
  bool block_loops = true;
  bool dce = true;
  // Data for folding values that depend only on constants and data (Arg).
  // Without it, Module::data_pool is used when it is not empty; without
  // either, only values that depend on constants alone are folded.
  const double* data_ptr = nullptr;
  int64_t data_size = 0;
};

struct PassStats {
  int const_folded = 0;
  int data_folded = 0;
  int algebraic_rewrites = 0;
  int licm_hoisted = 0;
  int cse_eliminated = 0;
  int eigen_shared = 0;
  int target_terms_scaled = 0;
  int gp_diag_fused = 0;
  int stores_forwarded = 0;
  int dead_stores_elided = 0;
  int loops_vectorized = 0;
  int branches_folded = 0;
  int loops_unswitched = 0;
  int carried_pruned = 0;
  // For loops run once because every trip computes the same values
  // (collapse_idempotent_loops).
  int loops_collapsed = 0;
  int ops_removed = 0;
  // Loops that pass_loop_data_tables replaced by table loops.
  int recorded_loops = 0;
  int dots_fused = 0;
  int target_terms_summed = 0;
  int stdlib_inlined = 0;
  // Ops that pass_loop_data_tables evaluated at compile time.
  int64_t record_visits = 0;
};

// k TargetAdds of one value in one region become one TargetAdd of k * value.
void pass_split_target_sums(Module& m, uint32_t fn_idx, const PassOptions& opt,
                            PassStats* stats = nullptr);

// A run of more than kPlainSumMax TargetAdds in
// the function's top-level region becomes one TargetAdd of the sum of their
// terms, placed where the last one was. Each term must be a scalar call of
// one density kernel (the same opcode and variant), read only by its own
// TargetAdd, and every term must have the same depth: the longest chain of
// top-level ops that leads to it. Such a run is a loop of scalar density
// calls that lowering unrolled, for instance because the call needs its
// integer outcome at compile time. The graph engine rerolled such a loop
// into one vector call, which adds its terms with pairwise_sum
// (pairwise_sum.hpp). The sum here is pairwise_sum's, op for op,
// which is what the vector bernoulli_logit_lpmf adds. Some other vector
// densities group a long sum in blocks (sum_of_terms in density_fused.cpp),
// so their targets can differ in the last bits. A term that a value
// carried from trip to trip reaches is one level deeper on each trip, so a
// recurrence stays in CmdStan's order, as it did when the graph engine
// could not reroll it. A TargetAdd of another term, a change of kernel or
// of depth, or an op whose regions add to the target ends a run. The terms'
// adjoints are 1 either way, so the gradient does not change. Returns the
// number of runs summed.
int pass_sum_density_runs(Module& m, uint32_t fn_idx,
                          PassStats* stats = nullptr);
// Runs of scalar density terms become one vector call (stanlir_reroll.cpp).
int pass_reroll_densities(Module& m, uint32_t fn_idx);

// A GP covariance kernel (OP_GP_COV, square form) whose result then gets one
// scalar added to each diagonal element, in an unrolled chain or a For loop
// over the diagonal, takes that scalar as its jitter input instead.
void pass_fuse_gp_diagonal_updates(Module& m, uint32_t fn_idx,
                                   PassStats* stats = nullptr);

// Proves indices in range (constants, and affine functions of a For index
// with constant bounds), folds constants, applies exact algebraic
// identities, evaluates values that depend only on constants and data once
// at compile time, and hoists loop-invariant ops out of For and While loops.
void pass_const_fold_and_licm(Module& m, uint32_t fn_idx,
                              const PassOptions& opt,
                              PassStats* stats = nullptr);

// Post-AD optimization on a joint FunctionRole::FwdBwd function:
// dominator-scoped CSE across Fwd -> Bwd, LICM out of For loops,
// CSE of newly hoisted ops, DCE, and dead-tape pruning + ALU rematerialization.
// Call before layout_values.
void run_post_ad_passes(Module& m, uint32_t fn_idx);

// Post-CSE dead-tape pruning and cost-based ALU rematerialization for paired
// forward/reverse For loops in a joint FunctionRole::FwdBwd function.
// Returns the number of tape slots eliminated.
int pass_remat_tape(Module& m, uint32_t fn_idx);

// Scoped common-subexpression elimination: an op reuses an identical op
// that dominates it (an outer region, an earlier op of its own region, or
// a While's before region for its after region). Branches of one If do not
// share.
void pass_cse(Module& m, uint32_t fn_idx, const PassOptions& opt,
              PassStats* stats = nullptr);

// eigenvalues_sym and eigenvectors_sym of one matrix: the dominating op
// also writes the other half (a second output) and the other op copies it
// (variant kEigFromPair) instead of running its own solver.
void pass_eigen_share(Module& m, uint32_t fn_idx, PassStats* stats = nullptr);

// Store-to-load forwarding through Insert, Broadcast and Concat, removal of
// overwritten element stores, and full-extent Insert chains replaced by one
// Concat. Storage sharing itself stays with coalesce_versions, which
// build_reverse_ad runs on the functions that it generates.
void pass_forward_stores_and_inplace(Module& m, uint32_t fn_idx,
                                     const PassOptions& opt,
                                     PassStats* stats = nullptr);

// A For loop with constant bounds whose body maps elements of loop-invariant
// containers to the elements of a carried container (or to one TargetAdd)
// becomes the same elementwise ops on whole containers, unless the block
// engines run it faster (`block_loops`, PassOptions::block_loops). The
// adjoint sums of a value read twice per trip may be grouped differently.
void pass_vectorize_for_interp(Module& m, uint32_t fn_idx,
                               PassStats* stats = nullptr,
                               bool block_loops = true);

// Sinks TargetAdd of scalar addition / 1-output If trees whose leaves are
// compensated TwoSum For-reduction loops (the shape of stdlib densities
// called inside user-defined *_lpdf wrappers) directly into TargetAdd inside
// those loops, enabling kForBlock + kForChunkReduce + FwdBwd fusion.
int pass_sink_target_add_twosum(Module& m, uint32_t fn_idx);

// The site of `s`'s call over `rows` rows, when `s` has a rows form that
// vectorize_loops and pass_reroll_densities batch trips into: OP_CUMSUM,
// OP_SOFTMAX and OP_LOG_SOFTMAX of a vector of w elements become their
// grouped form over rows * w elements (idata [rows, w, 0]), which cannot
// throw; the scalar-outcome OP_CATEGORICAL of a vector of w elements
// becomes its kCategoricalRows form, which reads rows outcomes and rows * w
// elements and adds the rows' terms in order, or with `per_row` returns
// the rows' terms, one per row.
bool rows_site(const KernelSite& s, int64_t rows, KernelSite* out,
               bool per_row = false);

// Emits the rows form of ops for `rows` trips (or unrolled lanes) of
// w-element vectors laid end to end, trip-major: the one implementation
// that vectorize_loops and pass_reroll_densities share. `op` appends one
// op of one result (kind, sub, operands, result type, aux, law, flags) and
// `ivec` one constant index vector, each where its caller emits.
struct RowEmitter {
  using EmitOp =
      std::function<ValueId(OpKind, uint16_t, const std::vector<ValueId>&, Type,
                            uint32_t, uint8_t, uint8_t)>;
  using EmitIvec = std::function<ValueId(const std::vector<int32_t>&)>;
  Module& m;
  int64_t rows;
  EmitOp op;
  EmitIvec ivec;

  // x spread over rows of w: a vector of rows lanes, each repeated w
  // times (`lanes`), or a vector of w elements repeated for every row.
  ValueId spread(ValueId x, int64_t w, bool lanes);
  // The rows (of type `out`) of the Concat of pieces of rows of widths[k]
  // elements, and the same from the pieces' Concat `all`.
  ValueId concat(const std::vector<ValueId>& pieces,
                 const std::vector<int64_t>& widths, Type out);
  ValueId concat_rows(ValueId all, const std::vector<int64_t>& widths);
  // Elementwise op `o` of row operands `ins`, rows of type `out`.
  ValueId elementwise(const Op& o, const std::vector<ValueId>& ins, Type out);
  // Kernel call `o` as one call of its rows form `site` on `ins`; the
  // call keeps kMayThrow only when the rows form may throw.
  ValueId call(const Op& o, KernelSite site, const std::vector<ValueId>& ins,
               Type out);
};

// Folds If ops with a constant condition, For loops with zero or one trip
// and While loops whose first condition is constant false; prunes dead loop
// carried values; propagates copies; removes dead ops.
void pass_dce_and_cleanup(Module& m, uint32_t fn_idx,
                          PassStats* stats = nullptr);

// The results of the @grad(vg) calls in a lowered function: each call's
// value, the partial derivatives that vg computed for it, and the ops of
// each lowered vg body, as [first, end) op ids.
struct GradValues {
  std::vector<ValueId> values, partials;
  std::vector<std::pair<uint32_t, uint32_t>> bodies;
};

// Sets kKeepUnread and kMayThrow on each op whose value nothing reads and
// that Stan would still evaluate to some effect: a Stan Math function that
// may reject its arguments, or (outside forward-only programs) an op of
// parameter-dependent values whose pullback may meet a non-finite partial.
// An op of a vg body that computes only @grad partials (`grad`) is not
// marked: a partial that nothing reads is a derivative that nobody asked
// for, so it is not evaluated, and dead_code and prune_carried may remove
// it. An op that a @grad value also needs is marked as usual, and so is
// an op outside the vg bodies (an argument of the call), which Stan
// evaluates before the call. A @grad value counts as needed unless a
// partial reads it (a @grad call inside another vg's partial).
// Call it once on a freshly lowered function, before any pass makes ops
// dead by rewriting their readers. Returns the number of ops marked.
int mark_unread_ops(Module& m, uint32_t fn_idx, bool forward_only,
                    const GradValues* grad = nullptr);

// Drops the constants that no op of any function reads from Module::pool.
// Passes append a new constant for every value they fold and never free the
// old one, so a pool can grow to many times what the program reads, and
// every engine that holds the module holds the whole pool. Every Const op that
// a function body reaches keeps its values at a new offset. A Const that no
// body reaches is never run; it points at a shared block of zeros so that its
// offset stays in range. Returns the number of doubles removed.
int64_t compact_pool(Module& m);

struct LoopTableOptions {
  // Largest total size of the tables, over every loop of the function.
  int64_t cap_bytes = int64_t{64} << 20;
  // Largest number of op visits that the recordings of one function may
  // spend at compile time.
  int64_t max_evals = int64_t{1} << 24;
};

// The recorder and follow-on table/slice rewrites. The function runs once at
// compile time, from the top, with constants, data and the trip indices of
// loops with known bounds known and parameters unknown; known ops run in the
// interpreter. Each For with known bounds is recorded: every op with an
// unknown operand is recorded, with its known operands as values, in the order
// the loop runs it. The trips of the loops at one nesting depth are blocks
// (deeper loops are unrolled into them), and blocks that record the same ops
// on the same operand wiring share a shape. The loop becomes one For over the
// blocks that record something, in trip order, that selects each block's shape
// from a constant table and reads the known operands that change between
// blocks from constant tables. Index checks and other known ops go. The
// recorded ops keep their order and operands, so the log density and its
// gradient keep their bits. A loop whose recording throws, or meets a print,
// reject or RNG call on a path that data decides, stays as it is; so does a
// loop over LoopTableOptions' limits, one that the loop vectorizer takes, and
// one whose recorded loop would not save work (unless a single-shape vector
// table enables follow-on slice hoisting or copy-loop collapse).
//
// After recording, the pass also hoists elementwise ops over contiguous trip
// slices before their For loop, collapses pure copy loops into a single
// Gather, and composes constant Gather chains. In Default mode, active scalar
// broadcasts require a single non-conflicting use (across Copy/Insert alias
// classes) in a top-level loop that does not fold the scalar's adjoint cell
// with compensation (including through Copy/Insert aliases), and are spread
// via OP_GATHER variant 2 (idata = {flat_idx, T, L, flags} with flags =
// grouped | (pairwise << 1)) so reverse AD accumulates in descending trip
// order, matching per-trip sum boundaries when Extract is loop-local and
// add_sum pairwise reduction for OP_ADD/OP_SUB/OP_MUL kernels; active external
// trip slices require non-overlapping alias-class accesses across the loop
// body; active scalar ops are not copied across trips; copy-loop collapse
// requires injective active source alias-class cells; and active Gather fusion
// requires injective indices in the same region with either sole-use
// intermediate alias classes (placed at the inner Gather's position, with the
// identity shortcut only when the source alias class has sole use) or a
// sole-use source alias class fanning out to pairwise-disjoint same-region
// constant Gather/Extract consumers. Fast mode permits adjoint regrouping. All
// helpers share LoopTableOptions' max_evals (across speculative retries) and
// cap_bytes budgets. lower_mir_model calls it; run_stanlir_passes does not.
// Returns the total number of rewrites applied.
int pass_loop_data_tables(Module& m, uint32_t fn_idx, const PassOptions& opt,
                          const LoopTableOptions& topt = {},
                          PassStats* stats = nullptr);

// Standalone contiguous trip-slice hoisting, pure copy-loop-to-Gather
// collapse, and constant Gather chain composition, independent of the
// multi-shape trace recorder in pass_loop_data_tables. Returns the number
// of rewrites applied.
int pass_hoist_trip_slices_and_gathers(Module& m, uint32_t fn_idx,
                                       const PassOptions& opt = {},
                                       PassStats* stats = nullptr);

// Nested Stage::Data hoisting, uniform-predicate If specialization, static
// CheckIndex elimination, zero-table data-only check loop elimination,
// O(1)-space pure-data scalar reductions, and compact lookup-table replacement
// across constant-bound loop nests (1D up to 65536, nested product <= 4096).
// Evaluates pure Stage::Data subtrees via FoldEvaluator respecting enclosing
// Data-stage If conditions, never throws at prep time on failing/unreachable
// checks, and runs pass_dce_and_cleanup when any rewrite fires. Optional
// `total_table_bytes` and `total_eval_ops` accumulate the 4 MiB table budget
// and 8M eval-op budget across rounds and successive pipeline calls. Returns
// the number of rewrites applied.
int pass_loop_data_hoist_and_spec(Module& m, uint32_t fn_idx,
                                  const PassOptions& opt,
                                  PassStats* stats = nullptr,
                                  int64_t* total_table_bytes = nullptr,
                                  int64_t* total_eval_ops = nullptr);

// Folds unconditional top-level TargetAdd additive trees inside counted
// For(lo, hi) loops (n_out == 0, static trip count N >= 1, no throwing,
// nested TargetAdd, or non-TargetAdd effectful ops inside the loop) by
// hoisting:
//   - Rule A: loop-invariant leaves +/- inv -> individual N * (+/- inv)
//     TargetAdds (never pre-combined in plain binary64) when provably bounded
//     for scaling by N (<= 1e100) in both Default and Fast modes so scaling
//     and target addition order cannot overflow finite values or erase small
//     invariants against large canceling terms
//   - Rule B: product +/- d(iv) * inv (d pure Stage::Data, inv loop-invariant)
//     when all d(iv) are finite, sum_d and sum(|d(iv)|) are finite,
//     sum(|d(iv)|) <= 1e100 (bounding inv's adjoint as well as forward value),
//     and:
//       * all_zero: inv is provably finite
//       * same_sign: (!any_zero || inv is provably finite) and inv is provably
//         bounded for scaling by sum(|d(iv)|)
//       * mixed_sign (Fast only): inv is provably finite and provably bounded
//         for scaling by sum(|d(iv)|) so no per-trip product or partial sum
//         can overflow to +/-Inf
//   - Rule C: Select(cond(iv), inv_t, inv_f) (cond pure Stage::Data, arms
//     loop-invariant): emits only non-zero arms k_t * inv_t and k_f * inv_f
//     when each emitted arm is provably bounded for scaling by its count in
//     both Default and Fast modes
//   - Rule D: pure Stage::Data leaf +/- d(iv) when all d(iv) are finite,
//     sum_d is finite, and sum(|d(iv)|) <= 1e100 in both modes; Default mode
//     additionally requires same-sign for all Rule D folds (not only when
//     splitting).
// Whenever any loop in the function is partially folded or splits into >= 2
// hoisted TargetAdds, marks all TargetAdds in the function with kCompensated
// so lp + lp_comp accumulates every target increment symmetrically via
// compensated summation.
// Never expands (y - mu)^2, preserves the exact original AST grouping of any
// un-folded residual subtree, uses an iterative bounded traversal (max 256
// visits / 64 leaves, stopping at shared SSA defs), and never hoists past
// potentially-throwing/effectful ops. Optional `total_eval_ops` shares the
// cumulative 8M eval-op preparation budget across rounds and pipeline calls.
// Runs pass_dce_and_cleanup when any term is folded. Returns the number of
// TargetAdd leaf terms folded.
int pass_fold_loop_target_terms(Module& m, uint32_t fn_idx,
                                const PassOptions& opt,
                                PassStats* stats = nullptr,
                                int64_t* total_eval_ops = nullptr);

// Guards a pure loop-invariant `For(lo, hi) { TargetAdd(term); }` (N >= 2)
// with `If (fabs(term) <= kMaxSafeScaledAbs / N) { TargetAdd(N * term); }
// else { For(lo, hi) { TargetAdd(term); } }`, collapsing the hot path to O(1)
// while preserving exact IEEE-754 overflow/Inf/NaN behavior on extreme values.
int pass_guard_inv_target_loops(Module& m, uint32_t fn_idx,
                                PassStats* stats = nullptr);

// Loop unswitching. A For whose body holds, at its top level, an If on a
// condition that the loop does not define (data, or a test of a value
// computed before the loop) becomes If(c) { the loop } else { the loop },
// and each copy folds the branch, so the condition is tested once instead
// of once per trip; the folding then reaches the flags with which an
// inlined function returns early, and the conditions that those decide.
// The pass moves no arithmetic, but the passes that may contract or
// regroup arithmetic see the copies and can round differently. Copies are
// bounded per loop and per function. Returns the number of loops
// unswitched.
int pass_unswitch_loops(Module& m, uint32_t fn_idx, const PassOptions& opt,
                        PassStats* stats = nullptr);

// OP_DOT (variant 0 or kDotEigen) of a run Gather (kGatherRun) that only
// the dot reads, in the same region, becomes one DotRun that reads the run
// in the Gather's base, so the run is never copied, saved on the tape or
// scattered back as an adjoint. The value is the same, bit for bit, and so
// is the gradient. Each side fuses on its own; a side that is not a run, or
// does not fuse, is a run of its whole value from 0. With `gradient`, a
// side whose other side may take an adjoint fuses only when its base is a
// parameter, or an Arg or Const defined outside every loop: the Bwd then
// reads its elements in the base, which nothing overwrites. The range
// checks of the runs move to the dot, so no op with an effect, or that may
// throw, may lie between the first fused Gather and the dot. Run last,
// right before AD. Returns the number of dots fused.
int pass_fuse_run_dots(Module& m, uint32_t fn_idx, bool gradient,
                       PassStats* stats = nullptr);

// Inlines every call of a standard-library density, CDF or LPMF
// (runtime/stdlib) into High-stage StanLIR before reverse AD: scalar,
// vectorized (a checked loop) and elementwise calls, and calls with an empty
// container. Then runs constant folding, LICM, CSE, branch folding, and DCE
// on the function when any call was inlined. These functions have no kernel,
// so the pass throws std::logic_error when a call of one is left. Returns
// the number of calls inlined.
int pass_inline_stdlib_densities(Module& m, uint32_t fn_idx,
                                 const PassOptions& opt,
                                 PassStats* stats = nullptr);

// Merges two For loops over the same trips into one, as an inlined density
// emits them: a loop that checks an argument (pure ops and Ifs that only
// reject) and the loop after it that reduces the trips (a pure body whose
// carried values add up or Or one term per trip, such as the test for an
// argument outside the support). The merged trip runs the first loop's
// trip, then the second's, so CSE can share the values that both compute.
// At most one of the two loops may reject, and no op of the other may
// throw or have an effect, so the first failing check and its message stay
// as they were. Ops between the loops may not throw or read the first
// loop's results. "May not throw" here means anywhere: an op that checks
// its domain when it runs (log1m, lbeta) does not qualify, even when a
// proof cleared its kMayThrow, because the proof may rest on the first
// loop's checks, which no longer run before it. Loops of fewer than 48 trips
// are left alone, as reverse mode gives a reduction its block form only
// from 48. Returns the number of merges; the caller runs CSE and DCE.
// Unified loop fusion and consumer-sinking pass over StanLIR For loops
// (stanlir_pass_loops.cpp). Combines:
//   - kFuseCheckLoops: merges adjacent same-bound For(>=48 trips) check +
//     reduction loops when at most one rejects and the pure loop cannot throw
//     anywhere (op_can_ever_throw).
//   - kFuseProducerLoops: clones single-use fresh-assignment producer For
//     loops directly into a matching-trip consuming For loop.
//   - kFuseElementwise: sinks pure elementwise Stage::Gradient vectors whose
//     uses are all Extracts inside non-nested For loops (preserving len >= 16
//     SIMD unary vector kernels and pairwise-broadcast loop guards).
// Runs post-fusion const_fold/licm, cse, dce, and mark_block_loops once when
// any mode changes the IR.
enum : uint32_t {
  kFuseCheckLoops = 1u << 0,
  kFuseProducerLoops = 1u << 1,
  kFuseElementwise = 1u << 2,
  kFuseAll = kFuseCheckLoops | kFuseProducerLoops | kFuseElementwise,
};
int pass_fuse_loops(Module& m, uint32_t fn_idx, const PassOptions& opt = {},
                    uint32_t modes = kFuseAll, PassStats* stats = nullptr);

// Compatibility entry point: pass_fuse_loops(..., kFuseCheckLoops) without
// post-fusion CSE/DCE (caller runs CSE and DCE).
int pass_merge_check_loops(Module& m, uint32_t fn_idx);

// Hoists pure elementwise unary ops (OpKind::Unary or pure 1-in/1-out unary
// CallKernel) above a Gather with constant in-range indices when the number of
// distinct gathered elements U is smaller than the output length ny:
//   - If U == nx: Unary(Gather(x, idx)) -> Gather(Unary(x), idx)
//   - If U < nx and 2 * U <= ny:
//       Unary(Gather(x, idx)) -> Gather(Unary(Gather(x, unique_idx)), remap)
// Using compact unique_idx guarantees that unreferenced elements of x are never
// evaluated (100% NaN/domain safe) and admits large source tables (nx >= ny)
// with a compact repeated subset (small U). When x is active, hoisting is
// restricted to consumers whose backward seed is structurally proven
// range-bounded so scatter_sum(seed) cannot overflow DBL_MAX before applying
// the unary pullback. Returns the number of ops hoisted.
int pass_hoist_unary_past_gather(Module& m, uint32_t fn_idx);

// Lowers elementwise Binary.Pow(a, b) with vector length >= 4 and
// constant small non-negative integer exponents (0 <= b[i] <= 32) to
// CallKernel(OP_POW_INT, {a}) using exact binary exponentiation in forward and
// division-free n * a^(n-1) in backward. Returns the number of ops lowered.
int pass_lower_pow_int(Module& m, uint32_t fn_idx);

// Hoists loop-invariant scalar F64 denominators out of kForBlock For loops:
// Binary.Div(x, d) -> Binary.Mul(x, inv_d) where inv_d = 1.0 / d is computed
// once outside the loop (guarded by 1e-150 < |d| < 1e150 for runtime d so
// subnormal/extreme scales keep the exact Div path). Eliminates per-lane fdiv
// in both forward and reverse passes (e.g. normal, cauchy, student_t).
int pass_hoist_loop_inv_div(Module& m, uint32_t fn_idx);

// Specification of one argument check for a single-pass speculative checked
// loop. `is_bad(b, iv)` emits a branchless scalar I1 condition (nonzero =
// invalid) for 0-based trip index `iv`. On cold failure, `reject_at(b, iv)`
// emits the exact Reject op (with 1-based index `iv + 1` and Stan's exact
// message).
struct SpeculativeArgCheck {
  std::function<ValueId(Builder&, ValueId iv)> is_bad;
  std::function<void(Builder&, ValueId iv)> reject_at;
  // Optional: emit a single-pass inline check for trip `iv` inside an
  // n_out == 0 kForBlock SIMD check loop (computing the predicate and any
  // reject operands outside the If so the taken arm contains ONLY Reject +
  // Const + empty Yield). When empty, emit_speculative_checked_block_loop
  // emits is_bad(b, iv) + If(bad_i) { reject_at(b, iv) } and hoists pure
  // integer operand setup out of the Reject arm.
  std::function<void(Builder&, ValueId iv)> emit_inline_check;
  // True when every argument read by this check has length 1 (evaluated O(1)
  // outside any loop).
  bool is_scalar = false;
  // True when every argument read by this check is Stage::Data (emitted as its
  // own pure-Data boolean reduction loop so LoopDataHoistAndSpec folds it to
  // Const(false) at prep time with 0 bytes of table memory).
  bool is_data = false;
};

struct SpeculativeCheckedLoopSpec {
  ValueId lo;  // inclusive 0-based lower bound (scalar I32)
  ValueId hi;  // inclusive 0-based upper bound (scalar I32)
  // Ordered per-argument domain/NaN checks (replayed on the cold path in exact
  // Stan argument order: arg0[lo..hi], arg1[lo..hi], ...).
  std::vector<SpeculativeArgCheck> checks;
  // Optional per-lane outside-support predicate (scalar I1, nonzero = outside
  // support -> whole density returns -inf with zero adjoints). Empty when the
  // distribution has full support.
  std::function<ValueId(Builder&, ValueId iv)> is_outside_support;
  bool oos_is_scalar = false;
  bool oos_is_data = false;
  // Emits the per-lane density contribution (scalar F64) for trip `iv`.
  // May be empty when propto drops all terms (keep == 0) and only checks run.
  std::function<ValueId(Builder&, ValueId iv)> emit_body;
  // Whether the density contribution depends on parameters (kStaticVar).
  bool is_var = false;
  // Optional flags for the post-loop TargetAdd(local_lp) (e.g. kCompensated).
  uint8_t target_add_flags = 0;
  // A _cdf's value: the loop multiplies the terms instead of summing them.
  // Needs out_value.
  bool product = false;
  // Optional output pointer for value-returning vectorized densities (e.g.
  // inside log_sum_exp, Add, Select). When non-null, emits a scalar-carried
  // For(lo, hi, {0.0}) accumulator loop (guarded by If(any_oos) { yield -inf }
  // else { Loop 2; yield acc }) instead of TargetAdd, and writes the resulting
  // scalar F64 ValueId to *out_value.
  ValueId* out_value = nullptr;
};

// Emits a two-phase checked block loop into `b`'s current region:
//   1. Inactive check-scan For(lo, hi) carrying ONLY Elem::I1 flags
//      (any_bad [, any_oos]) — zero AD, zero tape.
//   2. Cold check dispatch:
//      - If (any_bad): runs exact Stan-ordered per-argument loops calling
//        Reject on the first failing argument's 1-based index & message
//        (leaving frame.lp untouched).
//      - Else If (any_oos): TargetAdd(-inf) without executing Loop 2 in forward
//        or backward, keeping all density adjoints exact 0.0 (even with
//        singular lanes like log(0)) while preserving gradients from other
//        target contributions.
//      - Else: Loop 2 — a clean n_out == 0 For(lo, hi) emitting TargetAdd(term)
//        directly, 100% eligible for kForBlock / kForChunkReduce SIMD lowering.
void emit_speculative_checked_block_loop(
    Builder& b, const SpeculativeCheckedLoopSpec& spec);

// Prep-time Data-Partitioning pass (M4):
// For a For(0, N-1) loop (N >= 16, n_out == 0, no Reject/FatalError/Print/Rng)
// whose body has a Stage::Data boolean predicate cond(iv) gating a Select (or
// pure If) where at least one arm performs heavy transcendental ops unique to
// that arm, evaluates cond(iv) over 0..N-1 at prep time:
//   - If one partition is empty, folds cond to constant true/false in-place.
//   - Otherwise emits two dense For loops over 0..N_true-1 and 0..N_false-1
//     using constant int32 index arrays idx_true / idx_false in m.pool.
// Returns the number of loops partitioned or folded.
int pass_partition_data_select_loops(Module& m, uint32_t fn_idx,
                                     const PassOptions& opt = {},
                                     PassStats* stats = nullptr);

// Simple, always-profitable single-use / zero-buffer elementwise producer
// substitution into For loops (M5):
// Substitutes pure, non-throwing Stage::Gradient elementwise vector producers
// (Unary, Binary, Ternary, Broadcast, Select, Cast::ToF64) into Extract(vec,
// {idx}) inside non-nested For loops (trip_count <= len(vec)) when ALL uses of
// `vec` are such Extracts (guaranteeing 100% zero-buffer elimination via DCE):
//   - Case A (n_uses == 1): any pure non-throwing elementwise op.
//   - Case B (1 <= n_uses <= 3): cheap algebraic ops only (Add, Sub, Mul, Neg,
//     Square, Fabs, Broadcast, Fma), e.g. 2-phase speculative check + body +
//     cold reject loops.
// Never un-hoists Stage::Data/Build vectors, never duplicates heavy ops, never
// sinks kMayThrow/kLog1pChecked ops, and caps depth <= 6 and fused ops <= 16
// per Extract. Returns the number of producer vectors substituted.
// Compatibility entry point: pass_fuse_loops(..., kFuseElementwise).
int pass_fuse_elementwise_into_loops(Module& m, uint32_t fn_idx,
                                     const PassOptions& opt = {},
                                     PassStats* stats = nullptr);

// Scalar replacement of a short vector that a For loop carries
// (stanlir_pass_sroa.cpp): a real vector of static length at most 8 whose
// versions in the loop body are only read and updated element by element,
// combined elementwise, branched on by If and read by
// categorical_logit_lpmf, becomes one carried scalar per element. Dynamic
// reads and writes become Select chains; a checked index stays checked.
// Returns the number of carried vectors replaced.
int pass_sroa_small_vectors(Module& m, uint32_t fn_idx,
                            const PassOptions& opt = {});

// Every enabled pass in order. Post-AD functions (Fwd, Bwd or FwdBwd)
// are left alone.
PassStats run_stanlir_passes(Module& m, uint32_t fn_idx,
                             const PassOptions& opt = {});

// A long Gather of an active real container at constant in-range indices
// becomes a call of OP_GATHER.
int pass_gather_kernels(Module& m, uint32_t fn_idx);

// Lowers canonical elementwise High-IR ops to their vector CallKernel forms
// (Unary ops on >= 16 elements, Binary/Ternary specials on >= 16 elements,
// and real Binary Add/Sub/Mul on > kPairwiseBlock elements with matching or
// scalar-broadcast operands). Skips post-AD and Callback functions so exact
// callbacks keep native ops. Returns the number of ops lowered.
int pass_lower_elementwise_kernels(Module& m, uint32_t fn_idx);

// An OP_MATVEC (X * beta) or OP_GEMM (X * B) call whose X copies a matrix
// of the module's data (Module::data_pool) or constant pool with few
// nonzeros gets X in compressed form as its site's udata, so its kernels
// skip the zeros (sparse_data_product.hpp, stanlir_sparse_mv.cpp). It does
// not read PassOptions::data_ptr: the runner binds the module's data unless
// set_data binds other data, and the kernels can tell only that apart.
// Returns the number of calls changed.
int pass_sparse_data_products(Module& m, uint32_t fn_idx);

struct ModelPasses;  // stanlir_lower_mir.hpp

// The canonical pass schedule of a whole-model program's plain function,
// before AD (stanlir_pipeline.cpp). `forward_only`: a write_array program,
// which gets only the scalar passes. `outline_parfor`: whether a long
// log_prob loop may become a parallel kernel call afterwards.
void run_model_pipeline(Module& m, uint32_t fn_idx, const ModelPasses& passes,
                        bool forward_only, bool outline_parfor);

}  // namespace ir
}  // namespace stanli

#endif
