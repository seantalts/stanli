// Fusing the four GLM densities that brms and rstanarm emit with the group
// terms that build their intercept.
//
// brms writes a varying-intercept or varying-slope GLM as
//   mu = rep_vector(0, N) + Intercept;
//   for (n in 1:N) mu[n] += r_1[J_1[n]] * Z_1[n] (+ r_2[J_2[n]] * Z_2[n]);
//   target += <family>_glm_lpmf(Y | X, mu, b [, aux]);
// The StanLIR program then holds ADD, GATHER and MUL ops for mu and one GLM
// call. pass_fuse_glm_gather replaces them with one OP_FUSED_GLM_GATHER.
// Its kernel (runtime/kernels/fused_glm_gather.cpp) builds alpha, eta, the
// family's terms, and the sums for the reverse pass in one blocked pass over
// X, so the reverse pass never reads X again.
//
// pass_fuse_categorical_glm writes the rows of a rating scale model as
// categorical_logit_glm calls.
#ifndef STANLI_STANLIR_FUSE_GLM_HPP
#define STANLI_STANLIR_FUSE_GLM_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/stanlir.hpp>

#include <cstdint>
#include <vector>

namespace stanli {

// The family of a fused GLM. The values are part of the op's idata.
enum class GlmFamily : int {
  BernoulliLogit = 0,
  NormalId = 1,
  PoissonLog = 2,
  NegBinomial2Log = 3,
};

const char* glm_family_name(GlmFamily f);
// Stan Math's function name, which its error messages start with.
const char* glm_function_name(GlmFamily f);

// ---- the op's layout -------------------------------------------------------
// OP_FUSED_GLM_GATHER reads X in in[0], beta in in[1] and the base of alpha
// in in[2]. The other operands ("roles") are either direct inputs or
// segments of one packed input, built by a Concat when the op
// would otherwise need more than six inputs. idata is
//   [J_1 (N, with a gather)] [J_2 (N, with two)] [the GLM's own idata]
//   [trailer]
// and the trailer has kFusedGlmTrailer ints:
//   family, n_gathers, flags, n_glm_idata, glm_variant,
//   then for each role: input index (-1: absent), offset, length.
enum FusedGlmRole : int {
  kRoleY = 0,  // normal_id_glm's outcome (a real slot)
  kRoleAux,    // sigma or phi
  kRoleA,      // a scalar added to the base
  kRoleR1,
  kRoleZ1,
  kRoleR2,
  kRoleZ2,
  kFusedGlmRoles
};

enum FusedGlmFlag : int {
  // alpha = base + (t1 + t2) rather than (base + t1) + t2.
  kFusedGlmGroupedTerms = 1 << 0,
  // J1 (J2) never decreases, as when the rows are sorted by group: the
  // kernel then sums a gather's adjoint per group in its forward, finding
  // each group's rows by binary search, which needs the order.
  kFusedGlmSortedJ1 = 1 << 1,
  kFusedGlmSortedJ2 = 1 << 2,
  // The base, Z1 or Z2 is data (an Arg or a Const): it never gets an
  // adjoint, so the forward need not keep d for it.
  kFusedGlmBaseData = 1 << 3,
  kFusedGlmZ1Data = 1 << 4,
  kFusedGlmZ2Data = 1 << 5,
  // Every integer outcome is one that the family accepts (0 or 1 for
  // bernoulli, >= 0 for the counts): the outcomes are data, so the kernel
  // need not check them again on every call.
  kFusedGlmOutcomesValid = 1 << 6,
  // The call has rows enough for row_plan to cut it (row_kernel.hpp),
  // decided at preparation from its shapes. Without it the kernel runs in
  // one piece and never asks row_plan.
  kFusedGlmRowPlan = 1 << 7,
  // The site was lifted from a non-GLM density (bernoulli_logit_lpmf), so
  // cold-path checks and fallbacks preserve the source density's non-finite
  // rules instead of the GLM checks.
  kFusedGlmSourceSemantics = 1 << 8,
  // With n_gathers == 0 and kRoleA present, add (X * beta + a) + base rather
  // than X * beta + (base + a) to preserve the source predictor's association.
  kFusedGlmEtaPlusAFirst = 1 << 9,
  kFusedGlmFlagsAll = (1 << 10) - 1,
};

// kFusedGlmOutcomesValid when the integer outcomes y[0, n) of `family` are
// all in its support, else 0. Normal has real outcomes: 0.
inline int fused_glm_outcome_flag(GlmFamily family, const int* y, int64_t n) {
  if (family == GlmFamily::NormalId || y == nullptr) return 0;
  for (int64_t i = 0; i < n; ++i)
    if (y[i] < 0 || (family == GlmFamily::BernoulliLogit && y[i] > 1)) return 0;
  return kFusedGlmOutcomesValid;
}

// kFusedGlmSortedJ1 or kFusedGlmSortedJ2 (`bit`) when J[0, n) never
// decreases, else 0.
inline int fused_glm_sorted_flag(const int* J, int64_t n, int bit) {
  for (int64_t i = 1; i < n; ++i)
    if (J[i] < J[i - 1]) return 0;
  return bit;
}

inline constexpr int64_t kFusedGlmHeader = 5;
inline constexpr int64_t kFusedGlmTrailer =
    kFusedGlmHeader + 3 * kFusedGlmRoles;

struct FusedGlmRoleRef {
  int input = -1;  // index into KernelCtx::in, or -1
  int64_t offset = 0;
  int64_t len = 0;
  bool present() const { return input >= 0; }
};

struct FusedGlmLayout {
  GlmFamily family = GlmFamily::BernoulliLogit;
  int n_gathers = 0;
  int flags = 0;
  // The replaced GLM op's variant (its DensityMode), which decides the
  // terms that propto drops.
  uint8_t glm_variant = 0;
  const int* J1 = nullptr;
  const int* J2 = nullptr;
  const int* glm_idata = nullptr;
  int64_t n_glm_idata = 0;
  FusedGlmRoleRef role[kFusedGlmRoles];
};

// Throws std::logic_error on a malformed layout.
FusedGlmLayout fused_glm_layout(const int* idata, int64_t n_idata);

// Pre-grouped row indices (CSR) for an unsorted gather term, built once when
// the op is prepared so reverse-mode accumulation keeps compensated 4-lane
// TwoSum accumulators in registers with zero random stores.
struct FusedGlmGroupIndex {
  std::vector<int32_t> offsets;  // length G + 1 when present, empty otherwise
  std::vector<int32_t> rows;     // length N, ascending row index within each g
};

// Position-independent pre-decoded layout cached once when the op is built
// (stores offsets into idata rather than raw pointers so KernelSite copies and
// moves remain valid).
struct FusedGlmDecodedLayout {
  GlmFamily family = GlmFamily::BernoulliLogit;
  int n_gathers = 0;
  int flags = 0;
  uint8_t glm_variant = 0;
  bool valid = false;
  int64_t expected_n_idata = 0;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t outcomes_offset = 0;
  FusedGlmRoleRef role[kFusedGlmRoles];
};

// The op's udata: metadata that depends only on constant outcomes and group
// indices, worked out once when the op is built.
struct FusedGlmOutcomeData {
  // sum(lgamma(y + 1)), added in Stan Math's order (row by row). Used
  // without propto.
  double lgamma_y_sum = 0.0;
  // Maximum integer outcome in y[0..N), used to switch NegBinomial2Log's
  // gradient residual to exact e * yp / (e + phi) for large counts.
  int max_y = 0;
  // neg_binomial_2_log_glm: the distinct outcomes in ascending order, and
  // each row's index into them, when there are fewer distinct outcomes than
  // rows. With a scalar phi, lgamma(y + phi) and digamma(y + phi) then take
  // one evaluation per distinct outcome rather than one per row, with the
  // same arguments and so the same values. Empty otherwise.
  std::vector<int> distinct;
  std::vector<int32_t> rank;
  // Pre-grouped CSR row indices for unsorted gather terms (empty when unused).
  FusedGlmGroupIndex groups[2];
  // Pre-decoded layout metadata so fused_glm_fwd/bwd avoid re-validating
  // immutable idata on every gradient evaluation.
  FusedGlmDecodedLayout decoded;
};

// Populates od.decoded from idata[0, n_idata). Throws std::logic_error if
// idata is malformed.
void populate_fused_glm_decoded(FusedGlmOutcomeData& od, const int* idata,
                                int64_t n_idata);

// Builds FusedGlmOutcomeData for N outcomes y.
FusedGlmOutcomeData fused_glm_outcome_data(GlmFamily f, const int* y,
                                           int64_t N);

// Builds CSR row indices for group vector J[0, N) with values in [0, G).
FusedGlmGroupIndex build_fused_glm_group_index(const int* J, int64_t N,
                                               int64_t G);

// ---- options --------------------------------------------------------------
struct FuseGlmOptions {
  bool enabled = true;
  // Print one line per fused site to stderr.
  bool diagnostics = false;
};

// The options the environment selects: STANLI_DISABLE_FUSED_GLM=1 turns
// this pass and pass_fuse_categorical_glm off; STANLI_FUSED_GLM_DIAG=1
// prints each site. Both are developer switches.
FuseGlmOptions fuse_glm_options_from_env();

// ---- the StanLIR pass ------------------------------------------------------
// fuse_glm_gather on StanLIR, in function fn (before AD; post-AD functions
// are left alone). A site is a CallKernel of one of the four GLM
// kernels with the fusion's conditions on its shapes and mode. Its
// alpha may come from a For loop over the rows, as lowering emits brms's
//   for (n in 1:N) mu[n] += r_1[J_1[n]] * Z_1[n] (+ r_2[J_2[n]] * Z_2[n]);
// with the terms added by Add or a contracted Fma, in the shapes
// B + T1, B + (T1 + T2) and (B + T1) + T2, where B is the loop's initial
// vector, each T is r[J[n]] or r[J[n]] * Z with Z a scalar or Z[n], and r
// and Z come from outside the loop. J must be known at compile time (built
// from constants and the index) and in range for r, and every other op of
// the loop body must be an index check that cannot fail; the loop's result
// must have no other reader. The loop then goes, and the fused site reads
// its parts. Alpha may also come as whole-vector ops, the form in which
// lowering writes that loop when it lifts it: the same shapes of Add (or an
// Fma without negation) over terms Gather(r, J) or Gather(r, J) * Z, where
// J is a constant index vector in range for r, Z has length N or 1, and
// every value between alpha and the leaves has no other reader. A site
// whose alpha matches neither form fuses with no gathers, with
// alpha as its base. The fused kernel adds the terms in its own order, so it
// does not give the GLM op's bits, while keeping Stan Math's checks for
// non-finite X, alpha or beta. Returns the number of sites fused.
int pass_fuse_glm_gather(ir::Module& m, uint32_t fn_idx,
                         const FuseGlmOptions& options);

// The rows of a rating scale or partial credit model as
// categorical_logit_glm calls. vectorize_loops and pass_reroll_densities
// batch the trips of such a model mechanically into n rows of K = m + 1
// logits, row r the cumulative sum of (0, q[r] - t_r):
//
//   lp = categorical_rows(y | [softmax_rows](cumsum_rows(C)))
//   target += lp
//
// where C, after Gathers by constant indices and Concats, holds 0 then
// D[e] = Q[i(r)] - V[t(r, j)] in row r, for one Sub D over two leaves Q
// and V. Since cumsum is linear, row r's logits are j * q[r] -
// cumsum(concat(0, t_r))[j], so the rows that share their thresholds t_r
// are the rows of categorical_logit_glm(y | q, -cumsum(concat(0, t_r)),
// [0, 1, ..., m]). Each group of rows becomes one such call, with its own
// TargetAdd in place of the rows call's. When q[r] is a product whose
// factor is one element s for every row of a group, the call takes the
// other factor as x and s * [0, 1, ..., m] as beta. The rewrite needs the
// outcomes known and in [1, K], a first logit of exactly 0 in every row,
// cumsum and softmax read only by the next op, the rows call read only by
// its TargetAdd, and Q, V and the factors finite where they are data, so
// that the categorical call would raise no error of its own that the GLM
// does not. The GLM normalizes each row in its own order, so the value
// moves by rounding. A rows call of vectorize_loops returns each row's term
// for the TargetAdd to add in row order; its GLM calls do the same
// (DensityMode::elementwise), since one sum of a group's terms can overflow
// where adding them to the target one at a time does not. Returns the
// number of rows calls rewritten.
int pass_fuse_categorical_glm(ir::Module& m, uint32_t fn_idx);

}  // namespace stanli

#endif
