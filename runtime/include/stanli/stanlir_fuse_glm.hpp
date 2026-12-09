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
// Three other entry points share the description of a fused site:
//   - build_fused_glm_stanlir_program writes the same computation as a
//     StanLIR For loop, for the StanLIR interpreter and JIT;
//   - vectorize_stanlir_loops turns elementwise StanLIR For loops into
//     vector ops.
#ifndef STANLI_STANLIR_FUSE_GLM_HPP
#define STANLI_STANLIR_FUSE_GLM_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <cstdint>
#include <memory>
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
// segments of one packed input, built by a chain of OP_CONCAT2 when the op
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
  kFusedGlmFlagsAll = (1 << 7) - 1,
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
  int input = -1;  // index into Op::in / KernelCtx::in, or -1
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

// The op's udata for the count families: what depends only on the integer
// outcomes, worked out once when the op is built.
struct FusedGlmOutcomeData {
  // sum(lgamma(y + 1)), added in Stan Math's order (row by row). Used
  // without propto.
  double lgamma_y_sum = 0.0;
  // neg_binomial_2_log_glm: the distinct outcomes in ascending order, and
  // each row's index into them, when there are fewer distinct outcomes than
  // rows. With a scalar phi, lgamma(y + phi) and digamma(y + phi) then take
  // one evaluation per distinct outcome rather than one per row, with the
  // same arguments and so the same values. Empty otherwise.
  std::vector<int> distinct;
  std::vector<int32_t> rank;
};

// Builds FusedGlmOutcomeData for N outcomes y.
FusedGlmOutcomeData fused_glm_outcome_data(GlmFamily f, const int* y,
                                           int64_t N);

// ---- options --------------------------------------------------------------
// What pass_fuse_glm_gather emits for a site.
enum class FusedGlmForm : uint8_t {
  // One CallKernel of OP_FUSED_GLM_GATHER: the
  // interpreter and WebAssembly run its blocked kernel.
  Kernel,
  // A StanLIR For loop over the rows (build_fused_glm_module's), for the
  // JIT. Taken only where it applies (see pass_fuse_glm_gather); other
  // sites get the kernel form.
  Loop,
};

struct FuseGlmOptions {
  bool enabled = true;
  // Print one line per fused site to stderr.
  bool diagnostics = false;
  // pass_fuse_glm_gather only.
  FusedGlmForm form = FusedGlmForm::Kernel;
};

// The options the environment selects: STANLI_DISABLE_FUSED_GLM=1 (a
// developer switch) and STANLI_STRICT=1 (read in every build) turn the pass
// off; STANLI_FUSED_GLM_DIAG=1 (a developer switch) prints each site.
FuseGlmOptions fuse_glm_options_from_env();

// ---- the StanLIR form ------------------------------------------------------
// One fused site as a StanLIR program. Inputs, in order: X (N x K,
// column-major), beta (K), base (1 or N), then a (1) if has_a, r1, Z1 (1 or
// N) if has_Z1, r2, Z2 if has_Z2, aux (1 or N) for normal and negative
// binomial, and y (N) for normal. Integer data (y for the count families,
// J1, J2) is baked into the module. The program has no outputs; its target
// is the GLM's log density.
struct FusedGlmSpec {
  GlmFamily family = GlmFamily::BernoulliLogit;
  int64_t N = 0;
  int64_t K = 0;
  int n_gathers = 0;
  bool has_a = false;
  bool has_Z1 = false;
  bool has_Z2 = false;
  bool grouped_terms = false;
  bool scalar_base = false;
  bool scalar_Z1 = false;
  bool scalar_Z2 = false;
  bool scalar_aux = true;
  bool propto = false;
  int64_t n_groups1 = 0;
  int64_t n_groups2 = 0;
  // Activity of the arguments of the original Stan call. alpha is active
  // when any of base, a, r1, Z1, r2, Z2 is.
  bool x_active = false;
  bool beta_active = true;
  bool base_active = true;
  bool a_active = true;
  bool r1_active = true;
  bool Z1_active = false;
  bool r2_active = true;
  bool Z2_active = false;
  bool aux_active = true;
  bool y_active = false;   // normal only
  std::vector<int> y_int;  // count families: N outcomes
  std::vector<int> J1;     // 0-based group of each row
  std::vector<int> J2;
};

std::shared_ptr<ir::StanLirProgram> build_fused_glm_stanlir_program(
    const FusedGlmSpec& spec);

// The plain (pre-AD) module and function of the same program, for callers
// that transform it further (vectorize_stanlir_loops) before running AD.
struct FusedGlmModule {
  std::shared_ptr<ir::Module> module;
  uint32_t fn = ir::kNone;
  std::vector<ir::LiveIn> ins;
};
FusedGlmModule build_fused_glm_module(const FusedGlmSpec& spec);

// ---- the StanLIR pass ------------------------------------------------------
// fuse_glm_gather on StanLIR, in function fn (before AD; Fwd, Bwd and Jvp
// functions are left alone). A site is a CallKernel of one of the four GLM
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
// alpha as its base. The kernel form adds the terms in the fused kernel's
// order and the loop form in build_fused_glm_module's, so neither gives the
// GLM op's bits: neither form is for the strict tier. The loop form applies
// without propto, when the GLM's value goes only to a TargetAdd with no
// effect between them, X is a matrix and Stan Math accepts the integer
// outcomes. Like build_fused_glm_module it does not repeat Stan Math's
// checks for non-finite X, alpha or beta, which the kernel form keeps.
// Returns the number of sites fused.
int pass_fuse_glm_gather(ir::Module& m, uint32_t fn_idx,
                         const FuseGlmOptions& options);

// ---- StanLIR loop vectorization --------------------------------------------
struct VectorizeStats {
  int loops_vectorized = 0;
  int loops_fused = 0;
};

// In function fn (before AD): fuse adjacent For loops over the same
// constant [0, N) range whose bodies have no carried values, and turn each
// For loop over [0, N) whose body is elementwise into vector ops. A body is
// elementwise when every op is an Extract of a length-N vector at the
// induction variable, an Extract of a loop-invariant vector at an index
// that is itself such an Extract (a gather), a Unary, Binary, Cmp or Select
// of those, or a TargetAdd, and the loop carries no values. The vector form
// adds the target in the same order, element by element, so the log
// density is unchanged bit for bit. Loops that do not qualify are left as
// they are.
VectorizeStats vectorize_stanlir_loops(ir::Module& m, uint32_t fn);
// Every function of the module.
VectorizeStats vectorize_stanlir_loops(ir::Module& m);

}  // namespace stanli

#endif
