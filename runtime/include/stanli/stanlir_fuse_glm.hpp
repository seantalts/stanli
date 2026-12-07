// Fusing the four GLM densities that brms and rstanarm emit with the group
// terms that build their intercept.
//
// brms writes a varying-intercept or varying-slope GLM as
//   mu = rep_vector(0, N) + Intercept;
//   for (n in 1:N) mu[n] += r_1[J_1[n]] * Z_1[n] (+ r_2[J_2[n]] * Z_2[n]);
//   target += <family>_glm_lpmf(Y | X, mu, b [, aux]);
// After reroll the graph holds ADD, GATHER and MUL ops for mu and then one
// GLM op. fuse_glm_gather replaces those ops with one OP_FUSED_GLM_GATHER.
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

#include <stanli/graph.hpp>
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
};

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

// ---- the graph pass --------------------------------------------------------
struct FuseGlmOptions {
  bool enabled = true;
  // Print one line per fused site to stderr.
  bool diagnostics = false;
};

// The options the environment selects: STANLI_DISABLE_FUSED_GLM=1 (a
// developer switch) and STANLI_STRICT=1 (read in every build) turn the pass
// off; STANLI_FUSED_GLM_DIAG=1 (a developer switch) prints each site.
FuseGlmOptions fuse_glm_options_from_env();

// Replace each fusable GLM op, and the private ADD, MUL and GATHER ops that
// build its alpha, by OP_FUSED_GLM_GATHER. A site is fusable when its
// design is a column-major matrix with N > 0 rows and K > 0 columns, it
// sums its terms (not elementwise), its outcome is a vector, and, for
// normal_id_glm, the accelerated BLAS kernel would not take it. An op that
// builds alpha is folded in only when nothing else reads its output. The
// pass reads alpha's tree of ADD ops with either operand of each ADD in
// either role (addition commutes exactly) but keeps its grouping, and takes
// the split that folds in the most ops. A term is r[J] (* Z), or a vector
// of length N (* Z) as an identity gather. Returns the number of GLM ops
// replaced.
int fuse_glm_gather(Graph& g, const std::vector<int>& roots,
                    const FuseGlmOptions& options);
int fuse_glm_gather(Graph& g, const std::vector<int>& roots);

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
