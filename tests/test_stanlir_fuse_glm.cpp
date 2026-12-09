// OP_FUSED_GLM_GATHER, build_fused_glm_stanlir_program,
// vectorize_stanlir_loops and pass_fuse_glm_gather.
//
// Each kernel case builds the op list that lowering produces for a brms GLM
// (ADD, GATHER and MUL ops for alpha, then the GLM op) and compares three
// evaluations of it:
//   - the unfused list, whose GLM op is Stan Math's own function;
//   - a list with one OP_FUSED_GLM_GATHER op in place of the GLM op and the
//     ops that build alpha, laid out as pass_fuse_glm_gather lays it out;
//   - the StanLIR program of the same site, on the interpreter.
// The fused kernel and the StanLIR loop add their terms in other orders than
// Stan Math, so the log density is compared with the default tier's bound,
// 20 * 2^-53 * S with S the sum of the absolute values of the terms, and
// gradients relative to the largest gradient entry. Rejections must carry
// the same message as the unfused op. vectorize_stanlir_loops must leave
// the log density unchanged bit for bit.
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/dense_blas.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/threading.hpp>
#include "oplist.hpp"
#include <stanli/stanlir_fuse_glm.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_runner.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

namespace {

// ---- cases -----------------------------------------------------------------
enum ZKind { kNoZ = 0, kScalarZ = 1, kVectorZ = 2 };
enum Bad { kGood = 0, kBadY, kBadAux, kNanBeta, kInfX };

struct Case {
  std::string name;
  GlmFamily fam = GlmFamily::BernoulliLogit;
  int64_t N = 97, K = 3, G1 = 7, G2 = 5;
  int gathers = 1;
  bool grouped = false;
  // Term 1 is a vector of length N (* Z1) without a GATHER, as earlier
  // passes leave r[J] when J is 1:N; the pass reads it as an identity
  // gather. Needs G1 = N.
  bool identity1 = false;
  bool has_a = true;
  ZKind z1 = kScalarZ, z2 = kVectorZ;
  bool z1_param = false, z2_param = false;
  bool base_vec = true;
  bool base_param = false;
  bool aux_vec = false;
  bool aux_param = true;
  bool x_param = false;
  bool beta_param = true;
  bool y_param = false;  // normal only
  bool propto = false;
  double scale = 1.0;  // multiplies X and beta
  int y_big = 0;       // added to count outcomes
  // With K = 1 and a scalar base, set X = 1 and beta = target - base, so
  // that eta (and, for bernoulli, |ytheta|) is exactly the target.
  double eta_target = std::numeric_limits<double>::quiet_NaN();
  Bad bad = kGood;
  // Groups in order (J never decreases), as in data sorted by group.
  bool sorted_j = false;
};

bool has_aux(GlmFamily f) {
  return f == GlmFamily::NormalId || f == GlmFamily::NegBinomial2Log;
}

uint16_t opcode_of(GlmFamily f) {
  switch (f) {
    case GlmFamily::BernoulliLogit:
      return OP_BERNOULLI_LOGIT_GLM_LPMF;
    case GlmFamily::NormalId:
      return OP_NORMAL_ID_GLM_LPDF;
    case GlmFamily::PoissonLog:
      return OP_POISSON_LOG_GLM_LPMF;
    case GlmFamily::NegBinomial2Log:
      return OP_NEG_BINOMIAL_2_LOG_GLM_LPMF;
  }
  return 0;
}

// The values of every argument, shared by the op lists and the StanLIR
// program.
struct Values {
  std::vector<double> X, beta, base, a, r1, Z1, r2, Z2, aux, y_real;
  std::vector<int> y_int, J1, J2;
};

Values values_of(const Case& c) {
  Values v;
  const int64_t N = c.N, K = c.K;
  v.X.resize((size_t)(N * K));
  for (int64_t k = 0; k < K; ++k)
    for (int64_t n = 0; n < N; ++n)
      v.X[(size_t)(k * N + n)] = c.scale * std::sin(0.37 * n + 1.3 * k + 0.2);
  for (int64_t k = 0; k < K; ++k)
    v.beta.push_back(c.scale * 0.3 * std::cos(1.7 * k + 0.4));
  if (c.base_vec)
    for (int64_t n = 0; n < N; ++n) v.base.push_back(0.01 * std::sin(0.9 * n));
  else
    v.base.push_back(0.15);
  if (c.has_a) v.a.push_back(0.25);
  for (int64_t g = 0; g < c.G1; ++g)
    v.r1.push_back(0.4 * std::cos(2.1 * g + 1));
  for (int64_t g = 0; g < c.G2; ++g)
    v.r2.push_back(0.3 * std::sin(1.3 * g + 2));
  const auto z = [&](ZKind kind, double off) {
    std::vector<double> out;
    if (kind == kScalarZ) out.push_back(1.0 + off);
    if (kind == kVectorZ)
      for (int64_t n = 0; n < N; ++n) out.push_back(0.5 + off + 0.01 * n);
    return out;
  };
  v.Z1 = z(c.z1, 0.0);
  v.Z2 = z(c.z2, 0.2);
  if (has_aux(c.fam)) {
    const double base = c.fam == GlmFamily::NormalId ? 1.3 : 2.5;
    if (c.aux_vec)
      for (int64_t n = 0; n < N; ++n)
        v.aux.push_back(base + 0.3 * std::sin(0.5 * n));
    else
      v.aux.push_back(base);
  }
  for (int64_t n = 0; n < N; ++n) {
    // Duplicate groups, not in order.
    if (c.sorted_j) {
      v.J1.push_back(c.identity1 ? (int)n : (int)(n * c.G1 / N));
      v.J2.push_back((int)(n * c.G2 / N));
    } else {
      v.J1.push_back(c.identity1 ? (int)n : (int)((n * 5 + n / 3) % c.G1));
      v.J2.push_back((int)((n * 3 + 1) % c.G2));
    }
    if (c.fam == GlmFamily::NormalId)
      v.y_real.push_back(2.0 * std::sin(0.21 * n + 0.3) + 0.4);
    else if (c.fam == GlmFamily::BernoulliLogit)
      v.y_int.push_back((n * 7 + 3) % 5 < 2);
    else
      v.y_int.push_back((int)((n * 3) % 7) + c.y_big);
  }
  if (!std::isnan(c.eta_target)) {
    std::fill(v.X.begin(), v.X.end(), 1.0);
    v.beta[0] = c.eta_target - v.base[0];
  }
  switch (c.bad) {
    case kBadY:
      if (c.fam == GlmFamily::BernoulliLogit)
        v.y_int[(size_t)(N / 2)] = 2;
      else if (c.fam != GlmFamily::NormalId)
        v.y_int[(size_t)(N / 2)] = -1;
      else
        v.y_real[(size_t)(N / 2)] = std::numeric_limits<double>::quiet_NaN();
      break;
    case kBadAux:
      v.aux[v.aux.size() - 1] = c.fam == GlmFamily::NormalId ? 0.0 : -1.0;
      break;
    case kNanBeta:
      v.beta[0] = std::numeric_limits<double>::quiet_NaN();
      break;
    case kInfX:
      v.X[(size_t)(N / 3)] = std::numeric_limits<double>::infinity();
      break;
    case kGood:
      break;
  }
  return v;
}

// ---- the unfused op list
// -----------------------------------------------------
struct Built {
  OpList g;
  int X = -1, beta = -1, base = -1, a = -1, r1 = -1, Z1 = -1, r2 = -1, Z2 = -1,
      aux = -1, y = -1, alpha = -1, lp = -1;
};

Built build(const Case& c, const Values& v) {
  Built b;
  OpList& g = b.g;
  const int64_t N = c.N, K = c.K;
  std::vector<int> idata;
  if (c.fam != GlmFamily::NormalId) idata = v.y_int;
  append_glm_layout(idata, (int)N, (int)K, 0);
  b.X = g.add_slot(N * K, c.x_param);
  b.beta = g.add_slot(K, c.beta_param);
  b.base = g.add_slot(c.base_vec ? N : 1, c.base_param || !c.base_vec);
  if (c.has_a) b.a = g.add_slot(1, true);
  if (c.gathers >= 1) {
    b.r1 = g.add_slot(c.G1, true);
    if (c.z1 != kNoZ) b.Z1 = g.add_slot(c.z1 == kScalarZ ? 1 : N, c.z1_param);
  }
  if (c.gathers >= 2) {
    b.r2 = g.add_slot(c.G2, true);
    if (c.z2 != kNoZ) b.Z2 = g.add_slot(c.z2 == kScalarZ ? 1 : N, c.z2_param);
  }
  if (has_aux(c.fam)) b.aux = g.add_slot(c.aux_vec ? N : 1, c.aux_param);
  if (c.fam == GlmFamily::NormalId) b.y = g.add_slot(N, c.y_param);
  // alpha = B [+ terms], B = base + a or base.
  int B = b.base;
  if (c.has_a) {
    B = g.add_slot(c.base_vec ? N : 1, false);
    g.add_op(OP_ADD, {b.base, b.a}, B);
  }
  const auto term = [&](int r, int Z, const std::vector<int>& J) {
    int gathered = r;
    if (!(c.identity1 && r == b.r1)) {
      gathered = g.add_slot(N, false);
      g.add_op(OP_GATHER, {r}, gathered, J);
    }
    if (Z < 0) return gathered;
    const int t = g.add_slot(N, false);
    g.add_op(OP_MUL, {gathered, Z}, t);
    return t;
  };
  int alpha = B;
  if (c.gathers == 1) {
    const int t1 = term(b.r1, b.Z1, v.J1);
    alpha = g.add_slot(N, false);
    g.add_op(OP_ADD, {B, t1}, alpha);
  } else if (c.gathers == 2) {
    const int t1 = term(b.r1, b.Z1, v.J1);
    const int t2 = term(b.r2, b.Z2, v.J2);
    if (c.grouped) {
      const int pair = g.add_slot(N, false);
      g.add_op(OP_ADD, {t1, t2}, pair);
      alpha = g.add_slot(N, false);
      g.add_op(OP_ADD, {B, pair}, alpha);
    } else {
      const int inner = g.add_slot(N, false);
      g.add_op(OP_ADD, {B, t1}, inner);
      alpha = g.add_slot(N, false);
      g.add_op(OP_ADD, {inner, t2}, alpha);
    }
  }
  b.alpha = alpha;
  b.lp = g.add_slot(1, false);
  const bool alpha_active =
      c.base_param || !c.base_vec || c.has_a || c.gathers >= 1;
  uint8_t active = 0;
  int op = -1;
  if (c.fam == GlmFamily::NormalId) {
    active = (uint8_t)((c.y_param ? 1u : 0u) | (c.x_param ? 2u : 0u) |
                       (alpha_active ? 4u : 0u) | (c.beta_param ? 8u : 0u) |
                       (c.aux_param ? 16u : 0u));
    op = g.add_op(OP_NORMAL_ID_GLM_LPDF, {b.y, b.X, alpha, b.beta, b.aux}, b.lp,
                  idata);
  } else if (c.fam == GlmFamily::NegBinomial2Log) {
    active = (uint8_t)((c.x_param ? 1u : 0u) | (alpha_active ? 2u : 0u) |
                       (c.beta_param ? 4u : 0u) | (c.aux_param ? 8u : 0u));
    op = g.add_op(OP_NEG_BINOMIAL_2_LOG_GLM_LPMF, {b.X, alpha, b.beta, b.aux},
                  b.lp, idata);
  } else {
    active = (uint8_t)((c.x_param ? 1u : 0u) | (alpha_active ? 2u : 0u) |
                       (c.beta_param ? 4u : 0u));
    op = g.add_op(opcode_of(c.fam), {b.X, alpha, b.beta}, b.lp, idata);
  }
  g.ops[(size_t)op].variant = DensityMode{active, false, c.propto}.byte();
  g.result_slot = b.lp;
  return b;
}

// The list with the GLM op and every op that builds alpha replaced by one
// OP_FUSED_GLM_GATHER op that writes the GLM's output: alpha's base, the
// scalar a and each gather term (r, J, Z) become the fused op's roles, with
// the operand layout of pass_fuse_glm_gather (stanli/stanlir_fuse_glm.hpp).
// The parameter slots stay as they are, so the parameter vector and the
// gradient are indexed as in the unfused list.
Built build_fused(const Case& c, const Values& v) {
  Built b = build(c, v);
  OpList& g = b.g;
  const Op glm = [&] {
    for (const Op& op : g.ops)
      if (op.opcode == opcode_of(c.fam)) return op;
    throw std::logic_error("no GLM op");
  }();
  // The outputs of the replaced ops are no longer written.
  for (const Op& op : g.ops)
    if (op.out != b.lp) g.slots[(size_t)op.out].len = 0;
  g.ops.clear();
  const auto slot_len = [&](int s) { return g.slots[(size_t)s].len; };
  int role_slot[kFusedGlmRoles];
  std::fill(role_slot, role_slot + kFusedGlmRoles, -1);
  if (c.fam == GlmFamily::NormalId) role_slot[kRoleY] = b.y;
  if (has_aux(c.fam)) role_slot[kRoleAux] = b.aux;
  role_slot[kRoleA] = b.a;
  if (c.gathers >= 1) {
    role_slot[kRoleR1] = b.r1;
    role_slot[kRoleZ1] = b.Z1;
  }
  if (c.gathers >= 2) {
    role_slot[kRoleR2] = b.r2;
    role_slot[kRoleZ2] = b.Z2;
  }
  std::vector<int> present;
  for (int r = 0; r < kFusedGlmRoles; ++r)
    if (role_slot[r] >= 0) present.push_back(r);
  int role_input[kFusedGlmRoles];
  int64_t role_offset[kFusedGlmRoles] = {};
  std::fill(role_input, role_input + kFusedGlmRoles, -1);
  std::vector<int> ins{b.X, b.beta, b.base};
  if (present.size() <= 3) {
    for (int r : present) {
      role_input[r] = (int)ins.size();
      ins.push_back(role_slot[r]);
    }
  } else {
    // The two longest roles stay direct; the rest go into one input that a
    // chain of OP_CONCAT2 packs.
    std::vector<int> by_len = present;
    std::stable_sort(by_len.begin(), by_len.end(), [&](int x, int y) {
      return slot_len(role_slot[x]) > slot_len(role_slot[y]);
    });
    std::vector<char> direct(kFusedGlmRoles, 0);
    direct[(size_t)by_len[0]] = direct[(size_t)by_len[1]] = 1;
    for (int r : present)
      if (direct[(size_t)r]) {
        role_input[r] = (int)ins.size();
        ins.push_back(role_slot[r]);
      }
    int packed = -1;
    int64_t at = 0;
    for (int r : present) {
      if (direct[(size_t)r]) continue;
      role_offset[r] = at;
      role_input[r] = (int)ins.size();
      if (packed < 0) {
        packed = role_slot[r];
      } else {
        const int out =
            g.add_slot(slot_len(packed) + slot_len(role_slot[r]), false);
        g.add_op(OP_CONCAT2, {packed, role_slot[r]}, out);
        packed = out;
      }
      at += slot_len(role_slot[r]);
    }
    ins.push_back(packed);
  }
  std::vector<int> idata;
  if (c.gathers >= 1) idata = v.J1;
  if (c.gathers >= 2) idata.insert(idata.end(), v.J2.begin(), v.J2.end());
  idata.insert(idata.end(), glm.idata, glm.idata + glm.n_idata);
  idata.push_back(static_cast<int>(c.fam));
  idata.push_back(c.gathers);
  int flags = c.grouped ? kFusedGlmGroupedTerms : 0;
  if (c.gathers >= 1)
    flags |= fused_glm_sorted_flag(v.J1.data(), (int64_t)v.J1.size(),
                                   kFusedGlmSortedJ1);
  if (c.gathers >= 2)
    flags |= fused_glm_sorted_flag(v.J2.data(), (int64_t)v.J2.size(),
                                   kFusedGlmSortedJ2);
  // Data as the lowering marks it: whatever is not a parameter.
  if (!c.base_param && c.base_vec) flags |= kFusedGlmBaseData;
  if (c.gathers >= 1 && c.z1 != kNoZ && !c.z1_param) flags |= kFusedGlmZ1Data;
  if (c.gathers >= 2 && c.z2 != kNoZ && !c.z2_param) flags |= kFusedGlmZ2Data;
  flags |=
      fused_glm_outcome_flag(c.fam, v.y_int.data(), (int64_t)v.y_int.size());
  idata.push_back(flags);
  idata.push_back(static_cast<int>(glm.n_idata));
  idata.push_back(glm.variant);
  for (int r = 0; r < kFusedGlmRoles; ++r) {
    idata.push_back(role_input[r]);
    idata.push_back(static_cast<int>(role_offset[r]));
    idata.push_back(role_slot[r] >= 0 ? static_cast<int>(slot_len(role_slot[r]))
                                      : 0);
  }
  Op fused;
  fused.opcode = OP_FUSED_GLM_GATHER;
  fused.out = b.lp;
  fused.n_in = 0;
  for (int s : ins) fused.in[fused.n_in++] = s;
  g.idata_pool.push_back(std::move(idata));
  fused.idata = g.idata_pool.back().data();
  fused.n_idata = (int64_t)g.idata_pool.back().size();
  if (c.fam == GlmFamily::PoissonLog || c.fam == GlmFamily::NegBinomial2Log) {
    auto od = std::make_shared<FusedGlmOutcomeData>(
        fused_glm_outcome_data(c.fam, v.y_int.data(), c.N));
    fused.udata = od.get();
    g.udata_pool.push_back(std::move(od));
  }
  g.ops.push_back(fused);
  g.result_slot = b.lp;
  return b;
}

struct Run {
  double lp = 0;
  std::vector<double> grad;  // indexed like OpListRunner::params_data
  std::string error;
  std::vector<double> param_values;
};

void fill(OpListRunner& ex, int slot, const std::vector<double>& v) {
  if (slot < 0 || v.empty()) return;
  std::copy(v.begin(), v.end(), ex.value_ptr(slot));
}

void fill_all(OpListRunner& ex, const Built& b, const Values& v) {
  fill(ex, b.X, v.X);
  fill(ex, b.beta, v.beta);
  fill(ex, b.base, v.base);
  fill(ex, b.a, v.a);
  fill(ex, b.r1, v.r1);
  fill(ex, b.Z1, v.Z1);
  fill(ex, b.r2, v.r2);
  fill(ex, b.Z2, v.Z2);
  fill(ex, b.aux, v.aux);
  fill(ex, b.y, v.y_real);
}

Run run(OpList g, const Built& b, const Values& v) {
  Run out;
  OpListRunner ex(std::move(g));
  fill_all(ex, b, v);
  out.grad.assign((size_t)ex.n_params(), 0.0);
  out.param_values.assign(ex.params_data(), ex.params_data() + ex.n_params());
  try {
    out.lp = ex.gradient(out.grad.data());
  } catch (const std::exception& e) {
    out.error = e.what();
  }
  return out;
}

// The parameter offset of a slot in OpListRunner::params_data.
int64_t param_offset(const OpList& g, int slot) {
  OpListRunner ex(g);
  return ex.param_ptr(slot) - ex.params_data();
}

// ---- the size of the terms
// ---------------------------------------------------
double alpha_at(const Case& c, const Values& v, int64_t n) {
  double al = c.base_vec ? v.base[(size_t)n] : v.base[0];
  if (c.has_a) al += v.a[0];
  const auto t = [&](const std::vector<double>& r, const std::vector<int>& J,
                     const std::vector<double>& Z) {
    const double z = Z.empty() ? 1.0 : Z.size() == 1 ? Z[0] : Z[(size_t)n];
    return r[(size_t)J[(size_t)n]] * z;
  };
  if (c.gathers >= 1) al += t(v.r1, v.J1, v.Z1);
  if (c.gathers >= 2) al += t(v.r2, v.J2, v.Z2);
  return al;
}

// S: the sum of the absolute values of every term Stan Math adds.
double term_scale(const Case& c, const Values& v) {
  double S = 0.0;
  for (int64_t n = 0; n < c.N; ++n) {
    double eta = alpha_at(c, v, n);
    for (int64_t k = 0; k < c.K; ++k)
      eta += v.X[(size_t)(k * c.N + n)] * v.beta[(size_t)k];
    const double aux = v.aux.empty()       ? 0
                       : v.aux.size() == 1 ? v.aux[0]
                                           : v.aux[(size_t)n];
    switch (c.fam) {
      case GlmFamily::BernoulliLogit:
        S += std::fabs(eta) + std::log1p(std::exp(-std::fabs(eta)));
        break;
      case GlmFamily::PoissonLog: {
        const double y = v.y_int[(size_t)n];
        S += std::fabs(y * eta) + std::exp(eta) + std::lgamma(y + 1);
        break;
      }
      case GlmFamily::NormalId: {
        const double z = (v.y_real[(size_t)n] - eta) / aux;
        S += 0.5 * z * z + std::fabs(std::log(aux)) + 0.92;
        break;
      }
      case GlmFamily::NegBinomial2Log: {
        const double y = v.y_int[(size_t)n];
        S += (y + aux) * (std::fabs(eta) + std::fabs(std::log(aux)) + 1) +
             std::fabs(y * eta) + std::lgamma(y + aux) + std::lgamma(y + 1) +
             std::fabs(aux * std::log(aux)) + std::fabs(std::lgamma(aux));
        break;
      }
    }
  }
  return S;
}

double lp_bound(double S) { return 20.0 * std::ldexp(1.0, -53) * S; }

void expect_lp(const std::string& what, double got, double want, double S) {
  const double tol =
      std::max(lp_bound(S), 20 * std::ldexp(std::fabs(want), -52));
  if (!(std::fabs(got - want) <= tol) && !(std::isnan(got) && std::isnan(want)))
    report_mismatch(what, got, want, "outside 20 * 2^-53 * S");
}

void expect_grad(const std::string& what, const std::vector<double>& got,
                 const std::vector<double>& want, double rtol = 1e-11) {
  if (got.size() != want.size()) {
    expect_true(what + ": gradient sizes", false);
    return;
  }
  double scale = 1.0;
  for (double w : want) scale = std::max(scale, std::fabs(w));
  for (size_t i = 0; i < got.size(); ++i)
    if (!(std::fabs(got[i] - want[i]) <= rtol * scale)) {
      report_mismatch(what + " grad[" + std::to_string(i) + "]", got[i],
                      want[i], "outside tolerance");
      return;
    }
}

// ---- the StanLIR program
// -----------------------------------------------------
FusedGlmSpec spec_of(const Case& c, const Values& v) {
  FusedGlmSpec s;
  s.family = c.fam;
  s.N = c.N;
  s.K = c.K;
  s.n_gathers = c.gathers;
  s.has_a = c.has_a;
  s.has_Z1 = c.gathers >= 1 && c.z1 != kNoZ;
  s.has_Z2 = c.gathers >= 2 && c.z2 != kNoZ;
  s.grouped_terms = c.grouped;
  s.scalar_base = !c.base_vec;
  s.scalar_Z1 = c.z1 == kScalarZ;
  s.scalar_Z2 = c.z2 == kScalarZ;
  s.scalar_aux = !c.aux_vec;
  s.propto = c.propto;
  s.n_groups1 = c.G1;
  s.n_groups2 = c.G2;
  s.x_active = c.x_param;
  s.beta_active = c.beta_param;
  s.base_active = c.base_param || !c.base_vec;
  s.a_active = true;
  s.r1_active = s.r2_active = true;
  s.Z1_active = c.z1_param;
  s.Z2_active = c.z2_param;
  s.aux_active = c.aux_param;
  s.y_active = c.y_param;
  s.y_int = v.y_int;
  s.J1 = v.J1;
  s.J2 = v.J2;
  return s;
}

// The program's inputs, in its order, and the list slot of each.
std::vector<double> program_inputs(
    const Case& c, const Values& v, const Built& b,
    std::vector<std::pair<int, int64_t>>* where) {
  std::vector<double> in;
  const auto add = [&](int slot, const std::vector<double>& x) {
    where->push_back({slot, (int64_t)in.size()});
    in.insert(in.end(), x.begin(), x.end());
  };
  add(b.X, v.X);
  add(b.beta, v.beta);
  add(b.base, v.base);
  if (c.has_a) add(b.a, v.a);
  if (c.gathers >= 1) {
    add(b.r1, v.r1);
    if (c.z1 != kNoZ) add(b.Z1, v.Z1);
  }
  if (c.gathers >= 2) {
    add(b.r2, v.r2);
    if (c.z2 != kNoZ) add(b.Z2, v.Z2);
  }
  if (has_aux(c.fam)) add(b.aux, v.aux);
  if (c.fam == GlmFamily::NormalId) add(b.y, v.y_real);
  return in;
}

struct IrRun {
  double lp = 0;
  std::vector<double> adj;
  std::string error;
};

IrRun run_program(const std::shared_ptr<ir::StanLirProgram>& p,
                  const std::vector<double>& in) {
  IrRun out;
  try {
    ir::StanLirRunner r(p, false);
    out.lp = r.forward(in.data(), nullptr);
    out.adj.assign(in.size(), 0.0);
    r.reverse(nullptr, 1.0, out.adj.data());
  } catch (const std::exception& e) {
    out.error = e.what();
  }
  return out;
}

// The program's adjoints rearranged like the runner's gradient.
std::vector<double> as_gradient(const Case& c, const Values& v, const Built& b,
                                const OpList& g, const std::vector<double>& adj,
                                int64_t n_params) {
  std::vector<std::pair<int, int64_t>> where;
  program_inputs(c, v, b, &where);
  std::vector<double> grad((size_t)n_params, 0.0);
  for (const auto& [slot, at] : where) {
    if (!g.slots[(size_t)slot].is_param) continue;
    const int64_t off = param_offset(g, slot);
    for (int64_t k = 0; k < g.slots[(size_t)slot].len; ++k)
      grad[(size_t)(off + k)] = adj[(size_t)(at + k)];
  }
  return grad;
}

// ---- one case ---------------------------------------------------------------
int cases_run = 0;
// Set while the matrix runs with forced row chunks (row_kernel.hpp): the
// chunks add in another order, so no case is bitwise against Stan Math.
bool chunked = false;

// The largest finite distance from Stan Math per family and path, with
// the case that reached it, how many cases were beyond 20 ULP and how many
// differed at all. Paths: the fused kernel's lp, the StanLIR form's lp, and
// the fused kernel's gradient (its worst entry).
struct UlpStat {
  uint64_t worst = 0;
  std::string where;
  int over_20 = 0;
  int differ = 0;
  int n = 0;
};
constexpr int kUlpPaths = 3;
const char* const kUlpPathName[kUlpPaths] = {"fused", "StanLIR", "grad"};
UlpStat ulp_stats[4][kUlpPaths];

void record_ulp(const Case& c, int path, double got, double want) {
  if (!std::isfinite(got) || !std::isfinite(want)) return;
  UlpStat& st = ulp_stats[static_cast<int>(c.fam)][path];
  const uint64_t d = ulp_distance(got, want);
  ++st.n;
  st.over_20 += d > 20;
  st.differ += d != 0;
  if (d >= st.worst) {
    st.worst = d;
    st.where = c.name;
  }
}

void print_ulp_stats() {
  for (int f = 0; f < 4; ++f)
    for (int path = 0; path < kUlpPaths; ++path) {
      const UlpStat& st = ulp_stats[f][path];
      std::printf(
          "ULP %-18s %-7s worst %4llu (%s); %d of %d cases above 20 ULP, "
          "%d not bitwise\n",
          glm_family_name(static_cast<GlmFamily>(f)), kUlpPathName[path],
          static_cast<unsigned long long>(st.worst), st.where.c_str(),
          st.over_20, st.n, st.differ);
    }
}

void check(const Case& c) {
  ++cases_run;
  const Values v = values_of(c);
  Built plain = build(c, v);
  Built fused = build_fused(c, v);
  const OpList plain_list = plain.g;
  const Run a = run(std::move(plain.g), plain, v);
  const Run f = run(fused.g, fused, v);
  const auto program = [&]() -> std::shared_ptr<ir::StanLirProgram> {
    try {
      return build_fused_glm_stanlir_program(spec_of(c, v));
    } catch (const std::exception& e) {
      return nullptr;
    }
  }();
  if (!a.error.empty() || !f.error.empty()) {
    expect_true(c.name + ": same rejection (" + a.error + " | " + f.error + ")",
                a.error == f.error && !a.error.empty());
    if (c.bad == kBadY || c.bad == kBadAux) {
      // The StanLIR form checks the outcomes and the scale. A non-finite
      // real outcome gives a non-finite log density there instead.
      std::vector<std::pair<int, int64_t>> where;
      const std::vector<double> in = program_inputs(c, v, plain, &where);
      const IrRun ir = program ? run_program(program, in) : IrRun{};
      const bool ir_rejects = !program || !ir.error.empty() ||
                              (c.fam == GlmFamily::NormalId && c.bad == kBadY &&
                               !std::isfinite(ir.lp));
      expect_true(c.name + ": StanLIR rejects too", ir_rejects);
    }
    return;
  }
  {
    // The value alone, without the reverse pass's sums.
    OpListRunner pe(plain_list), fe(fused.g);
    fill_all(pe, plain, v);
    fill_all(fe, fused, v);
    expect_lp(c.name + ": value-only lp", fe.forward_value_only(),
              pe.forward_value_only(), term_scale(c, v));
  }
  expect_true(c.name + ": a program", program != nullptr);
  const double S = term_scale(c, v);
  expect_lp(c.name + ": fused lp", f.lp, a.lp, S);
  expect_grad(c.name + ": fused", f.grad, a.grad);
  record_ulp(c, 0, f.lp, a.lp);
#if defined(__aarch64__)
  // These two families form every term and sum as Stan Math does (Eigen 5
  // with two-lane packets), so their log density is the unfused op's.
  if (!chunked &&
      (c.fam == GlmFamily::NormalId || c.fam == GlmFamily::NegBinomial2Log))
    expect_true(c.name + ": lp bitwise", f.lp == a.lp);
#endif
  {
    // The worst gradient entry, as a distance.
    double got = 0.0, want = 0.0;
    uint64_t worst = 0;
    for (size_t i = 0; i < f.grad.size() && i < a.grad.size(); ++i) {
      if (!std::isfinite(f.grad[i]) || !std::isfinite(a.grad[i])) continue;
      const uint64_t d = ulp_distance(f.grad[i], a.grad[i]);
      if (d >= worst) {
        worst = d;
        got = f.grad[i];
        want = a.grad[i];
      }
    }
    record_ulp(c, 2, got, want);
  }
  if (!program) return;
  std::vector<std::pair<int, int64_t>> where;
  const std::vector<double> in = program_inputs(c, v, plain, &where);
  const IrRun ir = run_program(program, in);
  expect_true(c.name + ": StanLIR runs (" + ir.error + ")", ir.error.empty());
  if (!ir.error.empty()) return;
  expect_lp(c.name + ": StanLIR lp vs Stan Math", ir.lp, a.lp, S);
  record_ulp(c, 1, ir.lp, a.lp);
  expect_lp(c.name + ": StanLIR lp vs fused", ir.lp, f.lp, S);
  const std::vector<double> g =
      as_gradient(c, v, plain, plain_list, ir.adj, (int64_t)a.grad.size());
  expect_grad(c.name + ": StanLIR", g, a.grad);
}

// Central differences of the fused op's log density.
void check_fd(const Case& c) {
  const Values v = values_of(c);
  Built fused = build_fused(c, v);
  OpListRunner ex(fused.g);
  fill_all(ex, fused, v);
  std::vector<double> grad((size_t)ex.n_params());
  ex.gradient(grad.data());
  double* p = ex.params_data();
  for (int64_t i = 0; i < ex.n_params(); ++i) {
    const double x = p[i], h = 1e-6 * std::max(1.0, std::fabs(x));
    std::vector<double> scratch((size_t)ex.n_params());
    p[i] = x + h;
    const double hi = ex.gradient(scratch.data());
    p[i] = x - h;
    const double lo = ex.gradient(scratch.data());
    p[i] = x;
    const double fd = (hi - lo) / (2 * h);
    if (!(std::fabs(fd - grad[(size_t)i]) <=
          1e-5 * std::max(1.0, std::fabs(fd)))) {
      report_mismatch(c.name + ": finite difference " + std::to_string(i),
                      grad[(size_t)i], fd, "outside 1e-5");
      return;
    }
  }
}

Case base_case(const std::string& name, GlmFamily fam) {
  Case c;
  c.name = name;
  c.fam = fam;
  return c;
}

void family_matrix(GlmFamily fam) {
  const std::string F = glm_family_name(fam);
  for (int gathers = 0; gathers <= 2; ++gathers)
    for (int propto = 0; propto <= 1; ++propto)
      for (int64_t N : {1, 7, 256, 257, 1000}) {
        Case c =
            base_case(F + " g" + std::to_string(gathers) +
                          (propto ? " propto" : "") + " N" + std::to_string(N),
                      fam);
        c.gathers = gathers;
        c.propto = propto;
        c.N = N;
        c.G1 = std::min<int64_t>(7, N);
        c.G2 = std::min<int64_t>(5, N);
        check(c);
      }
  // Shapes and activity.
  {
    Case c = base_case(F + " grouped", fam);
    c.gathers = 2;
    c.grouped = true;
    check(c);
  }
  {
    Case c = base_case(F + " no Z, no a, scalar base", fam);
    c.gathers = 2;
    c.z1 = c.z2 = kNoZ;
    c.has_a = false;
    c.base_vec = false;
    check(c);
  }
  {
    Case c = base_case(F + " vector Z parameters", fam);
    c.gathers = 2;
    c.z1 = c.z2 = kVectorZ;
    c.z1_param = c.z2_param = true;
    check(c);
  }
  {
    Case c = base_case(F + " scalar Z parameter, active X", fam);
    c.z1_param = true;
    c.x_param = true;
    check(c);
  }
  {
    Case c = base_case(F + " vector base parameter, K 9", fam);
    c.base_param = true;
    c.K = 9;
    check(c);
  }
  {
    Case c = base_case(F + " eta 0", fam);
    c.scale = 0.0;
    check(c);
  }
  if (has_aux(fam)) {
    Case c = base_case(F + " vector aux", fam);
    c.aux_vec = true;
    c.gathers = 2;
    check(c);
    c.name = F + " vector data aux, propto";
    c.aux_param = false;
    c.propto = true;
    check(c);
    c.name = F + " vector data aux";
    c.propto = false;
    check(c);
  }
  if (fam == GlmFamily::NormalId) {
    Case c = base_case(F + " y parameter", fam);
    c.y_param = true;
    c.gathers = 2;
    check(c);
  }
  // Every argument data under propto: the value is 0.
  {
    Case c = base_case(F + " all data, propto", fam);
    c.gathers = 0;
    c.has_a = false;
    c.base_vec = true;
    c.aux_param = false;
    c.beta_param = false;
    c.propto = true;
    check(c);
  }
  // Large eta and large counts.
  for (double scale : {9.0, 25.0}) {
    if (fam == GlmFamily::PoissonLog && scale > 10) continue;
    Case c = base_case(F + " scale " + std::to_string((int)scale), fam);
    c.scale = scale;
    check(c);
  }
  // eta exactly at and just past the cutoffs: K = 1, X = 1, and beta
  // chosen so that X * beta + alpha lands on each target.
  for (double target : {20.0, -20.0, std::nextafter(20.0, 21.0),
                        std::nextafter(-20.0, -21.0), 50.0, -50.0, 0.0}) {
    if (fam == GlmFamily::PoissonLog && target > 40) continue;
    Case c = base_case(F + " eta " + std::to_string(target), fam);
    c.K = 1;
    c.gathers = 0;
    c.has_a = false;
    c.base_vec = false;
    c.eta_target = target;
    check(c);
  }
  if (fam == GlmFamily::PoissonLog || fam == GlmFamily::NegBinomial2Log) {
    Case c = base_case(F + " large counts", fam);
    c.y_big = 1000;
    check(c);
  }
  // Rejections.
  {
    Case c = base_case(F + " bad outcome", fam);
    c.bad = kBadY;
    check(c);
  }
  if (has_aux(fam)) {
    Case c = base_case(F + " bad aux", fam);
    c.bad = kBadAux;
    check(c);
    c.aux_vec = true;
    c.name = F + " bad vector aux";
    check(c);
  }
  {
    Case c = base_case(F + " NaN beta", fam);
    c.bad = kNanBeta;
    check(c);
  }
  {
    Case c = base_case(F + " infinite X", fam);
    c.bad = kInfX;
    check(c);
  }
  // Identity gathers: term 1 a vector of length N, with and without Z,
  // grouped and not.
  for (int grouped = 0; grouped <= 1; ++grouped)
    for (ZKind z : {kNoZ, kScalarZ, kVectorZ}) {
      Case c = base_case(F + " identity term, Z " + std::to_string(z) +
                             (grouped ? ", grouped" : ""),
                         fam);
      c.gathers = 2;
      c.grouped = grouped;
      c.identity1 = true;
      c.z1 = z;
      c.G1 = c.N;
      check(c);
    }
  // The orders of eta and the sums (Eigen's, see fused_glm_gather.cpp)
  // depend on N mod 2, 4 and 8 and on whether K is 1.
  for (int64_t K : {1, 2, 9})
    for (int64_t N : {1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 255, 257}) {
      Case c = base_case(
          F + " order K" + std::to_string(K) + " N" + std::to_string(N), fam);
      c.K = K;
      c.N = N;
      c.G1 = std::min<int64_t>(7, N);
      c.x_param = N % 2 == 1;
      check(c);
    }
  // Finite differences.
  {
    Case c = base_case(F + " fd", fam);
    c.gathers = 2;
    c.N = 23;
    c.z1 = c.z2 = kVectorZ;
    c.z1_param = true;
    c.x_param = true;
    c.aux_vec = true;
    check_fd(c);
  }
}

// Sorted groups, which the chunked forward sums per group.
void sorted_cases(GlmFamily fam) {
  const std::string F = glm_family_name(fam);
  for (int gathers = 1; gathers <= 2; ++gathers)
    for (ZKind z : {kNoZ, kScalarZ, kVectorZ})
      for (int64_t N : {16, 97, 1000}) {
        Case c = base_case(F + " sorted g" + std::to_string(gathers) + " Z" +
                               std::to_string(z) + " N" + std::to_string(N),
                           fam);
        c.gathers = gathers;
        c.sorted_j = true;
        c.z1 = c.z2 = z;
        c.N = N;
        c.G1 = std::min<int64_t>(7, N);
        c.G2 = std::min<int64_t>(5, N);
        check(c);
      }
}

// The same cases with the rows cut into chunks, which add their sums lane by
// lane in chunk order and the gathers' adjoints per group.
void check_chunked() {
  const GlmFamily fams[] = {GlmFamily::BernoulliLogit, GlmFamily::PoissonLog,
                            GlmFamily::NormalId, GlmFamily::NegBinomial2Log};
  for (int64_t chunks : {2, 3, 7}) {
    RowSplitScope force(chunks);
    chunked = true;
    for (GlmFamily fam : fams) {
      family_matrix(fam);
      sorted_cases(fam);
    }
    chunked = false;
  }
  // A fixed partition gives the same bits on every run.
  for (GlmFamily fam : fams) {
    Case c = base_case(std::string(glm_family_name(fam)) + " repeat", fam);
    c.gathers = 2;
    c.sorted_j = true;
    c.N = 1000;
    const Values v = values_of(c);
    RowSplitScope force(5);
    Built a = build_fused(c, v), b = build_fused(c, v);
    const Run ra = run(a.g, a, v), rb = run(b.g, b, v);
    bool same = same_bits(ra.lp, rb.lp) && ra.grad.size() == rb.grad.size();
    for (size_t i = 0; same && i < ra.grad.size(); ++i)
      same = same_bits(ra.grad[i], rb.grad[i]);
    expect_true(c.name + ": same bits", same);
  }
}

// With a chain team (EvalState::reduce), a call whose work passes
// kRowDispatchMinNs runs its chunks on the team's threads; the bits must be
// those of the same chunks on one thread, for every team size.
void check_team_bits() {
  if (!thread_safe_build()) return;
  const GlmFamily fams[] = {GlmFamily::BernoulliLogit, GlmFamily::PoissonLog,
                            GlmFamily::NormalId, GlmFamily::NegBinomial2Log};
  for (GlmFamily fam : fams)
    for (int sorted = 0; sorted <= 1; ++sorted) {
      Case c = base_case(std::string(glm_family_name(fam)) + " team" +
                             (sorted ? " sorted" : ""),
                         fam);
      c.gathers = 2;
      c.sorted_j = sorted;
      c.N = 60000;
      c.G1 = 300;
      c.G2 = 40;
      c.z1 = kVectorZ;
      c.z1_param = true;  // a backward over the rows, in chunks
      c.base_param = true;
      const Values v = values_of(c);
      std::vector<Run> runs;
      for (int threads : {1, 2, 4, 8}) {
        Built b = build_fused(c, v);
        OpListRunner ex(b.g);
        fill_all(ex, b, v);
        ReduceExecutionContext team(threads);
        ex.executor().set_reduce_context(&team);
        Run r;
        r.grad.assign((size_t)ex.n_params(), 0.0);
        r.lp = ex.gradient(r.grad.data());
        runs.push_back(std::move(r));
      }
      if (performance_cores() >= 2)
        expect_true(c.name + ": the team ran chunks",
                    row_dispatch_counts().team > 0);
      for (size_t t = 1; t < runs.size(); ++t) {
        bool same = same_bits(runs[t].lp, runs[0].lp) &&
                    runs[t].grad.size() == runs[0].grad.size();
        for (size_t i = 0; same && i < runs[0].grad.size(); ++i)
          same = same_bits(runs[t].grad[i], runs[0].grad[i]);
        expect_true(c.name + ": same bits with team " + std::to_string(t),
                    same);
      }
      // Against the same op in one piece, within the default tier.
      Run whole;
      {
        RowSplitScope one(1);
        Built b = build_fused(c, v);
        whole = run(b.g, b, v);
      }
      // The one-piece op adds neg_binomial_2_log_glm's row sums one row
      // after another, as Stan Math does, so it is itself only within
      // about N * 2^-53 * S of the exact sum; the chunks add them in
      // another order.
      const double S = term_scale(c, v);
      const double tol = (double)(c.N + 20) * std::ldexp(1.0, -53) * S;
      if (!(std::fabs(runs[0].lp - whole.lp) <= tol))
        report_mismatch(c.name + ": chunked lp", runs[0].lp, whole.lp,
                        "outside (N + 20) * 2^-53 * S");
      expect_grad(c.name + ": chunked", runs[0].grad, whole.grad);
    }
}

// The environment switches. STANLI_STRICT is read in every build; the
// others need developer switches.
void check_env() {
  expect_true("fusion on by default", fuse_glm_options_from_env().enabled);
  {
    test_setenv("STANLI_STRICT", "1");
    expect_true("STANLI_STRICT turns fusion off",
                !fuse_glm_options_from_env().enabled);
    test_unsetenv("STANLI_STRICT");
  }
  if (!skip_without_debug_switches("STANLI_DISABLE_FUSED_GLM")) {
    test_setenv("STANLI_DISABLE_FUSED_GLM", "1");
    expect_true("STANLI_DISABLE_FUSED_GLM turns fusion off",
                !fuse_glm_options_from_env().enabled);
    test_unsetenv("STANLI_DISABLE_FUSED_GLM");
  }
  if (!skip_without_debug_switches("STANLI_FUSED_GLM_DIAG")) {
    test_setenv("STANLI_FUSED_GLM_DIAG", "1");
    const FuseGlmOptions o = fuse_glm_options_from_env();
    expect_true("diagnostics: on and still fusing", o.enabled && o.diagnostics);
    test_unsetenv("STANLI_FUSED_GLM_DIAG");
  }
}

// ---- vectorize_stanlir_loops
// ---------------------------------------------------
struct IrResult {
  double lp = 0;
  std::vector<double> grad;
};

IrResult run_module(ir::Module m, uint32_t fn, const std::vector<double>& x) {
  const ir::AdResult ad = ir::build_reverse_ad(m, fn);
  ir::InterpRunner r(m, ad, fn);
  IrResult out;
  out.lp = r.forward(x.data());
  out.grad.assign(x.size(), 0.0);
  r.backward(out.grad.data());
  return out;
}

void expect_vectorized_same(const std::string& what, const ir::Module& m,
                            uint32_t fn, const std::vector<double>& x,
                            int min_vectorized, int fused = -1) {
  ir::Module v = m;
  const VectorizeStats st = vectorize_stanlir_loops(v, fn);
  expect_true(
      what + ": loops vectorized (" + std::to_string(st.loops_vectorized) + ")",
      st.loops_vectorized >= min_vectorized);
  if (fused >= 0)
    expect_true(what + ": loops fused (" + std::to_string(st.loops_fused) + ")",
                st.loops_fused == fused);
  int fors = 0;
  for (uint32_t oi : v.regions[v.functions[fn].body].ops)
    fors += v.ops[oi].kind == ir::OpKind::For;
  const IrResult a = run_module(m, fn, x);
  const IrResult b = run_module(v, fn, x);
  expect_true(what + ": lp bit for bit (" + std::to_string(a.lp) + " vs " +
                  std::to_string(b.lp) + ")",
              same_bits(a.lp, b.lp));
  expect_grad(what, b.grad, a.grad, 1e-13);
  (void)fors;
}

void check_vectorize() {
  // The fused GLM programs.
  for (GlmFamily fam : {GlmFamily::BernoulliLogit, GlmFamily::NormalId,
                        GlmFamily::PoissonLog, GlmFamily::NegBinomial2Log}) {
    for (int gathers = 0; gathers <= 2; ++gathers) {
      Case c = base_case(std::string("vectorize ") + glm_family_name(fam) +
                             " g" + std::to_string(gathers),
                         fam);
      c.gathers = gathers;
      c.z1 = kVectorZ;
      c.z1_param = true;
      c.x_param = true;
      c.N = 57;
      const Values v = values_of(c);
      const FusedGlmModule fm = build_fused_glm_module(spec_of(c, v));
      const Built b = build(c, v);
      std::vector<std::pair<int, int64_t>> where;
      const std::vector<double> x = program_inputs(c, v, b, &where);
      expect_vectorized_same(c.name, *fm.module, fm.fn, x, 1);
    }
  }
  using ir::BinaryOp;
  using ir::Builder;
  using ir::Type;
  using ir::UnaryOp;
  using ir::ValueId;
  const int32_t N = 9;
  std::vector<double> x;
  for (int k = 0; k < 2 * N + 1; ++k) x.push_back(0.3 + 0.1 * k);
  {
    // Two adjacent loops over the same range, a matrix column and a
    // broadcast scalar: fused, then vectorized.
    ir::Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
    const ValueId u = b.param(Type::vec(N));
    const ValueId w = b.param(Type::mat(N, 1));
    const ValueId s = b.param(Type::scalar());
    b.for_loop(
        b.constant_i32(0), b.constant_i32(N - 1), {},
        [&](ValueId n, const std::vector<ValueId>&) {
          const ValueId un = b.extract(u, {n});
          b.target_add(b.binary(BinaryOp::Mul, b.unary(UnaryOp::Log, un), s));
          return std::vector<ValueId>{};
        });
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId n, const std::vector<ValueId>&) {
                 const ValueId wn = b.extract(w, {n, b.constant_i32(0)});
                 b.target_add(b.unary(UnaryOp::Exp, wn));
                 b.target_add(s);  // the same scalar every row
                 return std::vector<ValueId>{};
               });
    expect_vectorized_same("adjacent loops", m, fn, x, 1, 1);
    ir::Module all = m;
    expect_true("every function",
                vectorize_stanlir_loops(all).loops_fused == 1);
  }
  {
    // A loop that carries an accumulator is left alone.
    ir::Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
    const ValueId u = b.param(Type::vec(N));
    const auto acc =
        b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {b.constant(0.0)},
                   [&](ValueId n, const std::vector<ValueId>& c) {
                     return std::vector<ValueId>{
                         b.binary(BinaryOp::Add, c[0], b.extract(u, {n}))};
                   });
    b.target_add(b.unary(UnaryOp::Log, acc[0]));
    ir::Module v = m;
    const VectorizeStats st = vectorize_stanlir_loops(v, fn);
    expect_true("carried loop left alone",
                st.loops_vectorized == 0 && st.loops_fused == 0);
    const std::vector<double> xs(x.begin(), x.begin() + N);
    const IrResult a = run_module(m, fn, xs);
    const IrResult c = run_module(v, fn, xs);
    expect_true("carried loop: same lp", same_bits(a.lp, c.lp));
  }
}

// ---- pass_fuse_glm_gather ---------------------------------------------------
// Functions in the shape that lowering gives brms's GLMs:
//   mu = rep_vector(0, N) + Intercept;
//   for (n in 1:N) mu[n] = mu[n] + r_1[J_1[n]] * Z_1[n] (+ ...);
//   target += <family>_glm_lpmf(y | X, mu, b [, aux]);
// with the index checks and 0-based index arithmetic of the lowering, and
// contract_fma run as the pipeline runs it. With vector_form, alpha is the
// vector expression that lowering gives the same loop when it lifts it:
//   mu = (rep_vector(0, N) + Intercept) + r_1[J_1] .* Z_1 (+ ...); The unfused
//   function, whose GLM
// kernel is Stan Math's, is the reference.
namespace irglm {

using ir::BinaryOp;
using ir::Builder;
using ir::CastOp;
using ir::Elem;
using ir::OpKind;
using ir::Type;
using ir::ValueId;

enum Miss {
  kNoMiss = 0,
  kJOutOfRange,  // J_1 has a group past r_1: the loop's check throws
  kBodyEffect,   // the loop body also adds to the target
  kMuReadAgain,  // the loop's result has another reader
  kShiftedZ,     // Z_1 is read at another row than mu
};

struct IrCase {
  std::string name;
  GlmFamily fam = GlmFamily::BernoulliLogit;
  int64_t N = 37, K = 3, G1 = 6, G2 = 4;
  int gathers = 1;
  bool grouped = false;
  ZKind z1 = kVectorZ, z2 = kScalarZ;
  bool contract = true;
  bool propto = false;
  bool aux_vec = false;
  bool bad_y = false;     // a negative count
  bool inf_beta = false;  // beta[1] = inf
  bool vector_form = false;
  // alpha from a loop that stores base[n] + terms into a new vector, which
  // the loop vectorizer can lift.
  bool lane_loop = false;
  Miss miss = kNoMiss;
};

struct GlmFn {
  ir::Module m;
  uint32_t fn = ir::kNone;
  std::vector<ir::LiveIn> ins;
  std::vector<double> x;
};

int native_loop_runs = 0;

double unit(uint64_t* s) {
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)(*s >> 11) * 0x1.0p-53;
}

bool has_aux_arg(GlmFamily f) {
  return f == GlmFamily::NormalId || f == GlmFamily::NegBinomial2Log;
}

GlmFn build_glm_fn(const IrCase& c) {
  GlmFn I;
  uint64_t seed = 12345 + (uint64_t)c.fam * 7 + (uint64_t)c.gathers;
  const int64_t N = c.N, K = c.K;
  const bool normal = c.fam == GlmFamily::NormalId;
  Builder b(I.m);
  I.fn = b.begin_function(ir::FunctionRole::LogProb);
  const auto param = [&](const char* name, Type t, bool active,
                         const std::vector<double>& v) {
    I.ins.push_back({name, t.size(), active, active});
    I.x.insert(I.x.end(), v.begin(), v.end());
    return b.param(t, active, active);
  };
  const auto values = [&](int64_t n, double lo, double hi) {
    std::vector<double> v((size_t)n);
    for (double& e : v) e = lo + (hi - lo) * unit(&seed);
    return v;
  };
  // An active parameter first: Builder::param records the activity of
  // the parameters only once one is inactive, and loses it when the first
  // one is.
  const ValueId ic = param("Intercept", Type::scalar(), true, {0.3});
  std::vector<double> bv = values(K, -0.5, 0.5);
  if (c.inf_beta) bv[0] = std::numeric_limits<double>::infinity();
  const ValueId beta = param("beta", Type::vec((int32_t)K), true, bv);
  ValueId yr;
  if (normal) yr = param("y", Type::vec((int32_t)N), false, values(N, -2, 2));
  const ValueId X = param("X", Type::mat((int32_t)N, (int32_t)K), false,
                          values(N * K, -1, 1));
  ValueId r[2], Z[2];
  const int64_t G[2] = {c.G1, c.G2};
  const ZKind zk[2] = {c.z1, c.z2};
  for (int k = 0; k < c.gathers; ++k) {
    r[k] = param(k ? "r_2" : "r_1", Type::vec((int32_t)G[k]), true,
                 values(G[k], -0.8, 0.8));
    if (zk[k] == kVectorZ)
      Z[k] = param(k ? "Z_2" : "Z_1", Type::vec((int32_t)N), false,
                   values(N, -1.5, 1.5));
    else if (zk[k] == kScalarZ)
      Z[k] = param(k ? "Z_2" : "Z_1", Type::scalar(), false, {0.7});
  }
  ValueId aux;
  if (has_aux_arg(c.fam))
    aux = param(normal ? "sigma" : "phi",
                c.aux_vec ? Type::vec((int32_t)N) : Type::scalar(), true,
                values(c.aux_vec ? N : 1, 0.8, 2.5));

  const ValueId base = b.binary(
      BinaryOp::Add, b.constant_vec(std::vector<double>((size_t)N, 0.0)), ic);
  ValueId alpha = base;
  if (c.gathers >= 1 && c.vector_form) {
    std::vector<int32_t> J[2] = {std::vector<int32_t>((size_t)N),
                                 std::vector<int32_t>((size_t)N)};
    for (int64_t n = 0; n < N; ++n) {
      J[0][(size_t)n] = (int32_t)((n * 5) % c.G1);
      J[1][(size_t)n] = (int32_t)((n * 3) % c.G2);
    }
    const auto term = [&](int k) {
      const ValueId g = b.gather(r[k], b.constant_ivec(J[k]));
      return zk[k] == kNoZ ? g : b.binary(BinaryOp::Mul, g, Z[k]);
    };
    if (c.gathers == 1) {
      alpha = b.binary(BinaryOp::Add, base, term(0));
    } else if (c.grouped) {
      const ValueId t1 = term(0);
      alpha =
          b.binary(BinaryOp::Add, base, b.binary(BinaryOp::Add, t1, term(1)));
    } else {
      const ValueId s1 = b.binary(BinaryOp::Add, base, term(0));
      alpha = b.binary(BinaryOp::Add, s1, term(1));
    }
  } else if (c.gathers >= 1 && c.lane_loop) {
    std::vector<int32_t> J[2] = {std::vector<int32_t>((size_t)N),
                                 std::vector<int32_t>((size_t)N)};
    for (int64_t n = 0; n < N; ++n) {
      J[0][(size_t)n] = (int32_t)((n * 5) % c.G1);
      J[1][(size_t)n] = (int32_t)((n * 3) % c.G2);
    }
    const ValueId Jc[2] = {b.constant_ivec(J[0]), b.constant_ivec(J[1])};
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32((int32_t)N - 1),
        {b.constant_vec(std::vector<double>((size_t)N, 0.0))},
        [&](ValueId n, const std::vector<ValueId>& cr) {
          const auto term = [&](int k) {
            const ValueId rj = b.extract(r[k], {b.extract(Jc[k], {n})});
            if (zk[k] == kNoZ) return rj;
            return b.binary(BinaryOp::Mul, rj,
                            zk[k] == kVectorZ ? b.extract(Z[k], {n}) : Z[k]);
          };
          ValueId val = b.binary(BinaryOp::Add, b.extract(base, {n}), term(0));
          if (c.gathers == 2) val = b.binary(BinaryOp::Add, val, term(1));
          return std::vector<ValueId>{b.insert(cr[0], {n}, val)};
        });
    alpha = out[0];
  } else if (c.gathers >= 1) {
    std::vector<double> J1((size_t)N);
    std::vector<int32_t> J2((size_t)N);
    for (int64_t n = 0; n < N; ++n) {
      J1[(size_t)n] = (double)(1 + (n * 5) % c.G1);
      J2[(size_t)n] = (int32_t)(1 + (n * 3) % c.G2);
    }
    if (c.miss == kJOutOfRange) J1[(size_t)N - 2] = (double)(c.G1 + 1);
    // J_1 as the lowering holds an int array of data (reals, then a
    // cast), J_2 as integer constants.
    const ValueId J1c = b.constant_vec(J1), J2c = b.constant_ivec(J2);
    const auto row = [&](ValueId n) {
      b.check_index(n, N);
      return b.binary(BinaryOp::IAdd, b.constant_i32(0),
                      b.binary(BinaryOp::ISub, n, b.constant_i32(1)));
    };
    const auto out = b.for_loop(
        b.constant_i32(1), b.constant_i32((int32_t)N), {base},
        [&](ValueId n, const std::vector<ValueId>& cr) {
          const ValueId mu_n = b.extract(cr[0], {row(n)});
          const auto term = [&](int k) {
            const ValueId i = row(n);
            const ValueId j = k == 0
                                  ? b.cast(CastOp::ToI32, b.extract(J1c, {i}))
                                  : b.extract(J2c, {i});
            b.check_index(j, G[k]);
            const ValueId rj = b.extract(
                r[k],
                {b.binary(BinaryOp::IAdd, b.constant_i32(0),
                          b.binary(BinaryOp::ISub, j, b.constant_i32(1)))});
            if (zk[k] == kNoZ) return rj;
            ValueId z = Z[k];
            if (zk[k] == kVectorZ) {
              ValueId zi = row(n);
              if (k == 0 && c.miss == kShiftedZ)
                zi = b.binary(BinaryOp::ISub, b.constant_i32((int32_t)N), n);
              z = b.extract(Z[k], {zi});
            }
            return b.binary(BinaryOp::Mul, rj, z);
          };
          ValueId val;
          if (c.gathers == 1) {
            val = b.binary(BinaryOp::Add, mu_n, term(0));
          } else if (c.grouped) {
            const ValueId t1 = term(0);
            val = b.binary(BinaryOp::Add, mu_n,
                           b.binary(BinaryOp::Add, t1, term(1)));
          } else {
            const ValueId s1 = b.binary(BinaryOp::Add, mu_n, term(0));
            val = b.binary(BinaryOp::Add, s1, term(1));
          }
          if (c.miss == kBodyEffect) b.target_add(b.constant(0.25));
          return std::vector<ValueId>{b.insert(cr[0], {row(n)}, val)};
        });
    alpha = out[0];
    if (c.miss == kMuReadAgain)
      b.target_add(b.extract(alpha, {b.constant_i32(0)}));
  }

  // The GLM call.
  std::vector<int32_t> idata;
  if (!normal) {
    for (int64_t n = 0; n < N; ++n) {
      int y = c.fam == GlmFamily::BernoulliLogit ? (int)((n * 7) % 2)
                                                 : (int)((n * 7) % 5);
      if (c.bad_y && n == 3) y = -1;
      idata.push_back(y);
    }
  }
  idata.push_back((int32_t)N);
  idata.push_back((int32_t)K);
  idata.push_back(0);
  std::vector<ValueId> ins;
  if (normal) ins.push_back(yr);
  ins.push_back(X);
  ins.push_back(alpha);
  ins.push_back(beta);
  if (has_aux_arg(c.fam)) ins.push_back(aux);
  DensityMode mode;
  for (size_t k = 0; k < ins.size(); ++k)
    if (ins[k] != X && !(normal && k == 0)) mode.active |= (uint8_t)(1u << k);
  mode.propto = c.propto;
  std::vector<int64_t> in_len;
  for (ValueId v : ins) in_len.push_back(I.m.type(v).size());
  ir::KernelSite site;
  if (!ir::bind_kernel_site(opcode_of(c.fam), mode.byte(), in_len, 1, idata,
                            nullptr, &site))
    throw std::logic_error("no GLM kernel");
  const uint32_t s = b.add_site(std::move(site));
  b.target_add(b.call_kernel(s, ins, {Type::scalar()})[0]);
  if (c.contract) ir::contract_fma(I.m);
  return I;
}

int count_ops(const ir::Module& m, uint32_t r,
              const std::function<bool(const ir::Op&)>& f) {
  int n = 0;
  for (uint32_t oi : m.regions[r].ops) {
    const ir::Op& op = m.ops[oi];
    if (f(op)) ++n;
    for (int k = 0; k < op.n_regions; ++k)
      n += count_ops(m, op.first_region + (uint32_t)k, f);
  }
  return n;
}
int count_sites(const GlmFn& I, uint16_t opcode) {
  return count_ops(I.m, I.m.functions[I.fn].body, [&](const ir::Op& op) {
    return op.kind == OpKind::CallKernel && I.m.sites[op.aux].opcode == opcode;
  });
}
int count_kind(const GlmFn& I, OpKind kind) {
  return count_ops(I.m, I.m.functions[I.fn].body,
                   [&](const ir::Op& op) { return op.kind == kind; });
}

std::shared_ptr<ir::StanLirProgram> program_of(const GlmFn& I) {
  auto m = std::make_shared<ir::Module>(I.m);
  auto p = std::make_shared<ir::StanLirProgram>();
  p->kind = ir::ProgramKind::Island;
  p->plain_fn = I.fn;
  p->ad = ir::build_reverse_ad(*m, I.fn);
  p->ins = I.ins;
  p->has_target = true;
  for (const ir::Op& op : m->ops)
    if (op.kind == OpKind::Reject && (op.flags & ir::kEffect))
      p->has_effect = true;
  p->module = std::move(m);
  return p;
}

// Evaluations through StanLirRunner; with `native`, the runner may compile
// the program, and *native_ran tells whether its last runs were native.
IrRun run_ir(const std::shared_ptr<ir::StanLirProgram>& p,
             const std::vector<double>& x, bool native,
             bool* native_ran = nullptr) {
  IrRun out;
  try {
    ir::StanLirRunner r(p, native);
    for (int k = 0; k < (native ? 3 : 1); ++k) {
      out.lp = r.forward(x.data(), nullptr);
      out.adj.assign(x.size(), 0.0);
      r.reverse(nullptr, 1.0, out.adj.data());
    }
    if (native_ran) *native_ran = r.engine() == ir::Engine::Native;
  } catch (const std::exception& e) {
    out.error = e.what();
  }
  return out;
}

void expect_close(const std::string& what, const IrRun& got, const IrRun& want,
                  double N) {
  expect_true(what + ": runs (" + got.error + ")", got.error.empty());
  if (!got.error.empty() || !want.error.empty()) return;
  const double tol = 64 * std::ldexp(1.0, -53) * (std::fabs(want.lp) + N);
  if (!(std::fabs(got.lp - want.lp) <= tol))
    report_mismatch(what + ": lp", got.lp, want.lp, "outside 64 * 2^-53 * S");
  expect_grad(what, got.adj, want.adj);
}

void check_ir(const IrCase& c, int want_gathers) {
  ++cases_run;
  const GlmFn plain = build_glm_fn(c);
  const IrRun ref = run_ir(program_of(plain), plain.x, false);
  const uint16_t glm = opcode_of(c.fam);
  const int loops = count_kind(plain, OpKind::For);
  for (FusedGlmForm form : {FusedGlmForm::Kernel, FusedGlmForm::Loop}) {
    const std::string tag =
        c.name + (form == FusedGlmForm::Kernel ? " [kernel]" : " [loop]");
    GlmFn f = plain;
    FuseGlmOptions o;
    o.form = form;
    expect_true(tag + ": one site", pass_fuse_glm_gather(f.m, f.fn, o) == 1);
    expect_true(tag + ": GLM call gone", count_sites(f, glm) == 0);
    // The loop form applies without propto and with outcomes that Stan
    // Math accepts; elsewhere the kernel form stands in.
    const bool loop_form = form == FusedGlmForm::Loop && !c.propto && !c.bad_y;
    expect_true(tag + ": fused kernel",
                count_sites(f, OP_FUSED_GLM_GATHER) == (loop_form ? 0 : 1));
    // A matched alpha loop goes; the loop form adds its own row loop (and
    // one for a vector scale).
    const int alpha_loops = want_gathers > 0 ? 0 : loops;
    const int own = loop_form ? 1 + (has_aux_arg(c.fam) && c.aux_vec) : 0;
    expect_true(tag + ": loops " + std::to_string(count_kind(f, OpKind::For)),
                count_kind(f, OpKind::For) == alpha_loops + own);
    if (!loop_form) {
      // The gathers that the kernel reads.
      int n_gathers = -1;
      for (const ir::KernelSite& s : f.m.sites)
        if (s.opcode == OP_FUSED_GLM_GATHER)
          n_gathers = fused_glm_layout(s.idata.data(), (int64_t)s.idata.size())
                          .n_gathers;
      expect_true(tag + ": gathers " + std::to_string(n_gathers),
                  n_gathers == want_gathers);
    }
    const auto p = program_of(f);
    const IrRun got = run_ir(p, f.x, false);
    if (!ref.error.empty()) {
      if (loop_form) {
        // The loop form does not repeat Stan Math's finiteness checks of
        // X, alpha and beta (stanlir_fuse_glm.hpp): a non-finite value
        // gives a non-finite log density instead of the error.
        expect_true(tag + ": rejects or is not finite (" + got.error + ")",
                    !got.error.empty() || !std::isfinite(got.lp));
      } else {
        expect_true(
            tag + ": same rejection (" + got.error + " | " + ref.error + ")",
            got.error == ref.error);
      }
      continue;
    }
    expect_close(tag, got, ref, (double)c.N);
    if (loop_form && ir::jit_available()) {
      bool native = false;
      const IrRun jit = run_ir(p, f.x, true, &native);
      const char* env = std::getenv("STANLI_DISABLE_JIT");
      if (!(env && env[0] == '1'))
        expect_true(tag + ": the JIT runs the loop form", native);
      native_loop_runs += native;
      expect_close(tag + " native", jit, ref, (double)c.N);
    }
  }
}

// The whole-model passes vectorize loops before the GLM fusion
// (run_model_passes): the loop that builds alpha becomes whole-vector
// Gather, multiply and add ops, which take the elementwise kernels for
// N > kPairwiseBlock, and the fusion then takes its gathers as it takes
// those that lowering lifted. Nothing of alpha's terms is left.
void check_vectorize_then_fuse() {
  for (GlmFamily fam : {GlmFamily::BernoulliLogit, GlmFamily::NormalId})
    for (int g = 1; g <= 2; ++g) {
      IrCase c;
      c.fam = fam;
      c.gathers = g;
      c.contract = false;
      c.lane_loop = true;
      c.name = std::string("vectorized loop ") + glm_family_name(fam) + " g" +
               std::to_string(g);
      ++cases_run;
      const GlmFn plain = build_glm_fn(c);
      const IrRun ref = run_ir(program_of(plain), plain.x, false);
      GlmFn f = plain;
      ir::PassStats st;
      ir::pass_vectorize_for_interp(f.m, f.fn, &st);
      expect_true(c.name + ": loop vectorized", st.loops_vectorized == 1);
      expect_true(c.name + ": no loop", count_kind(f, OpKind::For) == 0);
      expect_true(c.name + ": add kernels", count_sites(f, OP_ADD) > 0);
      expect_true(c.name + ": one site",
                  pass_fuse_glm_gather(f.m, f.fn, FuseGlmOptions{}) == 1);
      int n_gathers = -1;
      for (const ir::KernelSite& s : f.m.sites)
        if (s.opcode == OP_FUSED_GLM_GATHER)
          n_gathers = fused_glm_layout(s.idata.data(), (int64_t)s.idata.size())
                          .n_gathers;
      expect_true(c.name + ": gathers " + std::to_string(n_gathers),
                  n_gathers == g);
      ir::pass_dce_and_cleanup(f.m, f.fn);
      expect_true(c.name + ": terms gone", count_kind(f, OpKind::Gather) == 0 &&
                                               count_sites(f, OP_ADD) == 0 &&
                                               count_sites(f, OP_MUL) == 0);
      expect_close(c.name, run_ir(program_of(f), f.x, false), ref, (double)c.N);
    }
}

}  // namespace irglm

void check_stanlir_pass() {
  using namespace irglm;
  for (GlmFamily fam : {GlmFamily::BernoulliLogit, GlmFamily::NormalId,
                        GlmFamily::PoissonLog, GlmFamily::NegBinomial2Log}) {
    const std::string f = glm_family_name(fam);
    for (int g = 0; g <= 2; ++g)
      for (bool contract : {true, false}) {
        IrCase c;
        c.fam = fam;
        c.gathers = g;
        c.contract = contract;
        c.name = "stanlir " + f + " g" + std::to_string(g) +
                 (contract ? " fma" : " strict");
        check_ir(c, g);
        if (g == 2) {
          c.grouped = true;
          c.name += " grouped";
          check_ir(c, g);
        }
      }
    IrCase c;
    c.fam = fam;
    c.gathers = 2;
    c.z1 = kScalarZ;
    c.z2 = kNoZ;
    c.aux_vec = true;
    c.name = "stanlir " + f + " scalar Z1, no Z2, vector aux";
    check_ir(c, 2);
    c = IrCase{};
    c.fam = fam;
    c.propto = true;
    c.name = "stanlir " + f + " propto";
    check_ir(c, 1);
    c = IrCase{};
    c.fam = fam;
    c.inf_beta = true;
    c.name = "stanlir " + f + " inf beta";
    check_ir(c, 1);
    if (fam != GlmFamily::NormalId) {
      c = IrCase{};
      c.fam = fam;
      c.bad_y = true;
      c.name = "stanlir " + f + " negative outcome";
      check_ir(c, 1);
    }
  }
  // The vector form of alpha that lowering gives a lifted loop: the
  // gathers fuse, and the kernel form also takes the Intercept as `a`.
  for (GlmFamily fam : {GlmFamily::BernoulliLogit, GlmFamily::NormalId,
                        GlmFamily::PoissonLog, GlmFamily::NegBinomial2Log}) {
    const std::string f = glm_family_name(fam);
    for (int g = 1; g <= 2; ++g)
      for (bool contract : {true, false})
        for (bool grouped : {false, true}) {
          if (grouped && g == 1) continue;
          IrCase c;
          c.fam = fam;
          c.gathers = g;
          c.contract = contract;
          c.grouped = grouped;
          c.vector_form = true;
          c.name = "stanlir vector " + f + " g" + std::to_string(g) +
                   (contract ? " fma" : " strict") +
                   (grouped ? " grouped" : "");
          check_ir(c, g);
        }
    IrCase c;
    c.fam = fam;
    c.gathers = 2;
    c.z1 = kScalarZ;
    c.z2 = kNoZ;
    c.vector_form = true;
    c.name = "stanlir vector " + f + " scalar Z1, no Z2";
    check_ir(c, 2);
  }
  // Near misses: the alpha loop stays and the GLM fuses with no gathers.
  for (Miss miss : {kJOutOfRange, kBodyEffect, kMuReadAgain, kShiftedZ}) {
    IrCase c;
    c.fam = GlmFamily::PoissonLog;
    c.miss = miss;
    c.name = "stanlir near miss " + std::to_string((int)miss);
    check_ir(c, 0);
  }
  std::printf("stanlir pass: %d loop-form cases ran native code\n",
              native_loop_runs);
  // Off, and functions after AD, are left alone.
  {
    IrCase c;
    c.name = "stanlir off";
    GlmFn I = build_glm_fn(c);
    FuseGlmOptions o;
    o.enabled = false;
    expect_true("stanlir off: nothing",
                pass_fuse_glm_gather(I.m, I.fn, o) == 0);
    const ir::AdResult ad = ir::build_reverse_ad(I.m, I.fn);
    expect_true("stanlir Fwd: nothing",
                pass_fuse_glm_gather(I.m, ad.fwd_fn, FuseGlmOptions{}) == 0);
  }
}

}  // namespace

int main() {
  family_matrix(GlmFamily::BernoulliLogit);
  family_matrix(GlmFamily::PoissonLog);
  family_matrix(GlmFamily::NormalId);
  family_matrix(GlmFamily::NegBinomial2Log);
  for (GlmFamily fam : {GlmFamily::BernoulliLogit, GlmFamily::PoissonLog,
                        GlmFamily::NormalId, GlmFamily::NegBinomial2Log})
    sorted_cases(fam);
  check_chunked();
  check_team_bits();
  check_env();
  check_vectorize();
  check_stanlir_pass();
  irglm::check_vectorize_then_fuse();
  std::printf("%d cases\n", cases_run);
  print_ulp_stats();
  return finish("test_stanlir_fuse_glm");
}
