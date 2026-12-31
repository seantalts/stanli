// OP_FUSED_GLM_GATHER, pass_fuse_glm_gather and, for the rating scale models
// of tests/fixtures, the prepared programs that pass_fuse_categorical_glm
// gives.
//
// Each kernel case builds the op list that lowering produces for a brms GLM
// (ADD, GATHER and MUL ops for alpha, then the GLM op) and compares two
// evaluations of it:
//   - the unfused list, whose GLM op is Stan Math's own function;
//   - a list with one OP_FUSED_GLM_GATHER op in place of the GLM op and the
//     ops that build alpha, laid out as pass_fuse_glm_gather lays it out.
// The fused kernel adds its terms in another order than Stan Math, so the log
// density is compared with the default tier's bound, 20 * 2^-53 * S with S the
// sum of the absolute values of the terms, and gradients relative to the
// largest gradient entry. Rejections must carry the same message as the
// unfused op.
#include "env_helpers.hpp"
#include "test_helpers.hpp"
#include "expect.hpp"

#include <stanli/block_math_prim.hpp>
#include <stanli/compile.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/threading.hpp>
#include "oplist.hpp"
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_fuse_glm.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_runner.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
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
  const OpListOp glm = [&] {
    for (const OpListOp& op : g.ops)
      if (op.opcode == opcode_of(c.fam)) return op;
    throw std::logic_error("no GLM op");
  }();
  // The outputs of the replaced ops are no longer written.
  for (const OpListOp& op : g.ops)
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
    // chain of OPLIST_CONCAT packs.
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
        g.add_op(OPLIST_CONCAT, {packed, role_slot[r]}, out);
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
  // Let row_plan decide, so that a ChunkScope (Row) can cut small calls.
  int flags = kFusedGlmRowPlan | (c.grouped ? kFusedGlmGroupedTerms : 0);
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
  OpListOp fused;
  fused.opcode = OP_FUSED_GLM_GATHER;
  fused.out = b.lp;
  fused.n_in = 0;
  for (int s : ins) fused.in[fused.n_in++] = s;
  g.idata_pool.push_back(std::move(idata));
  fused.idata = g.idata_pool.back().data();
  fused.n_idata = (int64_t)g.idata_pool.back().size();
  std::shared_ptr<FusedGlmOutcomeData> od;
  if (c.fam == GlmFamily::PoissonLog || c.fam == GlmFamily::NegBinomial2Log)
    od = std::make_shared<FusedGlmOutcomeData>(
        fused_glm_outcome_data(c.fam, v.y_int.data(), c.N));
  for (int k = 0; k < c.gathers && k < 2; ++k) {
    const std::vector<int>& Jk = k ? v.J2 : v.J1;
    const ZKind zk = k ? c.z2 : c.z1;
    const int64_t G = k ? c.G2 : c.G1;
    if (!c.sorted_j && zk == kNoZ && c.N > kPlainSumMax * G && G > 0 &&
        G <= kScatterLaneSlotsMax) {
      if (!od) od = std::make_shared<FusedGlmOutcomeData>();
      od->groups[k] = build_fused_glm_group_index(Jk.data(), c.N, G);
    }
  }
  if (od) {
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

struct IrRun {
  double lp = 0;
  std::vector<double> adj;
  std::string error;
};

// ---- one case ---------------------------------------------------------------
int cases_run = 0;
// Set while the matrix runs with forced row chunks (row_kernel.hpp): the
// chunks add in another order, so no case is bitwise against Stan Math.
bool chunked = false;

// The largest finite distance from Stan Math per family and path, with
// the case that reached it, how many cases were beyond 20 ULP and how many
// differed at all. Paths: the fused kernel's lp and the fused kernel's
// gradient (its worst entry).
struct UlpStat {
  uint64_t worst = 0;
  std::string where;
  int over_20 = 0;
  int differ = 0;
  int n = 0;
};
constexpr int kUlpPaths = 2;
const char* const kUlpPathName[kUlpPaths] = {"fused", "grad"};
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
  if (!a.error.empty() || !f.error.empty()) {
    expect_true(c.name + ": same rejection (" + a.error + " | " + f.error + ")",
                a.error == f.error && !a.error.empty());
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
  const double S = term_scale(c, v);
  expect_lp(c.name + ": fused lp", f.lp, a.lp, S);
  expect_grad(c.name + ": fused", f.grad, a.grad);
  record_ulp(c, 0, f.lp, a.lp);
#if defined(__aarch64__)
  // normal_id_glm forms every term and sums as Stan Math does (Eigen 5 with
  // two-lane packets), so its log density is the unfused op's.
  if (!chunked && c.fam == GlmFamily::NormalId)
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
    record_ulp(c, 1, got, want);
  }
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
    ChunkScope force(ChunkLayer::Row, chunks);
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
    ChunkScope force(ChunkLayer::Row, 5);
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
                    dispatch_counts(ChunkLayer::Row).team > 0);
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
        ChunkScope one(ChunkLayer::Row, 1);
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

// The environment switches, which need developer switches.
void check_env() {
  expect_true("fusion on by default", fuse_glm_options_from_env().enabled);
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
  // rep_vector(0.0, N) + Intercept written as a broadcast Binary Add of two
  // scalars producing length N (canonical High-IR form from brms models).
  bool scalar_const_base = false;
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

  Type bcast_type = Type::vec((int32_t)N);
  bcast_type.elem = ir::Elem::F64;
  bcast_type.flags = ir::kStaticVar;
  const ValueId base =
      c.scalar_const_base
          ? b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Add,
                    {b.constant(0.0), ic}, bcast_type)
          : b.binary(BinaryOp::Add,
                     b.constant_vec(std::vector<double>((size_t)N, 0.0)), ic);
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

int count_ops(const ir::Module& m, ir::RegionId r,
              const std::function<bool(const ir::Op&)>& f) {
  int n = 0;
  for (ir::OpId oi : m.region(r).ops) {
    const ir::Op op = m.op(oi);
    if (f(op)) ++n;
    for (int k = 0; k < op.n_regions; ++k)
      n += count_ops(m, op.region_id(k), f);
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
  p->kind = ir::ProgramKind::Model;
  p->plain_fn = I.fn;
  p->ad = ir::build_reverse_ad(*m, I.fn);
  ir::lower_to_core(*m);
  p->ins = I.ins;
  p->has_target = true;
  for (uint32_t oi = 0; oi < m->num_ops(); ++oi) {
    const ir::Op op = m->op(ir::OpId{oi});
    if (op.kind == OpKind::Reject && (op.flags & ir::kEffect))
      p->has_effect = true;
  }
  p->module = std::move(m);
  return p;
}

// Evaluations through StanLirRunner; with `native`, the runner may compile
// the program, and *native_ran tells whether its last runs were native.
IrRun run_ir(const std::shared_ptr<ir::StanLirProgram>& p,
             const std::vector<double>& x, bool native,
             bool* native_ran = nullptr) {
  IrRun out;
  // Inline, so that the third run is native whenever the JIT compiles.
  ir::set_jit_compile_default(ir::JitCompile::Inline);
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
  ir::set_jit_compile_default(ir::JitCompile::Background);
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
  const std::string& tag = c.name;
  GlmFn f = plain;
  expect_true(tag + ": one site",
              pass_fuse_glm_gather(f.m, f.fn, FuseGlmOptions{}) == 1);
  expect_true(tag + ": GLM call gone", count_sites(f, glm) == 0);
  expect_true(tag + ": fused kernel", count_sites(f, OP_FUSED_GLM_GATHER) == 1);
  const int alpha_loops = want_gathers > 0 ? 0 : loops;
  expect_true(tag + ": loops " + std::to_string(count_kind(f, OpKind::For)),
              count_kind(f, OpKind::For) == alpha_loops);
  int n_gathers = -1;
  for (const ir::KernelSite& s : f.m.sites)
    if (s.opcode == OP_FUSED_GLM_GATHER)
      n_gathers =
          fused_glm_layout(s.idata.data(), (int64_t)s.idata.size()).n_gathers;
  expect_true(tag + ": gathers " + std::to_string(n_gathers),
              n_gathers == want_gathers);
  const auto p = program_of(f);
  const IrRun got = run_ir(p, f.x, false);
  if (!ref.error.empty()) {
    expect_true(
        tag + ": same rejection (" + got.error + " | " + ref.error + ")",
        got.error == ref.error);
    return;
  }
  expect_close(tag, got, ref, (double)c.N);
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
      expect_true(c.name + ": canonical binary adds",
                  count_sites(f, OP_ADD) == 0);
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
                 (contract ? " fma" : " no fma");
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
  // Canonical High-IR broadcast Add of a constant scalar and scalar Intercept
  // (brms rep_vector(0.0, N) + Intercept) must peel Intercept into kRoleA and
  // mark the materialized Const[N] base as data.
  for (GlmFamily fam : {GlmFamily::NormalId, GlmFamily::PoissonLog}) {
    IrCase c;
    c.fam = fam;
    c.gathers = 1;
    c.vector_form = true;
    c.scalar_const_base = true;
    c.name = std::string("stanlir ") + glm_family_name(fam) +
             " broadcast scalar-const base";
    const GlmFn plain = build_glm_fn(c);
    const IrRun ref = run_ir(program_of(plain), plain.x, false);
    GlmFn f = plain;
    expect_true(c.name + ": one site",
                pass_fuse_glm_gather(f.m, f.fn, FuseGlmOptions{}) == 1);
    bool peeled_a = false, base_data = false;
    for (const ir::KernelSite& s : f.m.sites) {
      if (s.opcode == OP_FUSED_GLM_GATHER) {
        const FusedGlmLayout lay =
            fused_glm_layout(s.idata.data(), (int64_t)s.idata.size());
        peeled_a = lay.role[kRoleA].len == 1 && lay.role[kRoleA].present();
        base_data = (lay.flags & kFusedGlmBaseData) != 0;
      }
    }
    expect_true(c.name + ": peels Intercept into kRoleA", peeled_a);
    expect_true(c.name + ": marks base as data", base_data);
    expect_close(c.name, run_ir(program_of(f), f.x, false), ref, (double)c.N);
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
                   (contract ? " fma" : " no fma") +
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
  // Bare Gather(r, J) with hoisted r = mu + sigma * z fuses into
  // OP_FUSED_GLM_GATHER with a scalar constant 0.0 base, no Z1, and r's
  // defining Mul/Add left outside the fused kernel.
  for (GlmFamily fam : {GlmFamily::BernoulliLogit, GlmFamily::NormalId,
                        GlmFamily::PoissonLog, GlmFamily::NegBinomial2Log}) {
    const std::string tag =
        std::string("stanlir bare gather ") + glm_family_name(fam);
    GlmFn I;
    const int64_t N = 29, K = 3, G = 5;
    const bool normal = fam == GlmFamily::NormalId;
    uint64_t seed = 54321 + (uint64_t)fam * 13;
    const auto vals = [&](int64_t n, double lo, double hi) {
      std::vector<double> v((size_t)n);
      for (double& e : v) e = lo + (hi - lo) * unit(&seed);
      return v;
    };
    Builder b(I.m);
    I.fn = b.begin_function(ir::FunctionRole::LogProb);
    const auto param = [&](const char* name, Type t, bool active,
                           const std::vector<double>& v) {
      I.ins.push_back({name, t.size(), active, active});
      I.x.insert(I.x.end(), v.begin(), v.end());
      return b.param(t, active, active);
    };
    const ValueId mu = param("mu", Type::scalar(), true, {0.2});
    const ValueId sigma = param("sigma", Type::scalar(), true, {0.7});
    const ValueId beta =
        param("beta", Type::vec((int32_t)K), true, vals(K, -0.4, 0.4));
    const ValueId z =
        param("z", Type::vec((int32_t)G), true, vals(G, -0.9, 0.9));
    ValueId yr;
    if (normal) yr = param("y", Type::vec((int32_t)N), false, vals(N, -2, 2));
    const ValueId X = param("X", Type::mat((int32_t)N, (int32_t)K), false,
                            vals(N * K, -1, 1));
    ValueId aux;
    if (has_aux_arg(fam))
      aux = param(normal ? "obs_sigma" : "phi", Type::scalar(), true, {1.4});
    const ValueId r =
        b.binary(BinaryOp::Add, mu, b.binary(BinaryOp::Mul, sigma, z));
    std::vector<int32_t> J((size_t)N);
    for (int64_t n = 0; n < N; ++n) J[(size_t)n] = (int32_t)((n * 3 + 1) % G);
    const ValueId alpha = b.gather(r, b.constant_ivec(J));
    std::vector<int32_t> idata;
    if (!normal)
      for (int64_t n = 0; n < N; ++n)
        idata.push_back(fam == GlmFamily::BernoulliLogit ? (int)((n * 7) % 2)
                                                         : (int)((n * 7) % 5));
    idata.push_back((int32_t)N);
    idata.push_back((int32_t)K);
    idata.push_back(0);
    std::vector<ValueId> ins;
    if (normal) ins.push_back(yr);
    ins.push_back(X);
    ins.push_back(alpha);
    ins.push_back(beta);
    if (has_aux_arg(fam)) ins.push_back(aux);
    DensityMode mode;
    for (size_t k = 0; k < ins.size(); ++k)
      if (ins[k] != X && !(normal && k == 0)) mode.active |= (uint8_t)(1u << k);
    std::vector<int64_t> in_len;
    for (ValueId v : ins) in_len.push_back(I.m.type(v).size());
    ir::KernelSite site;
    expect_true(tag + ": bind",
                ir::bind_kernel_site(opcode_of(fam), mode.byte(), in_len, 1,
                                     idata, nullptr, &site));
    const uint32_t s = b.add_site(std::move(site));
    b.target_add(b.call_kernel(s, ins, {Type::scalar()})[0]);
    const IrRun ref = run_ir(program_of(I), I.x, false);
    expect_true(tag + ": one site",
                pass_fuse_glm_gather(I.m, I.fn, FuseGlmOptions{}) == 1);
    bool fused_ok = false, scalar_base = false, has_mul = false,
         has_add = false;
    for (ir::OpId oi : I.m.region(I.m.functions[I.fn].body).ops) {
      const ir::Op op = I.m.op(oi);
      if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Mul)
        has_mul = true;
      if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Add)
        has_add = true;
      if (op.kind == OpKind::CallKernel &&
          I.m.sites[op.aux].opcode == OP_FUSED_GLM_GATHER) {
        const auto& sk = I.m.sites[op.aux];
        const FusedGlmLayout lay =
            fused_glm_layout(sk.idata.data(), (int64_t)sk.idata.size());
        fused_ok = lay.n_gathers == 1 && (lay.flags & kFusedGlmBaseData) != 0 &&
                   lay.role[kRoleR1].present() && lay.role[kRoleR1].len == G &&
                   !lay.role[kRoleZ1].present();
        scalar_base = I.m.type(I.m.in(op, 2)).size() == 1;
      }
    }
    expect_true(tag + ": layout", fused_ok);
    expect_true(tag + ": scalar zero base", scalar_base);
    expect_true(tag + ": keeps mu + sigma * z hoisted", has_mul && has_add);
    expect_close(tag, run_ir(program_of(I), I.x, false), ref, (double)N);
  }
}

void check_linear_density_lift() {
  using namespace irglm;
  const auto has_opcode = [](const ir::Module& m, uint32_t fn, uint16_t opc) {
    for (ir::OpId oi : m.region(m.functions[fn].body).ops) {
      const ir::Op op = m.op(oi);
      if (op.kind == OpKind::CallKernel && m.sites[op.aux].opcode == opc)
        return true;
    }
    return false;
  };
  const auto run_case = [&](const std::string& tag, bool normal, int assoc,
                            bool has_offset, bool inf_offset, bool expect_fused,
                            int64_t N = 129, int64_t K = 4) {
    GlmFn I;
    uint64_t seed = 98765 + (uint64_t)assoc * 17 + (normal ? 3 : 0);
    const auto vals = [&](int64_t n, double lo, double hi) {
      std::vector<double> v((size_t)n);
      for (double& e : v) e = lo + (hi - lo) * unit(&seed);
      return v;
    };
    Builder b(I.m);
    I.fn = b.begin_function(ir::FunctionRole::LogProb);
    const auto param = [&](const char* name, Type t, bool active,
                           const std::vector<double>& v) {
      I.ins.push_back({name, t.size(), active, active});
      I.x.insert(I.x.end(), v.begin(), v.end());
      return b.param(t, active, active);
    };
    const auto data_arg = [&](const char* name, Type t,
                              const std::vector<double>& v) {
      const uint32_t off = (uint32_t)I.m.data_pool.size();
      I.m.data_pool.insert(I.m.data_pool.end(), v.begin(), v.end());
      (void)name;
      return b.emit1(OpKind::Arg, 0, {}, t, off);
    };
    const ValueId alpha = param("alpha", Type::scalar(), true, {0.25});
    const ValueId beta =
        param("beta", Type::vec((int32_t)K), true, vals(K, -0.4, 0.4));
    const ValueId X =
        data_arg("X", Type::mat((int32_t)N, (int32_t)K), vals(N * K, -1, 1));
    std::vector<double> off_v =
        has_offset ? vals(N, -0.5, 0.5) : std::vector<double>{};
    if (inf_offset && has_offset)
      off_v[N / 2] = -std::numeric_limits<double>::infinity();
    const ValueId offset =
        has_offset ? data_arg("offset_v", Type::vec((int32_t)N), off_v)
                   : ValueId{};
    ValueId yr, sigma;
    if (normal) {
      yr = data_arg("y", Type::vec((int32_t)N), vals(N, -2, 2));
      sigma = param("sigma", Type::scalar(), true, {1.3});
    }
    ir::KernelSite mv_site;
    expect_true(
        tag + ": bind matvec",
        ir::bind_kernel_site(OP_MATVEC, 0, {N * K, K}, N,
                             {(int32_t)N, (int32_t)K}, nullptr, &mv_site));
    const ValueId mv = b.call_kernel(b.add_site(std::move(mv_site)), {X, beta},
                                     {Type::vec((int32_t)N)})[0];
    ValueId eta;
    if (!has_offset && assoc == 0) {
      eta = mv;
    } else if (!has_offset) {
      eta = b.binary(BinaryOp::Add, alpha, mv);
    } else if (assoc == 0) {
      eta = b.binary(BinaryOp::Add, b.binary(BinaryOp::Add, alpha, mv), offset);
    } else if (assoc == 1) {
      eta = b.binary(BinaryOp::Add, offset, b.binary(BinaryOp::Add, mv, alpha));
    } else {
      eta = b.binary(BinaryOp::Add, mv, b.binary(BinaryOp::Add, offset, alpha));
    }
    ir::KernelSite dsite;
    std::vector<ValueId> dins;
    std::vector<int64_t> dlen;
    std::vector<int32_t> idata;
    uint8_t variant = 0;
    if (normal) {
      dins = {yr, eta, sigma};
      dlen = {N, N, 1};
      variant = DensityMode{0x06u, false, false}.byte();
      expect_true(tag + ": bind normal",
                  ir::bind_kernel_site(OP_NORMAL_LPDF, variant, dlen, 1, {},
                                       nullptr, &dsite));
    } else {
      for (int64_t n = 0; n < N; ++n) idata.push_back((int32_t)((n * 7) % 2));
      dins = {eta};
      dlen = {N};
      variant = DensityMode{0x01u, false, false}.byte();
      expect_true(tag + ": bind bernoulli_logit",
                  ir::bind_kernel_site(OP_BERNOULLI_LOGIT_LPMF, variant, dlen,
                                       1, idata, nullptr, &dsite));
    }
    b.target_add(
        b.call_kernel(b.add_site(std::move(dsite)), dins, {Type::scalar()})[0]);
    const int n_fused = pass_fuse_glm_gather(I.m, I.fn, FuseGlmOptions{});
    expect_true(tag + ": fused count", n_fused == (expect_fused ? 1 : 0));
    expect_true(tag + ": OP_FUSED_GLM_GATHER presence",
                has_opcode(I.m, I.fn, OP_FUSED_GLM_GATHER) == expect_fused);
    expect_true(tag + ": OP_MATVEC presence",
                has_opcode(I.m, I.fn, OP_MATVEC) == !expect_fused);
    if (expect_fused) {
      for (ir::OpId oi : I.m.region(I.m.functions[I.fn].body).ops) {
        const ir::Op op = I.m.op(oi);
        if (op.kind == OpKind::CallKernel &&
            I.m.sites[op.aux].opcode == OP_FUSED_GLM_GATHER) {
          const FusedGlmLayout lay =
              fused_glm_layout(I.m.sites[op.aux].idata.data(),
                               (int64_t)I.m.sites[op.aux].idata.size());
          expect_true(tag + ": n_gathers == 0", lay.n_gathers == 0);
          expect_true(tag + ": source_semantics",
                      (lay.flags & kFusedGlmSourceSemantics) != 0);
          const bool expect_base_data = has_offset || assoc == 0;
          expect_true(tag + ": base_data", ((lay.flags & kFusedGlmBaseData) !=
                                            0) == expect_base_data);
          expect_true(tag + ": has_a",
                      lay.role[kRoleA].present() == has_offset);
        }
      }
      // Verify forward/backward against unfused reference module.
      GlmFn U;
      Builder ub(U.m);
      U.fn = ub.begin_function(ir::FunctionRole::LogProb);
      const auto uparam = [&](Type t, bool active,
                              const std::vector<double>& v) {
        U.ins.push_back({"p", t.size(), active, active});
        U.x.insert(U.x.end(), v.begin(), v.end());
        return ub.param(t, active, active);
      };
      const auto udata = [&](Type t, const std::vector<double>& v) {
        const uint32_t off = (uint32_t)U.m.data_pool.size();
        U.m.data_pool.insert(U.m.data_pool.end(), v.begin(), v.end());
        return ub.emit1(OpKind::Arg, 0, {}, t, off);
      };
      const ValueId ua = uparam(Type::scalar(), true, {0.25});
      const ValueId ubv =
          uparam(Type::vec((int32_t)K), true,
                 std::vector<double>(I.x.begin() + 1, I.x.begin() + 1 + K));
      const ValueId uX =
          udata(Type::mat((int32_t)N, (int32_t)K),
                std::vector<double>(I.m.data_pool.begin(),
                                    I.m.data_pool.begin() + N * K));
      const ValueId uoff =
          has_offset ? udata(Type::vec((int32_t)N), off_v) : ValueId{};
      ValueId uy, usig;
      if (normal) {
        const size_t yoff = (size_t)(N * K + (has_offset ? N : 0));
        uy = udata(
            Type::vec((int32_t)N),
            std::vector<double>(I.m.data_pool.begin() + (ptrdiff_t)yoff,
                                I.m.data_pool.begin() + (ptrdiff_t)(yoff + N)));
        usig = uparam(Type::scalar(), true, {1.3});
      }
      ir::KernelSite umvs;
      ir::bind_kernel_site(OP_MATVEC, 0, {N * K, K}, N,
                           {(int32_t)N, (int32_t)K}, nullptr, &umvs);
      const ValueId umv = ub.call_kernel(ub.add_site(std::move(umvs)),
                                         {uX, ubv}, {Type::vec((int32_t)N)})[0];
      ValueId ueta = umv;
      if (!has_offset && assoc != 0) ueta = ub.binary(BinaryOp::Add, ua, umv);
      if (has_offset) {
        if (assoc == 2)
          ueta =
              ub.binary(BinaryOp::Add, umv, ub.binary(BinaryOp::Add, uoff, ua));
        else
          ueta =
              ub.binary(BinaryOp::Add, ub.binary(BinaryOp::Add, ua, umv), uoff);
      }
      ir::KernelSite uds;
      if (normal) {
        ir::bind_kernel_site(OP_NORMAL_LPDF, variant, dlen, 1, {}, nullptr,
                             &uds);
        ub.target_add(ub.call_kernel(ub.add_site(std::move(uds)),
                                     {uy, ueta, usig}, {Type::scalar()})[0]);
      } else {
        ir::bind_kernel_site(OP_BERNOULLI_LOGIT_LPMF, variant, dlen, 1, idata,
                             nullptr, &uds);
        ub.target_add(ub.call_kernel(ub.add_site(std::move(uds)), {ueta},
                                     {Type::scalar()})[0]);
      }
      ir::pass_inline_stdlib_densities(U.m, U.fn, ir::PassOptions{});
      const IrRun ref = run_ir(program_of(U), U.x, false);
      expect_true(tag + ": oracle ok", ref.error.empty());
      const IrRun got = run_ir(program_of(I), I.x, false);
      expect_close(tag, got, ref, (double)N);
    }
  };
  run_case("lift bernoulli (alpha+mv)+offset", false, 0, true, false, true);
  run_case("lift bernoulli offset+(mv+alpha)", false, 1, true, false, true);
  run_case("lift bernoulli mv+(offset+alpha)", false, 2, true, false, true);
  run_case("lift bernoulli mv only", false, 0, false, false, true);
  run_case("lift bernoulli alpha+mv", false, 1, false, false, true);
  run_case("lift bernoulli -inf offset stays unfused", false, 0, true, true,
           false);
  run_case("lift bernoulli mv+(offset+alpha) -inf stays unfused", false, 2,
           true, true, false);
  // Guard regressions: small Bernoulli stays on native inline block loops +
  // small-GEMV, and normal_lpdf is never lifted into OP_FUSED_GLM_GATHER.
  run_case("guard bernoulli N=40 K=4 stays unfused", false, 0, true, false,
           false, 40, 4);
  run_case("guard bernoulli N=64 K=8 stays unfused", false, 0, true, false,
           false, 64, 8);
  run_case("guard normal N=40 K=1 stays unfused", true, 0, false, false, false,
           40, 1);
  run_case("guard normal N=129 K=4 stays unfused", true, 0, true, false, false,
           129, 4);
  run_case("guard normal N=256 K=8 stays unfused", true, 2, true, false, false,
           256, 8);

  // Runtime non-finite semantics must match the source density:
  // bernoulli_logit_lpmf accepts offset = -inf (returning -inf for y=1,
  // 0.0 for y=0).
  for (int y_val : {1, 0}) {
    const int64_t N = 129, K = 3;
    GlmFn I;
    Builder b(I.m);
    I.fn = b.begin_function(ir::FunctionRole::LogProb);
    const auto param = [&](const char* name, Type t,
                           const std::vector<double>& v) {
      I.ins.push_back({name, t.size(), true, true});
      I.x.insert(I.x.end(), v.begin(), v.end());
      return b.param(t, true, true);
    };
    const auto data_arg = [&](Type t, const std::vector<double>& v) {
      const uint32_t off = (uint32_t)I.m.data_pool.size();
      I.m.data_pool.insert(I.m.data_pool.end(), v.begin(), v.end());
      return b.emit1(OpKind::Arg, 0, {}, t, off);
    };
    const ValueId alpha = param("alpha", Type::scalar(), {0.2});
    const ValueId beta =
        param("beta", Type::vec((int32_t)K), std::vector<double>(K, 0.1));
    std::vector<double> off_v(N, 0.0);
    off_v[20] = -std::numeric_limits<double>::infinity();
    const ValueId offset = param("offset", Type::vec((int32_t)N), off_v);
    const ValueId X = data_arg(Type::mat((int32_t)N, (int32_t)K),
                               std::vector<double>(N * K, 0.25));
    std::vector<int32_t> y_int(N, 0);
    y_int[20] = y_val;
    ir::KernelSite mv_site, ds;
    ir::bind_kernel_site(OP_MATVEC, 0, {N * K, K}, N, {(int32_t)N, (int32_t)K},
                         nullptr, &mv_site);
    const ValueId mv = b.call_kernel(b.add_site(std::move(mv_site)), {X, beta},
                                     {Type::vec((int32_t)N)})[0];
    const ValueId eta =
        b.binary(BinaryOp::Add, b.binary(BinaryOp::Add, alpha, mv), offset);
    ir::bind_kernel_site(OP_BERNOULLI_LOGIT_LPMF,
                         DensityMode{0x01u, false, false}.byte(), {N}, 1, y_int,
                         nullptr, &ds);
    b.target_add(
        b.call_kernel(b.add_site(std::move(ds)), {eta}, {Type::scalar()})[0]);
    const std::string tag =
        std::string("lift bernoulli runtime -inf offset y=") +
        std::to_string(y_val);
    expect_true(tag + ": fused",
                pass_fuse_glm_gather(I.m, I.fn, FuseGlmOptions{}) == 1);
    const IrRun r = run_ir(program_of(I), I.x, false);
    if (y_val == 1) {
      expect_true(
          tag + ": returns -inf",
          r.error.empty() && r.lp == -std::numeric_limits<double>::infinity());
    } else {
      expect_true(tag + ": returns finite",
                  r.error.empty() && std::isfinite(r.lp));
    }
  }
  // Cancellation-sensitive association: (alpha + X*beta) + offset with
  // alpha = 1e16, X*beta = -1e16, offset = 1 must stay 1.0 (not 0.0) across
  // all rows so the lifted kernel preserves exact IEEE addition order.
  {
    const int64_t N = 128;
    GlmFn I, U;
    const auto build_cancel = [N](GlmFn& G) {
      Builder b(G.m);
      G.fn = b.begin_function(ir::FunctionRole::LogProb);
      const auto param = [&](const char* name, Type t,
                             const std::vector<double>& v) {
        G.ins.push_back({name, t.size(), true, true});
        G.x.insert(G.x.end(), v.begin(), v.end());
        return b.param(t, true, true);
      };
      const auto data_arg = [&](Type t, const std::vector<double>& v) {
        const uint32_t off = (uint32_t)G.m.data_pool.size();
        G.m.data_pool.insert(G.m.data_pool.end(), v.begin(), v.end());
        return b.emit1(OpKind::Arg, 0, {}, t, off);
      };
      const ValueId alpha = param("alpha", Type::scalar(), {1e16});
      const ValueId beta = param("beta", Type::vec(1), {-1e16});
      const ValueId offset =
          param("offset", Type::vec((int32_t)N), std::vector<double>(N, 1.0));
      const ValueId X =
          data_arg(Type::mat((int32_t)N, 1), std::vector<double>(N, 1.0));
      ir::KernelSite mv_site, ds;
      ir::bind_kernel_site(OP_MATVEC, 0, {N, 1}, N, {(int32_t)N, 1}, nullptr,
                           &mv_site);
      const ValueId mv = b.call_kernel(b.add_site(std::move(mv_site)),
                                       {X, beta}, {Type::vec((int32_t)N)})[0];
      const ValueId eta =
          b.binary(BinaryOp::Add, b.binary(BinaryOp::Add, alpha, mv), offset);
      ir::bind_kernel_site(OP_BERNOULLI_LOGIT_LPMF,
                           DensityMode{0x01u, false, false}.byte(), {N}, 1,
                           std::vector<int32_t>(N, 0), nullptr, &ds);
      b.target_add(
          b.call_kernel(b.add_site(std::move(ds)), {eta}, {Type::scalar()})[0]);
    };
    build_cancel(I);
    build_cancel(U);
    expect_true("lift bernoulli cancellation fused",
                pass_fuse_glm_gather(I.m, I.fn, FuseGlmOptions{}) == 1);
    ir::pass_inline_stdlib_densities(U.m, U.fn, ir::PassOptions{});
    const IrRun ref = run_ir(program_of(U), U.x, false);
    const IrRun got = run_ir(program_of(I), I.x, false);
    expect_true("lift bernoulli cancellation oracle ok", ref.error.empty());
    expect_true("lift bernoulli cancellation exact lp",
                got.error.empty() &&
                    std::fabs(got.lp - ((double)N *
                                        -std::log1p(std::exp(1.0)))) <= 1e-10);
    expect_close("lift bernoulli cancellation", got, ref, (double)N);
  }
  // Scope preservation: never sink an outer matvec (or outer absorbed add)
  // into a nested loop region when lifting bernoulli_logit_lpmf.
  for (bool outer_add : {false, true}) {
    const int64_t N = 129, K = 4;
    GlmFn I;
    Builder b(I.m);
    I.fn = b.begin_function(ir::FunctionRole::LogProb);
    const auto param = [&](const char* name, Type t,
                           const std::vector<double>& v) {
      I.ins.push_back({name, t.size(), true, true});
      I.x.insert(I.x.end(), v.begin(), v.end());
      return b.param(t, true, true);
    };
    const auto data_arg = [&](Type t, const std::vector<double>& v) {
      const uint32_t off = (uint32_t)I.m.data_pool.size();
      I.m.data_pool.insert(I.m.data_pool.end(), v.begin(), v.end());
      return b.emit1(OpKind::Arg, 0, {}, t, off);
    };
    const ValueId alpha = param("alpha", Type::scalar(), {0.2});
    const ValueId beta =
        param("beta", Type::vec((int32_t)K), std::vector<double>(K, 0.1));
    const ValueId offset =
        data_arg(Type::vec((int32_t)N), std::vector<double>(N, 0.25));
    const ValueId X = data_arg(Type::mat((int32_t)N, (int32_t)K),
                               std::vector<double>(N * K, 0.1));
    ir::KernelSite mv_site;
    ir::bind_kernel_site(OP_MATVEC, 0, {N * K, K}, N, {(int32_t)N, (int32_t)K},
                         nullptr, &mv_site);
    const ValueId mv = b.call_kernel(b.add_site(std::move(mv_site)), {X, beta},
                                     {Type::vec((int32_t)N)})[0];
    const ValueId outer_val =
        outer_add ? b.binary(BinaryOp::Add, alpha, mv) : mv;
    b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
               [&](ValueId, const std::vector<ValueId>&) {
                 const ValueId eta = b.binary(BinaryOp::Add, outer_val, offset);
                 ir::KernelSite ds;
                 ir::bind_kernel_site(OP_BERNOULLI_LOGIT_LPMF,
                                      DensityMode{0x01u, false, false}.byte(),
                                      {N}, 1, std::vector<int32_t>(N, 0),
                                      nullptr, &ds);
                 b.target_add(b.call_kernel(b.add_site(std::move(ds)), {eta},
                                            {Type::scalar()})[0]);
                 return std::vector<ValueId>{};
               });
    const std::string tag = outer_add ? "guard nested loop outer add"
                                      : "guard nested loop outer matvec";
    expect_true(tag + ": not fused",
                pass_fuse_glm_gather(I.m, I.fn, FuseGlmOptions{}) == 0);
    const auto count_all = [&](uint16_t opcode) {
      int total = 0;
      const auto walk = [&](const auto& self, ir::RegionId r) -> void {
        for (ir::OpId oi : I.m.region(r).ops) {
          const ir::Op op = I.m.op(oi);
          if (op.kind == OpKind::CallKernel &&
              I.m.sites[op.aux].opcode == opcode)
            ++total;
          for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
        }
      };
      walk(walk, I.m.functions[I.fn].body);
      return total;
    };
    expect_true(tag + ": keeps OP_MATVEC", count_all(OP_MATVEC) == 1);
    expect_true(tag + ": no OP_FUSED_GLM_GATHER",
                count_all(OP_FUSED_GLM_GATHER) == 0);
    expect_true(tag + ": keeps OP_BERNOULLI_LOGIT_LPMF",
                count_all(OP_BERNOULLI_LOGIT_LPMF) == 1);
  }
}

// The rating scale and partial credit models of tests/fixtures, in the three
// shapes that reach pass_fuse_categorical_glm: the rsm function in a rolled
// loop (vectorize_loops batches its trips), the pcm function over segments
// of different lengths (lowering unrolls the loop and pass_reroll_densities
// batches the trips), and a loop over a linear predictor vectorized by hand.
// Each prepared program computes its categorical terms with
// categorical_logit_glm. With STANLI_DISABLE_FUSED_GLM=1 (a developer
// switch) the program keeps the categorical calls; the log density and the
// gradient of the two programs agree to rounding.
int count_opcode(const ir::Module& m, ir::RegionId region, uint16_t opcode) {
  int n = 0;
  for (ir::OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == ir::OpKind::CallKernel && m.sites[op.aux].opcode == opcode)
      ++n;
    for (int k = 0; k < op.n_regions; ++k)
      n += count_opcode(m, op.region_id(k), opcode);
  }
  return n;
}
int count_opcode(const ir::Module& m, uint16_t opcode) {
  int n = 0;
  for (const ir::Function& f : m.functions)
    if (f.body.valid()) n += count_opcode(m, f.body, opcode);
  return n;
}

using stanli_test::slurp;

void check_rating_scale_models() {
  for (const char* name :
       {"rating_scale_glm_loop", "rating_scale_glm_vectorized",
        "partial_credit_glm_unrolled"}) {
    const std::string tag = name;
    const DataMap data =
        DataMap::from_json_file("tests/fixtures/" + tag + ".json");
    const std::string mir = slurp("tests/fixtures/" + tag + ".mir");
    CompiledModel fused = compile_model(mir, data);
    const ir::Module& fm = *fused.program.program->module;
    expect_true(tag + " has categorical_logit_glm",
                count_opcode(fm, OP_CATEGORICAL_LOGIT_GLM_LPMF) > 0);
    expect_true(tag + " has no categorical",
                count_opcode(fm, OP_CATEGORICAL) == 0);
    if (skip_without_debug_switches("STANLI_DISABLE_FUSED_GLM")) continue;
    test_setenv("STANLI_DISABLE_FUSED_GLM", "1");
    CompiledModel unfused = compile_model(mir, data);
    test_unsetenv("STANLI_DISABLE_FUSED_GLM");
    const ir::Module& sm = *unfused.program.program->module;
    expect_true(tag + " unfused has no categorical_logit_glm",
                count_opcode(sm, OP_CATEGORICAL_LOGIT_GLM_LPMF) == 0);
    expect_true(tag + " unfused has categorical",
                count_opcode(sm, OP_CATEGORICAL) > 0);
    Executor fx(std::move(fused.program)), sx(std::move(unfused.program));
    const int64_t n = fx.n_params();
    expect_true(tag + " same parameters", sx.n_params() == n);
    std::vector<double> fg((size_t)n), sg((size_t)n);
    for (int64_t k = 0; k < n; ++k)
      fx.params_data()[k] = sx.params_data()[k] = 0.4 * std::sin(1.7 * k);
    const double flp = fx.gradient(fg.data()), slp = sx.gradient(sg.data());
    expect_true(tag + " lp", std::fabs(flp - slp) <= 1e-12 * std::fabs(slp));
    bool grad_ok = std::isfinite(flp) && std::isfinite(slp);
    double scale = 0, worst = 0;
    for (int64_t k = 0; k < n; ++k) {
      if (!std::isfinite(fg[k]) || !std::isfinite(sg[k])) grad_ok = false;
      scale = std::max(scale, std::fabs(sg[k]));
    }
    for (int64_t k = 0; k < n; ++k)
      worst = std::max(worst, std::fabs(fg[k] - sg[k]));
    expect_true(tag + " gradient", grad_ok && worst <= 1e-12 * scale);
  }
}

// One call of the elementwise categorical_logit_glm kernel
// (DensityMode::elementwise) on x (rows x cols), alpha (classes) and beta
// (cols x classes), all column-major, with outcomes y (1-based) and one
// incoming adjoint per row: the forward's row terms, then the backward's
// adjoints of x, alpha and beta, accumulated into zeros.
struct ClglmRows {
  int rows = 0, cols = 1, classes = 0;
  std::vector<double> x, alpha, beta, w;
  std::vector<int> y;
};
struct ClglmRowsResult {
  std::vector<double> out, dx, dalpha, dbeta;
};

ClglmRowsResult run_clglm_rows(const ClglmRows& c) {
  const Kernel* kernel = find_kernel(OP_CATEGORICAL_LOGIT_GLM_LPMF);
  const int64_t nx = (int64_t)c.rows * c.cols;
  const int64_t nb = (int64_t)c.cols * c.classes;
  std::vector<int> idata = c.y;
  append_glm_layout(idata, c.rows, c.cols, 0);
  ClglmRowsResult r;
  r.out.assign((size_t)c.rows, 0.0);
  r.dx.assign((size_t)nx, 0.0);
  r.dalpha.assign((size_t)c.classes, 0.0);
  r.dbeta.assign((size_t)nb, 0.0);
  std::vector<double> x = c.x, alpha = c.alpha, beta = c.beta, w = c.w;
  KernelCtx ctx{};
  ctx.n_in = 3;
  ctx.in[0] = Desc{x.data(), nx};
  ctx.in[1] = Desc{alpha.data(), c.classes};
  ctx.in[2] = Desc{beta.data(), nb};
  ctx.out = Desc{r.out.data(), c.rows};
  ctx.idata = idata.data();
  ctx.n_idata = (int64_t)idata.size();
  ctx.variant = DensityMode{7, true, false}.byte();
  KernelShape shape{};
  shape.variant = ctx.variant;
  shape.n_in = 3;
  shape.in_len[0] = nx;
  shape.in_len[1] = c.classes;
  shape.in_len[2] = nb;
  shape.out_len = c.rows;
  std::vector<double> scratch((size_t)kernel->scratch_size(shape),
                              std::numeric_limits<double>::quiet_NaN());
  ctx.scratch = scratch.data();
  kernel->forward(ctx);
  ctx.in_adj[0] = Desc{r.dx.data(), nx};
  ctx.in_adj[1] = Desc{r.dalpha.data(), c.classes};
  ctx.in_adj[2] = Desc{r.dbeta.data(), nb};
  ctx.out_adj_vec = Desc{w.data(), c.rows};
  kernel->backward(ctx);
  return r;
}

// The elementwise categorical_logit_glm that pass_fuse_categorical_glm
// makes for a rating scale model adds one term per row to the intercept's
// and the weights' adjoints. In grsm_latent_reg_irt those sums run over
// all 2744 rows, which share their thresholds, to gradients near -600, and a
// plain sum rounded at the scale of its partial sums: 61 ULP from the true
// value. Here 4000 rows whose outcome is mostly the first class give partial
// sums in the thousands. The plain sum missed the exact sum of the same terms
// by up to 26 ULP; the kernel's sums now stay within 4.
void check_elementwise_categorical_glm_long_sums() {
  ClglmRows c;
  c.rows = 4000;
  c.classes = 4;
  for (int i = 0; i < c.rows; ++i) {
    c.x.push_back(0.25 + ((i * 37) % 101) / 128.0);
    c.w.push_back(1.0 + ((i * 13) % 7) / 16.0);
    c.y.push_back(i % 5 == 4 ? 1 + (i / 5) % c.classes : 1);
  }
  c.alpha = {0, -0.375, -1.0, -1.875};
  c.beta = {0, 1, 2, 3};
  const ClglmRowsResult r = run_clglm_rows(c);

  // Each term in double, added with Neumaier's sequential compensation:
  // the sum is exact to well under one ULP of these totals, and each term's
  // own rounding varies from row to row.
  struct Exact {
    double sum = 0, err = 0;
    void add(double t) {
      const double s = sum + t;
      err += std::fabs(sum) >= std::fabs(t) ? (sum - s) + t : (t - s) + sum;
      sum = s;
    }
    double value() const { return sum + err; }
  };
  std::vector<Exact> want_alpha((size_t)c.classes),
      want_beta((size_t)c.classes);
  for (int i = 0; i < c.rows; ++i) {
    const double xi = c.x[(size_t)i], wi = c.w[(size_t)i];
    std::vector<double> e((size_t)c.classes);
    double sum = 0;
    for (int k = 0; k < c.classes; ++k)
      sum += e[(size_t)k] =
          std::exp(c.alpha[(size_t)k] + xi * c.beta[(size_t)k]);
    for (int k = 0; k < c.classes; ++k) {
      const double t =
          wi * ((k == c.y[(size_t)i] - 1 ? 1.0 : 0.0) - e[(size_t)k] / sum);
      want_alpha[(size_t)k].add(t);
      want_beta[(size_t)k].add(xi * t);
    }
  }
  for (int k = 0; k < c.classes; ++k) {
    const std::string at = std::to_string(k);
    expect_ulp("elementwise cat glm long sum dalpha " + at, r.dalpha[(size_t)k],
               want_alpha[(size_t)k].value(), 4);
    expect_ulp("elementwise cat glm long sum dbeta " + at, r.dbeta[(size_t)k],
               want_beta[(size_t)k].value(), 4);
  }
}

// A finite reference is within `budget` spacings of the double at `scale`;
// an infinite or NaN one is matched exactly (any NaN matches any NaN).
void expect_clglm(const std::string& what, double got, double want,
                  double scale, int64_t budget) {
  if (std::isfinite(want))
    expect_ulp_of(what, got, want, scale, budget);
  else
    expect_eq_or_both_nan(what, got, want);
}

// Every row term and every adjoint of the elementwise kernel against a
// reference that forms each row's softmax more carefully than the kernel
// does. The cases choose x, alpha and beta so that the reference starts
// from the kernel's own logits: every finite logit is exact in double, in
// any order of the products and sums, except in the overflow case, which
// has one column, so that the kernel and the reference round x * beta + alpha
// the same way.
//
// Error budgets: the kernel forms a row's term as log(1 / s) + (l_y - max),
// where l_y - max is exact and log(1 / s) is off by a few ULP of 1 when the
// sum s is near 1, so a term is within 4 spacings of max(1, |term|). Each
// e_{y} - p of the backward is off by about one ULP of 1, so an adjoint is
// within 4 spacings of the sum of the magnitudes that scale those
// differences: |w_i| sum_k |beta_ck| for x, sum_i |w_i| for alpha and
// sum_i |x_ic w_i| for beta.
// Measured on arm64 the distances reach 1 spacing for the terms, 0.6 for
// x and 0.2 for the sums.
//
// A nonfinite logit takes the kernel's other path: with a +inf logit the
// probabilities are the softmax's limit, split evenly between the +inf
// logits, and a -inf logit has probability 0. A nonfinite incoming adjoint
// gives the IEEE result of adding w_i (e_{y_i} - p_i) row by row: NaN where
// it meets a NaN, a zero or an infinity of the other sign.
void check_clglm_rows(const std::string& name, const ClglmRows& c) {
  const ClglmRowsResult r = run_clglm_rows(c);
  const int rows = c.rows, cols = c.cols, classes = c.classes;
  const auto X = [&](int i, int col) {
    return c.x[(size_t)i + (size_t)col * rows];
  };
  const auto B = [&](int col, int k) {
    return c.beta[(size_t)col + (size_t)k * cols];
  };
  // g(i, k) = e_{y_i} - p(i, k), to about one ULP.
  std::vector<double> g((size_t)rows * classes);
  for (int i = 0; i < rows; ++i) {
    const int yi = c.y[(size_t)i] - 1;
    std::vector<double> l((size_t)classes), e((size_t)classes);
    for (int k = 0; k < classes; ++k) {
      double v = 0;
      for (int col = 0; col < cols; ++col) v += X(i, col) * B(col, k);
      l[(size_t)k] = v + c.alpha[(size_t)k];
    }
    const double m = *std::max_element(l.begin(), l.end());
    const bool inf_max = std::isinf(m) && m > 0;
    for (int k = 0; k < classes; ++k)
      e[(size_t)k] = inf_max ? (l[(size_t)k] == m ? 1.0 : 0.0)
                             : std::exp(l[(size_t)k] - m);
    // s = sum_k e_k, rest = s - e_y (the e_k of the other classes), and
    // above = s - 1 (all but the first maximum, whose e_k is 1).
    ExactSum s, rest, above;
    const int first_max =
        (int)(std::max_element(l.begin(), l.end()) - l.begin());
    for (int k = 0; k < classes; ++k) {
      s.add(e[(size_t)k]);
      if (k != yi) rest.add(e[(size_t)k]);
      if (k != first_max) above.add(e[(size_t)k]);
    }
    const double ly = l[(size_t)yi];
    double want_row;
    if (inf_max)
      want_row = ly == m ? -std::log(s.value())
                         : -std::numeric_limits<double>::infinity();
    else
      want_row = (ly - m) - std::log1p(above.value());
    expect_clglm(name + " row " + std::to_string(i), r.out[(size_t)i], want_row,
                 std::max(1.0, std::fabs(want_row)), 4);
    for (int k = 0; k < classes; ++k)
      g[(size_t)i + (size_t)k * rows] =
          k == yi ? rest.value() / s.value() : -(e[(size_t)k] / s.value());
  }
  const auto G = [&](int i, int k) { return g[(size_t)i + (size_t)k * rows]; };
  // d x(i, c) = w_i sum_k g(i, k) beta(c, k).
  for (int i = 0; i < rows; ++i) {
    const double wi = c.w[(size_t)i];
    for (int col = 0; col < cols; ++col) {
      ExactSum sum;
      double scale = 0;
      for (int k = 0; k < classes; ++k) {
        sum.add_product(G(i, k), B(col, k));
        scale += std::fabs(B(col, k));
      }
      const double want = wi * sum.value();
      expect_clglm(
          name + " dx " + std::to_string(i) + "," + std::to_string(col),
          r.dx[(size_t)i + (size_t)col * rows], want, std::fabs(wi) * scale, 4);
    }
  }
  // An adjoint that adds `term(i)` over the rows: the exact sum when every
  // term is finite, else the plain sum of the rounded terms, which is NaN or
  // an infinity.
  const auto row_sum = [&](const std::string& what, double got,
                           const std::function<double(int)>& factor, int k) {
    ExactSum sum;
    double plain = 0, scale = 0;
    for (int i = 0; i < rows; ++i) {
      const double f = factor(i);
      sum.add_product(f, G(i, k));
      plain += f * G(i, k);
      scale += std::fabs(f);
    }
    const double want = std::isfinite(plain) ? sum.value() : plain;
    expect_clglm(what, got, want, scale, 4);
  };
  for (int k = 0; k < classes; ++k) {
    const std::string at = std::to_string(k);
    row_sum(
        name + " dalpha " + at, r.dalpha[(size_t)k],
        [&](int i) { return c.w[(size_t)i]; }, k);
    for (int col = 0; col < cols; ++col)
      row_sum(
          name + " dbeta " + std::to_string(col) + "," + at,
          r.dbeta[(size_t)col + (size_t)k * cols],
          [&](int i) { return X(i, col) * c.w[(size_t)i]; }, k);
  }
}

// Rows whose count leaves a remainder of 3 for the four lanes of the
// adjoints' compensated sums; logits so negative that their probabilities
// underflow; logits that overflow to +inf; +-inf intercepts; and NaN and
// +-inf incoming adjoints.
void check_elementwise_categorical_glm_rows() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // Four classes and one column, 4003 rows; w takes both signs and 0.
  ClglmRows base;
  base.rows = 4003;
  base.classes = 4;
  for (int i = 0; i < base.rows; ++i) {
    base.x.push_back(0.25 + ((i * 37) % 101) / 128.0);
    base.w.push_back(((i * 13) % 7 - 3) / 4.0);
    base.y.push_back(i % 3 == 0 ? 1 + (i / 3) % base.classes : 1);
  }
  base.alpha = {0, -0.375, -1.0, -1.875};
  base.beta = {0, 1, 2, 3};
  check_clglm_rows("cat glm rows 4003", base);

  // Two columns, 19 rows: the logits come from a matrix product.
  ClglmRows two;
  two.rows = 19;
  two.cols = 2;
  two.classes = 4;
  for (int i = 0; i < two.rows; ++i) two.x.push_back((i * 37) % 101 / 128.0);
  for (int i = 0; i < two.rows; ++i)
    two.x.push_back(((i * 11) % 17 - 8) / 32.0);
  for (int i = 0; i < two.rows; ++i) {
    two.w.push_back(0.5 + (i % 5) / 8.0);
    two.y.push_back(1 + (i * 7) % two.classes);
  }
  two.alpha = {0.5, -0.25, 0, 1};
  two.beta = {0, 1, 0.5, -0.25, -1, 0.75, 1.5, 0};
  check_clglm_rows("cat glm rows 19x2", two);

  // Very negative logits, 4001 rows: every exp(l) would underflow, and
  // after the shift by the row's max e^-720 is subnormal and the other two
  // classes are exactly 0, including for outcomes in those classes.
  ClglmRows under = base;
  under.rows = 4001;
  under.x.resize((size_t)under.rows);
  under.w.resize((size_t)under.rows);
  under.y.clear();
  for (int i = 0; i < under.rows; ++i) under.y.push_back(1 + (i * 7) % 4);
  under.alpha = {-1000, -1720, -1800, -2100};
  under.beta = {0, 0.5, -0.5, 1};
  check_clglm_rows("cat glm rows underflow", under);

  // A NaN, then a +inf and a -inf, incoming adjoint in the 4003 rows.
  ClglmRows seeds = base;
  seeds.w[7] = nan;
  check_clglm_rows("cat glm rows nan seed", seeds);
  seeds = base;
  seeds.w[10] = inf;
  check_clglm_rows("cat glm rows inf seed", seeds);
  seeds.w[4001] = -inf;
  check_clglm_rows("cat glm rows +-inf seeds", seeds);

  // Overflow, 21 rows: x = +-1e300 times beta = 1e10 is +-inf for the last
  // class, the other logits stay finite. With an outcome in the last class
  // a +inf row's term is 0, else -inf; a -inf logit has probability 0.
  ClglmRows over;
  over.rows = 21;
  over.classes = 4;
  for (int i = 0; i < over.rows; ++i) {
    over.x.push_back(i == 3 || i == 8 ? 1e300
                     : i == 12        ? -1e300
                                      : 0.25 + i / 64.0);
    over.w.push_back(1.0 + (i % 3) / 4.0);
    over.y.push_back(i == 3 ? 4 : 1 + (i * 5) % 4);
  }
  over.alpha = {0, -0.5, 0.25, -1};
  over.beta = {0, 1, 2, 1e10};
  check_clglm_rows("cat glm rows overflow", over);
  // The same rows with infinite incoming adjoints: on a row whose
  // probabilities are exactly 0 and 1, an infinity times e_y - p = 0 is NaN.
  ClglmRows over_seeds = over;
  over_seeds.w[3] = inf;
  over_seeds.w[5] = -inf;
  check_clglm_rows("cat glm rows overflow inf seeds", over_seeds);

  // +-inf intercepts, 18 rows: two classes tie at +inf and share the
  // probability, a third is -inf. Every outcome is a +inf class, so every
  // term is log(1/2).
  ClglmRows inf_alpha;
  inf_alpha.rows = 18;
  inf_alpha.classes = 4;
  for (int i = 0; i < inf_alpha.rows; ++i) {
    inf_alpha.x.push_back((i - 9) / 8.0);
    inf_alpha.w.push_back(1.0 - (i % 4) / 8.0);
    inf_alpha.y.push_back(3 + i % 2);
  }
  inf_alpha.alpha = {-inf, 0, inf, inf};
  inf_alpha.beta = {1, -2, 0.5, 3};
  check_clglm_rows("cat glm rows inf alpha", inf_alpha);
}

void check_concurrent_lgamma_factorial() {
  if (!thread_safe_build()) return;
  std::vector<int> y;
  y.reserve(1024);
  for (int i = 0; i < 512; ++i) y.push_back(i);        // in-table [0, 511]
  for (int i = 0; i < 16; ++i) y.push_back(1000 + i);  // out-of-table (>= 512)
  const FusedGlmOutcomeData ref_p = fused_glm_outcome_data(
      GlmFamily::PoissonLog, y.data(), (int64_t)y.size());
  const FusedGlmOutcomeData ref_nb = fused_glm_outcome_data(
      GlmFamily::NegBinomial2Log, y.data(), (int64_t)y.size());
  const double ref_out = block_math::lgamma_factorial(1000);
  const double ref_in = block_math::lgamma_factorial(42);

  constexpr int kThreads = 8;
  constexpr int kIters = 16;
  std::vector<uint8_t> ok((size_t)kThreads, 1);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      for (int it = 0; it < kIters; ++it) {
        const FusedGlmOutcomeData p = fused_glm_outcome_data(
            GlmFamily::PoissonLog, y.data(), (int64_t)y.size());
        const FusedGlmOutcomeData nb = fused_glm_outcome_data(
            GlmFamily::NegBinomial2Log, y.data(), (int64_t)y.size());
        const double out_v = block_math::lgamma_factorial(1000);
        const double in_v = block_math::lgamma_factorial(42);
        if (!same_bits(p.lgamma_y_sum, ref_p.lgamma_y_sum) ||
            !same_bits(nb.lgamma_y_sum, ref_nb.lgamma_y_sum) ||
            !same_bits(out_v, ref_out) || !same_bits(in_v, ref_in)) {
          ok[(size_t)t] = 0;
          return;
        }
      }
    });
  }
  for (std::thread& th : threads) th.join();
  for (int t = 0; t < kThreads; ++t)
    expect_true("concurrent lgamma_factorial thread " + std::to_string(t),
                ok[(size_t)t] != 0);
}

void check_bernoulli_fused_tightening() {
  // Exercises single-pass fused Bernoulli-logit GLM (K=1..8, no gathers, no a)
  // for both P==1 and P>1, keep_d==false (data X/y, scalar/data base) and
  // keep_d==true (param base_vec / X), plus |yt| > 20 and non-finite fallback.
  for (int64_t chunks : {int64_t{1}, int64_t{3}}) {
    ChunkScope force(ChunkLayer::Row, chunks);
    chunked = chunks > 1;
    for (int64_t K : {int64_t{1}, int64_t{2}, int64_t{3}, int64_t{4},
                      int64_t{5}, int64_t{6}, int64_t{7}, int64_t{8}}) {
      for (int64_t N : {int64_t{1}, int64_t{7}, int64_t{255}, int64_t{256},
                        int64_t{257}, int64_t{513}, int64_t{1000}}) {
        for (int base_vec = 0; base_vec <= 1; ++base_vec) {
          Case c = base_case("bern_fused P" + std::to_string(chunks) + " K" +
                                 std::to_string(K) + " N" + std::to_string(N) +
                                 (base_vec ? " bv" : " bs"),
                             GlmFamily::BernoulliLogit);
          c.gathers = 0;
          c.has_a = false;
          c.K = K;
          c.N = N;
          c.base_vec = base_vec != 0;
          check(c);
        }
      }
      // keep_d == true cases (active base_vec / active X).
      {
        Case c = base_case("bern_fused P" + std::to_string(chunks) + " K" +
                               std::to_string(K) + " active_base",
                           GlmFamily::BernoulliLogit);
        c.gathers = 0;
        c.has_a = false;
        c.K = K;
        c.N = 513;
        c.base_vec = true;
        c.base_param = true;
        check(c);
      }
      // Large |yt| > 20 fallback to stan_element.
      {
        Case c = base_case("bern_fused P" + std::to_string(chunks) + " K" +
                               std::to_string(K) + " large_yt",
                           GlmFamily::BernoulliLogit);
        c.gathers = 0;
        c.has_a = false;
        c.K = K;
        c.N = 263;
        c.base_vec = false;
        c.scale = 15.0;
        check(c);
      }
    }
    chunked = false;
  }
}

void check_bernoulli_bounded_scatter() {
  // Exercises the 4-lane uncompensated scatter for BernoulliLogit (!Z,
  // unsorted J, N > kPlainSumMax * G) including odd tail (N % 4 != 0),
  // boundary G == kScatterLaneSlotsMax, and fallback G == kScatterLaneSlotsMax
  // + 1.
  struct Shape {
    int64_t G;
    int64_t N;
  };
  for (const Shape sh :
       {Shape{50, 2000}, Shape{50, 2003},
        Shape{kScatterLaneSlotsMax, kScatterLaneSlotsMax * 33},
        Shape{kScatterLaneSlotsMax + 1, (kScatterLaneSlotsMax + 1) * 33}}) {
    Case c = base_case(
        "bern_scatter G" + std::to_string(sh.G) + " N" + std::to_string(sh.N),
        GlmFamily::BernoulliLogit);
    c.gathers = 1;
    c.has_a = false;
    c.base_vec = false;
    c.base_param = false;
    c.z1 = kNoZ;
    c.sorted_j = false;
    c.G1 = sh.G;
    c.N = sh.N;
    c.K = 5;
    check(c);
  }
  // Cancelling Bernoulli residuals on valid interior logits: each group gets
  // +0.5 and -0.5 cancelling around 98 residuals near 2^-55. Uncompensated
  // summation loses the entire gradient (returns 0).
  {
    const int64_t N = 400, G = 2, K = 1;
    Case c = base_case("bern_scatter cancelling residuals",
                       GlmFamily::BernoulliLogit);
    c.gathers = 1;
    c.has_a = false;
    c.base_vec = false;
    c.base_param = false;
    c.z1 = kNoZ;
    c.sorted_j = false;
    c.G1 = G;
    c.N = N;
    c.K = K;
    Values v = values_of(c);
    v.base = {0.0};
    v.beta = {1.0};
    v.r1 = {0.0, 0.0};
    const double logit_hi = 55.0 * std::log(2.0);
    for (int64_t n = 0; n < N; ++n) {
      v.J1[(size_t)n] = static_cast<int>(n % G);
      v.X[(size_t)n] = (n < 4 || n >= 396) ? 0.0 : logit_hi;
      v.y_int[(size_t)n] = n >= 396 ? 0 : 1;
    }
    const Built u = build(c, v);
    const Built f = build_fused(c, v);
    const Run ru = run(u.g, u, v);
    const Run rf = run(f.g, f, v);
    const int64_t ur = param_offset(u.g, u.r1);
    const int64_t fr = param_offset(f.g, f.r1);
    expect_true("bern_scatter cancelling: non-zero ref",
                std::fabs(ru.grad[(size_t)ur]) > 1e-15 &&
                    std::fabs(ru.grad[(size_t)(ur + 1)]) > 1e-15);
    for (int64_t j = 0; j < G; ++j) {
      const double got = rf.grad[(size_t)(fr + j)];
      const double want = ru.grad[(size_t)(ur + j)];
      expect_true("bern_scatter cancelling g" + std::to_string(j),
                  std::fabs(got - want) <= 1e-3 * std::fabs(want));
    }
  }
  // Direct CSR fused_glm_bwd checks for (1) existing adj[j] cancellation with
  // accumulated residual and (2) cold replay scaling large d[n] by small w.
  {
    const Kernel* k = find_kernel(OP_FUSED_GLM_GATHER);
    expect_true("bern_scatter kernel present", k != nullptr);
    const int64_t N = 100, G = 2, K = 1;
    std::vector<int32_t> J((size_t)N);
    for (int64_t n = 0; n < N; ++n) J[(size_t)n] = static_cast<int32_t>(n % G);
    std::vector<int32_t> idata(J.begin(), J.end());
    for (int64_t n = 0; n < N; ++n) idata.push_back(1);
    idata.push_back((int32_t)N);
    idata.push_back((int32_t)K);
    idata.push_back(0);
    const int32_t n_glm_idata = static_cast<int32_t>(N + 3);
    const int32_t glm_variant = DensityMode{0x02u, false, false}.byte();
    idata.push_back(static_cast<int32_t>(GlmFamily::BernoulliLogit));
    idata.push_back(1);  // n_gathers
    idata.push_back(kFusedGlmBaseData | kFusedGlmOutcomesValid);
    idata.push_back(n_glm_idata);
    idata.push_back(glm_variant);
    for (int r = 0; r < kFusedGlmRoles; ++r) {
      if (r == kRoleR1) {
        idata.push_back(3);
        idata.push_back(0);
        idata.push_back((int32_t)G);
      } else {
        idata.push_back(-1);
        idata.push_back(0);
        idata.push_back(0);
      }
    }
    FusedGlmOutcomeData od;
    od.groups[0] = build_fused_glm_group_index(J.data(), N, G);
    std::vector<double> X((size_t)N, 0.0), beta((size_t)K, 0.0),
        base = {0.0}, r1((size_t)G, 0.0);
    const KernelShape shape{
        OP_FUSED_GLM_GATHER,   0,  0, 4, {N, K, 1, G}, 1, idata.data(),
        (int64_t)idata.size(), &od};
    std::vector<double> scratch((size_t)k->scratch_size(shape), 0.0);
    double out_val = 0.0;
    KernelCtx ctx{};
    ctx.scratch = scratch.data();
    ctx.idata = idata.data();
    ctx.n_idata = (int64_t)idata.size();
    ctx.udata = &od;
    ctx.n_in = 4;
    ctx.in[0] = {X.data(), N};
    ctx.in[1] = {beta.data(), K};
    ctx.in[2] = {base.data(), 1};
    ctx.in[3] = {r1.data(), G};
    ctx.out = {&out_val, 1};
    // Valid bit: 1 | 8 (keep_d = true).
    scratch[(size_t)(N + K + 1)] = 9.0;
    // Case 1: existing adj[0] = -1 cancels +1.0 leaving 0x1p-54.
    std::fill_n(scratch.data(), N, 0.0);
    scratch[0] = 1.0;
    scratch[2] = 0x1p-54;
    double adj_r1[2] = {-1.0, 0.0};
    ctx.in_adj[3] = {adj_r1, G};
    ctx.out_adj = 1.0;
    k->backward(ctx);
    expect_true("bern_scatter carries existing adj[0] cancellation",
                adj_r1[0] == 0x1p-54 && adj_r1[1] == 0.0);
    // Case 2: unscaled d[n] = 1e307 overflows, scaled w = 0.01 is finite.
    std::fill_n(scratch.data(), N, 1e307);
    adj_r1[0] = 0.0;
    adj_r1[1] = 0.0;
    ctx.out_adj = 0.01;
    k->backward(ctx);
    const double want_scaled = (double)(N / G) * (0.01 * 1e307);
    expect_true("bern_scatter cold replay scales w * d[n]",
                std::isfinite(adj_r1[0]) && std::isfinite(adj_r1[1]) &&
                    std::fabs(adj_r1[0] - want_scaled) <= 1e-12 * want_scaled &&
                    std::fabs(adj_r1[1] - want_scaled) <= 1e-12 * want_scaled);
  }
}

void check_negbin_subnormal_tail() {
  const Kernel* k = find_kernel(OP_FUSED_GLM_GATHER);
  expect_true("negbin subnormal tail kernel present", k != nullptr);
  const int64_t N = 4, K = 1;
  std::vector<int32_t> idata;
  for (int i = 0; i < N; ++i) idata.push_back(0);  // y = 0
  idata.push_back((int32_t)N);
  idata.push_back((int32_t)K);
  idata.push_back(0);  // offset
  const int32_t n_glm_idata = static_cast<int32_t>(N + 3);
  const int32_t glm_variant = DensityMode{0x0fu, false, false}.byte();
  idata.push_back(static_cast<int32_t>(GlmFamily::NegBinomial2Log));
  idata.push_back(0);  // n_gathers
  idata.push_back(kFusedGlmOutcomesValid);
  idata.push_back(n_glm_idata);
  idata.push_back(glm_variant);
  for (int r = 0; r < kFusedGlmRoles; ++r) {
    if (r == kRoleAux) {
      idata.push_back(3);
      idata.push_back(0);
      idata.push_back(1);
    } else {
      idata.push_back(-1);
      idata.push_back(0);
      idata.push_back(0);
    }
  }
  const int32_t y_arr[4] = {0, 0, 0, 0};
  FusedGlmOutcomeData od =
      fused_glm_outcome_data(GlmFamily::NegBinomial2Log, y_arr, N);
  // Check predictor gradients (X, beta, base) for subnormal phi = 1e-310
  // (where 1/(exp(th)+phi) and 1/phi overflow; digamma(1e-310) is -inf so
  // phi's own partial matches Stan Math), plus finite adj_phi at 1e-305.
  for (const auto& tc : std::vector<std::pair<double, double>>{
           {-740.0, 1e-310}, {-713.0, 1e-310}, {-740.0, 1e-305}}) {
    const double th = tc.first;
    const double phi_val = tc.second;
    std::vector<double> X = {1.0, 2.0, 1.5, 0.5};
    std::vector<double> beta = {0.0};
    std::vector<double> base = {th};
    std::vector<double> phi = {phi_val};
    const KernelShape shape{
        OP_FUSED_GLM_GATHER,   0,  0, 4, {N, K, 1, 1}, 0, idata.data(),
        (int64_t)idata.size(), &od};
    std::vector<double> scratch((size_t)k->scratch_size(shape), 0.0);
    double out_val = 0.0;
    double adj_x[4] = {}, adj_b[1] = {}, adj_base[1] = {}, adj_phi[1] = {};
    KernelCtx ctx{};
    ctx.scratch = scratch.data();
    ctx.idata = idata.data();
    ctx.n_idata = (int64_t)idata.size();
    ctx.udata = &od;
    ctx.n_in = 4;
    ctx.in[0] = {X.data(), N};
    ctx.in[1] = {beta.data(), K};
    ctx.in[2] = {base.data(), 1};
    ctx.in[3] = {phi.data(), 1};
    ctx.in_adj[0] = {adj_x, N};
    ctx.in_adj[1] = {adj_b, K};
    ctx.in_adj[2] = {adj_base, 1};
    ctx.in_adj[3] = {adj_phi, 1};
    ctx.out = {&out_val, 1};
    ctx.out_adj = 1.0;
    k->forward(ctx);
    k->backward(ctx);
    const std::string tag = "negbin subnormal th=" + std::to_string((int)th) +
                            " phi=" + std::to_string(phi_val) + " ";
    expect_true(tag + "finite lp", std::isfinite(out_val));
    expect_true(tag + "finite beta/base grad",
                std::isfinite(adj_b[0]) && std::isfinite(adj_base[0]));
    if (std::isfinite(1.0 / phi_val))
      expect_true(tag + "finite phi grad", std::isfinite(adj_phi[0]));
    expect_true(tag + "finite X grad",
                std::isfinite(adj_x[0]) && std::isfinite(adj_x[1]) &&
                    std::isfinite(adj_x[2]) && std::isfinite(adj_x[3]));
  }
}

void check_negbin_large_y_exact() {
  const Kernel* k = find_kernel(OP_FUSED_GLM_GATHER);
  expect_true("negbin large-y kernel present", k != nullptr);
  const int64_t N = 4, K = 1;
  const int32_t y_rep[4] = {10000000, 10000000, 12000000, 12000000};
  const int32_t y_uniq[4] = {10000000, 10000001, 10000002, 10000003};
  const auto run_case = [&](const int32_t* y_arr, bool expect_distinct,
                            double th, const std::string& tag) {
    std::vector<int32_t> idata(y_arr, y_arr + N);
    idata.push_back((int32_t)N);
    idata.push_back((int32_t)K);
    idata.push_back(0);
    const int32_t n_glm_idata = static_cast<int32_t>(N + 3);
    const int32_t glm_variant = DensityMode{0x07u, false, false}.byte();
    idata.push_back(static_cast<int32_t>(GlmFamily::NegBinomial2Log));
    idata.push_back(0);
    idata.push_back(kFusedGlmOutcomesValid);
    idata.push_back(n_glm_idata);
    idata.push_back(glm_variant);
    for (int r = 0; r < kFusedGlmRoles; ++r) {
      if (r == kRoleAux) {
        idata.push_back(3);
        idata.push_back(0);
        idata.push_back(1);
      } else {
        idata.push_back(-1);
        idata.push_back(0);
        idata.push_back(0);
      }
    }
    FusedGlmOutcomeData od =
        fused_glm_outcome_data(GlmFamily::NegBinomial2Log, y_arr, N);
    expect_true(tag + " distinct expectation",
                (!od.distinct.empty()) == expect_distinct);
    expect_true(tag + " max_y > 1000", od.max_y > 1000);
    const double phi_val = 0.5;
    std::vector<double> X = {1.0, -0.5, 0.75, -1.25};
    std::vector<double> beta = {0.0};
    std::vector<double> base = {th};
    std::vector<double> phi = {phi_val};
    const KernelShape shape{
        OP_FUSED_GLM_GATHER,   0,  0, 4, {N, K, 1, 1}, 0, idata.data(),
        (int64_t)idata.size(), &od};
    std::vector<double> scratch((size_t)k->scratch_size(shape), 0.0);
    double out_val = 0.0, adj_x[4] = {}, adj_b[1] = {}, adj_base[1] = {};
    KernelCtx ctx{};
    ctx.scratch = scratch.data();
    ctx.idata = idata.data();
    ctx.n_idata = (int64_t)idata.size();
    ctx.udata = &od;
    ctx.n_in = 4;
    ctx.in[0] = {X.data(), N};
    ctx.in[1] = {beta.data(), K};
    ctx.in[2] = {base.data(), 1};
    ctx.in[3] = {phi.data(), 1};
    ctx.in_adj[0] = {adj_x, N};
    ctx.in_adj[1] = {adj_b, K};
    ctx.in_adj[2] = {adj_base, 1};
    ctx.out = {&out_val, 1};
    ctx.out_adj = 1.0;
    k->forward(ctx);
    k->backward(ctx);
    expect_true(tag + " finite grads",
                std::isfinite(adj_b[0]) && std::isfinite(adj_base[0]));
    const double e = std::exp(th);
    const double ep = e + phi_val;
    const double lph = std::log(phi_val);
    const double u = std::exp(-std::fabs(th - lph));
    const double pmu = (th < lph ? u : 1.0) * (1.0 / (1.0 + u));
    double want_b = 0.0, want_base = 0.0, pmu_b = 0.0;
    for (int i = 0; i < N; ++i) {
      const double yd = (double)y_arr[i];
      const double yp = yd + phi_val;
      const double eyp = e * yp;
      const double di = (std::isfinite(eyp) && std::isfinite(ep))
                            ? (yd - eyp / ep)
                            : (yd - yp * (e / ep));
      want_b += X[i] * di;
      want_base += di;
      pmu_b += X[i] * (yd - yp * pmu);
    }
    expect_true(tag + " exact beta grad", adj_b[0] == want_b);
    expect_true(tag + " exact base grad", adj_base[0] == want_base);
    if (th < 100.0)
      expect_true(tag + " exact differs from pmu", want_b != pmu_b);
  };
  run_case(y_rep, true, 16.1234567, "negbin large-y repeated");
  run_case(y_rep, true, 700.0, "negbin large-y repeated th=700 overflow");
  run_case(y_uniq, false, 16.1234567, "negbin large-y unique");
}

void check_propto_nonfinite_x() {
  // All-data propto=true GLMs must reject non-finite X in both the direct
  // unfused kernel and the fused GLM gather kernel across Bernoulli, Poisson,
  // and Normal.
  for (GlmFamily fam : {GlmFamily::BernoulliLogit, GlmFamily::PoissonLog,
                        GlmFamily::NormalId}) {
    for (double bad_x : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
      const int64_t N = 4, K = 2;
      std::vector<double> X(static_cast<size_t>(N * K), 0.25);
      X[1] = bad_x;
      std::vector<double> beta(static_cast<size_t>(K), 0.1);
      std::vector<double> alpha(static_cast<size_t>(N), 0.0);
      std::vector<double> y_real(static_cast<size_t>(N), 0.5);
      std::vector<double> sigma{1.0};
      std::vector<int> y_int(static_cast<size_t>(N), 1);

      // Direct unfused kernel.
      {
        const uint16_t code = opcode_of(fam);
        const Kernel* k = find_kernel(code);
        expect_true("direct kernel exists", k != nullptr);
        std::vector<int> dir_idata;
        if (fam != GlmFamily::NormalId)
          dir_idata.insert(dir_idata.end(), y_int.begin(), y_int.end());
        dir_idata.push_back(static_cast<int>(N));
        dir_idata.push_back(static_cast<int>(K));
        dir_idata.push_back(0);
        double lp = 0.0;
        KernelCtx ctx{};
        ctx.variant = DensityMode{0, false, true}.byte();
        ctx.out = {&lp, 1};
        ctx.out_adj = 1.0;
        ctx.idata = dir_idata.data();
        ctx.n_idata = static_cast<int64_t>(dir_idata.size());
        if (fam == GlmFamily::NormalId) {
          ctx.n_in = 5;
          ctx.in[0] = {y_real.data(), N};
          ctx.in[1] = {X.data(), N * K};
          ctx.in[2] = {alpha.data(), N};
          ctx.in[3] = {beta.data(), K};
          ctx.in[4] = {sigma.data(), 1};
        } else {
          ctx.n_in = 3;
          ctx.in[0] = {X.data(), N * K};
          ctx.in[1] = {alpha.data(), N};
          ctx.in[2] = {beta.data(), K};
        }
        bool threw = false;
        try {
          k->forward(ctx);
        } catch (const std::exception&) {
          threw = true;
        }
        expect_true(std::string(glm_family_name(fam)) +
                        " direct propto rejects nonfinite X",
                    threw);
      }

      // Fused GLM kernel.
      {
        const Kernel* k = find_kernel(OP_FUSED_GLM_GATHER);
        expect_true("fused kernel exists", k != nullptr);
        std::vector<int> idata;
        int32_t n_glm_idata = 0;
        if (fam == GlmFamily::NormalId) {
          idata.push_back(static_cast<int32_t>(N));
          idata.push_back(static_cast<int32_t>(K));
          idata.push_back(0);
          n_glm_idata = 3;
        } else {
          idata.insert(idata.end(), y_int.begin(), y_int.end());
          idata.push_back(static_cast<int32_t>(N));
          idata.push_back(static_cast<int32_t>(K));
          idata.push_back(0);
          n_glm_idata = static_cast<int32_t>(N + 3);
        }
        const int32_t glm_variant = DensityMode{0, false, true}.byte();
        idata.push_back(static_cast<int32_t>(fam));
        idata.push_back(0);  // n_gathers
        idata.push_back(0);  // flags
        idata.push_back(n_glm_idata);
        idata.push_back(glm_variant);
        for (int r = 0; r < kFusedGlmRoles; ++r) {
          if (fam == GlmFamily::NormalId && r == kRoleAux) {
            idata.push_back(3);
            idata.push_back(0);
            idata.push_back(1);
          } else if (fam == GlmFamily::NormalId && r == kRoleY) {
            idata.push_back(4);
            idata.push_back(0);
            idata.push_back(static_cast<int32_t>(N));
          } else {
            idata.push_back(-1);
            idata.push_back(0);
            idata.push_back(0);
          }
        }
        const KernelShape shape{OP_FUSED_GLM_GATHER,
                                0,
                                0,
                                fam == GlmFamily::NormalId ? 5 : 3,
                                {N, K, N, 1},
                                0,
                                idata.data(),
                                static_cast<int64_t>(idata.size()),
                                nullptr};
        std::vector<double> scratch(
            static_cast<size_t>(std::max<int64_t>(1, k->scratch_size(shape))),
            0.0);
        double lp = 0.0;
        KernelCtx ctx{};
        ctx.variant = glm_variant;
        ctx.scratch = scratch.data();
        ctx.idata = idata.data();
        ctx.n_idata = static_cast<int64_t>(idata.size());
        ctx.out = {&lp, 1};
        ctx.out_adj = 1.0;
        ctx.n_in = fam == GlmFamily::NormalId ? 5 : 3;
        ctx.in[0] = {X.data(), N * K};
        ctx.in[1] = {beta.data(), K};
        ctx.in[2] = {alpha.data(), N};
        if (fam == GlmFamily::NormalId) {
          ctx.in[3] = {sigma.data(), 1};
          ctx.in[4] = {y_real.data(), N};
        }
        bool threw = false;
        try {
          k->forward(ctx);
        } catch (const std::exception&) {
          threw = true;
        }
        expect_true(std::string(glm_family_name(fam)) +
                        " fused propto rejects nonfinite X",
                    threw);
      }
    }
  }
}

}  // namespace

void check_mixed_static_and_dyn() {
  using namespace irglm;
  IrCase c;
  c.fam = GlmFamily::NormalId;
  c.gathers = 1;
  c.name = "stanlir normal_id mixed static+dyn";
  GlmFn f = build_glm_fn(c);
  // Prepend an unrelated dynamic allocation so has_dyn_types(f.m, f.fn) is
  // true while the static GLM site remains fusible.
  {
    ir::Builder b(f.m);
    const ir::RegionId root = f.m.functions[f.fn].body;
    const size_t before = f.m.region(root).ops.size();
    b.set_region(root);
    const ir::ValueId buf =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, ir::DynInitKind::Zero);
    (void)b.dyn_store(buf, {b.constant_i32(0)}, b.constant(0.0));
    auto& ops = f.m.region(root).ops;
    std::rotate(ops.begin(), ops.begin() + (ptrdiff_t)before, ops.end());
  }
  expect_true(c.name + ": has dyn types", ir::has_dyn_types(f.m, f.fn));
  const IrRun ref = run_ir(program_of(f), f.x, false);
  expect_true(c.name + ": fused static site",
              pass_fuse_glm_gather(f.m, f.fn, FuseGlmOptions{}) == 1);
  expect_true(c.name + ": fused kernel present",
              count_sites(f, OP_FUSED_GLM_GATHER) == 1);
  const IrRun got = run_ir(program_of(f), f.x, false);
  expect_close(c.name, got, ref, (double)c.N);
}

int main() {
  family_matrix(GlmFamily::BernoulliLogit);
  family_matrix(GlmFamily::PoissonLog);
  family_matrix(GlmFamily::NormalId);
  family_matrix(GlmFamily::NegBinomial2Log);
  for (GlmFamily fam : {GlmFamily::BernoulliLogit, GlmFamily::PoissonLog,
                        GlmFamily::NormalId, GlmFamily::NegBinomial2Log})
    sorted_cases(fam);
  check_chunked();
  check_bernoulli_fused_tightening();
  check_bernoulli_bounded_scatter();
  check_negbin_subnormal_tail();
  check_negbin_large_y_exact();
  check_team_bits();
  check_concurrent_lgamma_factorial();
  check_env();
  check_stanlir_pass();
  check_mixed_static_and_dyn();
  irglm::check_vectorize_then_fuse();
  check_linear_density_lift();
  check_rating_scale_models();
  check_elementwise_categorical_glm_long_sums();
  check_elementwise_categorical_glm_rows();
  check_propto_nonfinite_x();
  std::printf("%d cases\n", cases_run);
  print_ulp_stats();
  return finish("test_stanlir_fuse_glm");
}
