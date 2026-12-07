// fuse_glm_gather, OP_FUSED_GLM_GATHER, build_fused_glm_stanlir_program and
// vectorize_stanlir_loops.
//
// Each case builds the graph that lowering produces for a brms GLM (ADD,
// GATHER and MUL ops for alpha, then the GLM op) and compares three
// evaluations of it:
//   - the unfused graph, whose GLM op is Stan Math's own function;
//   - the same graph after fuse_glm_gather;
//   - the StanLIR program of the same site, on the interpreter.
// The fused kernel and the StanLIR loop add their terms in other orders than
// Stan Math, so the log density is compared with the default tier's bound,
// 20 * 2^-53 * S with S the sum of the absolute values of the terms, and
// gradients relative to the largest gradient entry. Rejections must carry
// the same message as the unfused op. vectorize_stanlir_loops must leave
// the log density unchanged bit for bit.
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/density_layout.hpp>
#include <stanli/graph.hpp>
#include <stanli/stanlir_fuse_glm.hpp>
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

// The values of every argument, shared by the graph and the StanLIR program.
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
    v.J1.push_back(c.identity1 ? (int)n : (int)((n * 5 + n / 3) % c.G1));
    v.J2.push_back((int)((n * 3 + 1) % c.G2));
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

// ---- the unfused graph
// -------------------------------------------------------
struct Built {
  Graph g;
  int X = -1, beta = -1, base = -1, a = -1, r1 = -1, Z1 = -1, r2 = -1, Z2 = -1,
      aux = -1, y = -1, alpha = -1, lp = -1;
};

Built build(const Case& c, const Values& v, bool extra_use = false) {
  Built b;
  Graph& g = b.g;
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
  int result = b.lp;
  if (extra_use) {
    // Another reader of alpha: the chain is no longer private.
    const int s = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {alpha}, s);
    result = g.add_slot(1, false);
    g.add_op(OP_ADD, {b.lp, s}, result);
  }
  g.result_slot = result;
  return b;
}

struct Run {
  double lp = 0;
  std::vector<double> grad;  // indexed like Executor::params_data
  std::string error;
  std::vector<double> param_values;
};

void fill(Executor& ex, int slot, const std::vector<double>& v) {
  if (slot < 0 || v.empty()) return;
  std::copy(v.begin(), v.end(), ex.value_ptr(slot));
}

void fill_all(Executor& ex, const Built& b, const Values& v) {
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

Run run(Graph g, const Built& b, const Values& v) {
  Run out;
  Executor ex(std::move(g));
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

int count(const Graph& g, uint16_t opcode) {
  int k = 0;
  for (const Op& op : g.ops) k += op.opcode == opcode;
  return k;
}

// The parameter offset of a slot in Executor::params_data.
int64_t param_offset(const Graph& g, int slot) {
  Executor ex(g);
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

// The program's inputs, in its order, and the graph slot of each.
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

// The program's adjoints rearranged like the executor's gradient.
std::vector<double> as_gradient(const Case& c, const Values& v, const Built& b,
                                const Graph& g, const std::vector<double>& adj,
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
  Built fused = build(c, v);
  FuseGlmOptions on;
  const int replaced = fuse_glm_gather(fused.g, {}, on);
  expect_true(c.name + ": one site fused", replaced == 1);
  expect_true(c.name + ": GLM and chain replaced",
              count(fused.g, opcode_of(c.fam)) == 0 &&
                  count(fused.g, OP_GATHER) == 0 &&
                  count(fused.g, OP_MUL) == 0 &&
                  count(fused.g, OP_FUSED_GLM_GATHER) == 1);
  const Graph plain_graph = plain.g;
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
    Executor pe(plain_graph), fe(fused.g);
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
  if (c.fam == GlmFamily::NormalId || c.fam == GlmFamily::NegBinomial2Log)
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
      as_gradient(c, v, plain, plain_graph, ir.adj, (int64_t)a.grad.size());
  expect_grad(c.name + ": StanLIR", g, a.grad);
}

// Central differences of the fused graph's log density.
void check_fd(const Case& c) {
  const Values v = values_of(c);
  Built fused = build(c, v);
  fuse_glm_gather(fused.g, {}, FuseGlmOptions{});
  Executor ex(fused.g);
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

void check_declines() {
  {
    // alpha read by another op: the chain stays, the GLM is fused alone.
    const Case c = base_case("shared alpha", GlmFamily::BernoulliLogit);
    const Values v = values_of(c);
    Built plain = build(c, v, true);
    Built fused = build(c, v, true);
    const int n = fuse_glm_gather(fused.g, {}, FuseGlmOptions{});
    expect_true("shared alpha: fused without the chain",
                n == 1 && count(fused.g, OP_GATHER) == 1 &&
                    count(fused.g, OP_MUL) == 1);
    const Run a = run(std::move(plain.g), plain, v);
    const Run f = run(std::move(fused.g), fused, v);
    expect_lp("shared alpha lp", f.lp, a.lp, term_scale(c, v) + 1e3);
    expect_grad("shared alpha", f.grad, a.grad);
  }
  {
    // An elementwise GLM is not a sum: declined.
    Case c = base_case("elementwise", GlmFamily::PoissonLog);
    const Values v = values_of(c);
    Built b = build(c, v);
    for (Op& op : b.g.ops)
      if (op.opcode == OP_POISSON_LOG_GLM_LPMF)
        op.variant = elementwise_density(op.variant);
    expect_true("elementwise declined",
                fuse_glm_gather(b.g, {}, FuseGlmOptions{}) == 0);
  }
  {
    // N = 0 and K = 0: declined.
    for (int which = 0; which < 2; ++which) {
      Graph g;
      const int64_t N = which == 0 ? 0 : 5, K = which == 0 ? 2 : 0;
      std::vector<int> idata(N, 1);
      append_glm_layout(idata, (int)N, (int)K, 0);
      const int X = g.add_slot(N * K, false), alpha = g.add_slot(1, true),
                beta = g.add_slot(K, true), lp = g.add_slot(1, false);
      g.add_op(OP_BERNOULLI_LOGIT_GLM_LPMF, {X, alpha, beta}, lp, idata);
      g.result_slot = lp;
      expect_true("empty design declined",
                  fuse_glm_gather(g, {}, FuseGlmOptions{}) == 0);
    }
  }
  {
    // Disabled by options: the graph is untouched.
    const Case c = base_case("disabled", GlmFamily::NormalId);
    const Values v = values_of(c);
    Built b = build(c, v);
    FuseGlmOptions off;
    off.enabled = false;
    const size_t ops = b.g.ops.size();
    expect_true("disabled: nothing fused",
                fuse_glm_gather(b.g, {}, off) == 0 && b.g.ops.size() == ops);
  }
}

// The environment switches. STANLI_STRICT is read in every build; the
// others need developer switches.
void check_env() {
  const Case c = base_case("env", GlmFamily::NegBinomial2Log);
  const Values v = values_of(c);
  {
    test_setenv("STANLI_STRICT", "1");
    Built b = build(c, v);
    expect_true("STANLI_STRICT turns fusion off",
                fuse_glm_gather(b.g, {}) == 0);
    test_unsetenv("STANLI_STRICT");
  }
  if (!skip_without_debug_switches("STANLI_DISABLE_FUSED_GLM")) {
    test_setenv("STANLI_DISABLE_FUSED_GLM", "1");
    Built plain = build(c, v);
    Built b = build(c, v);
    expect_true("STANLI_DISABLE_FUSED_GLM turns fusion off",
                fuse_glm_gather(b.g, {}) == 0);
    test_unsetenv("STANLI_DISABLE_FUSED_GLM");
    const Run x = run(std::move(plain.g), plain, v);
    const Run y = run(std::move(b.g), b, v);
    expect_true("disabled: 0 ULP", same_bits(x.lp, y.lp));
    bool same = x.grad.size() == y.grad.size();
    for (size_t i = 0; same && i < x.grad.size(); ++i)
      same = same_bits(x.grad[i], y.grad[i]);
    expect_true("disabled: gradient 0 ULP", same);
  }
  if (!skip_without_debug_switches("STANLI_FUSED_GLM_DIAG")) {
    test_setenv("STANLI_FUSED_GLM_DIAG", "1");
    Built b = build(c, v);
    expect_true("diagnostics: still fuses", fuse_glm_gather(b.g, {}) == 1);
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

}  // namespace

int main() {
  family_matrix(GlmFamily::BernoulliLogit);
  family_matrix(GlmFamily::PoissonLog);
  family_matrix(GlmFamily::NormalId);
  family_matrix(GlmFamily::NegBinomial2Log);
  check_declines();
  check_env();
  check_vectorize();
  std::printf("%d cases\n", cases_run);
  print_ulp_stats();
  return finish("test_stanlir_fuse_glm");
}
