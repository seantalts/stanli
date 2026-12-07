// Re-roll pass: unrolled scalar-loop regions collapse to vector ops with
// gradients preserved (up to summation order, 1e-12 rel).
#include "density_ops.hpp"
#include "env_helpers.hpp"
#include "graph_helpers.hpp"
#include <stanli/compile.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/graph.hpp>
#include <stanli/inplace.hpp>
#include <stanli/island.hpp>
#include <stanli/optable.hpp>
#include <stanli/partition.hpp>
#include <stanli/reroll.hpp>

#include "../runtime/src/reroll_profile.hpp"
#include "../runtime/src/reroll_plan.hpp"

#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <new>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static std::atomic<size_t> largest_request{0};

void* operator new(size_t n) {
  size_t seen = largest_request.load(std::memory_order_relaxed);
  while (n > seen && !largest_request.compare_exchange_weak(
                         seen, n, std::memory_order_relaxed)) {
  }
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

static int failures = 0;
static void expect(const char* what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what);
  }
}
static void expect_close(const char* what, double got, double want) {
  const double rel = std::abs(got - want) / std::max(std::abs(want), 1e-300);
  if (!(rel < 1e-12)) {
    ++failures;
    std::printf("FAIL %-24s got %.17g want %.17g rel %.2e\n", what, got, want,
                rel);
  }
}

using namespace stanli;
using stanli::testutil::Fills;
using stanli::testutil::reduce_into_result;

static double fill_at(int64_t i) { return 0.2 + 0.1 * (i % 3); }
static std::vector<double> run_grad(Graph g, const Fills& fills) {
  return testutil::run_grad(std::move(g), fills, fill_at);
}

// Identical visible operands do not make opaque programs identical. Each
// lane multiplies the same parameter by a different constant in its payload.
// Hoisting one lane would silently repeat its value and derivative six times.
static void test_opaque_payload_not_hoisted() {
  Graph g;
  Fills fills;
  const int x = g.add_slot(1, true);
  const int values = g.add_slot(6, false);
  fills.emplace_back(values, std::vector<double>(6, 0.));
  for (int lane = 0; lane < 6; ++lane) {
    auto p = std::make_shared<IslandProg>();
    p->n_regs = 3;
    p->ins = {{0, 1}};
    p->pool = {double(lane + 1)};
    p->code = {{Program::CONST, 1, 0}, {Program::MUL, 2, 0, 1}};
    p->out_regs = {2};
    expect("opaque adjoint generated", gen_adjoint(*p));
    p->native_adj = true;
    const int value = g.add_slot(1, false);
    const int op = g.add_op(OP_ISLAND, {x}, value);
    g.ops[op].udata = p.get();
    g.udata_pool.push_back(p);
    g.add_op(OP_SET_INDEX_INPLACE, {values, value}, values, {lane});
  }
  const int sum = g.add_slot(1, false);
  g.add_op(OP_SUM_VEC, {values}, sum);
  g.result_slot = sum;
  const auto expected = run_grad(g, fills);
  std::vector<int> terms;
  const auto result = reroll(g, fills, terms, {sum});
  expect("opaque region refused", result.regions == 0);
  const auto actual = run_grad(std::move(g), fills);
  expect_close("opaque independent value", actual[0], 21 * fill_at(0));
  expect_close("opaque independent gradient", actual[1], 21.);
  expect("opaque exact value and gradient", actual == expected);
}

// Scalar LPDF kernels all use density_fwd_v, so their re-roll eligibility is
// generated from the same list. Shapes with a distinct contract must remain
// fail-closed rather than inheriting the trait by looking density-like.
static void test_scalar_density_traits() {
#define EXPECT_REROLL_TRAIT(code, fn, arity, tier) \
  expect(#code " has scalar-density trait",        \
         has_op_trait(code, op_trait::kRerollDensity));
  STANLI_SCALAR_DENSITY_LIST(EXPECT_REROLL_TRAIT)
#undef EXPECT_REROLL_TRAIT
  expect("ordered density stays excluded",
         !has_op_trait(OP_ORDERED_LOGISTIC_LPMF, op_trait::kRerollDensity));
  expect("matrix density stays excluded",
         !has_op_trait(OP_MULTI_NORMAL_LPDF, op_trait::kRerollDensity));
  expect("unrelated opcode stays excluded",
         !has_op_trait(OP_EXPV, op_trait::kRerollDensity));
}

static void test_scalar_math_widenable_traits() {
#define EXPECT_UNARY_WIDENABLE(code, fn, value, delta, topology) \
  expect(#code " has widenable trait",                           \
         has_op_trait(code, op_trait::kRerollWidenable));
  STANLI_SCALAR_UNARY_LIST(EXPECT_UNARY_WIDENABLE)
#undef EXPECT_UNARY_WIDENABLE
#define EXPECT_BINARY_WIDENABLE(code, fn, name) \
  expect(#code " has widenable trait",          \
         has_op_trait(code, op_trait::kRerollWidenable));
  STANLI_SCALAR_BINARY_LIST(EXPECT_BINARY_WIDENABLE)
#undef EXPECT_BINARY_WIDENABLE
}

// radon shape: mu = vector intermediate written by an op; per lane
// {INDEX(mu,n); NORMAL(y_const_n, idx, sigma)}, lp -> target term.
// y consts deliberately share slots (dedup pool) between lanes 1 and 5.
static void test_radon_shape() {
  const int L = 8;
  Graph g;
  Fills fills;
  const int alpha = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  const int base = g.add_slot(L, false);
  g.add_op(OP_REP_VEC, {alpha}, base);  // makes base a written slot
  std::vector<int> yconst(L);
  for (int n = 0; n < L; ++n) {
    if (n == 5) {
      yconst[n] = yconst[1];
      continue;
    }  // dedup'd pool
    yconst[n] = g.add_slot(1, false);
    fills.emplace_back(yconst[n], std::vector<double>{0.25 * n - 1.0});
  }
  std::vector<int> terms;
  for (int n = 0; n < L; ++n) {
    const int idx = g.add_slot(1, false);
    g.add_op(OP_INDEX, {base}, idx, {n});
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(g, OP_NORMAL_LPDF,
                                                 {yconst[n], idx, sigma}, lp);
    g.ops[id].variant = 0x06;
    terms.push_back(lp);
  }
  // Reference BEFORE the pass (reduce terms via chained ADD_N).
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("radon regions==1", st.regions == 1);
  expect("radon term-density disposition", st.term_density == 1);
  expect("radon no other dispositions",
         st.packed_rows == 0 && st.element_density == 0 && st.term_widen == 0 &&
             st.element_store == 0);
  // 1 REP_VEC survives; 8 INDEX + 8 NORMAL collapse to 1 NORMAL.
  expect("radon ops==2", g.ops.size() == 2);
  expect("radon one term", tt.size() == 1);
  expect("radon vec y filled", f2.size() == fills.size() + 1);
  g.result_slot = tt[0];
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("radon sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("radon v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// arK shape: per lane {INDEX(beta,k), MUL, ADD} x K then NORMAL.
// beta INDEX ops are lane-invariant (same idata) -> hoisted once.
// MUL second args are per-lane consts (the lag values).
static void test_ark_shape() {
  const int L = 6, K = 2;
  Graph g;
  Fills fills;
  const int alpha = g.add_slot(1, true);
  const int beta = g.add_slot(K, true);
  const int sigma = g.add_slot(1, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<std::vector<int>> lag(K, std::vector<int>(L));
  std::vector<int> yobs(L);
  for (int l = 0; l < L; ++l) {
    for (int k = 0; k < K; ++k) lag[k][l] = cslot(0.3 * l + 0.1 * k);
    yobs[l] = cslot(0.5 * l - 0.7);
  }
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    int mu = alpha;
    for (int k = 0; k < K; ++k) {
      const int bk = g.add_slot(1, false);
      g.add_op(OP_INDEX, {beta}, bk, {k});
      const int prod = g.add_slot(1, false);
      g.add_op(OP_MUL, {bk, lag[k][l]}, prod);
      const int acc = g.add_slot(1, false);
      g.add_op(OP_ADD, {mu, prod}, acc);
      mu = acc;
    }
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(g, OP_NORMAL_LPDF,
                                                 {yobs[l], mu, sigma}, lp);
    g.ops[id].variant = 0x86;  // propto + mu,sigma active, like real arK
    terms.push_back(lp);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  RerollStats st = reroll(g, f2, tt, {});
  expect("ark regions==1", st.regions == 1);
  // 2 hoisted INDEX + 2 vec MUL + 2 vec ADD + 1 vec NORMAL = 7 ops.
  expect("ark ops==7", g.ops.size() == 7);
  expect("ark one term", tt.size() == 1);
  g.result_slot = tt[0];
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("ark sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("ark v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// (a) cross-lane dependence: lane l reads lane l-1's output (a recurrence
// on parameters). Must NOT vectorize.
static void test_bail_recurrence() {
  const int L = 6;
  Graph g;
  Fills fills;
  const int sigma = g.add_slot(1, true);
  int prev = g.add_slot(1, true);  // x0 param
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int nx = g.add_slot(1, false);
    g.add_op(OP_MUL, {prev, sigma}, nx);
    const int lp = g.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {nx, prev, sigma}, lp);
    g.ops[id].variant = 0x06;
    terms.push_back(lp);
    prev = nx;  // <- lane l+1 reads lane l's out
  }
  std::vector<int> tt = terms;
  const size_t before = g.ops.size();
  RerollStats st = reroll(g, fills, tt, {});
  expect("recurrence not rerolled", st.regions == 0);
  expect("recurrence ops unchanged", g.ops.size() == before);
  expect("recurrence names the varying slot",
         !st.declines.empty() &&
             st.declines[0].why == LaneDecline::kVaryingSlot &&
             st.declines[0].period == 2 && st.declines[0].op == 0);
}

// (b) density outs consumed inside their own lanes (gauss_mix shape): the
// elementwise-lp rule fuses the densities (variant bit 6), widens the
// consumer, and swaps the lane terms for one SUM_VEC.
static void test_gauss_mix_shape() {
  const int L = 6;
  Graph g;
  Fills fills;
  const int theta = g.add_slot(1, true);
  const int mu1 = g.add_slot(1, true);
  const int sig1 = g.add_slot(1, true);
  const int mu2 = g.add_slot(1, true);
  const int sig2 = g.add_slot(1, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int y = cslot(0.4 * l - 1.1);
    const int lp1 = g.add_slot(1, false);
    const int i1 =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu1, sig1}, lp1);
    g.ops[i1].variant = 0x06;
    const int lp2 = g.add_slot(1, false);
    const int i2 =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu2, sig2}, lp2);
    g.ops[i2].variant = 0x06;
    const int t = g.add_slot(1, false);
    g.add_op(OP_LOG_MIX, {theta, lp1, lp2}, t);
    terms.push_back(t);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("gmix regions==1", st.regions == 1);
  expect("gmix element-density dispositions", st.element_density == 2);
  expect("gmix term-widen disposition", st.term_widen == 1);
  // 2 elementwise NORMAL + 1 widened LOG_MIX + 1 SUM_VEC.
  expect("gmix ops==4", g.ops.size() == 4);
  expect("gmix one term", tt.size() == 1);
  expect("gmix elt variant", (g.ops[0].variant & 0x40) != 0);
  g.result_slot = tt[0];
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("gmix sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("gmix v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// A density whose variant byte is left at zero must mean the same thing in
// its summed form and in the elementwise form the reroll emits.
static void test_unset_variant_survives_elementwise_fusion() {
  const int L = 6;
  Graph g;
  Fills fills;
  const int theta = g.add_slot(1, true);
  const int mu1 = g.add_slot(1, true);
  const int sig1 = g.add_slot(1, true);
  const int mu2 = g.add_slot(1, true);
  const int sig2 = g.add_slot(1, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int y = cslot(0.4 * l - 1.1);
    const int lp1 = g.add_slot(1, false);
    g.add_op(OP_NORMAL_LPDF, {y, mu1, sig1}, lp1);
    const int lp2 = g.add_slot(1, false);
    g.add_op(OP_NORMAL_LPDF, {y, mu2, sig2}, lp2);
    const int t = g.add_slot(1, false);
    g.add_op(OP_LOG_MIX, {theta, lp1, lp2}, t);
    terms.push_back(t);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("unset variant fused", st.element_density == 2);
  g.result_slot = tt[0];
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("unset variant sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("unset variant v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

// Gap 3 (docs/internal/archive/plans/2026-09-11-lane-layout-unification.md):
// the gauss_mix idiom above, but each lane's density result is a row rather
// than a scalar, the way a per-subject mixture over several binary items looks
// (log_mix(theta, bernoulli_logit_lpmf(y[i,:] | eta1), bernoulli_logit_lpmf
// (y[i,:] | eta2))). bernoulli_logit has an elementwise form that costs per
// element what its summed one does, so widening it costs nothing extra: an
// OP_SUM_ROWS after each row-wide elementwise call folds it back to one lp
// per lane before OP_LOG_MIX ever sees it, unchanged from the scalar case.
static void test_row_mixture_shape() {
  const int L = 12, C = 4;
  Graph g;
  Fills fills;
  const int base = g.add_slot(L * C, true);  // row-major, a parameter
  const int theta = g.add_slot(1, true);
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int row = g.add_slot(C, false);
    g.add_op(OP_SLICE, {base}, row, {l * C});
    std::vector<int> outcomes1(C), outcomes2(C);
    for (int k = 0; k < C; ++k) {
      outcomes1[(size_t)k] = (l + k) % 2;
      outcomes2[(size_t)k] = (l + k + 1) % 2;
    }
    const int lp1 = g.add_slot(1, false);
    const int i1 = stanli::testutil::add_density(g, OP_BERNOULLI_LOGIT_LPMF,
                                                 {row}, lp1, outcomes1);
    g.ops[(size_t)i1].variant = 0x81;
    const int lp2 = g.add_slot(1, false);
    const int i2 = stanli::testutil::add_density(g, OP_BERNOULLI_LOGIT_LPMF,
                                                 {row}, lp2, outcomes2);
    g.ops[(size_t)i2].variant = 0x81;
    const int t = g.add_slot(1, false);
    g.add_op(OP_LOG_MIX, {theta, lp1, lp2}, t);
    terms.push_back(t);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("row mix regions==1", st.regions == 1);
  expect("row mix element-density dispositions", st.element_density == 2);
  expect("row mix term-widen disposition", st.term_widen == 1);
  // 2 elementwise BERNOULLI_LOGIT + 2 SUM_ROWS + 1 widened LOG_MIX + 1
  // SUM_VEC; the row itself elides.
  expect("row mix ops==6", g.ops.size() == 6);
  int densities = 0, sum_rows = 0;
  for (const Op& op : g.ops) {
    densities += op.opcode == OP_BERNOULLI_LOGIT_LPMF;
    sum_rows += op.opcode == OP_SUM_ROWS;
  }
  expect("row mix two densities, two sum_rows",
         densities == 2 && sum_rows == 2);
  expect("row mix one term", tt.size() == 1);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("row mix sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("row mix v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// The same gap, column-major (a matrix row: OP_SLICE_STRIDED, the shape a
// real `y[i, :]` compiles to). The elementwise density packs in column-major
// order (element k of lane l at l + Luse*k); OP_SUM_ROWS needs lane l's
// elements contiguous, so this must repack before it, not just widen.
static void test_row_mixture_shape_column_major() {
  const int L = 12, C = 4;
  Graph g;
  Fills fills;
  const int base = g.add_slot(L * C, true);  // column-major, a parameter
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int row = g.add_slot(C, false);
    g.add_op(OP_SLICE_STRIDED, {base}, row, {l, L});
    std::vector<int> outcomes(C);
    for (int k = 0; k < C; ++k) outcomes[(size_t)k] = (l + k) % 2;
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(g, OP_BERNOULLI_LOGIT_LPMF,
                                                 {row}, lp, outcomes);
    g.ops[(size_t)id].variant = 0x81;
    const int zero = g.add_slot(1, false);
    fills.emplace_back(zero, std::vector<double>{0.0});
    const int t = g.add_slot(1, false);
    g.add_op(OP_ADD, {lp, zero}, t);
    terms.push_back(t);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("row mix col-major regions==1", st.regions == 1);
  expect("row mix col-major element-density disposition",
         st.element_density == 1);
  // BERNOULLI_LOGIT + one repacking OP_GATHER + OP_SUM_ROWS + widened ADD
  // (the zero it adds is a fresh constant per lane, so the chain does not
  // stay scalar) + OP_SUM_VEC.
  expect("row mix col-major ops==5", g.ops.size() == 5);
  int gathers = 0, sum_rows = 0;
  for (const Op& op : g.ops) {
    gathers += op.opcode == OP_GATHER;
    sum_rows += op.opcode == OP_SUM_ROWS;
  }
  expect("row mix col-major repacks before summing",
         gathers == 1 && sum_rows == 1);
  expect("row mix col-major one term", tt.size() == 1);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("row mix col-major sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("row mix col-major v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

// Logistic was historically omitted from the hand-maintained density
// allowlist even though it has the same density_fwd_v elementwise kernel as
// normal. Its lane-local lps must fuse behind bit 6, not merely acquire a
// trait that no behavioral test exercises.
static void test_logistic_elt_shape() {
  const int L = 6;
  Graph g;
  Fills fills;
  const int mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(
        g, OP_LOGISTIC_LPDF, {cslot(0.35 * l - 0.8), mu, sigma}, lp);
    g.ops[(size_t)id].variant = 0x06;
    const int term = g.add_slot(1, false);
    g.add_op(OP_ADD, {lp, cslot(0.1 * l - 0.25)}, term);
    terms.push_back(term);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats profiled = reroll(g, f2, tt, {});
  expect("logistic elt regions==1", profiled.regions == 1);
  expect("logistic elt density disposition", profiled.element_density == 1);
  expect("logistic elt term disposition", profiled.term_widen == 1);
  expect("logistic elt ops==3", g.ops.size() == 3 && tt.size() == 1);
  expect("logistic elt opcode", g.ops[0].opcode == OP_LOGISTIC_LPDF &&
                                    (g.ops[0].variant & 0x40u) != 0 &&
                                    g.slots[(size_t)g.ops[0].out].len == L);
  g.result_slot = tt[0];
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("logistic elt sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("logistic elt v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

// (b2) idata-outcome lpmf feeding an in-lane op: the elementwise lpmf
// concatenates the lane outcomes into one idata array.
static void test_elt_lpmf_shape() {
  const int L = 6;
  Graph g;
  Fills fills;
  const int alpha = g.add_slot(L, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int a = g.add_slot(1, false);
    g.add_op(OP_INDEX, {alpha}, a, {l});
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(g, OP_BERNOULLI_LOGIT_LPMF,
                                                 {a}, lp, {l % 2});
    g.ops[id].variant = 0x81;
    const int t = g.add_slot(1, false);
    g.add_op(OP_ADD, {lp, cslot(0.2 * l)}, t);
    terms.push_back(t);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  RerollStats st = reroll(g, f2, tt, {});
  expect("eltlpmf regions==1", st.regions == 1);
  // INDEX elides; 1 elementwise BERNOULLI_LOGIT + 1 widened ADD + SUM_VEC.
  expect("eltlpmf ops==3", g.ops.size() == 3);
  expect("eltlpmf idata==L", g.ops[0].n_idata == L);
  g.result_slot = tt[0];
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("eltlpmf sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("eltlpmf v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// (b3) density whose inputs are all lane-invariant, feeding an in-lane op:
// the density HOISTS to one scalar op (widening scalar inputs into a len-N
// out is the losscurve hazard); the consumer broadcasts it.
static void test_elt_scalar_density_hoists() {
  const int L = 6;
  Graph g;
  Fills fills;
  const int mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  const int y = cslot(0.7);  // same slot every lane: invariant
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int lp = g.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
    g.ops[id].variant = 0x06;
    const int t = g.add_slot(1, false);
    g.add_op(OP_ADD, {lp, cslot(0.3 * l - 0.5)}, t);
    terms.push_back(t);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  RerollStats st = reroll(g, f2, tt, {});
  expect("elthoist regions==1", st.regions == 1);
  // 1 hoisted scalar NORMAL + 1 widened ADD (broadcast lp) + SUM_VEC.
  expect("elthoist ops==3", g.ops.size() == 3);
  expect("elthoist density scalar",
         (g.ops[0].variant & 0x40) == 0);  // NOT elementwise
  g.result_slot = tt[0];
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("elthoist sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("elthoist v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// Each `target +=` adds its term once, so a lane whose slot the term list
// names k times counts k times. Lane l is normal_lpdf(y_l | mu[l], sigma);
// the expected value and gradient are the closed-form log density.
static void test_repeated_terms() {
  const int L = 8;
  struct Case {
    const char* name;
    int copies;       // copies of each lane's term, listed next to each other
    bool last_again;  // the last lane's term listed once more at the end
  };
  const Case cases[] = {{"twice", 2, false},
                        {"three times", 3, false},
                        {"last lane again", 1, true}};
  for (const Case& c : cases) {
    Graph g;
    Fills fills;
    const int mu = g.add_slot(L, true);
    const int sigma = g.add_slot(1, true);
    std::vector<int> terms, lane_terms;
    for (int l = 0; l < L; ++l) {
      const int y = g.add_slot(1, false);
      fills.emplace_back(y, std::vector<double>{0.2 * l - 0.5});
      const int m = g.add_slot(1, false);
      g.add_op(OP_INDEX, {mu}, m, {l});
      const int lp = g.add_slot(1, false);
      const int id =
          stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, m, sigma}, lp);
      g.ops[(size_t)id].variant = 0x06;
      for (int k = 0; k < c.copies; ++k) terms.push_back(lp);
      lane_terms.push_back(lp);
    }
    std::vector<int> listed(L, c.copies);
    if (c.last_again) {
      terms.push_back(lane_terms.back());
      ++listed.back();
    }
    const double s = fill_at(L);
    std::vector<double> want(2 + (size_t)L, 0.);
    for (int l = 0; l < L; ++l) {
      const double z = (0.2 * l - 0.5 - fill_at(l)) / s;
      want[0] += listed[l] * (-0.5 * std::log(2 * std::acos(-1.0)) -
                              std::log(s) - 0.5 * z * z);
      want[1 + (size_t)l] = listed[l] * z / s;
      want[1 + (size_t)L] += listed[l] * (z * z - 1) / s;
    }
    reroll(g, fills, terms, {});
    reduce_into_result(g, terms);
    const std::vector<double> got = run_grad(std::move(g), fills);
    const std::string tag = std::string("repeated terms ") + c.name;
    expect((tag + " sizes").c_str(), got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close((tag + " v" + std::to_string(i)).c_str(), got[i], want[i]);
  }
}

// (b4) density out consumed by ANOTHER lane's op (cross-lane mixture
// recursion): must still bail.
static void test_bail_cross_lane_density() {
  const int L = 6;
  Graph g;
  Fills fills;
  const int mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<int> terms;
  int prev_lp = -1;
  for (int l = 0; l < L; ++l) {
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(
        g, OP_NORMAL_LPDF, {cslot(0.1 * l), mu, sigma}, lp);
    g.ops[id].variant = 0x06;
    const int t = g.add_slot(1, false);
    // Lane 0 consumes its own lp; every later lane consumes the PREVIOUS
    // lane's lp: the density out escapes its lane.
    g.add_op(OP_ADD, {l == 0 ? lp : prev_lp, cslot(0.2)}, t);
    prev_lp = lp;
    terms.push_back(t);
  }
  std::vector<int> tt = terms;
  const size_t before = g.ops.size();
  RerollStats st = reroll(g, fills, tt, {});
  expect("crosslane not rerolled", st.regions == 0);
  expect("crosslane ops unchanged", g.ops.size() == before);
}

// (b5) density outs consumed only outside the region (one op sums them all
// after the run): must still bail.
static void test_bail_escaping_density() {
  const int L = 6;
  Graph g;
  Fills fills;
  const int mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<int> lps;
  for (int l = 0; l < L; ++l) {
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(
        g, OP_NORMAL_LPDF, {cslot(0.1 * l), mu, sigma}, lp);
    g.ops[id].variant = 0x06;
    const int sq = g.add_slot(1, false);
    g.add_op(OP_SQUARE, {lp}, sq);  // in-lane consumer, keeps shape periodic
    lps.push_back(sq);
  }
  // The escape: everything ALSO read by one op past the region.
  const int total = g.add_slot(1, false);
  g.add_op(OP_ADD_N, {lps[0], lps[1], lps[2], lps[3], lps[4], lps[5]}, total);
  std::vector<int> tt{total};
  const size_t before = g.ops.size();
  RerollStats st = reroll(g, fills, tt, {});
  expect("escape not rerolled", st.regions == 0);
  expect("escape ops unchanged", g.ops.size() == before);
}

// (c) partial-range INDEX progression (a contiguous window of a longer
// base): one OP_SLICE, which is cheaper than a gather -- no index array.
static void test_partial_range_slices() {
  const int L = 6, START = 2;
  Graph g;
  Fills fills;
  const int alpha = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  const int base = g.add_slot(L + 3, false);  // longer than lane count
  g.add_op(OP_REP_VEC, {alpha}, base);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int idx = g.add_slot(1, false);
    g.add_op(OP_INDEX, {base}, idx, {START + l});
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(
        g, OP_NORMAL_LPDF, {cslot(0.2 * l), idx, sigma}, lp);
    g.ops[id].variant = 0x06;
    terms.push_back(lp);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  RerollStats st = reroll(g, f2, tt, {});
  expect("partial range rerolled", st.regions == 1);
  int slices = 0;
  for (const Op& op : g.ops) slices += op.opcode == OP_SLICE;
  expect("window becomes a slice", slices == 1);
  expect("slice ops==3", g.ops.size() == 3);  // REP_VEC + SLICE + NORMAL
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("slice v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// A data-driven index (`alpha[county_idx[n]]`, the hierarchical idiom,
// repeats and all) becomes one OP_GATHER over the lane indices.
static void test_data_index_gathers() {
  const int L = 9, J = 4;
  const int idx[L] = {0, 1, 2, 3, 0, 1, 2, 3, 0};  // repeats, wraps
  Graph g;
  Fills fills;
  const int alpha = g.add_slot(J, true);
  const int sigma = g.add_slot(1, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int a = g.add_slot(1, false);
    g.add_op(OP_INDEX, {alpha}, a, {idx[l]});
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(
        g, OP_NORMAL_LPDF, {cslot(0.3 * l - 1.0), a, sigma}, lp);
    g.ops[id].variant = 0x06;
    terms.push_back(lp);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  RerollStats st = reroll(g, f2, tt, {});
  expect("gather regions==1", st.regions == 1);
  int gathers = 0;
  for (const Op& op : g.ops) gathers += op.opcode == OP_GATHER;
  expect("index becomes a gather", gathers == 1);
  expect("gather ops==2", g.ops.size() == 2);  // GATHER + vector NORMAL
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  // Repeated indices mean the gather's scatter-add accumulates several
  // lanes into one alpha element: the value that matters most here.
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("gather v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// The cost model: the same shape as test_data_index_gathers, but at four
// lanes (the pass's own floor) instead of nine. A gather prices at
// 2*Luse*width against a scalar dispatch's kLaneOpCost=5; at four lanes
// the two positions' eliminated dispatches (4*2*5=40) do not clear their
// own cost (2*4*1 + 2*5 = 18) plus partition.cpp's 40-unit margin, so the
// region stays scalar. test_data_index_gathers proves the identical shape
// packs once there are enough lanes to amortize the fixed overhead.
static void test_cost_model_declines_small_gather() {
  const int L = 4, J = 4;
  const int idx[L] = {3, 1, 0, 2};  // a permutation: forces OP_GATHER
  Graph g;
  Fills fills;
  const int alpha = g.add_slot(J, true);
  const int sigma = g.add_slot(1, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int a = g.add_slot(1, false);
    g.add_op(OP_INDEX, {alpha}, a, {idx[l]});
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(
        g, OP_NORMAL_LPDF, {cslot(0.3 * l - 1.0), a, sigma}, lp);
    g.ops[id].variant = 0x06;
    terms.push_back(lp);
  }
  const size_t before = g.ops.size();
  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("small gather declines",
         st.regions == 0 && g.ops.size() == before && tt.size() == (size_t)L);
  expect("small gather names the cost model",
         st.declines.size() == 1 && st.declines[0].why == LaneDecline::kCost &&
             st.declines[0].lanes == L);
}

// A reject between two lanes stays between them: reroll fuses only
// contiguous lanes, and an effect never matches a template, so no lane after
// the reject moves ahead of it.
static void test_reject_between_lanes_stays() {
  const int L = 40, at = 5;
  Graph g;
  Fills fills;
  const int mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    if (l == at) {
      const int msg = g.add_slot(1, false);
      fills.emplace_back(msg, std::vector<double>{0.0});
      const int dead = g.add_slot(1, false);
      g.add_op(OP_REJECT, {msg}, dead);
    }
    const int y = g.add_slot(1, false);
    fills.emplace_back(y, std::vector<double>{0.05 * l + 0.3});
    const int lp = g.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
    g.ops[id].variant = 0x06;
    terms.push_back(lp);
  }
  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  size_t reject = g.ops.size();
  int64_t lanes_before = 0;
  for (size_t u = 0; u < g.ops.size(); ++u) {
    const Op& op = g.ops[u];
    if (op.opcode == OP_REJECT) reject = u;
    if (op.opcode == OP_NORMAL_LPDF && reject == g.ops.size())
      lanes_before += g.slots[op.in[0]].len;
  }
  expect("reject keeps its place", st.regions >= 1 && reject < g.ops.size());
  expect("no lane moves ahead of the reject", lanes_before == at);
}

// (d) STANLI_NO_REROLL disables the pass.
static void test_env_disable() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  test_setenv("STANLI_NO_REROLL", "1", 1);
  const int L = 6;
  Graph g;
  Fills fills;
  const int mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int c = g.add_slot(1, false);
    fills.emplace_back(c, std::vector<double>{0.1 * l});
    const int lp = g.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {c, mu, sigma}, lp);
    g.ops[id].variant = 0x06;
    terms.push_back(lp);
  }
  std::vector<int> tt = terms;
  const size_t before = g.ops.size();
  RerollStats st = reroll(g, fills, tt, {});
  expect("env disables", st.regions == 0);
  expect("env ops unchanged", g.ops.size() == before);
  test_unsetenv("STANLI_NO_REROLL");
}

// (e) first lane anomalous (its y is an op output, not a const): the pass
// must skip lane 0 and still re-roll lanes 1..L-1 on the second attempt.
// L is large enough that the remaining 1-position region clears reroll's
// cost model (a bare term density needs Luse > 9 to beat 40's margin at
// kLaneOpCost=5 per op); a smaller L here would report a correct decline,
// not a bug, and is exactly what test_bail_recurrence-style cases are for.
static void test_first_lane_anomalous() {
  const int L = 16;
  Graph g;
  Fills fills;
  const int mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  // lane 0's observation comes from an op, not the const pool
  const int y0 = g.add_slot(1, false);
  g.add_op(OP_MUL, {mu, sigma}, y0);
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    int y;
    if (l == 0) {
      y = y0;
    } else {
      y = g.add_slot(1, false);
      fills.emplace_back(y, std::vector<double>{0.1 * l});
    }
    const int lp = g.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
    g.ops[id].variant = 0x06;
    terms.push_back(lp);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  RerollStats st = reroll(g, f2, tt, {});
  expect("anomalous regions==1", st.regions == 1);
  // MUL + lane-0 NORMAL survive scalar; lanes 1..7 collapse to 1 vec op.
  expect("anomalous ops==3", g.ops.size() == 3);
  expect("anomalous terms==2", tt.size() == 2);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("anomalous sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("anom v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// (f) block-structured region (rats_model shape, time-major data): the
// INDEX idata is a 0..B-1 progression that restarts every block. The pass
// must split the run at block boundaries and re-roll every block.
static void test_block_structured() {
  const int B = 5;   // lanes per block (== param vector length)
  const int NB = 3;  // blocks
  Graph g;
  Fills fills;
  const int theta = g.add_slot(B, true);
  const int sigma = g.add_slot(1, true);
  std::vector<int> terms;
  for (int b = 0; b < NB; ++b) {
    for (int l = 0; l < B; ++l) {
      const int y = g.add_slot(1, false);
      fills.emplace_back(y, std::vector<double>{0.2 * (b * B + l) - 0.5});
      const int idx = g.add_slot(1, false);
      g.add_op(OP_INDEX, {theta}, idx, {l});  // restarts every block
      const int lp = g.add_slot(1, false);
      const int id =
          stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, idx, sigma}, lp);
      g.ops[id].variant = 0x06;
      terms.push_back(lp);
    }
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  RerollStats st = reroll(g, f2, tt, {});
  // The cycling index (0..B-1 restarting per block) is now a single
  // data-driven gather over all NB*B lanes, so the blocks fuse into ONE
  // region instead of one region per block.
  expect("block regions==1", st.regions == 1);
  expect("block ops==2", g.ops.size() == 2);  // GATHER + vector NORMAL
  expect("block terms==1", tt.size() == 1);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("block sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("block v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// (i) Write-side fusion. `y_hat[n] = a[idx[n]]` under an unrolled loop, then
// one vector density over y_hat: the whole run of element writes becomes the
// gathered vector itself, with no store at all when it covers the vector.
//
// Builds the run at `start`, so the same code exercises the full-vector case
// (start 0, the writes ARE the vector) and the window case (start 1, which
// has to keep a real store for the element the run does not reach).
namespace writefuse {

struct Built {
  Graph g;
  Fills fills;
  std::vector<int> terms;
  int y_hat = -1, a = -1, sigma = -1;
};

Built build(int L, int start, int stride = 1) {
  Built b;
  Graph& g = b.g;
  const int J = 5;
  b.a = g.add_slot(J, true);
  b.sigma = g.add_slot(1, true);
  // stride 1: exactly the window, so the start==0 case covers the vector
  // and exercises the no-store elision. Otherwise: big enough for the comb.
  const int64_t last = start + (int64_t)(L - 1) * stride;
  const int64_t vlen =
      stride == 1 ? start + (int64_t)L : std::max((int64_t)start, last) + 1;
  b.y_hat = g.add_slot(vlen, false);
  b.fills.emplace_back(b.y_hat, std::vector<double>((size_t)vlen, 0.0));
  const int ydata = g.add_slot(vlen, false);
  std::vector<double> yv((size_t)vlen);
  for (int64_t k = 0; k < vlen; ++k) yv[(size_t)k] = 0.4 * (double)k - 1.0;
  b.fills.emplace_back(ydata, yv);
  for (int l = 0; l < L; ++l) {
    const int v = g.add_slot(1, false);
    g.add_op(OP_INDEX, {b.a}, v, {l % J});
    g.add_op(OP_SET_INDEX_INPLACE, {b.y_hat, v}, b.y_hat, {start + l * stride});
  }
  const int lp = g.add_slot(1, false);
  const int id = stanli::testutil::add_density(g, OP_NORMAL_LPDF,
                                               {ydata, b.y_hat, b.sigma}, lp);
  g.ops[(size_t)id].variant = 0x06;
  b.terms.push_back(lp);
  return b;
}

int count(const Graph& g, uint16_t oc) {
  int n = 0;
  for (const Op& op : g.ops) n += op.opcode == oc;
  return n;
}

}  // namespace writefuse

// (n) ldaK5 shape: gamma may be one shared vector refilled by every outer
// iteration, or a fresh unrolled declaration per row. Each inner loop writes
// every element and LOG_SUM_EXP reads the completed row. The former chains N
// store regions through one slot, so eager tail renaming made the pass
// quadratic in both time and memory (the real model: 32,877 iterations, 52 s
// and 49 GB to compile, which OOM-killed every CI runner).
//
// Both are linear now, but they were fixed in two separate goes: the
// lazy renaming took the quadratic term out of the allocation and left
// one in the work, which stood for a while because nothing measured it
// (n=32,000 was 350 MB and 4 s). Binary search over the sorted use and
// writer lists in reroll.cpp took out the second: 0.2 s at that size.
//
// The guards below are a memory ceiling and a scaling ratio rather than
// the wall-clock budget this test used to carry. A budget cannot work
// here. The gap between a regression and a fix is around 13x, CI's
// slowest runner is 9x slower than its fastest, and those two overlap --
// the old budget duly failed a commit that touched nothing but an
// unrelated directory. A ratio and an RSS figure mean the same thing on
// every machine.
namespace ldashape {

struct Built {
  Graph g;
  Fills fills;
  std::vector<int> terms;
};

enum class GammaMode { Shared, Fresh };

Built build(int N, int K = 5, GammaMode mode = GammaMode::Shared) {
  const int V = 7;
  Built b;
  Graph& g = b.g;
  const int t0 = g.add_slot(1, true);
  const int p0 = g.add_slot(1, true);
  const int thetav = g.add_slot(K, false);
  g.add_op(OP_REP_VEC, {t0}, thetav);
  const int phiv = g.add_slot(V, false);
  g.add_op(OP_REP_VEC, {p0}, phiv);
  int gamma = -1;
  if (mode == GammaMode::Shared) {
    gamma = g.add_slot(K, false);
    b.fills.emplace_back(gamma, std::vector<double>(K, 0.0));
  }
  for (int n = 0; n < N; ++n) {
    if (mode == GammaMode::Fresh) {
      gamma = g.add_slot(K, false);
      b.fills.emplace_back(gamma, std::vector<double>(K, 0.0));
    }
    for (int k = 0; k < K; ++k) {
      const int i1 = g.add_slot(1, false);
      g.add_op(OP_INDEX, {thetav}, i1, {k});
      const int l1 = g.add_slot(1, false);
      g.add_op(OP_LOGV, {i1}, l1);
      const int i2 = g.add_slot(1, false);
      g.add_op(OP_INDEX, {phiv}, i2, {(n + 2 * k) % V});
      const int l2 = g.add_slot(1, false);
      g.add_op(OP_LOGV, {i2}, l2);
      const int s = g.add_slot(1, false);
      g.add_op(OP_ADD, {l1, l2}, s);
      if (k == 0 && (n == 0 || mode == GammaMode::Fresh)) {
        // The in-place pass cannot mutate a fill-backed declaration on its
        // first write: repeated evaluations would inherit the last draw. A
        // shared declaration copies once; fresh unrolled declarations copy at
        // the start of every row. Later writes share the copied output.
        const int next = g.add_slot(K, false);
        g.add_op(OP_SET_INDEX, {gamma, s}, next, {k});
        gamma = next;
      } else {
        g.add_op(OP_SET_INDEX_INPLACE, {gamma, s}, gamma, {k});
      }
    }
    const int lse = g.add_slot(1, false);
    g.add_op(OP_LOG_SUM_EXP, {gamma}, lse);
    b.terms.push_back(lse);
  }
  return b;
}

static void test_lda_shape_refusals() {
  // Fewer than four row targets cannot amortize the packed form and should
  // return before even scanning the graph for a row signature.
  {
    ldashape::Built b = ldashape::build(3, 2);
    const size_t before = b.g.ops.size();
    const RerollStats st = reroll(b.g, b.fills, b.terms, {});
    expect("lda short rows do not pack",
           writefuse::count(b.g, OP_LOG_SUM_EXP_ROWS) == 0);
    expect("lda short rows skip recognizer", st.row_steps == 0);
    expect("lda short rows keep graph", b.g.ops.size() == before);
  }

  // A graph-external view of gamma is invisible to op use counts. The explicit
  // root must keep the complete mutable row chain intact.
  {
    ldashape::Built b = ldashape::build(12, 2);
    int gamma = -1;
    for (const Op& op : b.g.ops)
      if (op.opcode == OP_SET_INDEX || op.opcode == OP_SET_INDEX_INPLACE)
        gamma = op.out;
    const size_t before = b.g.ops.size();
    const RerollStats st = reroll(b.g, b.fills, b.terms, {gamma});
    expect("lda rows refuse gamma root",
           writefuse::count(b.g, OP_LOG_SUM_EXP_ROWS) == 0);
    expect("lda gamma-root refusal keeps graph", b.g.ops.size() == before);
    expect("lda gamma-root refusal stays linear",
           st.row_steps < 4 * (int64_t)before);
  }

  // The gathers are hoisted ahead of every row. A base that is also the
  // mutable gamma buffer would therefore turn a recurrence into independent
  // reads and must be rejected explicitly.
  {
    ldashape::Built b = ldashape::build(12, 2);
    int gamma = -1;
    for (const Op& op : b.g.ops)
      if (op.opcode == OP_SET_INDEX || op.opcode == OP_SET_INDEX_INPLACE)
        gamma = op.out;
    int seen_index = 0;
    for (Op& op : b.g.ops)
      if (op.opcode == OP_INDEX && (seen_index++ % 2) == 0) op.in[0] = gamma;
    reroll(b.g, b.fills, b.terms, {});
    expect("lda rows refuse mutable base",
           writefuse::count(b.g, OP_LOG_SUM_EXP_ROWS) == 0);
  }

  // Full overwrite makes the old gamma contents dead, but its final contents
  // are not dead when another op observes them after the candidate batch.
  {
    ldashape::Built b = ldashape::build(12, 2);
    int gamma = -1;
    for (const Op& op : b.g.ops)
      if (op.opcode == OP_SET_INDEX || op.opcode == OP_SET_INDEX_INPLACE)
        gamma = op.out;
    const int escaped = b.g.add_slot(1, false);
    b.g.add_op(OP_LOG_SUM_EXP, {gamma}, escaped);
    reroll(b.g, b.fills, b.terms, {});
    expect("lda rows refuse live gamma",
           writefuse::count(b.g, OP_LOG_SUM_EXP_ROWS) == 0);
  }

  // Fresh scratch does not weaken the escape rule: observing any completed
  // row buffer after the candidate run keeps all of its stores intact.
  {
    ldashape::Built b = ldashape::build(12, 2, ldashape::GammaMode::Fresh);
    int gamma = -1;
    int row = 0;
    for (const Op& op : b.g.ops)
      if (op.opcode == OP_SET_INDEX && ++row == 6) gamma = op.out;
    const int escaped = b.g.add_slot(1, false);
    b.g.add_op(OP_LOG_SUM_EXP, {gamma}, escaped);
    reroll(b.g, b.fills, b.terms, {});
    expect("lda fresh rows refuse live gamma",
           writefuse::count(b.g, OP_LOG_SUM_EXP_ROWS) == 0);
  }

  // The packed SUM replaces one contiguous subsequence. A target list with
  // the same slots in a different order must not be silently regrouped.
  {
    ldashape::Built b = ldashape::build(12, 2);
    std::swap(b.terms[1], b.terms[2]);
    const size_t before = b.g.ops.size();
    reroll(b.g, b.fills, b.terms, {});
    expect("lda rows refuse reordered targets",
           writefuse::count(b.g, OP_LOG_SUM_EXP_ROWS) == 0);
    expect("lda target-order refusal keeps graph", b.g.ops.size() == before);
  }

  // Every scalar intermediate must belong solely to its grammar consumer.
  // Give one ADD per row a second reader; K=2 also prevents the generic inner
  // reroller from obscuring the row recognizer's refusal.
  {
    ldashape::Built b = ldashape::build(12, 2);
    int seen_add = 0;
    std::vector<int> escaped;
    for (const Op& op : b.g.ops)
      if (op.opcode == OP_ADD && (seen_add++ % 2) == 0)
        escaped.push_back(op.out);
    for (int s : escaped) {
      const int dead = b.g.add_slot(1, false);
      b.g.add_op(OP_NEG, {s}, dead);
    }
    reroll(b.g, b.fills, b.terms, {});
    expect("lda rows refuse escaped intermediates",
           writefuse::count(b.g, OP_LOG_SUM_EXP_ROWS) == 0);
  }

  // One malformed first row is a boundary, not a model-wide bail: the exact
  // suffix still fuses, while the incomplete row retains its scalar LSE.
  {
    ldashape::Built b = ldashape::build(12, 2);
    for (Op& op : b.g.ops) {
      if (op.opcode != OP_SET_INDEX) continue;
      b.g.idata_pool.push_back(std::vector<int>{1});  // duplicate k=1
      op.idata = b.g.idata_pool.back().data();
      op.n_idata = 1;
      break;
    }
    reroll(b.g, b.fills, b.terms, {});
    expect("lda malformed row stays scalar",
           writefuse::count(b.g, OP_LOG_SUM_EXP) == 1);
    expect("lda valid suffix still packs",
           writefuse::count(b.g, OP_LOG_SUM_EXP_ROWS) == 1);
  }
}

}  // namespace ldashape

static void test_lda_shape_gradients() {
  const int N = 40;
  for (ldashape::GammaMode mode :
       {ldashape::GammaMode::Shared, ldashape::GammaMode::Fresh})
    for (int K : {2, 5}) {
      const std::string shape =
          mode == ldashape::GammaMode::Shared ? "shared" : "fresh";
      const std::string label = "lda " + shape + " K" + std::to_string(K);
      ldashape::Built b = ldashape::build(N, K, mode);
      expect((label + " fill shape").c_str(),
             b.fills.size() ==
                 (mode == ldashape::GammaMode::Shared ? 1u : (size_t)N));
      Graph ref = b.g;
      reduce_into_result(ref, b.terms);
      const std::vector<double> want = run_grad(std::move(ref), b.fills);

      std::vector<int> tt = b.terms;
      Fills f2 = b.fills;
      const RerollStats st = reroll(b.g, f2, tt, {});
      expect((label + " becomes one region").c_str(), st.regions == 1);
      expect((label + " records packed-row disposition").c_str(),
             st.packed_rows == 1);
      expect((label + " has seven fused ops plus inputs").c_str(),
             b.g.ops.size() == 9);
      expect((label + " has one packed reduction").c_str(),
             writefuse::count(b.g, OP_LOG_SUM_EXP_ROWS) == 1);
      expect((label + " has no scalar reductions").c_str(),
             writefuse::count(b.g, OP_LOG_SUM_EXP) == 0);
      expect((label + " has no stores").c_str(),
             writefuse::count(b.g, OP_SET_INDEX) == 0 &&
                 writefuse::count(b.g, OP_SET_INDEX_INPLACE) == 0);
      expect((label + " has one target").c_str(), tt.size() == 1);
      reduce_into_result(b.g, tt);
      const std::vector<double> got = run_grad(std::move(b.g), f2);
      expect((label + " gradient sizes").c_str(), got.size() == want.size());
      for (size_t i = 0; i < want.size() && i < got.size(); ++i)
        expect_close((label + " v" + std::to_string(i)).c_str(), got[i],
                     want[i]);
    }
}

// Peak resident set for the process in MB, or -1 where the platform does
// not report one. ru_maxrss is bytes on macOS and kilobytes elsewhere, a
// difference that would otherwise read as a 1000x regression.
static double peak_rss_mb() {
#ifdef _WIN32
  return -1.0;
#else
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) != 0) return -1.0;
#ifdef __APPLE__
  return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
  return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
#endif
}

// What reroll costs on the lda shape at size n: deterministic row-recognizer
// work and the wall clock, which is reported but not asserted on. The fused
// graph shape is checked so a pass that got cheap by doing less is not mistaken
// for a pass that got cheap.
struct LdaCost {
  double sec;
  int64_t steps;
};

static LdaCost lda_reroll_cost(int n) {
  ldashape::Built b = ldashape::build(n);
  std::vector<int> tt = b.terms;
  const auto t0 = std::chrono::steady_clock::now();
  RerollStats st = reroll(b.g, b.fills, tt, {});
  const double sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  expect("lda big rows fused", st.regions == 1);
  expect("lda big fixed fused graph", b.g.ops.size() == 9 && tt.size() == 1);
  return {sec, st.row_steps};
}

static void test_lda_shape_cost() {
  const LdaCost small = lda_reroll_cost(8000);
  const LdaCost big = lda_reroll_cost(16000);
  const double rss = peak_rss_mb();
  std::printf(
      "  lda shape reroll: n=8000 %.2f s / %lld steps,"
      " n=16000 %.2f s / %lld steps (%.1fx steps, %.1fx time),"
      " peak RSS %.0f MB\n",
      small.sec, (long long)small.steps, big.sec, (long long)big.steps,
      small.steps > 0 ? (double)big.steps / (double)small.steps : 0.0,
      small.sec > 0.0 ? big.sec / small.sec : 0.0, rss);

  // The memory ceiling is the guard that matters, because memory is what
  // broke, and unlike a wall-clock number an RSS figure means the same
  // thing on every machine. This is the whole process's peak, so it
  // counts every case that ran before this one -- an over-estimate,
  // which is the safe direction. All of them together reach under
  // 200 MB; the same shape under the quadratic-space bug would be around
  // 12 GB at n=16000, so 1 GB separates them with room on both sides.
  if (rss > 0.0) expect("lda reroll space stays linear", rss < 1024.0);

  // Count the work, do not time it. A doubling of n doubles the scalar row
  // grammar and the ownership scan. The count is the same integer on every
  // machine and also covers late fail-closed runs, which must not retry every
  // suffix of one shared gamma chain.
  //
  // The wall clock is not. Two earlier versions of this check gated on
  // it, first as an absolute budget and then as a ratio, and between
  // them they failed three CI runs in one day on the shared macOS
  // runners, on both arches, while the same binary measured 2.1x on a
  // quiet laptop. The ratio formulation barely separated the two cases
  // even there: the quadratic scan timed 3.1x against a 3.0x bound.
  expect("lda reroll work stays near-linear", big.steps < 3 * small.steps);
}

// A graph with no density, element store, or target-term widenable op cannot
// contain a profitable region at any period. LOG_SUM_EXP is deliberately not
// in that allowlist: this is the scalar residue left by ldaK5 after its gamma
// rows are built, and making every output a target proves the fast path is not
// merely relying on an empty target list.
struct NoCandidateCost {
  double sec;
  int64_t steps;
};

static NoCandidateCost no_candidate_cost(int n) {
  Graph g;
  Fills fills;
  const int row = g.add_slot(5, true);
  std::vector<int> terms;
  terms.reserve((size_t)n);
  for (int i = 0; i < n; ++i) {
    const int out = g.add_slot(1, false);
    g.add_op(OP_LOG_SUM_EXP, {row}, out);
    terms.push_back(out);
  }
  const size_t before_ops = g.ops.size();
  const std::vector<int> before_terms = terms;
  const auto t0 = std::chrono::steady_clock::now();
  const RerollStats st = reroll(g, fills, terms, {});
  const double sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  expect("no-candidate finds no regions", st.regions == 0);
  expect("no-candidate never reads use lists", st.list_steps == 0);
  expect("no-candidate graph unchanged", g.ops.size() == before_ops);
  expect("no-candidate terms unchanged", terms == before_terms);
  return {sec, st.candidate_steps};
}

static void test_no_candidate_cost() {
  const NoCandidateCost small = no_candidate_cost(8000);
  const NoCandidateCost big = no_candidate_cost(16000);
  std::printf(
      "  no-candidate reroll: n=8000 %.6f s / %lld steps,"
      " n=16000 %.6f s / %lld steps (%.1fx steps, %.1fx time)\n",
      small.sec, (long long)small.steps, big.sec, (long long)big.steps,
      small.steps > 0 ? (double)big.steps / (double)small.steps : 0.0,
      small.sec > 0.0 ? big.sec / small.sec : 0.0);

  // Count the work rather than asserting on a machine-dependent timer. The
  // one viability pass examines every op exactly once.
  expect("no-candidate small scans once", small.steps == 8000);
  expect("no-candidate big scans once", big.steps == 16000);
  expect("no-candidate work scales linearly", big.steps == 2 * small.steps);
}

// One early density makes the whole-graph guard pass, but the long tail has no
// candidates. This is nn_rbm's shape: a few prior densities followed by a
// large scalar residue. Candidate windows must be range queries over the index,
// not repeated scans through that tail.
struct SparseCandidateCost {
  double sec;
  int64_t steps;
  int64_t expected;
};

static SparseCandidateCost sparse_candidate_cost(int n) {
  Graph g;
  Fills fills;
  const int y = g.add_slot(1, false);
  const int mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  const int lp = g.add_slot(1, false);
  stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
  std::vector<int> terms{lp};
  const int row = g.add_slot(5, true);
  terms.reserve((size_t)n + 1);
  for (int i = 0; i < n; ++i) {
    const int out = g.add_slot(1, false);
    g.add_op(OP_LOG_SUM_EXP, {row}, out);
    terms.push_back(out);
  }

  const size_t n_ops = g.ops.size();
  // Build the next-candidate index, then one step per scan position.
  const int64_t expected = 2 * (int64_t)n_ops;

  const size_t before_ops = g.ops.size();
  const std::vector<int> before_terms = terms;
  const auto t0 = std::chrono::steady_clock::now();
  const RerollStats st = reroll(g, fills, terms, {});
  const double sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  expect("sparse-candidate finds no regions", st.regions == 0);
  expect("sparse-candidate never reads use lists", st.list_steps == 0);
  expect("sparse-candidate graph unchanged", g.ops.size() == before_ops);
  expect("sparse-candidate terms unchanged", terms == before_terms);
  return {sec, st.candidate_steps, expected};
}

static void test_sparse_candidate_cost() {
  const SparseCandidateCost small = sparse_candidate_cost(8000);
  const SparseCandidateCost big = sparse_candidate_cost(16000);
  std::printf(
      "  sparse-candidate reroll: n=8000 %.6f s / %lld steps,"
      " n=16000 %.6f s / %lld steps (%.1fx steps, %.1fx time)\n",
      small.sec, (long long)small.steps, big.sec, (long long)big.steps,
      small.steps > 0 ? (double)big.steps / (double)small.steps : 0.0,
      small.sec > 0.0 ? big.sec / small.sec : 0.0);

  expect("sparse-candidate small counts index queries",
         small.steps == small.expected);
  expect("sparse-candidate big counts index queries",
         big.steps == big.expected);
  expect("sparse-candidate work stays linear", big.steps < 3 * small.steps);
}

// Bodies of one density each, with `filler(b)` scalar ops in front of body b.
// Every density shares one signature, so each is an anchor recurrence of the
// last; a filler count that keeps changing means no period ever repeats for
// kMinLanes lanes. The period search must stay linear in the op count.
static int64_t anchor_recurrence_steps(int bodies, int (*filler)(int)) {
  Graph g;
  Fills fills;
  const int sigma = g.add_slot(1, true);
  int x = g.add_slot(1, true);
  std::vector<int> terms;
  for (int b = 0; b < bodies; ++b) {
    for (int f = 0; f < filler(b); ++f) {
      const int next = g.add_slot(1, false);
      g.add_op(OP_ADD, {x, sigma}, next);
      x = next;
    }
    const int y = g.add_slot(1, false);
    fills.emplace_back(y, std::vector<double>{0.1 * (b % 11)});
    const int lp = g.add_slot(1, false);
    stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, x, sigma}, lp);
    terms.push_back(lp);
  }
  const size_t before_ops = g.ops.size();
  const RerollStats st = reroll(g, fills, terms, {});
  expect("anchor recurrences find no regions", st.regions == 0);
  expect("anchor recurrences leave graph unchanged",
         g.ops.size() == before_ops);
  return st.candidate_steps;
}

static void test_anchor_recurrence_cost() {
  struct Case {
    const char* name;
    int (*filler)(int);
  };
  const Case cases[] = {
      {"diverging run", [](int b) { return 40 + (b % 3 == 2 ? 1 : 0); }},
      {"no period",
       [](int b) { return 30 + (int)((uint32_t)b * 2654435761u >> 27); }},
  };
  for (const Case& c : cases) {
    const int64_t small = anchor_recurrence_steps(2000, c.filler);
    const int64_t big = anchor_recurrence_steps(4000, c.filler);
    std::printf("  %s reroll: %lld steps, twice the bodies %lld steps\n",
                c.name, (long long)small, (long long)big);
    expect((std::string(c.name) + " work scales linearly").c_str(),
           big < 2 * small + small / 10);
  }
}

// Groups chained by a scalar recurrence, each with its own run of densities:
// re-roll fuses every group into a region of its own, and each region retires
// its lanes' terms. Doing that by rewriting the whole term list per region
// made preparation quadratic in the number of groups.
struct ManyRegionsCost {
  int regions;
  int64_t steps;
};

static ManyRegionsCost many_regions_cost(int groups) {
  Graph g;
  Fills fills;
  const int alpha = g.add_slot(8, true);
  const int rho = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  int m = g.add_slot(1, true);
  std::vector<int> terms;
  int n = 0;
  for (int i = 0; i < groups; ++i) {
    const int z = g.add_slot(1, false);
    fills.emplace_back(z, std::vector<double>{0.01 * (i % 7)});
    const int prod = g.add_slot(1, false);
    g.add_op(OP_MUL, {rho, m}, prod);
    m = g.add_slot(1, false);
    g.add_op(OP_ADD, {prod, z}, m);
    const int lanes = 4 + (i % 5);
    for (int l = 0; l < lanes; ++l, ++n) {
      const int y = g.add_slot(1, false);
      fills.emplace_back(y, std::vector<double>{0.1 * (n % 11) - 0.5});
      const int a = g.add_slot(1, false);
      g.add_op(OP_INDEX, {alpha}, a, {l});
      const int mu = g.add_slot(1, false);
      g.add_op(OP_ADD, {m, a}, mu);
      const int lp = g.add_slot(1, false);
      const int id =
          stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
      g.ops[id].variant = 0x06;
      terms.push_back(lp);
    }
  }
  const RerollStats st = reroll(g, fills, terms, {});
  expect("many regions leave one term each",
         terms.size() == (size_t)st.regions);
  return {st.regions, st.term_steps};
}

static void test_many_regions_cost() {
  const ManyRegionsCost small = many_regions_cost(2000);
  const ManyRegionsCost big = many_regions_cost(4000);
  std::printf(
      "  many-region reroll: groups=2000 %lld term steps,"
      " groups=4000 %lld term steps (%.1fx)\n",
      (long long)small.steps, (long long)big.steps,
      small.steps > 0 ? (double)big.steps / (double)small.steps : 0.0);
  expect("many regions small: one region per group", small.regions == 2000);
  expect("many regions big: one region per group", big.regions == 4000);
  expect("many regions term work stays linear", big.steps < 3 * small.steps);
}

// `for (n in 1:N) for (k in 1:K) mu[n, k] = alpha[k] + x[n] * beta[k];` into
// a column-major matrix: every lane matches, but the store's stride run
// restarts after K lanes, so the run fuses in N blocks. Counting and
// classifying the whole remaining run again at every block made the pass
// quadratic in N.
static int64_t column_fill_steps(int N) {
  const int K = 10;
  Graph g;
  Fills fills;
  const int alpha = g.add_slot(K, true);
  const int beta = g.add_slot(K, true);
  const int sigma = g.add_slot(1, true);
  const int x = g.add_slot(N, false);
  std::vector<double> xs((size_t)N);
  for (int n = 0; n < N; ++n) xs[(size_t)n] = 0.001 * n;
  fills.emplace_back(x, xs);
  int mu = g.add_slot((int64_t)N * K, false);
  fills.emplace_back(mu, std::vector<double>((size_t)N * K, 0.0));
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      const int a = g.add_slot(1, false);
      g.add_op(OP_INDEX, {alpha}, a, {k});
      const int xn = g.add_slot(1, false);
      g.add_op(OP_INDEX, {x}, xn, {n});
      const int b = g.add_slot(1, false);
      g.add_op(OP_INDEX, {beta}, b, {k});
      const int prod = g.add_slot(1, false);
      g.add_op(OP_MUL, {xn, b}, prod);
      const int sum = g.add_slot(1, false);
      g.add_op(OP_ADD, {a, prod}, sum);
      g.add_op(OP_SET_INDEX_INPLACE, {mu, sum}, mu, {n + k * N});
    }
  const int y = g.add_slot((int64_t)N * K, false);
  fills.emplace_back(y, std::vector<double>((size_t)N * K, 0.5));
  const int lp = g.add_slot(1, false);
  const int id =
      stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
  g.ops[id].variant = 0x06;
  std::vector<int> terms{lp};
  const RerollStats st = reroll(g, fills, terms, {});
  expect("column fill fuses every row block", st.regions == N);
  return st.lane_steps + st.list_steps;
}

static void test_column_fill_cost() {
  const int64_t small = column_fill_steps(1000);
  const int64_t big = column_fill_steps(2000);
  std::printf("  column fill reroll: N=1000 %lld steps, N=2000 %lld (%.1fx)\n",
              (long long)small, (long long)big, (double)big / (double)small);
  expect("column fill work stays linear", big < 3 * small);
}

static void test_write_fusion() {
  using namespace writefuse;
  for (int start : {0, 1}) {
    const int L = 8;
    Built b = build(L, start);
    Graph ref = b.g;
    reduce_into_result(ref, b.terms);
    const std::vector<double> want = run_grad(std::move(ref), b.fills);

    std::vector<int> tt = b.terms;
    Fills f2 = b.fills;
    const RerollStats st = reroll(b.g, f2, tt, {});
    const std::string tag = start ? "window" : "whole";
    expect((tag + " regions==1").c_str(), st.regions == 1);
    expect((tag + " records element-store disposition").c_str(),
           st.element_store == 1);
    expect((tag + " one gather").c_str(), count(b.g, OP_GATHER) == 1);
    expect((tag + " no element writes left").c_str(),
           count(b.g, OP_SET_INDEX_INPLACE) == 0);
    // Covering the vector needs no store; a window has to keep one.
    expect((tag + " store count").c_str(),
           count(b.g, OP_SET_SLICE) == (start ? 1 : 0));
    expect((tag + " op count").c_str(),
           b.g.ops.size() == (size_t)(start ? 3 : 2));
    reduce_into_result(b.g, tt);
    const std::vector<double> got = run_grad(std::move(b.g), f2);
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close((tag + " v" + std::to_string(i)).c_str(), got[i], want[i]);
  }
}

// `mu[n] = (x[n] < xc ? beta[1] : beta[2]) * x[n]` unrolled: per lane
// {COMPARE, INDEX, INDEX, SELECT, SUB, MUL, store}. xc is read by the compare
// and by the SUB of the next statement: a comparison passes no adjoint, so
// that is not two readers of one active scalar. The lanes widen to one
// COMPARE and one SELECT with broadcast arms. The select's backward adds the
// lanes to an arm in descending order, as the scalar lanes' reverse sweep
// does, so the value and beta's gradient match the scalar graph bit for bit;
// xc's gradient goes through the widened SUB's broadcast sum.
static void test_select_lanes_widen() {
  const int L = 8;
  Graph g;
  Fills fills;
  const int beta = g.add_slot(2, true);
  const int xc = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  const int mu = g.add_slot(L, false);
  fills.emplace_back(mu, std::vector<double>((size_t)L, 0.0));
  const int y = g.add_slot(L, false);
  std::vector<double> yv((size_t)L);
  for (int l = 0; l < L; ++l) yv[(size_t)l] = 0.3 * l - 0.7;
  fills.emplace_back(y, yv);
  for (int l = 0; l < L; ++l) {
    const int x = g.add_slot(1, false);
    fills.emplace_back(x, std::vector<double>{0.1 * l + 0.01 * (l % 3)});
    const int c = g.add_slot(1, false), b1 = g.add_slot(1, false),
              b2 = g.add_slot(1, false), s = g.add_slot(1, false),
              d = g.add_slot(1, false), m = g.add_slot(1, false),
              v = g.add_slot(1, false);
    g.add_op(OP_COMPARE, {x, xc}, c);
    g.add_op(OP_INDEX, {beta}, b1, {0});
    g.add_op(OP_INDEX, {beta}, b2, {1});
    g.add_op(OP_SELECT, {c, b1, b2}, s);
    g.add_op(OP_SUB, {x, xc}, d);
    g.add_op(OP_MUL, {s, x}, m);
    g.add_op(OP_ADD, {m, d}, v);
    g.add_op(OP_SET_INDEX_INPLACE, {mu, v}, mu, {l});
  }
  const int lp = g.add_slot(1, false);
  const int id =
      stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
  g.ops[(size_t)id].variant = 0x06;
  std::vector<int> terms{lp};
  Graph ref = g;
  reduce_into_result(ref, terms);
  // fill_at puts params at 0.2, 0.3, 0.4, 0.2, so xc = 0.4 splits the lanes.
  const std::vector<double> want = run_grad(std::move(ref), fills);

  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, terms, {});
  expect("select lanes: one region", st.regions == 1);
  int compares = 0, selects = 0;
  for (const Op& op : g.ops) {
    if (op.opcode == OP_COMPARE) compares += g.slots[(size_t)op.out].len == L;
    if (op.opcode == OP_SELECT) selects += g.slots[(size_t)op.out].len == L;
  }
  expect("select lanes: one widened compare", compares == 1);
  expect("select lanes: one widened select", selects == 1);
  reduce_into_result(g, terms);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("select lanes: sizes", got.size() == want.size() && want.size() == 5);
  if (got.size() != want.size() || want.size() != 5) return;
  expect("select lanes: value bitwise", got[0] == want[0]);
  expect("select lanes: beta[1] gradient bitwise", got[1] == want[1]);
  expect("select lanes: beta[2] gradient bitwise", got[2] == want[2]);
  expect("select lanes: both arms taken", want[1] != 0 && want[2] != 0);
  expect_close("select lanes: xc gradient", got[3], want[3]);
  expect("select lanes: sigma gradient bitwise", got[4] == want[4]);
}

// The select and compare kernels directly. One vector select must equal N
// scalar selects run in reverse order, bit for bit, and never touch an
// untaken arm's adjoint, whatever that arm's value is.
static void test_select_kernel() {
  const Kernel* sel = find_kernel(OP_SELECT);
  const Kernel* cmp = find_kernel(OP_COMPARE);
  expect("select kernel registered", sel && sel->forward && sel->backward);
  expect("compare kernel registered", cmp && cmp->forward && !cmp->backward);
  if (!sel || !cmp) return;
  const double inf = INFINITY, nan = NAN;
  // Compare: a vector against a broadcast scalar, every variant 0-5.
  {
    double a[4] = {-1, 0.5, nan, 2}, b = 0.5, out[4];
    const bool want[6][4] = {{1, 0, 0, 0}, {1, 1, 0, 0}, {0, 0, 0, 1},
                             {0, 1, 0, 1}, {0, 1, 0, 0}, {1, 0, 1, 1}};
    for (uint8_t v = 0; v < 6; ++v) {
      KernelCtx c;
      c.n_in = 2;
      c.in[0] = {a, 4};
      c.in[1] = {&b, 1};
      c.out = {out, 4};
      c.variant = v;
      cmp->forward(c);
      for (int i = 0; i < 4; ++i)
        expect("compare vector lane", out[i] == (want[v][i] ? 1.0 : 0.0));
    }
  }
  // Select: lanes 0 and 2 take a, lanes 1 and 3 take b. The untaken values
  // are NaN and infinite. a is broadcast, b is a vector.
  double cond[4] = {1, 0, 1, 0};
  double a = 3.0, b[4] = {nan, -7.0, inf, 9.0};
  double out[4];
  KernelCtx f;
  f.n_in = 3;
  f.in[0] = {cond, 4};
  f.in[1] = {&a, 1};
  f.in[2] = {b, 4};
  f.out = {out, 4};
  sel->forward(f);
  expect("select forward lanes",
         out[0] == 3.0 && out[1] == -7.0 && out[2] == 3.0 && out[3] == 9.0);
  // Seeds whose sum depends on the order: descending gives 1, ascending 0.
  double dout[4] = {1.0, nan, 1e16, inf};
  double cond_b[4] = {1, 0, 1, 1};
  dout[1] = -1e16;
  cond_b[1] = 1;
  cond_b[3] = 0;
  double adj_a = 0.0, adj_b[4] = {-0.0, 0.0, nan, 0.0};
  KernelCtx r = f;
  r.in[0] = {cond_b, 4};
  r.in_adj[1] = {&adj_a, 1};
  r.in_adj[2] = {adj_b, 4};
  r.out_adj_vec = {dout, 4};
  sel->backward(r);
  // Scalar reference: the same selects one lane at a time, in reverse.
  double want_a = 0.0, want_b[4] = {-0.0, 0.0, nan, 0.0};
  for (int i = 3; i >= 0; --i) {
    KernelCtx one;
    one.n_in = 3;
    one.in[0] = {&cond_b[i], 1};
    one.in[1] = {&a, 1};
    one.in[2] = {&b[i], 1};
    double o = 0;
    one.out = {&o, 1};
    one.out_adj = dout[i];
    one.in_adj[1] = {&want_a, 1};
    one.in_adj[2] = {&want_b[i], 1};
    sel->backward(one);
  }
  expect("select broadcast arm sums lanes descending", adj_a == 1.0);
  expect("select vector equals scalar selects", adj_a == want_a);
  expect("select untaken -0 adjoint untouched",
         adj_b[0] == 0 && std::signbit(adj_b[0]));
  expect("select untaken NaN adjoint untouched", std::isnan(adj_b[2]));
  expect("select taken infinite seed", adj_b[3] == inf);
  expect("select untaken lane 1 untouched", adj_b[1] == 0.0);
  // A data arm has no adjoint: the backward must skip it.
  KernelCtx data_arm = r;
  data_arm.in_adj[1] = {nullptr, 1};
  double adj_b2[4] = {0, 0, 0, 0};
  data_arm.in_adj[2] = {adj_b2, 4};
  sel->backward(data_arm);
  expect("select data arm skipped", adj_b2[3] == inf && adj_b2[0] == 0);
}

static void test_select_compare_traits() {
  expect("OP_SELECT widenable",
         has_op_trait(OP_SELECT, op_trait::kRerollWidenable));
  expect("OP_COMPARE widenable",
         has_op_trait(OP_COMPARE, op_trait::kRerollWidenable));
  // The select's backward reads its condition.
  expect("OP_SELECT not value-free",
         !has_op_trait(OP_SELECT, op_trait::kBackwardValueFree));
  Op select;
  select.opcode = OP_SELECT;
  select.n_in = 3;
  select.in[0] = 0;
  select.in[1] = 1;
  select.in[2] = 2;
  select.out = 3;
  expect("OP_SELECT is pure", is_pure_dce_op(select));
  Op compare = select;
  compare.opcode = OP_COMPARE;
  compare.n_in = 2;
  expect("OP_COMPARE is pure", is_pure_dce_op(compare));
}

// Nine stores per lane, all with one signature: the period (18 ops) is the
// ninth recurrence of the first store, behind eight shorter distances inside
// one body.
static void test_write_fusion_many_stores() {
  const int L = 8, K = 9, J = 5;
  Graph g;
  Fills fills;
  const int sigma = g.add_slot(1, true);
  std::vector<int> a(K), y(K);
  for (int k = 0; k < K; ++k) {
    a[k] = g.add_slot(J, true);
    y[k] = g.add_slot(L, false);
    fills.emplace_back(y[k], std::vector<double>((size_t)L, 0.0));
  }
  for (int l = 0; l < L; ++l)
    for (int k = 0; k < K; ++k) {
      const int v = g.add_slot(1, false);
      g.add_op(OP_INDEX, {a[k]}, v, {(l + k) % J});
      g.add_op(OP_SET_INDEX_INPLACE, {y[k], v}, y[k], {l});
    }
  const int ydata = g.add_slot(L, false);
  std::vector<double> yv((size_t)L);
  for (int l = 0; l < L; ++l) yv[(size_t)l] = 0.3 * l - 1.0;
  fills.emplace_back(ydata, yv);
  std::vector<int> terms;
  for (int k = 0; k < K; ++k) {
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(g, OP_NORMAL_LPDF,
                                                 {ydata, y[k], sigma}, lp);
    g.ops[(size_t)id].variant = 0x06;
    terms.push_back(lp);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  const RerollStats st = reroll(g, fills, terms, {});
  expect("many stores regions==1", st.regions == 1);
  expect("many stores no element writes left",
         writefuse::count(g, OP_SET_INDEX_INPLACE) == 0);
  reduce_into_result(g, terms);
  const std::vector<double> got = run_grad(std::move(g), fills);
  expect("many stores sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("many stores v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

// (j) What write-side fusion must refuse. Each case leaves the run alone:
// redirecting later readers to the fused value is only sound when nothing
// else observes the vector mid-run, writes it afterwards, or reads it from
// outside the graph entirely.
static void test_write_fusion_bails() {
  using namespace writefuse;
  {  // a strided run fuses into OP_SET_SLICE_STRIDED, gradients preserved
    Built b = build(8, 0, 2);
    Graph ref = b.g;
    reduce_into_result(ref, b.terms);
    const std::vector<double> want = run_grad(std::move(ref), b.fills);
    Fills f2 = b.fills;
    std::vector<int> tt = b.terms;
    reroll(b.g, f2, tt, {});
    expect("strided writes fused", count(b.g, OP_SET_INDEX_INPLACE) == 0 &&
                                       count(b.g, OP_SET_SLICE_STRIDED) == 1);
    reduce_into_result(b.g, tt);
    const std::vector<double> got = run_grad(std::move(b.g), f2);
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close(("strided v" + std::to_string(i)).c_str(), got[i], want[i]);
  }
  {  // indices marching backwards: no positive stride, no fusion
    Built b = build(8, 14, -2);
    Fills f2 = b.fills;
    std::vector<int> tt = b.terms;
    const size_t before = b.g.ops.size();
    reroll(b.g, f2, tt, {});
    expect("descending writes not fused",
           count(b.g, OP_SET_INDEX_INPLACE) == 8 && b.g.ops.size() == before);
  }
  {  // the vector is a root: something outside the graph reads it
    Built b = build(8, 0);
    Fills f2 = b.fills;
    std::vector<int> tt = b.terms;
    const size_t before = b.g.ops.size();
    reroll(b.g, f2, tt, {b.y_hat});
    expect("root vector not fused",
           count(b.g, OP_SET_INDEX_INPLACE) == 8 && b.g.ops.size() == before);
  }
  {  // a later op writes the vector again: the run still fuses, into the
     // STORE form, and the later write chains onto the store's output --
     // the interleaved-block shape (dogs) in miniature.
    Graph g;
    Fills fills;
    const int a = g.add_slot(5, true), sigma = g.add_slot(1, true);
    const int yh = g.add_slot(8, false);
    fills.emplace_back(yh, std::vector<double>(8, 0.0));
    const int yd = g.add_slot(8, false);
    fills.emplace_back(yd, std::vector<double>(8, 0.75));
    for (int l = 0; l < 8; ++l) {
      const int v = g.add_slot(1, false);
      g.add_op(OP_INDEX, {a}, v, {l % 5});
      g.add_op(OP_SET_INDEX_INPLACE, {yh, v}, yh, {l});
    }
    const int extra = g.add_slot(1, false);
    fills.emplace_back(extra, std::vector<double>{2.5});
    g.add_op(OP_SET_INDEX_INPLACE, {yh, extra}, yh, {0});
    const int lp = g.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {yd, yh, sigma}, lp);
    g.ops[(size_t)id].variant = 0x06;
    std::vector<int> terms{lp};

    Graph ref = g;
    reduce_into_result(ref, terms);
    const std::vector<double> want = run_grad(std::move(ref), fills);

    Fills f2 = fills;
    std::vector<int> tt = terms;
    reroll(g, f2, tt, {});
    expect("later writer forces the store form",
           count(g, OP_SET_SLICE) == 1 && count(g, OP_GATHER) == 1);
    expect("later write chains, not blocks",
           count(g, OP_SET_INDEX_INPLACE) == 1);
    reduce_into_result(g, tt);
    const std::vector<double> got = run_grad(std::move(g), f2);
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close(("chain v" + std::to_string(i)).c_str(), got[i], want[i]);
  }
  {  // something reads the vector while it is still half-written
    // Built by hand with a read of y_hat inside every lane.
    Graph g2;
    Fills f2;
    const int a = g2.add_slot(5, true), sigma = g2.add_slot(1, true);
    const int yh = g2.add_slot(8, false);
    f2.emplace_back(yh, std::vector<double>(8, 0.0));
    const int yd = g2.add_slot(8, false);
    f2.emplace_back(yd, std::vector<double>(8, 0.75));
    std::vector<int> terms;
    for (int l = 0; l < 8; ++l) {
      const int v = g2.add_slot(1, false);
      g2.add_op(OP_INDEX, {a}, v, {l % 5});
      g2.add_op(OP_SET_INDEX_INPLACE, {yh, v}, yh, {l});
      const int peek = g2.add_slot(1, false);
      g2.add_op(OP_INDEX, {yh}, peek, {0});  // mid-run reader
    }
    const int lp = g2.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g2, OP_NORMAL_LPDF, {yd, yh, sigma}, lp);
    g2.ops[(size_t)id].variant = 0x06;
    terms.push_back(lp);
    std::vector<int> tt = terms;
    reroll(g2, f2, tt, {});
    expect("mid-run reader blocks fusion",
           count(g2, OP_SET_INDEX_INPLACE) == 8);
  }
}

// `mu[e] += a[l % J] * c_l`; `read_shift` reads another element instead.
namespace rmwlanes {

struct Built {
  Graph g;
  Fills fills;
  std::vector<int> terms;
  int mu = -1, a = -1, sigma = -1;
};

Built build(int L, int start = 0, int stride = 1, int read_shift = 0,
            int64_t tail = 0) {
  Built b;
  Graph& g = b.g;
  const int J = 5;
  const int t0 = g.add_slot(1, true);
  b.a = g.add_slot(J, true);
  b.sigma = g.add_slot(1, true);
  const int64_t last = start + (int64_t)(L - 1) * stride;
  const int64_t vlen = last + 1 + tail + (read_shift > 0 ? read_shift : 0);
  b.mu = g.add_slot(vlen, false);
  g.add_op(OP_REP_VEC, {t0}, b.mu);
  const int ydata = g.add_slot(vlen, false);
  std::vector<double> yv((size_t)vlen);
  for (int64_t k = 0; k < vlen; ++k) yv[(size_t)k] = 0.4 * (double)k - 1.0;
  b.fills.emplace_back(ydata, yv);
  for (int l = 0; l < L; ++l) {
    const int e = start + l * stride;
    const int m = g.add_slot(1, false);
    g.add_op(OP_INDEX, {b.mu}, m, {e + read_shift});
    const int r = g.add_slot(1, false);
    g.add_op(OP_INDEX, {b.a}, r, {l % J});
    const int c = g.add_slot(1, false);
    b.fills.emplace_back(c, std::vector<double>{0.3 + 0.07 * (l % 11)});
    const int h = g.add_slot(1, false);
    g.add_op(OP_MUL, {r, c}, h);
    const int v = g.add_slot(1, false);
    g.add_op(OP_ADD, {m, h}, v);
    g.add_op(OP_SET_INDEX_INPLACE, {b.mu, v}, b.mu, {e});
  }
  const int lp = g.add_slot(1, false);
  const int id = stanli::testutil::add_density(g, OP_NORMAL_LPDF,
                                               {ydata, b.mu, b.sigma}, lp);
  g.ops[(size_t)id].variant = 0x06;
  b.terms.push_back(lp);
  return b;
}

int reads_of(const Graph& g, int vec) {
  int n = 0;
  for (const Op& op : g.ops) n += op.opcode == OP_INDEX && op.in[0] == vec;
  return n;
}

std::vector<double> reference(const Built& b) {
  Graph ref = b.g;
  reduce_into_result(ref, b.terms);
  return run_grad(std::move(ref), b.fills);
}

}  // namespace rmwlanes

static void test_read_modify_write_lanes() {
  using namespace rmwlanes;
  struct Case {
    const char* name;
    int start, stride;
    int64_t tail;
    int stores_left, slice_stores;
  };
  const Case cases[] = {
      {"whole", 0, 1, 0, 0, 0},
      {"window", 2, 1, 3, 0, 1},
      {"comb", 1, 2, 0, 0, 1},
  };
  for (const Case& c : cases) {
    const std::string tag = c.name;
    Built b = build(16, c.start, c.stride, 0, c.tail);
    const std::vector<double> want = reference(b);
    std::vector<int> tt = b.terms;
    Fills f2 = b.fills;
    const RerollStats profiled = reroll(b.g, f2, tt, {});
    expect((tag + " rmw regions").c_str(), profiled.regions == 1);
    expect((tag + " rmw element store recorded").c_str(),
           profiled.element_store == 1);
    expect((tag + " rmw no element writes left").c_str(),
           writefuse::count(b.g, OP_SET_INDEX_INPLACE) == c.stores_left);
    expect((tag + " rmw no scalar reads of the vector").c_str(),
           reads_of(b.g, b.mu) == 0);
    const size_t ops16 = b.g.ops.size();
    reduce_into_result(b.g, tt);
    const std::vector<double> got = run_grad(std::move(b.g), f2);
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close((tag + " rmw v" + std::to_string(i)).c_str(), got[i],
                   want[i]);

    Built big = build(64, c.start, c.stride, 0, c.tail);
    std::vector<int> tt64 = big.terms;
    Fills f64 = big.fills;
    reroll(big.g, f64, tt64, {});
    expect((tag + " rmw op count independent of lanes").c_str(),
           big.g.ops.size() == ops16);
  }
}

static void adjacent_loops(int L, Graph& g, Fills& fills,
                           std::vector<int>& terms, int loops = 2,
                           bool last_lane_escapes = false) {
  const int J = 5;
  const int t0 = g.add_slot(1, true), a = g.add_slot(J, true);
  const int sigma = g.add_slot(1, true);
  std::vector<int> mus((size_t)loops), ys((size_t)loops);
  for (int v = 0; v < loops; ++v) {
    mus[(size_t)v] = g.add_slot(L, false);
    g.add_op(OP_REP_VEC, {t0}, mus[(size_t)v]);
    ys[(size_t)v] = g.add_slot(L, false);
    std::vector<double> yv((size_t)L);
    for (int k = 0; k < L; ++k) yv[(size_t)k] = 0.4 * k - 1.0 + v;
    fills.emplace_back(ys[(size_t)v], yv);
  }
  int stage = 0;
  std::vector<int> last_values;
  for (int v = 0; v < loops; ++v) {
    const int mu = mus[(size_t)v];
    for (int l = 0; l < L; ++l, ++stage) {
      const int m = g.add_slot(1, false);
      g.add_op(OP_INDEX, {mu}, m, {l});
      const int r = g.add_slot(1, false);
      g.add_op(OP_INDEX, {a}, r, {(l + v) % J});
      const int c = g.add_slot(1, false);
      fills.emplace_back(c, std::vector<double>{0.3 + 0.07 * (stage % 11)});
      const int h = g.add_slot(1, false);
      g.add_op(OP_MUL, {r, c}, h);
      const int s = g.add_slot(1, false);
      g.add_op(OP_ADD, {m, h}, s);
      g.add_op(OP_SET_INDEX_INPLACE, {mu, s}, mu, {l});
      if (l == L - 1) last_values.push_back(s);
    }
  }
  for (int v = 0; v < loops; ++v) {
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(
        g, OP_NORMAL_LPDF, {ys[(size_t)v], mus[(size_t)v], sigma}, lp);
    g.ops[(size_t)id].variant = 0x06;
    terms.push_back(lp);
  }
  // A later read of mu[L] that store forwarding pointed at the stored value.
  if (last_lane_escapes)
    for (int s : last_values) {
      const int sq = g.add_slot(1, false);
      g.add_op(OP_MUL, {s, s}, sq);
      terms.push_back(sq);
    }
}

static void test_read_modify_write_adjacent_loops() {
  Graph g;
  Fills fills;
  std::vector<int> terms;
  adjacent_loops(16, g, fills, terms);
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);
  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("adjacent loops: both fused", st.regions == 2);
  expect("adjacent loops: no element writes left",
         writefuse::count(g, OP_SET_INDEX_INPLACE) == 0);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("adjacent loops v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

// Each loop's last lane stays scalar because its value escapes. Its scan
// fails over a run of matching lanes that reaches into every later loop, and
// that failure must not skip the loops after the next fused one.
static void test_read_modify_write_loops_after_escaping_lanes() {
  const int L = 16, loops = 4;
  Graph g;
  Fills fills;
  std::vector<int> terms;
  adjacent_loops(L, g, fills, terms, loops, true);
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);
  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("escaping last lanes: every loop fused", st.regions == loops);
  expect("escaping last lanes: only the last lanes stay scalar",
         writefuse::count(g, OP_SET_INDEX_INPLACE) == loops);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("escaping last lanes v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

static void test_read_modify_write_working_set_is_linear() {
  const int L = 20000;
  Graph g;
  Fills fills;
  std::vector<int> terms;
  adjacent_loops(L, g, fills, terms);
  largest_request = 0;
  const RerollStats st = reroll(g, fills, terms, {});
  expect("adjacent loops at scale: both fused", st.regions == 2);
  expect("adjacent loops at scale: largest allocation is linear in lanes",
         largest_request.load() < (size_t)L * 1024);
}

static void test_read_modify_write_recurrence_stays_scalar() {
  using namespace rmwlanes;
  for (int shift : {-1, 1}) {
    const std::string tag = shift < 0 ? "recurrence" : "read ahead";
    Built b = build(16, 1, 1, shift);
    const std::vector<double> want = reference(b);
    std::vector<int> tt = b.terms;
    Fills f2 = b.fills;
    const size_t before = b.g.ops.size();
    reroll(b.g, f2, tt, {});
    expect((tag + " not fused").c_str(),
           writefuse::count(b.g, OP_SET_INDEX_INPLACE) == 16 &&
               b.g.ops.size() == before);
    reduce_into_result(b.g, tt);
    const std::vector<double> got = run_grad(std::move(b.g), f2);
    expect((tag + " exact value and gradient").c_str(), got == want);
  }
}

// Reroll creates slice stores after the compiler's first in-place pass has
// already run. Two disjoint comb runs model Mtbh's column fills: the first
// store must copy its fill-backed base, while the second can reuse that fresh
// result when the pass runs again.
// Six lanes per region, not reroll's four-lane floor: two OP_INDEX/
// OP_SET_INDEX_INPLACE positions priced honestly (reroll.cpp's cost model)
// need more than the floor to beat staying scalar by more than a rounding
// error, the same bar partition.cpp's bucket pricing applies.
static void test_post_reroll_slice_inplace() {
  const int kLanes = 6;
  const int n = 2 * kLanes;
  Graph g;
  Fills fills;
  const int a = g.add_slot(n, true), sigma = g.add_slot(1, true);
  const int yh = g.add_slot(n, false);
  fills.emplace_back(yh, std::vector<double>((size_t)n, -0.25));
  const int yd = g.add_slot(n, false);
  fills.emplace_back(yd, std::vector<double>((size_t)n, 0.75));

  for (int l = 0; l < kLanes; ++l) {
    const int v = g.add_slot(1, false);
    g.add_op(OP_INDEX, {a}, v, {l});
    g.add_op(OP_SET_INDEX_INPLACE, {yh, v}, yh, {2 * l});
  }
  // A non-lane scalar op separates the two affine store regions.
  const int sep = g.add_slot(1, false);
  g.add_op(OP_SUM_VEC, {a}, sep);
  for (int l = 0; l < kLanes; ++l) {
    const int v = g.add_slot(1, false);
    g.add_op(OP_INDEX, {a}, v, {kLanes + l});
    g.add_op(OP_SET_INDEX_INPLACE, {yh, v}, yh, {1 + 2 * l});
  }
  const int lp = g.add_slot(1, false);
  const int id =
      stanli::testutil::add_density(g, OP_NORMAL_LPDF, {yd, yh, sigma}, lp);
  g.ops[(size_t)id].variant = 0x06;
  std::vector<int> terms{sep, lp};

  Graph ref = g;
  std::vector<int> ref_terms = terms;
  reduce_into_result(ref, ref_terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  Fills optimized_fills = fills;
  std::vector<int> optimized_terms = terms;
  reroll(g, optimized_fills, optimized_terms, {});
  expect("reroll made two strided stores",
         writefuse::count(g, OP_SET_SLICE_STRIDED) == 2);
  std::vector<int> roots = optimized_terms;
  expect("post-reroll rewrites later slice",
         make_inplace_updates(g, roots) == 1);
  expect("post-reroll preserves first copy",
         writefuse::count(g, OP_SET_SLICE_STRIDED) == 1 &&
             writefuse::count(g, OP_SET_SLICE_STRIDED_INPLACE) == 1);
  reduce_into_result(g, optimized_terms);

  Executor ex(std::move(g));
  for (const auto& f : optimized_fills) {
    double* p = ex.value_ptr(f.first);
    for (size_t j = 0; j < f.second.size(); ++j) p[j] = f.second[j];
  }
  for (int64_t i = 0; i < ex.n_params(); ++i) ex.params_data()[i] = fill_at(i);
  std::vector<double> first(1 + ex.n_params()), second(1 + ex.n_params());
  first[0] = ex.gradient(first.data() + 1);
  second[0] = ex.gradient(second.data() + 1);
  for (size_t i = 0; i < want.size() && i < first.size(); ++i) {
    expect_close(("post-reroll v" + std::to_string(i)).c_str(), first[i],
                 want[i]);
    expect_close(("post-reroll repeat v" + std::to_string(i)).c_str(),
                 second[i], first[i]);
  }
}

// (k) The losscurve shape: a run whose value chain is scalar end to end,
// because its lane-varying inputs all come from HOISTED producers. Widening
// such an op hands the kernels scalar inputs with a vector output, and their
// scalar-x-scalar paths write element 0 only -- the rest of the window
// filled with arena zeros. Found by the corpus A/B (losscurve_sislob,
// deviation 1.14e+00); the fix keeps the chain scalar and broadcasts at the
// store.
static void test_write_fusion_scalar_chain() {
  const int L = 8;
  Graph g;
  Fills fills;
  const int a = g.add_slot(5, true), sigma = g.add_slot(1, true);
  const int yh = g.add_slot(L + 4, false);
  fills.emplace_back(yh, std::vector<double>((size_t)L + 4, 0.25));
  const int yd = g.add_slot(L + 4, false);
  fills.emplace_back(yd, std::vector<double>((size_t)L + 4, 0.75));
  const int c2 = g.add_slot(1, false);
  fills.emplace_back(c2, std::vector<double>{1.75});
  for (int l = 0; l < L; ++l) {
    // Same element of `a` every lane -> the INDEX hoists; the MUL's inputs
    // are then a hoisted scalar and an invariant scalar.
    const int v = g.add_slot(1, false);
    g.add_op(OP_INDEX, {a}, v, {2});
    const int m = g.add_slot(1, false);
    g.add_op(OP_MUL, {v, c2}, m);
    g.add_op(OP_SET_INDEX_INPLACE, {yh, m}, yh, {l});
  }
  const int lp = g.add_slot(1, false);
  const int id =
      stanli::testutil::add_density(g, OP_NORMAL_LPDF, {yd, yh, sigma}, lp);
  g.ops[(size_t)id].variant = 0x06;
  std::vector<int> terms{lp};

  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  Fills f2 = fills;
  std::vector<int> tt = terms;
  RerollStats st = reroll(g, f2, tt, {});
  expect("scalar-chain region rewrote", st.regions == 1);
  int repv = 0;
  for (const Op& op : g.ops) repv += op.opcode == OP_REP_VEC;
  expect("scalar value broadcast once", repv == 1);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("scalar-chain v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

// The dogs shape: per lane, two data exponents index a data vector and raise
// a scalar parameter, and the product is the lane's target term. POW is
// widened with a broadcast base and a per-lane exponent.
static void test_pow_widens() {
  const int L = 8;
  Graph g;
  Fills fills;
  const int a = g.add_slot(1, true), b = g.add_slot(1, true);
  const int shock = g.add_slot(L, false), avoid = g.add_slot(L, false);
  std::vector<double> sv((size_t)L), av((size_t)L);
  for (int l = 0; l < L; ++l) {
    sv[(size_t)l] = (double)(l % 4);
    av[(size_t)l] = (double)(l / 2);
  }
  fills.emplace_back(shock, sv);
  fills.emplace_back(avoid, av);
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int s = g.add_slot(1, false);
    g.add_op(OP_INDEX, {shock}, s, {l});
    const int v = g.add_slot(1, false);
    g.add_op(OP_INDEX, {avoid}, v, {l});
    const int pa = g.add_slot(1, false);
    g.add_op(OP_POW, {a, s}, pa);
    const int pb = g.add_slot(1, false);
    g.add_op(OP_POW, {b, v}, pb);
    const int t = g.add_slot(1, false);
    g.add_op(OP_MUL, {pa, pb}, t);
    terms.push_back(t);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  RerollStats st = reroll(g, f2, tt, {});
  expect("pow regions==1", st.regions == 1);
  // The indexed constants become the lanes' exponent vectors, so the INDEX
  // ops elide: 2 POW + MUL + SUM_VEC.
  expect("pow ops==4", g.ops.size() == 4);
  expect("pow one term", tt.size() == 1);
  int widened = 0;
  for (const Op& op : g.ops)
    if (op.opcode == OP_POW) widened += g.slots[(size_t)op.out].len == L;
  expect("both pows widened", widened == 2);
  g.result_slot = tt[0];
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("pow sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("pow v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// ---- vector lanes: a lane is one row of a container ----------------------

namespace rowlanes {

// Row l of a column-major R x C matrix reads as SLICE_STRIDED {l, R}; row l
// of an array of C-vectors as SLICE {l * C}.
enum class Rows { kMatrix, kArray };

struct Built {
  Graph g;
  Fills fills;
  std::vector<int> terms;
  int base = -1;
  std::vector<std::vector<int>> outcomes;   // density lanes: y per lane
  std::vector<std::vector<double>> rowval;  // store lanes: x per lane
};

int flat(Rows rows, int L, int C, int l, int k) {
  return rows == Rows::kMatrix ? l + L * k : l * C + k;
}

// L lanes {SLICE row l of a parameter base; BERNOULLI_LOGIT(row) with C
// outcomes} -> target terms: the dogs likelihood. extra_rows > 0 leaves
// rows the lanes never read.
Built build_density(int L, int C, Rows rows, int extra_rows = 0) {
  Built b;
  Graph& g = b.g;
  const int R = L + extra_rows;
  b.base = g.add_slot((int64_t)R * C, true);
  for (int l = 0; l < L; ++l) {
    const int row = g.add_slot(C, false);
    if (rows == Rows::kMatrix)
      g.add_op(OP_SLICE_STRIDED, {b.base}, row, {l, R});
    else
      g.add_op(OP_SLICE, {b.base}, row, {l * C});
    std::vector<int> y((size_t)C);
    for (int k = 0; k < C; ++k) y[(size_t)k] = (l * 7 + k * 3) % 2;
    const int lp = g.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g, OP_BERNOULLI_LOGIT_LPMF, {row}, lp, y);
    g.ops[(size_t)id].variant = 0x81;
    b.outcomes.push_back(y);
    b.terms.push_back(lp);
  }
  return b;
}

Built build_density_shared_row(int L, int C, Rows rows) {
  Built b;
  Graph& g = b.g;
  b.base = g.add_slot((int64_t)L * C, true);
  const int shared = g.add_slot(1, true);
  for (int l = 0; l < L; ++l) {
    const int row = g.add_slot(C, false);
    if (rows == Rows::kMatrix)
      g.add_op(OP_SLICE_STRIDED, {b.base}, row, {l, L});
    else
      g.add_op(OP_SLICE, {b.base}, row, {l * C});
    const int fixed = g.add_slot(1, false);
    if (rows == Rows::kMatrix)
      g.add_op(OP_SLICE_STRIDED, {shared}, fixed, {0, 1});
    else
      g.add_op(OP_SLICE, {shared}, fixed, {0});
    const int combined = g.add_slot(C, false);
    g.add_op(OP_ADD, {row, fixed}, combined);
    std::vector<int> y((size_t)C);
    for (int k = 0; k < C; ++k) y[(size_t)k] = (l * 7 + k * 3) % 2;
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(g, OP_BERNOULLI_LOGIT_LPMF,
                                                 {combined}, lp, y);
    g.ops[(size_t)id].variant = 0x81;
    b.outcomes.push_back(y);
    b.terms.push_back(lp);
  }
  return b;
}

// L lanes {INDEX beta[0]; INDEX beta[1]; FMA(b1, x row, b0); store to row l}
// filling a declared R x C matrix, then one density over the whole matrix.
// Lane 0 writes the fill-backed declaration functionally, the rest in place.
Built build_store(int L, int C, Rows rows, int extra_rows = 0,
                  bool later_write = false) {
  Built b;
  Graph& g = b.g;
  const int R = L + extra_rows;
  const int beta = g.add_slot(2, true);
  const int sigma = g.add_slot(1, true);
  const int decl = g.add_slot((int64_t)R * C, false);
  b.fills.emplace_back(decl, std::vector<double>((size_t)(R * C), 0.0));
  b.base = g.add_slot((int64_t)R * C, false);
  const int ydata = g.add_slot((int64_t)R * C, false);
  std::vector<double> yv((size_t)(R * C));
  for (size_t i = 0; i < yv.size(); ++i) yv[i] = 0.3 * (double)i - 1.0;
  b.fills.emplace_back(ydata, yv);
  for (int l = 0; l < L; ++l) {
    const int b0 = g.add_slot(1, false);
    g.add_op(OP_INDEX, {beta}, b0, {0});
    const int b1 = g.add_slot(1, false);
    g.add_op(OP_INDEX, {beta}, b1, {1});
    const int x = g.add_slot(C, false);
    std::vector<double> xv((size_t)C);
    for (int k = 0; k < C; ++k) xv[(size_t)k] = 0.5 * l + 0.25 * k - 1.0;
    b.fills.emplace_back(x, xv);
    b.rowval.push_back(xv);
    const int v = g.add_slot(C, false);
    g.add_op(OP_FMA, {b1, x, b0}, v);
    const int src = l == 0 ? decl : b.base;
    if (rows == Rows::kMatrix)
      g.add_op(l == 0 ? OP_SET_SLICE_STRIDED : OP_SET_SLICE_STRIDED_INPLACE,
               {src, v}, b.base, {l, R});
    else
      g.add_op(l == 0 ? OP_SET_SLICE : OP_SET_SLICE_INPLACE, {src, v}, b.base,
               {l * C});
  }
  if (later_write) {
    const int extra = g.add_slot(C, false);
    b.fills.emplace_back(extra, std::vector<double>((size_t)C, 2.5));
    if (rows == Rows::kMatrix)
      g.add_op(OP_SET_SLICE_STRIDED_INPLACE, {b.base, extra}, b.base, {2, R});
    else
      g.add_op(OP_SET_SLICE_INPLACE, {b.base, extra}, b.base, {2 * C});
  }
  const int lp = g.add_slot(1, false);
  const int id = stanli::testutil::add_density(g, OP_NORMAL_LPDF,
                                               {ydata, b.base, sigma}, lp);
  g.ops[(size_t)id].variant = 0x06;
  b.terms.push_back(lp);
  return b;
}

int row_stores(const Graph& g) {
  return writefuse::count(g, OP_SET_SLICE) +
         writefuse::count(g, OP_SET_SLICE_INPLACE) +
         writefuse::count(g, OP_SET_SLICE_STRIDED) +
         writefuse::count(g, OP_SET_SLICE_STRIDED_INPLACE);
}

}  // namespace rowlanes

// (a, b) L row-density lanes over a matrix base and over an array of
// vectors: one density over L*C elements reading the base in place, with
// the lanes' outcomes laid out in the base's storage order.
static void test_row_density_lanes() {
  using namespace rowlanes;
  for (Rows rows : {Rows::kMatrix, Rows::kArray}) {
    const int L = 6, C = 4;
    const std::string tag =
        rows == Rows::kMatrix ? "rowdens-mat" : "rowdens-arr";
    Built b = build_density(L, C, rows);
    Graph ref = b.g;
    reduce_into_result(ref, b.terms);
    const std::vector<double> want = run_grad(std::move(ref), b.fills);

    std::vector<int> tt = b.terms;
    Fills f2 = b.fills;
    const RerollStats profiled = reroll(b.g, f2, tt, {});
    expect((tag + " regions==1").c_str(), profiled.regions == 1);
    expect((tag + " term-density disposition").c_str(),
           profiled.term_density == 1);
    expect((tag + " ops==1").c_str(), b.g.ops.size() == 1);
    expect((tag + " one term").c_str(), tt.size() == 1);
    expect((tag + " no constant materialized").c_str(),
           f2.size() == b.fills.size());
    if (b.g.ops.size() == 1) {
      const Op& d = b.g.ops[0];
      expect((tag + " density reads the base").c_str(),
             d.opcode == OP_BERNOULLI_LOGIT_LPMF && d.in[0] == b.base);
      expect((tag + " outcomes L*C").c_str(), d.n_idata == L * C);
      bool laid_out = d.n_idata == L * C;
      for (int l = 0; laid_out && l < L; ++l)
        for (int k = 0; k < C; ++k)
          if (d.idata[flat(rows, L, C, l, k)] !=
              b.outcomes[(size_t)l][(size_t)k])
            laid_out = false;
      expect((tag + " outcomes in storage order").c_str(), laid_out);
    }
    if (!tt.empty()) {
      reduce_into_result(b.g, tt);
      const std::vector<double> got = run_grad(std::move(b.g), f2);
      expect((tag + " sizes").c_str(), got.size() == want.size());
      for (size_t i = 0; i < want.size() && i < got.size(); ++i)
        expect_close((tag + " v" + std::to_string(i)).c_str(), got[i], want[i]);
    }
  }
}

// (c) L row-store lanes: the FMA chain widens to L*C, its data rows pack
// into one constant in the base's storage order, and the fused value IS
// the matrix: no per-row stores remain.
static void test_row_store_lanes() {
  using namespace rowlanes;
  for (Rows rows : {Rows::kMatrix, Rows::kArray}) {
    const int L = 6, C = 4;
    const std::string tag =
        rows == Rows::kMatrix ? "rowstore-mat" : "rowstore-arr";
    Built b = build_store(L, C, rows);
    Graph ref = b.g;
    reduce_into_result(ref, b.terms);
    const std::vector<double> want = run_grad(std::move(ref), b.fills);

    std::vector<int> tt = b.terms;
    Fills f2 = b.fills;
    const RerollStats profiled = reroll(b.g, f2, tt, {});
    expect((tag + " regions==1").c_str(), profiled.regions == 1);
    expect((tag + " element-store disposition").c_str(),
           profiled.element_store == 1);
    expect((tag + " no row stores left").c_str(), row_stores(b.g) == 0);
    expect((tag + " one FMA").c_str(), writefuse::count(b.g, OP_FMA) == 1);
    // 2 hoisted INDEX + 1 FMA + NORMAL.
    expect((tag + " ops==4").c_str(), b.g.ops.size() == 4);
    expect((tag + " one constant materialized").c_str(),
           f2.size() == b.fills.size() + 1);
    int fma_out = -1, fma_x = -1;
    for (const Op& op : b.g.ops)
      if (op.opcode == OP_FMA) {
        fma_out = op.out;
        fma_x = op.in[1];
      }
    expect((tag + " FMA widened to L*C").c_str(),
           fma_out >= 0 && b.g.slots[(size_t)fma_out].len == L * C);
    for (const Op& op : b.g.ops)
      if (op.opcode == OP_NORMAL_LPDF)
        expect((tag + " density reads the fused value").c_str(),
               op.in[1] == fma_out);
    if (f2.size() == b.fills.size() + 1) {
      const auto& packed = f2.back();
      bool laid_out =
          packed.first == fma_x && packed.second.size() == (size_t)(L * C);
      for (int l = 0; laid_out && l < L; ++l)
        for (int k = 0; k < C; ++k)
          if (packed.second[(size_t)flat(rows, L, C, l, k)] !=
              b.rowval[(size_t)l][(size_t)k])
            laid_out = false;
      expect((tag + " rows packed in storage order").c_str(), laid_out);
    }
    reduce_into_result(b.g, tt);
    const std::vector<double> got = run_grad(std::move(b.g), f2);
    expect((tag + " sizes").c_str(), got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close((tag + " v" + std::to_string(i)).c_str(), got[i], want[i]);
  }
}

// (c2) `mu[n] = transpose([0, a[n], b[n], c[n]])`: each lane builds its row
// from a shared zero and three elements with a CONCAT2 chain, then stores
// it. Packed column-major (element k of lane l at l + L*k), the lanes'
// concatenations are one CONCAT2 of the packed operands, so the chain
// widens as it is. A matrix container already has that order. An array of
// vectors is row-major: a widened chain there would copy the growing
// prefix once per link and then transpose, so instead the first column
// fills the row-major matrix and each further column goes in with one
// strided store. `lead_param` starts each row with a parameter instead of
// the shared zero.
static void test_concat_row_store_lanes() {
  using namespace rowlanes;
  for (Rows rows : {Rows::kMatrix, Rows::kArray}) {
    for (bool lead_param : {false, true}) {
      const int L = 8, C = 4;
      const std::string tag =
          std::string(rows == Rows::kMatrix ? "concat-mat" : "concat-arr") +
          (lead_param ? "-param" : "-zero");
      Graph g;
      Fills fills;
      const int sigma = g.add_slot(1, true);
      std::vector<int> elems;
      for (int k = lead_param ? 0 : 1; k < C; ++k)
        elems.push_back(g.add_slot(L, true));
      const int zero = g.add_slot(1, false);
      fills.emplace_back(zero, std::vector<double>{0.0});
      const int decl = g.add_slot((int64_t)L * C, false);
      fills.emplace_back(decl, std::vector<double>((size_t)(L * C), 0.0));
      const int base = g.add_slot((int64_t)L * C, false);
      const int ydata = g.add_slot((int64_t)L * C, false);
      std::vector<double> yv((size_t)(L * C));
      for (size_t i = 0; i < yv.size(); ++i) yv[i] = 0.3 * (double)i - 1.0;
      fills.emplace_back(ydata, yv);
      for (int l = 0; l < L; ++l) {
        std::vector<int> picked;
        for (int e : elems) {
          const int s = g.add_slot(1, false);
          g.add_op(OP_INDEX, {e}, s, {l});
          picked.push_back(s);
        }
        int row = lead_param ? picked[0] : zero;
        for (int k = 1; k < C; ++k) {
          const int next = g.add_slot(k + 1, false);
          g.add_op(OP_CONCAT2, {row, picked[(size_t)(k - !lead_param)]}, next);
          row = next;
        }
        const int src = l == 0 ? decl : base;
        if (rows == Rows::kMatrix)
          g.add_op(l == 0 ? OP_SET_SLICE_STRIDED : OP_SET_SLICE_STRIDED_INPLACE,
                   {src, row}, base, {l, L});
        else
          g.add_op(l == 0 ? OP_SET_SLICE : OP_SET_SLICE_INPLACE, {src, row},
                   base, {l * C});
      }
      const int lp = g.add_slot(1, false);
      const int id = stanli::testutil::add_density(g, OP_NORMAL_LPDF,
                                                   {ydata, base, sigma}, lp);
      g.ops[(size_t)id].variant = 0x06;
      std::vector<int> terms{lp};

      Graph ref = g;
      reduce_into_result(ref, terms);
      const std::vector<double> want = run_grad(std::move(ref), fills);
      std::vector<int> tt = terms;
      Fills f2 = fills;
      const RerollStats st = reroll(g, f2, tt, {});
      expect((tag + " regions==1").c_str(), st.regions == 1);
      expect((tag + " element-store disposition").c_str(),
             st.element_store == 1);
      expect((tag + " no element reads left").c_str(),
             writefuse::count(g, OP_INDEX) == 0);
      expect((tag + " no transpose").c_str(),
             writefuse::count(g, OP_TRANSPOSE) == 0);
      expect((tag + " one fill").c_str(),
             writefuse::count(g, OP_REP_MAT) ==
                 (rows == Rows::kArray || !lead_param));
      if (rows == Rows::kMatrix) {
        expect((tag + " no row stores left").c_str(), row_stores(g) == 0);
        expect((tag + " one CONCAT2 per link").c_str(),
               writefuse::count(g, OP_CONCAT2) == C - 1);
        for (const Op& op : g.ops)
          if (op.opcode == OP_CONCAT2)
            expect((tag + " CONCAT2 widened").c_str(),
                   g.slots[(size_t)op.out].len % L == 0 &&
                       g.slots[(size_t)op.out].len >= 2 * L);
      } else {
        expect((tag + " no CONCAT2").c_str(),
               writefuse::count(g, OP_CONCAT2) == 0);
        int column = 1;
        for (const Op& op : g.ops) {
          if (op.opcode == OP_REP_MAT)
            expect((tag + " fill covers the matrix").c_str(),
                   g.slots[(size_t)op.out].len == L * C);
          if (op.opcode != OP_SET_SLICE_STRIDED_INPLACE) continue;
          expect((tag + " column store").c_str(),
                 op.n_idata == 2 && op.idata[0] == column && op.idata[1] == C &&
                     g.slots[(size_t)op.in[1]].len == L);
          ++column;
        }
        expect((tag + " one store per further column").c_str(), column == C);
      }
      reduce_into_result(g, tt);
      const std::vector<double> got = run_grad(std::move(g), f2);
      expect((tag + " sizes").c_str(), got.size() == want.size());
      for (size_t i = 0; i < want.size() && i < got.size(); ++i)
        expect((tag + " bitwise v" + std::to_string(i)).c_str(),
               got[i] == want[i]);
    }
  }
}

// A lane that appends to a row read row-major has committed the region to
// row-major packing, where the lanes' concatenations interleave and no one
// op forms them. The lanes stay scalar.
static void test_concat_row_major_region_bails() {
  using namespace rowlanes;
  const int L = 8, C = 2;
  Graph g;
  Fills fills;
  const int sigma = g.add_slot(1, true);
  const int rowsrc = g.add_slot((int64_t)L * C, true);
  const int extra = g.add_slot(L, true);
  const int decl = g.add_slot((int64_t)L * (C + 1), false);
  fills.emplace_back(decl, std::vector<double>((size_t)(L * (C + 1)), 0.0));
  const int base = g.add_slot((int64_t)L * (C + 1), false);
  const int ydata = g.add_slot((int64_t)L * (C + 1), false);
  std::vector<double> yv((size_t)(L * (C + 1)));
  for (size_t i = 0; i < yv.size(); ++i) yv[i] = 0.2 * (double)i - 0.5;
  fills.emplace_back(ydata, yv);
  for (int l = 0; l < L; ++l) {
    const int row = g.add_slot(C, false);
    g.add_op(OP_SLICE, {rowsrc}, row, {l * C});
    const int e = g.add_slot(1, false);
    g.add_op(OP_INDEX, {extra}, e, {l});
    const int cat = g.add_slot(C + 1, false);
    g.add_op(OP_CONCAT2, {row, e}, cat);
    g.add_op(l == 0 ? OP_SET_SLICE : OP_SET_SLICE_INPLACE,
             {l == 0 ? decl : base, cat}, base, {l * (C + 1)});
  }
  const int lp = g.add_slot(1, false);
  const int id = stanli::testutil::add_density(g, OP_NORMAL_LPDF,
                                               {ydata, base, sigma}, lp);
  g.ops[(size_t)id].variant = 0x06;
  std::vector<int> terms{lp};
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);
  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("concat-rowmajor not fused", st.regions == 0);
  expect("concat-rowmajor CONCAT2 per lane",
         writefuse::count(g, OP_CONCAT2) == L);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("concat-rowmajor sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("concat-rowmajor v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

// `M[l, :] += x_l` over every row; `shift` reads another row instead.
static void test_read_modify_write_rows() {
  using rowlanes::Rows;
  for (Rows rows : {Rows::kMatrix, Rows::kArray}) {
    for (int shift : {0, 1}) {
      const int L = 6, C = 4;
      const std::string tag =
          std::string(rows == Rows::kMatrix ? "rmw-mat" : "rmw-arr") +
          (shift ? " shifted" : "");
      Graph g;
      Fills fills;
      const int t0 = g.add_slot(1, true);
      const int sigma = g.add_slot(1, true);
      const int base = g.add_slot((int64_t)L * C, false);
      g.add_op(OP_REP_VEC, {t0}, base);
      const int ydata = g.add_slot((int64_t)L * C, false);
      std::vector<double> yv((size_t)(L * C));
      for (size_t i = 0; i < yv.size(); ++i) yv[i] = 0.3 * (double)i - 1.0;
      fills.emplace_back(ydata, yv);
      const auto row_idata = [&](int l) {
        return rows == Rows::kMatrix ? std::vector<int>{l, L}
                                     : std::vector<int>{l * C};
      };
      for (int l = 0; l < L; ++l) {
        const int row = g.add_slot(C, false);
        std::vector<int> read_at = row_idata(shift ? (l + 1) % L : l);
        g.add_op(rows == Rows::kMatrix ? OP_SLICE_STRIDED : OP_SLICE, {base},
                 row, read_at);
        const int x = g.add_slot(C, false);
        std::vector<double> xv((size_t)C);
        for (int k = 0; k < C; ++k) xv[(size_t)k] = 0.5 * l + 0.25 * k - 1.0;
        fills.emplace_back(x, xv);
        const int v = g.add_slot(C, false);
        g.add_op(OP_ADD, {row, x}, v);
        g.add_op(rows == Rows::kMatrix ? OP_SET_SLICE_STRIDED_INPLACE
                                       : OP_SET_SLICE_INPLACE,
                 {base, v}, base, row_idata(l));
      }
      const int lp = g.add_slot(1, false);
      const int id = stanli::testutil::add_density(g, OP_NORMAL_LPDF,
                                                   {ydata, base, sigma}, lp);
      g.ops[(size_t)id].variant = 0x06;
      std::vector<int> terms{lp};

      Graph ref = g;
      reduce_into_result(ref, terms);
      const std::vector<double> want = run_grad(std::move(ref), fills);
      std::vector<int> tt = terms;
      Fills f2 = fills;
      const size_t before = g.ops.size();
      const RerollStats st = reroll(g, f2, tt, {});
      if (shift) {
        expect((tag + " not fused").c_str(),
               st.regions == 0 && g.ops.size() == before);
      } else {
        expect((tag + " fused").c_str(), st.regions == 1);
        expect((tag + " no row stores left").c_str(),
               rowlanes::row_stores(g) == 0);
        expect((tag + " no row reads left").c_str(),
               writefuse::count(g, OP_SLICE) +
                       writefuse::count(g, OP_SLICE_STRIDED) ==
                   0);
      }
      reduce_into_result(g, tt);
      const std::vector<double> got = run_grad(std::move(g), f2);
      expect((tag + " sizes").c_str(), got.size() == want.size());
      for (size_t i = 0; i < want.size() && i < got.size(); ++i)
        expect_close((tag + " v" + std::to_string(i)).c_str(), got[i], want[i]);
    }
  }
}

// (d) What vector lanes must leave alone: lanes that do not cover every
// row, a reduction inside the lane, and an invariant operand as wide as
// the lane.
static void test_row_lanes_bail() {
  using namespace rowlanes;
  {  // rows 0..L-1 of an (L+1)-row base: the fused op cannot read it whole
    Built b = build_density(6, 4, Rows::kMatrix, 1);
    const size_t before = b.g.ops.size();
    Fills f2 = b.fills;
    std::vector<int> tt = b.terms;
    const RerollStats st = reroll(b.g, f2, tt, {});
    expect("uncovered rows not fused",
           st.regions == 0 && b.g.ops.size() == before && tt.size() == 6);
  }
  {  // the same for row stores
    Built b = build_store(6, 4, Rows::kMatrix, 1);
    const size_t before = b.g.ops.size();
    Fills f2 = b.fills;
    std::vector<int> tt = b.terms;
    const RerollStats st = reroll(b.g, f2, tt, {});
    expect("uncovered row stores not fused",
           st.regions == 0 && b.g.ops.size() == before && row_stores(b.g) == 6);
  }
  {  // row-major rows are contiguous, so uncovered rows still fuse: one
     // window store, the remaining row keeps the declaration's values
    Built b = build_store(6, 4, Rows::kArray, 1);
    Graph ref = b.g;
    reduce_into_result(ref, b.terms);
    const std::vector<double> want = run_grad(std::move(ref), b.fills);
    Fills f2 = b.fills;
    std::vector<int> tt = b.terms;
    const RerollStats st = reroll(b.g, f2, tt, {});
    expect("uncovered row-major rows fuse into one window store",
           st.regions == 1 && row_stores(b.g) == 1 &&
               writefuse::count(b.g, OP_SET_SLICE) == 1);
    reduce_into_result(b.g, tt);
    const std::vector<double> got = run_grad(std::move(b.g), f2);
    expect("row window sizes", got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close(("row window v" + std::to_string(i)).c_str(), got[i],
                   want[i]);
  }
  {  // a later writer of the matrix: the run fuses into a whole-vector
     // store and the later write chains onto it
    Built b = build_store(6, 4, Rows::kMatrix, 0, true);
    Graph ref = b.g;
    reduce_into_result(ref, b.terms);
    const std::vector<double> want = run_grad(std::move(ref), b.fills);
    Fills f2 = b.fills;
    std::vector<int> tt = b.terms;
    const RerollStats st = reroll(b.g, f2, tt, {});
    expect("later writer forces the whole-vector store form",
           st.regions == 1 && writefuse::count(b.g, OP_SET_SLICE) == 1 &&
               writefuse::count(b.g, OP_SET_SLICE_STRIDED) == 0);
    expect("later row write chains, not blocks",
           writefuse::count(b.g, OP_SET_SLICE_STRIDED_INPLACE) == 1);
    reduce_into_result(b.g, tt);
    const std::vector<double> got = run_grad(std::move(b.g), f2);
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close(("rowstore-chain v" + std::to_string(i)).c_str(), got[i],
                   want[i]);
  }
  {  // DOT inside the lane
    const int L = 6, C = 4;
    Graph g;
    Fills fills;
    const int base = g.add_slot(L * C, true);
    const int w = g.add_slot(C, true);
    const int sigma = g.add_slot(1, true);
    std::vector<int> terms;
    for (int l = 0; l < L; ++l) {
      const int row = g.add_slot(C, false);
      g.add_op(OP_SLICE_STRIDED, {base}, row, {l, L});
      const int d = g.add_slot(1, false);
      g.add_op(OP_DOT, {row, w}, d);
      const int y = g.add_slot(1, false);
      fills.emplace_back(y, std::vector<double>{0.1 * l});
      const int lp = g.add_slot(1, false);
      const int id =
          stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, d, sigma}, lp);
      g.ops[(size_t)id].variant = 0x06;
      terms.push_back(lp);
    }
    const size_t before = g.ops.size();
    std::vector<int> tt = terms;
    const RerollStats st = reroll(g, fills, tt, {});
    expect("lane reduction not fused",
           st.regions == 0 && g.ops.size() == before);
  }
  {  // An invariant vector operand as wide as the lane tiles via OP_REP_MAT
     // (gap 2, lane-layout-unification.md) instead of blocking the region.
     // The row read is OP_SLICE_STRIDED (column-major), so the tile must
     // repeat each of mu's elements Luse times consecutively, not mu itself
     // Luse times end to end.
    const int L = 6, C = 4;
    Graph g;
    Fills fills;
    const int base = g.add_slot(L * C, true);
    const int mu = g.add_slot(C, true);
    std::vector<int> terms;
    for (int l = 0; l < L; ++l) {
      const int row = g.add_slot(C, false);
      g.add_op(OP_SLICE_STRIDED, {base}, row, {l, L});
      const int s = g.add_slot(C, false);
      g.add_op(OP_ADD, {row, mu}, s);
      const int lp = g.add_slot(1, false);
      const int id =
          stanli::testutil::add_density(g, OP_BERNOULLI_LOGIT_LPMF, {s}, lp,
                                        std::vector<int>((size_t)C, l % 2));
      g.ops[(size_t)id].variant = 0x81;
      terms.push_back(lp);
    }
    Graph ref = g;
    reduce_into_result(ref, terms);
    const std::vector<double> want = run_grad(std::move(ref), fills);

    std::vector<int> tt = terms;
    Fills f2 = fills;
    const RerollStats st = reroll(g, f2, tt, {});
    expect("lane-wide invariant operand regions==1", st.regions == 1);
    expect("lane-wide invariant operand ops==3", g.ops.size() == 3);
    int rep_mats = 0, adds = 0, densities = 0;
    for (const Op& op : g.ops) {
      rep_mats += op.opcode == OP_REP_MAT;
      adds += op.opcode == OP_ADD;
      densities += op.opcode == OP_BERNOULLI_LOGIT_LPMF;
    }
    expect("lane-wide invariant operand tiles mu",
           rep_mats == 1 && adds == 1 && densities == 1);
    for (const Op& op : g.ops)
      if (op.opcode == OP_REP_MAT)
        expect("lane-wide invariant operand tiles column-major",
               op.n_idata == 3 && op.idata[0] == L && op.idata[1] == C &&
                   op.idata[2] == 2 && g.slots[(size_t)op.out].len == L * C);
    expect("lane-wide invariant operand one term", tt.size() == 1);
    reduce_into_result(g, tt);
    const std::vector<double> got = run_grad(std::move(g), f2);
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close(("lane-wide invariant v" + std::to_string(i)).c_str(),
                   got[i], want[i]);
  }
}

static void test_row_lane_shared_read() {
  using namespace rowlanes;
  for (Rows rows : {Rows::kMatrix, Rows::kArray}) {
    const int L = 6, C = 4;
    const std::string tag =
        rows == Rows::kMatrix ? "rowshared-mat" : "rowshared-arr";
    Built b = build_density_shared_row(L, C, rows);
    Graph ref = b.g;
    reduce_into_result(ref, b.terms);
    const std::vector<double> want = run_grad(std::move(ref), b.fills);

    std::vector<int> tt = b.terms;
    Fills f2 = b.fills;
    const RerollStats profiled = reroll(b.g, f2, tt, {});
    expect((tag + " regions==1").c_str(), profiled.regions == 1);
    expect((tag + " shared row hoisted").c_str(),
           writefuse::count(b.g, OP_SLICE) +
                   writefuse::count(b.g, OP_SLICE_STRIDED) <=
               1);
    if (!tt.empty()) {
      reduce_into_result(b.g, tt);
      const std::vector<double> got = run_grad(std::move(b.g), f2);
      expect((tag + " sizes").c_str(), got.size() == want.size());
      for (size_t i = 0; i < want.size() && i < got.size(); ++i)
        expect_close((tag + " v" + std::to_string(i)).c_str(), got[i], want[i]);
    }
  }
}

// Gap 1 (docs/internal/archive/plans/2026-09-11-lane-layout-unification.md): a
// partial row read that lowering hands reroll as one OP_GATHER per lane
// (`m[i, 2:K]` on a column-major parameter matrix, a fixed row alongside a
// range on the other axis) rather than a strided window. Twelve lanes, each
// gathering two of the base's three columns skipping column 0: the twelve
// lanes' gathered offsets are, as a set, one contiguous span of the base
// (columns 1 and 2 for every row), so the fused form is one OP_SLICE.
static void test_gather_lane_partial_row() {
  const int N = 12, C = 3;
  Graph g;
  Fills fills;
  const int m = g.add_slot(N * C, true);  // column-major, a parameter
  const int mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  std::vector<int> terms;
  for (int i = 0; i < N; ++i) {
    const int w = g.add_slot(2, false);
    g.add_op(OP_GATHER, {m}, w, {i + N, i + 2 * N});
    const int lp = g.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {w, mu, sigma}, lp);
    g.ops[(size_t)id].variant = 0x07;
    terms.push_back(lp);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("gap1 regions==1", st.regions == 1);
  expect("gap1 ops==2", g.ops.size() == 2);  // SLICE + NORMAL_LPDF
  int slices = 0, gathers = 0;
  for (const Op& op : g.ops) {
    slices += op.opcode == OP_SLICE;
    gathers += op.opcode == OP_GATHER;
  }
  expect("gap1 is a slice, not a gather", slices == 1 && gathers == 0);
  expect("gap1 one term", tt.size() == 1);
  for (const Op& op : g.ops)
    if (op.opcode == OP_SLICE)
      expect("gap1 slice reads columns 1 and 2 of every row",
             op.idata[0] == N && g.slots[(size_t)op.out].len == 2 * N);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("gap1 sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("gap1 v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// Gap 2 (docs/internal/archive/plans/2026-09-11-lane-layout-unification.md): a
// vector operand shared by every lane, as wide as the row itself
// (`y[i,:] ~ normal(mu, s)` with `mu` a parameter vector). Row-major
// storage (a plain OP_SLICE row read): mu tiles tail-to-tail, mode
// {width, count, 1}, not element-repeated.
static void test_shared_vector_mean_row_major() {
  const int L = 12, C = 4;
  Graph g;
  Fills fills;
  const int base = g.add_slot(L * C, true);  // y, row-major, a parameter
  const int mu = g.add_slot(C, true);
  const int sigma = g.add_slot(1, true);
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int row = g.add_slot(C, false);
    g.add_op(OP_SLICE, {base}, row, {l * C});
    const int lp = g.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {row, mu, sigma}, lp);
    g.ops[(size_t)id].variant = 0x07;
    terms.push_back(lp);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("shared mean regions==1", st.regions == 1);
  expect("shared mean ops==2", g.ops.size() == 2);  // OP_REP_MAT + NORMAL_LPDF
  int rep_mats = 0, densities = 0;
  for (const Op& op : g.ops) {
    rep_mats += op.opcode == OP_REP_MAT;
    densities += op.opcode == OP_NORMAL_LPDF;
  }
  expect("shared mean tiles mu", rep_mats == 1 && densities == 1);
  for (const Op& op : g.ops)
    if (op.opcode == OP_REP_MAT)
      expect("shared mean tiles row-major",
             op.n_idata == 3 && op.idata[0] == C && op.idata[1] == L &&
                 op.idata[2] == 1 && op.in[0] == mu &&
                 g.slots[(size_t)op.out].len == L * C);
    else if (op.opcode == OP_NORMAL_LPDF)
      expect("shared mean density reads the base directly", op.in[0] == base);
  expect("shared mean one term", tt.size() == 1);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("shared mean sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("shared mean v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

// ---- per-lane data rows and irregular row reads (issue 657) ---------------

// Gradient at the file's evaluation point, then the values of `slots`, in
// order.
static std::vector<double> values_after_grad(Graph g, const Fills& fills,
                                             const std::vector<int>& slots) {
  std::vector<int64_t> lens;
  for (int s : slots) lens.push_back(g.slots[(size_t)s].len);
  Executor ex(std::move(g));
  for (const auto& f : fills) {
    double* p = ex.value_ptr(f.first);
    for (size_t j = 0; j < f.second.size(); ++j) p[j] = f.second[j];
  }
  for (int64_t i = 0; i < ex.n_params(); ++i) ex.params_data()[i] = fill_at(i);
  std::vector<double> grad((size_t)ex.n_params());
  ex.gradient(grad.data());
  std::vector<double> out;
  for (size_t k = 0; k < slots.size(); ++k) {
    const double* v = std::as_const(ex).value_ptr(slots[k]);
    out.insert(out.end(), v, v + lens[k]);
  }
  return out;
}

static int count_op(const Graph& g, uint16_t opcode) {
  int n = 0;
  for (const Op& op : g.ops) n += op.opcode == opcode;
  return n;
}

static int out_of_first(const Graph& g, uint16_t opcode) {
  for (const Op& op : g.ops)
    if (op.opcode == opcode) return op.out;
  return -1;
}

// Data rows as constant folding leaves them: one fill per distinct row,
// shared by lanes with equal rows as the deduplicated pool does.
static std::vector<int> data_rows(Graph& g, Fills& fills, int n, int K) {
  std::vector<int> rows;
  for (int r = 0; r < n; ++r) {
    const int s = g.add_slot(K, false);
    std::vector<double> v((size_t)K);
    for (int k = 0; k < K; ++k)
      v[(size_t)k] = std::sin(1.3 * r + 0.7 * k) * (1.0 + 0.37 * k);
    fills.emplace_back(s, std::move(v));
    rows.push_back(s);
  }
  return rows;
}

static int const_scalar(Graph& g, Fills& fills, double v) {
  const int s = g.add_slot(1, false);
  fills.emplace_back(s, std::vector<double>{v});
  return s;
}

// `y[i] ~ normal(X[i] * beta, sigma)` after constant folding: every lane
// reads its own data row. The rows pack into one data matrix and the lanes'
// dots become one OP_GROUP_DOT. K=5 is wider than any packet, so the per-lane
// dots match the scalar OP_DOT only if they reduce the same way.
static void test_data_rows_dot_parameter() {
  const int L = 12, K = 5;
  Graph g;
  Fills fills;
  const int beta = g.add_slot(K, true);
  const int sigma = g.add_slot(1, true);
  const std::vector<int> rows = data_rows(g, fills, 7, K);
  std::vector<int> terms, dots;
  for (int l = 0; l < L; ++l) {
    const int d = g.add_slot(1, false);
    g.add_op(OP_DOT, {rows[(size_t)((5 * l) % 7)], beta}, d);
    dots.push_back(d);
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(
        g, OP_NORMAL_LPDF, {const_scalar(g, fills, 0.3 * l - 1.0), d, sigma},
        lp);
    g.ops[(size_t)id].variant = 0x06;
    terms.push_back(lp);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want_dots = values_after_grad(ref, fills, dots);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("data rows: one region", st.regions == 1);
  expect("data rows: no scalar dot left", count_op(g, OP_DOT) == 0);
  expect("data rows: one grouped dot", count_op(g, OP_GROUP_DOT) == 1);
  expect("data rows: one term", tt.size() == 1);
  reduce_into_result(g, tt);
  const int grouped = out_of_first(g, OP_GROUP_DOT);
  if (grouped >= 0)
    expect("data rows: dots bitwise equal to the scalar lanes",
           values_after_grad(g, f2, {grouped}) == want_dots);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("data rows sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("data rows v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// `y[i] ~ normal(X[i] * beta + a[s[i]], sigma)`: a data row and an irregular
// scalar index of a parameter vector in one lane.
static void test_data_rows_with_scalar_gather() {
  const int L = 14, K = 3, J = 4;
  const int s[L] = {2, 0, 3, 3, 1, 0, 2, 1, 1, 3, 0, 2, 0, 1};
  Graph g;
  Fills fills;
  const int beta = g.add_slot(K, true);
  const int a = g.add_slot(J, true);
  const int sigma = g.add_slot(1, true);
  const std::vector<int> rows = data_rows(g, fills, L, K);
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int d = g.add_slot(1, false);
    g.add_op(OP_DOT, {rows[(size_t)l], beta}, d);
    const int ai = g.add_slot(1, false);
    g.add_op(OP_INDEX, {a}, ai, {s[l]});
    const int mu = g.add_slot(1, false);
    g.add_op(OP_ADD, {d, ai}, mu);
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(
        g, OP_NORMAL_LPDF, {const_scalar(g, fills, 0.2 * l - 0.9), mu, sigma},
        lp);
    g.ops[(size_t)id].variant = 0x06;
    terms.push_back(lp);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("rows + gather: one region", st.regions == 1);
  expect("rows + gather: no scalar dot left", count_op(g, OP_DOT) == 0);
  expect("rows + gather: one grouped dot", count_op(g, OP_GROUP_DOT) == 1);
  expect("rows + gather: one gather", count_op(g, OP_GATHER) == 1);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("rows + gather sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("rows + gather v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

// One lane of the issue 657 loop, `mu[i] = X[i] * (beta + z[, s[i]])`,
// with unsorted subjects. Each lane slices column s[i] of a computed matrix
// at an offset that follows the data irregularly. The slices become one
// OP_GATHER, the dots one OP_GROUP_DOT, and the element stores fill mu.
// The first lane writes mu functionally and the rest in place, so it stays
// scalar.
struct RowGatherLanes {
  Graph g;
  Fills fills;
  std::vector<int> terms;
  int mu_in = -1;  // the density's mean, read back after the pass
};

static RowGatherLanes row_gather_lanes(int L, int K, int J, const int* subj,
                                       bool write_z) {
  RowGatherLanes b;
  Graph& g = b.g;
  const int z_raw = g.add_slot(K * J, true);
  const int tau = g.add_slot(1, true);
  const int beta = g.add_slot(K, true);
  const int sigma = g.add_slot(1, true);
  const int z = g.add_slot(K * J, false);
  g.add_op(OP_MUL, {z_raw, tau}, z);
  const std::vector<int> rows = data_rows(g, b.fills, L, K);
  const int mu0 = g.add_slot(L, false);
  b.fills.emplace_back(mu0, std::vector<double>((size_t)L, std::nan("")));
  int mu = -1;
  for (int l = 0; l < L; ++l) {
    const int col = g.add_slot(K, false);
    g.add_op(OP_SLICE, {z}, col, {K * subj[l]});
    const int sum = g.add_slot(K, false);
    g.add_op(OP_ADD, {beta, col}, sum);
    const int d = g.add_slot(1, false);
    g.add_op(OP_DOT, {rows[(size_t)l], sum}, d);
    if (l == 0) {
      mu = g.add_slot(L, false);
      g.add_op(OP_SET_INDEX, {mu0, d}, mu, {0});
    } else {
      g.add_op(OP_SET_INDEX_INPLACE, {mu, d}, mu, {l});
    }
    if (write_z) g.add_op(OP_SET_INDEX_INPLACE, {z, d}, z, {K * subj[l]});
  }
  const int y = g.add_slot(L, false);
  std::vector<double> yv((size_t)L);
  for (int l = 0; l < L; ++l) yv[(size_t)l] = 0.4 * std::cos(0.9 * l);
  b.fills.emplace_back(y, std::move(yv));
  const int lp = g.add_slot(1, false);
  const int id =
      stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
  g.ops[(size_t)id].variant = 0x06;
  b.terms.push_back(lp);
  b.mu_in = mu;
  return b;
}

static int density_mean(const Graph& g) {
  for (const Op& op : g.ops)
    if (op.opcode == OP_NORMAL_LPDF) return op.in[1];
  return -1;
}

static void test_row_gather_dot() {
  const int L = 16, K = 4, J = 5;
  const int subj[L] = {3, 0, 4, 4, 1, 0, 2, 3, 1, 4, 0, 2, 2, 3, 1, 0};
  RowGatherLanes b = row_gather_lanes(L, K, J, subj, false);
  Graph ref = b.g;
  reduce_into_result(ref, b.terms);
  const std::vector<double> want_mu =
      values_after_grad(ref, b.fills, {density_mean(ref)});
  const std::vector<double> want = run_grad(std::move(ref), b.fills);

  Graph& g = b.g;
  std::vector<int> tt = b.terms;
  Fills f2 = b.fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("row gather: one region", st.regions == 1);
  expect("row gather: one gather", count_op(g, OP_GATHER) == 1);
  expect("row gather: one grouped dot", count_op(g, OP_GROUP_DOT) == 1);
  expect("row gather: only the first lane slices", count_op(g, OP_SLICE) == 1);
  expect("row gather: only the first lane dots", count_op(g, OP_DOT) == 1);
  expect("row gather: no scalar store after the first lane",
         count_op(g, OP_SET_INDEX_INPLACE) == 0);
  reduce_into_result(g, tt);
  const int mean = density_mean(g);
  if (mean >= 0)
    expect("row gather: mu bitwise equal to the scalar lanes",
           values_after_grad(g, f2, {mean}) == want_mu);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("row gather sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("row gather v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// The same lanes, but each also writes into z at its own column: a later
// lane's slice then reads what an earlier lane wrote. Gathering every
// column up front would read z before those writes.
static void test_row_gather_written_base_declines() {
  const int L = 16, K = 4, J = 5;
  const int subj[L] = {3, 0, 4, 4, 1, 0, 2, 3, 1, 4, 0, 2, 2, 3, 1, 0};
  RowGatherLanes b = row_gather_lanes(L, K, J, subj, true);
  Graph ref = b.g;
  reduce_into_result(ref, b.terms);
  const std::vector<double> want = run_grad(std::move(ref), b.fills);
  Graph& g = b.g;
  const size_t before = g.ops.size();
  std::vector<int> tt = b.terms;
  Fills f2 = b.fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("written base declines", st.regions == 0 && g.ops.size() == before);
  reduce_into_result(g, tt);
  expect("written base unchanged", run_grad(std::move(g), f2) == want);
}

// Rows read at offsets that advance by a fixed step, but not every row of
// the base: a partial block. Reroll leaves this shape to partition.cpp,
// which packs it already, so the models that fold there keep their graphs.
static void test_partial_row_block_declines() {
  const int L = 60, R = 80, W = 3;
  Graph g;
  Fills fills;
  const int base = g.add_slot(R * W, true);
  const int mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int row = g.add_slot(W, false);
    g.add_op(OP_SLICE, {base}, row, {l * W});
    const int lp = g.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {row, mu, sigma}, lp);
    g.ops[(size_t)id].variant = 0x07;
    terms.push_back(lp);
  }
  const size_t before = g.ops.size();
  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("partial row block declines",
         st.regions == 0 && g.ops.size() == before && tt.size() == (size_t)L);
  bool row_shape = false;
  for (const LaneDeclineRecord& d : st.declines)
    row_shape = row_shape || d.why == LaneDecline::kRowShape;
  expect("partial row block names the row shape", row_shape);
}

// Each lane dots its data row with a different parameter vector. Those
// vectors are neither constants nor values computed in the lane, so there
// is nothing to pack them into.
static void test_row_dot_varying_parameter_declines() {
  const int L = 10, K = 3;
  Graph g;
  Fills fills;
  const int sigma = g.add_slot(1, true);
  const std::vector<int> rows = data_rows(g, fills, L, K);
  std::vector<int> terms;
  for (int l = 0; l < L; ++l) {
    const int w = g.add_slot(K, true);
    const int d = g.add_slot(1, false);
    g.add_op(OP_DOT, {rows[(size_t)l], w}, d);
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(
        g, OP_NORMAL_LPDF, {const_scalar(g, fills, 0.1 * l), d, sigma}, lp);
    g.ops[(size_t)id].variant = 0x06;
    terms.push_back(lp);
  }
  const size_t before = g.ops.size();
  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {});
  expect("varying parameter declines",
         st.regions == 0 && g.ops.size() == before && tt.size() == (size_t)L);
  bool all_varying = !st.declines.empty();
  for (const LaneDeclineRecord& d : st.declines)
    all_varying = all_varying && d.why == LaneDecline::kVaryingSlot;
  expect("varying parameter names the varying slot", all_varying);
}

// ---- end to end through compile_model ------------------------------------

static std::string slurp(const char* p) {
  std::ifstream f(p);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static std::vector<double> e2e_grad(const char* sexp, const char* json,
                                    size_t* n_ops) {
  DataMap data = DataMap::from_json(json);
  CompiledModel cm = compile_model(slurp(sexp), data);
  *n_ops = cm.graph.ops.size();
  Executor ex(std::move(cm.graph));
  cm.bind(ex);
  for (int64_t i = 0; i < ex.n_params(); ++i)
    ex.params_data()[i] = 0.1 + 0.05 * (i % 7) - 0.15 * (i % 3);
  std::vector<double> out(1 + ex.n_params());
  out[0] = ex.gradient(out.data() + 1);
  return out;
}

static void test_e2e_fixtures() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const char* rdata =
      "{\"N\":16,\"x\":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,"
      "1.3,1.4,1.5,1.6],"
      "\"y\":[1.1,0.9,1.3,0.7,1.0,1.2,0.8,1.05,0.95,1.15,0.85,1.0,1.1,"
      "0.92,1.08,0.98]}";
  const char* adata =
      "{\"K\":2,\"T\":12,\"y\":[0.3,0.5,0.2,0.6,0.4,0.55,0.35,0.45,0.5,"
      "0.42,0.48,0.44]}";
  struct Case {
    const char* sexp;
    const char* json;
    const char* name;
    size_t max_ops;
  };
  const Case cases[] = {
      {"tests/fixtures/rloop.mir", rdata, "rloop", 7},
      {"tests/fixtures/arloop.mir", adata, "arloop", 10},
  };
  for (const Case& c : cases) {
    size_t ops_unrolled = 0, ops_rerolled = 0;
    // Both lane passes off: partition finds these same loops from their
    // delimiters, so leaving it on would compare the fused graph with itself.
    test_setenv("STANLI_NO_REROLL", "1", 1);
    test_setenv("STANLI_NO_PARTITION", "1", 1);
    const std::vector<double> want = e2e_grad(c.sexp, c.json, &ops_unrolled);
    test_unsetenv("STANLI_NO_REROLL");
    test_unsetenv("STANLI_NO_PARTITION");
    const std::vector<double> got = e2e_grad(c.sexp, c.json, &ops_rerolled);
    expect((std::string(c.name) + " sizes").c_str(), got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close((std::string(c.name) + " v" + std::to_string(i)).c_str(),
                   got[i], want[i]);
    std::printf("%s: %zu ops -> %zu ops\n", c.name, ops_unrolled, ops_rerolled);
    expect((std::string(c.name) + " preserves compact loop").c_str(),
           ops_rerolled <= c.max_ops && ops_rerolled < ops_unrolled);
  }
}

static std::string json_array(int n, double (*f)(int)) {
  std::string s = "[";
  for (int i = 0; i < n; ++i) {
    if (i) s += ",";
    s += std::to_string(f(i));
  }
  return s + "]";
}

static std::string json_int_array(int n, int (*f)(int)) {
  std::string s = "[";
  for (int i = 0; i < n; ++i) {
    if (i) s += ",";
    s += std::to_string(f(i));
  }
  return s + "]";
}

static std::string rmw_re_json(int N) {
  return "{\"N\":" + std::to_string(N) + ",\"N_1\":5,\"Y\":" +
         json_array(N, [](int i) { return 0.3 * std::sin(1.7 * i) + 0.2; }) +
         ",\"J_1\":" +
         json_int_array(N, [](int i) { return (i * 7) % 5 + 1; }) +
         ",\"Z_1_1\":" + json_array(N, [](int) { return 1.0; }) +
         ",\"Z_1_2\":" +
         json_array(N, [](int i) { return i % 2 ? 0.5 : -0.5; }) + "}";
}

static std::string rmw_double_json(int N) {
  return "{\"N\":" + std::to_string(N) + ",\"actor\":" +
         json_int_array(N, [](int i) { return (i * 3) % 7 + 1; }) +
         ",\"treatment\":" +
         json_int_array(N, [](int i) { return i % 4 + 1; }) + ",\"y\":" +
         json_int_array(N, [](int i) { return (i * i + i / 3) % 2; }) + "}";
}

static std::string rmw_recurrence_json(int N) {
  return "{\"N\":" + std::to_string(N) +
         ",\"J\":" + json_int_array(N, [](int i) { return (i * 2) % 5 + 1; }) +
         ",\"Y\":" +
         json_array(N, [](int i) { return 0.4 * std::cos(0.9 * i); }) + "}";
}

static std::string rmw_terms_json(int N, int k) {
  std::string s =
      "{\"N\":" + std::to_string(N) + ",\"N_1\":5,\"Y\":" +
      json_array(N, [](int i) { return 0.3 * std::sin(1.7 * i); }) +
      ",\"J_1\":" + json_int_array(N, [](int i) { return (i * 7) % 5 + 1; });
  for (int j = 1; j <= k; ++j) {
    s += ",\"Z_1_" + std::to_string(j) + "\":[";
    for (int i = 0; i < N; ++i)
      s += (i ? "," : "") + std::to_string(std::cos(0.3 * j + 1.1 * i));
    s += "]";
  }
  return s + "}";
}

static std::string rmw_terms16_json(int N) { return rmw_terms_json(N, 16); }
static std::string rmw_terms25_json(int N) { return rmw_terms_json(N, 25); }

static std::string ordered_logistic_json(int N) {
  return "{\"N\":" + std::to_string(N) + ",\"K\":4,\"y\":" +
         json_int_array(N, [](int i) { return (i * 5 + i / 3) % 4 + 1; }) +
         ",\"x\":" + json_array(N, [](int i) { return std::sin(0.7 * i); }) +
         "}";
}

static void test_read_modify_write_models() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  struct Case {
    const char* sexp;
    std::string (*json)(int);
    const char* name;
    bool vectorizes;
  };
  const Case cases[] = {
      {"tests/fixtures/rmw_re.mir", rmw_re_json, "rmw_re", true},
      {"tests/fixtures/rmw_double_store.mir", rmw_double_json,
       "rmw_double_store", true},
      {"tests/fixtures/rmw_recurrence.mir", rmw_recurrence_json,
       "rmw_recurrence", false},
      {"tests/fixtures/rmw_terms16.mir", rmw_terms16_json, "rmw_terms16", true},
      {"tests/fixtures/rmw_terms25.mir", rmw_terms25_json, "rmw_terms25", true},
      {"tests/fixtures/reroll_ordered_logistic.mir", ordered_logistic_json,
       "ordered_logistic", true},
  };
  for (const Case& c : cases) {
    const std::string tag = c.name;
    size_t small = 0, large = 0, unrolled = 0, scratch = 0;
    const std::string json24 = c.json(24), json96 = c.json(96);
    test_setenv("STANLI_NO_REROLL", "1", 1);
    test_setenv("STANLI_NO_PARTITION", "1", 1);
    test_setenv("STANLI_NO_ISLAND", "1", 1);
    const std::vector<double> want =
        e2e_grad(c.sexp, json96.c_str(), &unrolled);
    test_unsetenv("STANLI_NO_REROLL");
    test_unsetenv("STANLI_NO_PARTITION");
    const std::vector<double> got = e2e_grad(c.sexp, json96.c_str(), &large);
    e2e_grad(c.sexp, json24.c_str(), &small);
    test_unsetenv("STANLI_NO_ISLAND");
    (void)scratch;
    std::printf("%s: unrolled %zu ops, N=24 %zu ops, N=96 %zu ops\n", c.name,
                unrolled, small, large);
    expect((tag + " sizes").c_str(), got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close((tag + " v" + std::to_string(i)).c_str(), got[i], want[i]);
    if (c.vectorizes) {
      expect((tag + " op count independent of N").c_str(), small == large);
      expect((tag + " collapsed").c_str(), large * 4 < unrolled);
    } else {
      expect((tag + " stays sequential").c_str(), large > small);
    }
  }
}

// brms's random-effect shape: one `mu_k[n] += r_k[J_k[n]] * Z_k[n]` loop per
// linear predictor, then a loop that reads every mu_k[n] back. Every lane of
// every loop must fuse, including the last one, whose value the read-back
// loop also reads.
static void test_random_effect_loops_fully_rerolled() {
  const auto ints = [](int i) { return (i * 7) % 5 + 1; };
  const auto ones = [](int) { return 1.0; };
  const int N = 96;
  const std::string json =
      "{\"N\":" + std::to_string(N) + ",\"N_1\":5,\"Y\":" +
      json_array(N, [](int i) { return 0.3 * std::sin(1.7 * i); }) +
      ",\"J_1\":" + json_int_array(N, ints) +
      ",\"J_2\":" + json_int_array(N, ints) +
      ",\"J_3\":" + json_int_array(N, ints) +
      ",\"Z_1\":" + json_array(N, ones) + ",\"Z_2\":" + json_array(N, ones) +
      ",\"Z_3\":" + json_array(N, ones) + "}";
  const char* sexp = "tests/fixtures/rmw_re_adjacent.mir";
  size_t n_ops = 0;
  test_setenv("STANLI_NO_REROLL", "1", 1);
  test_setenv("STANLI_NO_PARTITION", "1", 1);
  test_setenv("STANLI_NO_ISLAND", "1", 1);
  const std::vector<double> want = e2e_grad(sexp, json.c_str(), &n_ops);
  test_unsetenv("STANLI_NO_REROLL");
  test_unsetenv("STANLI_NO_PARTITION");
  test_unsetenv("STANLI_NO_ISLAND");
  const std::vector<double> got = e2e_grad(sexp, json.c_str(), &n_ops);
  expect("random-effect loops sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("random-effect loops v" + std::to_string(i)).c_str(), got[i],
                 want[i]);

  CompiledModel cm = compile_model(slurp(sexp), DataMap::from_json(json));
  int scalar = 0;
  for (const Op& op : cm.graph.ops)
    scalar += op.opcode == OP_SET_INDEX || op.opcode == OP_SET_INDEX_INPLACE ||
              op.opcode == OP_ISLAND;
  std::printf("rmw_re_adjacent: %zu ops, %d scalar stores or islands\n",
              cm.graph.ops.size(), scalar);
  expect("random-effect loops: no scalar lanes left", scalar == 0);
}

static std::string json_matrix(int rows, int cols, double (*f)(int, int)) {
  std::string s = "[";
  for (int i = 0; i < rows; ++i) {
    s += i ? ",[" : "[";
    for (int k = 0; k < cols; ++k)
      s += (k ? "," : "") + std::to_string(f(i, k));
    s += "]";
  }
  return s + "]";
}

static double row_value(int i, int k) {
  return k == 0 ? 1.0 : std::sin(0.37 * i + 1.1 * k) * (1.0 + 0.5 * k);
}

static std::string row_gather_json(int N) {
  return "{\"N\":" + std::to_string(N) + ",\"J\":7,\"K\":4,\"subject\":" +
         json_int_array(N, [](int i) { return (i * 5 + i / 3) % 7 + 1; }) +
         ",\"X\":" + json_matrix(N, 4, row_value) + ",\"y\":" +
         json_array(N, [](int i) { return 0.6 * std::cos(0.8 * i); }) + "}";
}

static std::string loglik_json(int N) {
  return "{\"N\":" + std::to_string(N) +
         ",\"J\":5,\"K\":4,\"X\":" + json_matrix(N, 4, row_value) + ",\"s\":" +
         json_int_array(N, [](int i) { return (i * 7 + i / 2) % 5 + 1; }) +
         ",\"y\":" +
         json_array(N, [](int i) { return 0.3 * std::sin(1.3 * i); }) + "}";
}

// The issue 657 loop through the whole pipeline: constant folding turns each
// X[i] into its own fill and each z column read is a slice at a data-driven
// offset. Unrolled, the loop is four ops per row; folded, the op count must
// not grow with N, and the gradient must match the unrolled one.
static void test_row_gather_model() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const char* sexp = "tests/fixtures/reroll_row_gather.mir";
  size_t small = 0, large = 0, unrolled = 0;
  const std::string json24 = row_gather_json(24), json96 = row_gather_json(96);
  test_setenv("STANLI_NO_REROLL", "1", 1);
  test_setenv("STANLI_NO_PARTITION", "1", 1);
  test_setenv("STANLI_NO_ISLAND", "1", 1);
  const std::vector<double> want = e2e_grad(sexp, json96.c_str(), &unrolled);
  test_unsetenv("STANLI_NO_REROLL");
  test_unsetenv("STANLI_NO_PARTITION");
  const std::vector<double> got = e2e_grad(sexp, json96.c_str(), &large);
  e2e_grad(sexp, json24.c_str(), &small);
  test_unsetenv("STANLI_NO_ISLAND");
  std::printf(
      "reroll_row_gather: unrolled %zu ops, N=24 %zu ops, N=96 %zu ops\n",
      unrolled, small, large);
  expect("row gather model sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("row gather model v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
  expect("row gather model: op count independent of N", small == large);
  expect("row gather model: collapsed", large * 4 < unrolled);

  CompiledModel cm =
      compile_model(slurp(sexp), DataMap::from_json(json96.c_str()));
  expect("row gather model: one grouped dot",
         count_op(cm.graph, OP_GROUP_DOT) == 1);
}

static std::vector<double> loglik_columns(const std::string& json,
                                          size_t* wa_ops, int* dots) {
  CompiledModel cm = compile_model(slurp("tests/fixtures/reroll_loglik.mir"),
                                   DataMap::from_json(json));
  std::vector<double> out;
  if (!cm.write_array || cm.write_array->truncated) return out;
  *wa_ops = cm.write_array->graph.ops.size();
  *dots = count_op(cm.write_array->graph, OP_DOT);
  Executor wex(std::move(cm.write_array->graph));
  cm.write_array->bind(wex);
  for (int64_t i = 0; i < wex.n_params(); ++i)
    wex.params_data()[i] = 0.1 + 0.05 * (i % 7) - 0.15 * (i % 3);
  wex.run_forward_only();
  for (const auto& col : cm.write_array->columns) {
    const double* v = std::as_const(wex).value_ptr(col.slot);
    out.insert(out.end(), v, v + col.len);
  }
  return out;
}

// `log_lik[i] = normal_lpdf(y[i] | X[i] * beta + a[s[i]], sigma)` in
// generated quantities: the same data rows and irregular index in the
// write_array graph. Every output column must be bitwise the unrolled one.
static void test_loglik_write_array() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  size_t unrolled = 0, small = 0, large = 0;
  int dots_unrolled = 0, dots_small = 0, dots_large = 0;
  test_setenv("STANLI_NO_REROLL", "1", 1);
  const std::vector<double> want =
      loglik_columns(loglik_json(96), &unrolled, &dots_unrolled);
  test_unsetenv("STANLI_NO_REROLL");
  const std::vector<double> got =
      loglik_columns(loglik_json(96), &large, &dots_large);
  loglik_columns(loglik_json(24), &small, &dots_small);
  std::printf(
      "reroll_loglik write_array: unrolled %zu ops (%d dots), "
      "N=24 %zu ops, N=96 %zu ops (%d dots)\n",
      unrolled, dots_unrolled, small, large, dots_large);
  expect("loglik columns present", !want.empty() && got.size() == want.size());
  expect("loglik columns bitwise equal", got == want);
  expect("loglik write_array: op count independent of N", small == large);
  // The first lane writes log_lik functionally from its declaration and the
  // last one into the output column; the element-store rule leaves both
  // scalar, as it does for every store run. The lanes between them fold.
  expect("loglik write_array: only the end lanes stay scalar",
         dots_large == dots_small && dots_large <= 2);
}

// Signature prefilter: op_signature(a) != op_signature(b) must prove
// ops_match(g, a, b, *) false, checked directly against ops_match on a mix
// of handbuilt graphs covering every ops_match branch and a couple of
// compiled models.
static void test_signature_soundness() {
  const auto check = [&](const std::string& name, const Graph& g) {
    const auto result =
        detail::check_signature_soundness(g, 32 * detail::kMinLanes);
    expect((name + " signature sound").c_str(), result.violations == 0);
  };

  {
    ldashape::Built b = ldashape::build(24);
    check("lda", b.g);
  }
  {
    rowlanes::Built b = rowlanes::build_density(6, 4, rowlanes::Rows::kMatrix);
    check("row density matrix", b.g);
  }
  {
    rowlanes::Built b = rowlanes::build_density(6, 4, rowlanes::Rows::kArray);
    check("row density array", b.g);
  }
  {
    rowlanes::Built b = rowlanes::build_store(6, 4, rowlanes::Rows::kMatrix);
    check("row store matrix", b.g);
  }
  {
    rowlanes::Built b = rowlanes::build_store(6, 4, rowlanes::Rows::kArray);
    check("row store array", b.g);
  }
  {
    rowlanes::Built b =
        rowlanes::build_density_shared_row(6, 4, rowlanes::Rows::kMatrix);
    check("row density shared", b.g);
  }

  const char* rdata =
      "{\"N\":16,\"x\":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,"
      "1.3,1.4,1.5,1.6],"
      "\"y\":[1.1,0.9,1.3,0.7,1.0,1.2,0.8,1.05,0.95,1.15,0.85,1.0,1.1,"
      "0.92,1.08,0.98]}";
  const char* adata =
      "{\"K\":2,\"T\":12,\"y\":[0.3,0.5,0.2,0.6,0.4,0.55,0.35,0.45,0.5,"
      "0.42,0.48,0.44]}";
  struct Fixture {
    const char* sexp;
    const char* json;
    const char* name;
  };
  const Fixture fixtures[] = {
      {"tests/fixtures/rloop.mir", rdata, "rloop corpus"},
      {"tests/fixtures/arloop.mir", adata, "arloop corpus"},
  };
  test_setenv("STANLI_NO_REROLL", "1", 1);
  for (const Fixture& f : fixtures) {
    DataMap data = DataMap::from_json(f.json);
    CompiledModel cm = compile_model(slurp(f.sexp), data);
    check(f.name, cm.graph);
    if (cm.write_array)
      check(std::string(f.name) + " write_array", cm.write_array->graph);
  }
  {
    DataMap data = DataMap::from_json_file("tests/fixtures/brmsmono.json");
    CompiledModel cm =
        compile_model(slurp("tests/fixtures/brmsmono.mir"), data);
    check("brmsmono corpus", cm.graph);
    if (cm.write_array)
      check("brmsmono corpus write_array", cm.write_array->graph);
  }
  test_unsetenv("STANLI_NO_REROLL");
}

static bool ops_equal(const Op& a, const Op& b) {
  if (a.opcode != b.opcode || a.variant != b.variant || a.out != b.out ||
      a.out2 != b.out2 || a.n_in != b.n_in || a.n_idata != b.n_idata)
    return false;
  for (int j = 0; j < a.n_in; ++j)
    if (a.in[j] != b.in[j]) return false;
  for (int64_t k = 0; k < a.n_idata; ++k)
    if (a.idata[k] != b.idata[k]) return false;
  return true;
}

static bool graphs_equal(const Graph& a, const Graph& b) {
  if (a.ops.size() != b.ops.size()) return false;
  for (size_t u = 0; u < a.ops.size(); ++u)
    if (!ops_equal(a.ops[u], b.ops[u])) return false;
  return true;
}

// (e) a lane output that is a graph root the pass is not told about. The
// executor reads jacobian slots and constrained-parameter views directly,
// with no consuming op, so `uses` cannot see them: a region that folds one
// away would silently stop writing a slot something still reads. Same
// graph twice, the second time declaring one lane's intermediate a root.
static void test_bail_extra_root() {
  const auto build = [](Graph& g, Fills& fills, std::vector<int>& terms) {
    const int L = 6;
    const int alpha = g.add_slot(1, true);
    const int sigma = g.add_slot(1, true);
    std::vector<int> scaled(L);
    auto cslot = [&](double v) {
      const int s = g.add_slot(1, false);
      fills.emplace_back(s, std::vector<double>{v});
      return s;
    };
    for (int l = 0; l < L; ++l) {
      scaled[l] = g.add_slot(1, false);
      g.add_op(OP_MUL, {alpha, cslot(0.3 + 0.1 * l)}, scaled[l]);
      const int lp = g.add_slot(1, false);
      const int id = stanli::testutil::add_density(
          g, OP_NORMAL_LPDF, {cslot(0.2 * l), scaled[l], sigma}, lp);
      g.ops[id].variant = 0x06;
      terms.push_back(lp);
    }
    return scaled;
  };

  {  // control: nothing else reads the intermediates, so it re-rolls
    Graph g;
    Fills fills;
    std::vector<int> tt;
    build(g, fills, tt);
    RerollStats st = reroll(g, fills, tt, {});
    expect("extra-root control rerolls", st.regions == 1);
  }
  {  // one lane's intermediate is a root: the region must not fold it away
    Graph g;
    Fills fills;
    std::vector<int> tt;
    const std::vector<int> scaled = build(g, fills, tt);
    const size_t before = g.ops.size();
    RerollStats st = reroll(g, fills, tt, {scaled[2]});
    expect("extra root not rerolled", st.regions == 0);
    expect("extra root ops unchanged", g.ops.size() == before);
  }
}

static void test_bail_categorical_ops() {
  Graph g;
  Fills fills;
  const int outcome = g.add_slot(1, false);
  const int theta = g.add_slot(3, false);
  const int mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  fills.emplace_back(outcome, std::vector<double>{2.0});
  fills.emplace_back(theta, std::vector<double>{0.2, 0.3, 0.5});
  std::vector<int> terms;
  for (int lane = 0; lane < 8; ++lane) {
    const int checked = g.add_slot(1, false);
    const int op = g.add_op(OP_CATEGORICAL, {outcome, theta}, checked);
    g.ops[(size_t)op].variant = kCategoricalScalarOutcome;
    const int y = g.add_slot(1, false);
    fills.emplace_back(y, std::vector<double>{0.1 * lane});
    const int lp = g.add_slot(1, false);
    const int density =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
    g.ops[(size_t)density].variant = 0x06;
    terms.push_back(lp);
  }
  const size_t before = g.ops.size();
  RerollStats st = reroll(g, fills, terms, {});
  expect("categorical ops are not rerolled", st.regions == 0);
  expect("categorical ops survive", g.ops.size() == before);
  expect("categorical terms survive", terms.size() == 8);
}

static void test_bail_message_ops() {
  for (uint16_t opcode : {OP_PRINT, OP_REJECT}) {
    Graph g;
    Fills fills;
    const int mu = g.add_slot(1, true);
    const int sigma = g.add_slot(1, true);
    auto spec = std::make_shared<MessageSpec>();
    spec->chunks = {"mu = ", ""};
    std::vector<int> terms;
    for (int lane = 0; lane < 8; ++lane) {
      const int dead = g.add_slot(1, false);
      const int msg = g.add_op(opcode, {mu}, dead);
      g.ops[(size_t)msg].udata = spec.get();
      const int y = g.add_slot(1, false);
      fills.emplace_back(y, std::vector<double>{0.1 * lane});
      const int lp = g.add_slot(1, false);
      const int density =
          stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
      g.ops[(size_t)density].variant = 0x06;
      terms.push_back(lp);
    }
    g.udata_pool.push_back(std::move(spec));

    const size_t before = g.ops.size();
    RerollStats st = reroll(g, fills, terms, {});
    const char* name = opcode_name(opcode);
    expect(name, st.regions == 0);
    expect(name, g.ops.size() == before);
    expect(name, terms.size() == 8);
    int kept = 0;
    for (const Op& op : g.ops) kept += op.opcode == opcode;
    expect(name, kept == 8);
  }
}

// Pricing is a read-only gate, not permission inferred from the lane count.
// In particular, the four-lane cancellation fixture must retain scalar
// accumulation while a larger distinct-lane region may use the vector plan.
static void test_lane_plan_boundary() {
  namespace rp = stanli::detail::reroll_plan;
  for (int lanes : {4, 8}) {
    for (bool repeated : {false, true}) {
      Graph g;
      Fills fills;
      const int a = g.add_slot(1, true);
      const int b = g.add_slot(1, true);
      const int prefix = g.add_slot(1, false);
      const int suffix = g.add_slot(1, false);
      fills.emplace_back(prefix, std::vector<double>{10});
      fills.emplace_back(suffix, std::vector<double>{20});
      std::vector<int> terms{prefix};
      int shared = -1;
      rp::CandidatePlan plan;
      plan.lanes = lanes;
      plan.positions.resize(2);
      auto& fma = plan.positions[0];
      fma.ins.resize(3);
      fma.ins[0].kind = rp::InKind::kInvariant;
      fma.ins[1].kind = rp::InKind::kConstLanes;
      fma.ins[2].kind = rp::InKind::kInvariant;
      auto& exp = plan.positions[1];
      exp.ins.resize(1);
      exp.ins[0].kind = rp::InKind::kLaneLocal;
      exp.ins[0].producer_pos = 0;
      exp.term_widen = true;
      for (int lane = 0; lane < lanes; ++lane) {
        const double value = repeated ? 0.2 : 0.2 + 0.1 * lane;
        int y = shared;
        if (!repeated || y < 0) {
          y = g.add_slot(1, false);
          fills.emplace_back(y, std::vector<double>{value});
          shared = y;
        }
        fma.ins[1].values.push_back(value);
        const int x = g.add_slot(1, false);
        g.add_op(OP_FMA, {b, y, a}, x);
        const int out = g.add_slot(1, false);
        g.add_op(OP_EXPV, {x}, out);
        terms.push_back(out);
      }
      terms.push_back(suffix);
      const Graph before = g;
      const Fills old_fills = fills;
      const std::vector<int> old_terms = terms;
      const rp::GraphSource source{g.ops.data(), 2};
      const bool selected = rp::profitable(g, plan, source);
      expect("lane pricing respects margin and CSE",
             selected == (lanes == 8 && !repeated));
      expect("lane pricing leaves ops unchanged", graphs_equal(g, before));
      expect("lane pricing leaves allocation unchanged",
             g.slots.size() == before.slots.size() &&
                 g.idata_pool.size() == before.idata_pool.size() &&
                 g.udata_pool.size() == before.udata_pool.size());
      expect("lane pricing leaves fills/targets unchanged",
             fills == old_fills && terms == old_terms);
      auto accepted = rp::SelectedPlan::select(g, plan, source);
      expect("selection follows unchanged price",
             accepted.has_value() == selected);
      if (!selected) {
        expect("rejected selection retains candidate for retry",
               plan.positions.size() == 2 &&
                   plan.positions[0].ins[1].values.size() == (size_t)lanes);
        continue;
      }

      std::unordered_set<int> term_set(terms.begin(), terms.end());
      std::unordered_map<int, int> renamed;
      std::vector<Op> emitted;
      TermRetirement retired;
      std::move(*accepted).emit(g, fills, retired, term_set, emitted, renamed);
      retired.apply(terms);
      expect("lane emitter keeps operation order",
             emitted.size() == 3 && emitted[0].opcode == OP_FMA &&
                 emitted[1].opcode == OP_EXPV &&
                 emitted[2].opcode == OP_SUM_VEC &&
                 emitted[2].variant == (uint8_t)SumGrouping::Pairwise);
      expect("lane emitter preserves target boundaries",
             terms == std::vector<int>({prefix, emitted[2].out, suffix}));
      expect("lane emitter keeps source stable", graphs_equal(g, before));
      expect("lane emitter updates target membership",
             term_set == std::unordered_set<int>(terms.begin(), terms.end()));
      expect("lane emitter owns packed constants",
             fills.back().second ==
                     accepted->description().positions[0].ins[1].values &&
                 g.slots[emitted[0].out].len == lanes &&
                 g.slots[emitted[1].out].len == lanes &&
                 g.slots[emitted[2].out].len == 1);
    }
  }
}

static void test_shared_gradient_source_order() {
  for (bool partition : {false, true}) {
    Graph g;
    Fills fills;
    const int parameter = g.add_slot(1, true);
    std::vector<int> terms;
    stan::math::nested_rev_autodiff scope;
    stan::math::var x = fill_at(0), total = 0;
    const double weights[] = {1e16, -1e16, 1.0};
    for (int lane = 0; lane < 12; ++lane) {
      const double weight = weights[lane % 3];
      const int coefficient = g.add_slot(1, false);
      fills.emplace_back(coefficient, std::vector<double>{weight});
      const int product = g.add_slot(1, false), term = g.add_slot(1, false);
      g.add_op(OP_MUL, {parameter, coefficient}, product);
      g.add_op(OP_ADD, {product, parameter}, term);
      terms.push_back(term);
      total += x * weight + x;
    }
    stan::math::grad(total.vi_);
    if (partition)
      partition_lanes(g, fills, terms, {});
    else
      reroll(g, fills, terms, {});
    expect("shared gradient keeps source operations", g.ops.size() == 24);
    reduce_into_result(g, terms);
    const auto got = run_grad(std::move(g), fills);
    expect("shared gradient preserves cancellation", got[1] == x.adj());
  }
}

static void test_fast_fuses_shared_parameter() {
  const int L = 12;
  Graph g;
  Fills fills;
  const int parameter = g.add_slot(1, true);
  std::vector<int> terms;
  for (int lane = 0; lane < L; ++lane) {
    const int coefficient = g.add_slot(1, false);
    fills.emplace_back(coefficient, std::vector<double>{0.5 + 0.25 * lane});
    const int product = g.add_slot(1, false), term = g.add_slot(1, false);
    g.add_op(OP_MUL, {parameter, coefficient}, product);
    g.add_op(OP_ADD, {product, parameter}, term);
    terms.push_back(term);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  {
    Graph off = g;
    Fills f = fills;
    std::vector<int> tt = terms;
    const RerollStats st = reroll(off, f, tt, {}, false);
    expect("shared parameter stays scalar by default",
           st.regions == 0 && off.ops.size() == 2 * (size_t)L);
  }
  std::vector<int> tt = terms;
  Fills f2 = fills;
  const RerollStats st = reroll(g, f2, tt, {}, true);
  expect("fast mode fuses the shared parameter", st.regions == 1);
  expect("fast mode shrinks the graph", g.ops.size() < 2 * (size_t)L);
  reduce_into_result(g, tt);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect("fast gradient size", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("fast shared v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

static RerollStats fast_poisson_lanes(int L, int period, bool varied_per_lane,
                                      std::vector<size_t>* ops_after) {
  Graph g;
  Fills fills;
  const int parameter = g.add_slot(1, true);
  std::vector<int> terms;
  for (int lane = 0; lane < L; ++lane)
    for (int p = 0; p < period; ++p) {
      const int out = g.add_slot(1, false);
      const int y =
          varied_per_lane ? lane * period + p : (lane / (p + 1) + p) % 3 + 1;
      stanli::testutil::add_density(g, OP_POISSON_LPMF, {parameter}, out, {y});
      terms.push_back(out);
    }
  const RerollStats st = reroll(g, fills, terms, {}, true);
  if (ops_after) ops_after->push_back(g.ops.size());
  return st;
}

static void test_fast_prices_shared_density_duplicates() {
  std::vector<size_t> ops;
  const RerollStats dup = fast_poisson_lanes(44, 3, false, &ops);
  expect("fast mode leaves duplicated shared densities for cse",
         dup.regions == 0);
  const RerollStats distinct = fast_poisson_lanes(44, 3, true, &ops);
  expect("fast mode still fuses distinct shared densities",
         distinct.regions == 1 && ops.back() < 44 * 3);
}

// Lanes that read a few shared parameter rows, as a regression's
// observation loop reads b[j] and sigma[j] for each of K states: lane l
// takes SLICE(b, 4 * (l % 3)), dots it with its own data row, takes
// INDEX(sigma, l % 3) and stores normal_lpdf(y_l | dot, sigma) into element
// l of a vector the target sums. The reads repeat three values, so fast
// mode's CSE would leave three scalar reads, but every lane still runs its
// own dot product and density. Fusing replaces the reads with one gather
// each, which the price already charges, so the repeats are no reason to
// stay scalar in either mode.
static Graph shared_row_lanes(int L, Fills& fills, std::vector<int>& terms) {
  Graph g;
  const int b = g.add_slot(12, true);
  const int sigma = g.add_slot(3, true);
  const int base = g.add_slot(L, false);
  fills.emplace_back(base, std::vector<double>((size_t)L, 0.0));
  const int lik = g.add_slot(L, false);
  for (int l = 0; l < L; ++l) {
    const int u = g.add_slot(4, false);
    fills.emplace_back(u, std::vector<double>{0.1 * (l % 7), -0.3 + 0.01 * l,
                                              0.5, 0.2 * (l % 5) - 0.4});
    const int y = g.add_slot(1, false);
    fills.emplace_back(y, std::vector<double>{0.05 * (l % 11) - 0.25});
    const int row = g.add_slot(4, false);
    g.add_op(OP_SLICE, {b}, row, {4 * (l % 3)});
    const int dot = g.add_slot(1, false);
    g.add_op(OP_DOT, {u, row}, dot);
    const int sd = g.add_slot(1, false);
    g.add_op(OP_INDEX, {sigma}, sd, {l % 3});
    const int lp = g.add_slot(1, false);
    g.add_op(OP_NORMAL_LPDF, {y, dot, sd}, lp);
    g.ops.back().variant = 0x06u;
    g.add_op(l == 0 ? OP_SET_INDEX : OP_SET_INDEX_INPLACE,
             {l == 0 ? base : lik, lp}, lik, {l});
  }
  const int total = g.add_slot(1, false);
  g.add_op(OP_SUM_VEC, {lik}, total);
  terms.push_back(total);
  return g;
}

static void test_shared_row_reads_fuse_in_both_modes() {
  const int L = 300;
  for (const bool fast : {false, true}) {
    Fills fills;
    std::vector<int> terms;
    Graph g = shared_row_lanes(L, fills, terms);
    // reroll adds fills for the slots it creates, which the original graph
    // does not have: the reference keeps the fills it was built with.
    Graph ref = g;
    const Fills ref_fills = fills;
    std::vector<int> ref_terms = terms;
    const RerollStats st = reroll(g, fills, terms, {}, fast);
    expect(fast ? "fast mode fuses lanes reading shared parameter rows"
                : "default mode fuses lanes reading shared parameter rows",
           st.regions == 1 && g.ops.size() < (size_t)L);
    const auto at = [](int64_t i) { return 0.4 + 0.1 * (double)(i % 5); };
    testutil::reduce_into_result(g, terms);
    testutil::reduce_into_result(ref, ref_terms);
    const std::vector<double> got = testutil::run_grad(std::move(g), fills, at);
    const std::vector<double> want =
        testutil::run_grad(std::move(ref), ref_fills, at);
    bool same = got.size() == want.size() && !got.empty();
    for (size_t k = 0; same && k < got.size(); ++k)
      same = std::abs(got[k] - want[k]) <=
             1e-12 * std::max(1.0, std::abs(want[k]));
    expect(fast ? "fast shared-row fusion keeps value and gradient"
                : "default shared-row fusion keeps value and gradient",
           same);
  }
}

static void test_ordered_probit_reroll() {
  // Shared cutpoints: L lanes of {INDEX(mu, n); ORDERED_PROBIT_LPMF(y_n |
  // mu[n], cuts)} fuse into one vectorized OP_ORDERED_PROBIT_LPMF op.
  {
    const int L = 12;
    const int K = 3;
    Graph g;
    Fills fills;
    const int mu = g.add_slot(L, true);
    const int cuts = g.add_slot(K, true);
    std::vector<int> terms;
    for (int l = 0; l < L; ++l) {
      const int idx = g.add_slot(1, false);
      g.add_op(OP_INDEX, {mu}, idx, {l});
      const int lp = g.add_slot(1, false);
      g.add_op(OP_ORDERED_PROBIT_LPMF, {idx, cuts}, lp,
               {1 + (l % (K + 1)), K, 1, 0});
      g.ops.back().variant = 0x03u;
      terms.push_back(lp);
    }
    Graph g_ref = g;
    Fills f_ref = fills;
    std::vector<int> terms_ref = terms;
    const RerollStats st = reroll(g, fills, terms, {});
    expect("ordered_probit shared cuts fuses into 1 region",
           st.regions == 1 && st.term_density == 1);
    expect("ordered_probit fused graph has 1 op",
           g.ops.size() == 1 && g.ops[0].opcode == OP_ORDERED_PROBIT_LPMF &&
               g.ops[0].in[0] == mu && g.ops[0].in[1] == cuts);
    expect("ordered_probit fused has 1 term", terms.size() == 1);

    // Compare value and gradient against the un-rerolled graph.
    const auto sum_terms = [](Graph& gr, const std::vector<int>& ts) {
      int acc = ts[0];
      for (size_t k = 1; k < ts.size(); ++k) {
        const int nxt = gr.add_slot(1, false);
        gr.add_op(OP_ADD, {acc, ts[k]}, nxt);
        acc = nxt;
      }
      gr.result_slot = acc;
    };
    sum_terms(g, terms);
    sum_terms(g_ref, terms_ref);
    Executor ex_fused(std::move(g)), ex_ref(std::move(g_ref));
    for (int l = 0; l < L; ++l) {
      const double v = -0.8 + 0.15 * l;
      ex_fused.param_ptr(mu)[l] = ex_ref.param_ptr(mu)[l] = v;
    }
    for (int k = 0; k < K; ++k) {
      const double c = -0.9 + 0.9 * k;
      ex_fused.param_ptr(cuts)[k] = ex_ref.param_ptr(cuts)[k] = c;
    }
    std::vector<double> gf(L + K), gr(L + K);
    const double vf = ex_fused.gradient(gf.data());
    const double vr = ex_ref.gradient(gr.data());
    expect_close("ordered_probit reroll value", vf, vr);
    for (int i = 0; i < L + K; ++i)
      expect_close("ordered_probit reroll grad", gf[(size_t)i], gr[(size_t)i]);
  }

  // Varying per-lane 1-element cutpoints (K == 1): ap.width is 1, so reroll
  // must STILL refuse fusion because cutpoints are not shared across lanes.
  {
    const int L = 10;
    Graph g;
    Fills fills;
    const int mu = g.add_slot(L, true);
    const int cuts = g.add_slot(L, true);
    std::vector<int> terms;
    for (int l = 0; l < L; ++l) {
      const int mi = g.add_slot(1, false);
      g.add_op(OP_INDEX, {mu}, mi, {l});
      const int ci = g.add_slot(1, false);
      g.add_op(OP_INDEX, {cuts}, ci, {l});
      const int lp = g.add_slot(1, false);
      g.add_op(OP_ORDERED_PROBIT_LPMF, {mi, ci}, lp, {1 + (l % 2), 1, 1, 0});
      g.ops.back().variant = 0x03u;
      terms.push_back(lp);
    }
    const RerollStats st = reroll(g, fills, terms, {});
    expect("ordered_probit varying K=1 cutpoints must not fuse",
           st.regions == 0 && terms.size() == (size_t)L);
  }
}

// Alternating column-major matrix fills with row wraps and invariant scalar
// RHS (examplemodels_mr_ss / hbayesdm_prl_rp shape) must scale linearly in
// lane_steps rather than O(N^2), and a valid fusable store region after many
// consecutive sub-kMinLanes blocks must still fuse.
static RerollStats alternating_store_fill_stats(int N) {
  const int K = 14;
  Graph g;
  Fills fills;
  const int mean_s = g.add_slot(1, true);
  const int mean_r = g.add_slot(1, true);
  const int zero = g.add_slot(1, false);
  fills.emplace_back(zero, std::vector<double>{0.0});
  const int s = g.add_slot((int64_t)N * K, false);
  const int r = g.add_slot((int64_t)N * K, false);
  fills.emplace_back(s, std::vector<double>((size_t)(N * K), 0.0));
  fills.emplace_back(r, std::vector<double>((size_t)(N * K), 0.0));
  for (int i = 0; i < N; ++i) {
    const int first = i % 5;
    for (int t = 0; t < first; ++t) {
      g.add_op(OP_SET_INDEX_INPLACE, {s, zero}, s, {i + t * N});
      g.add_op(OP_SET_INDEX_INPLACE, {r, zero}, r, {i + t * N});
    }
    for (int t = first; t < K; ++t) {
      g.add_op(OP_SET_INDEX_INPLACE, {s, mean_s}, s, {i + t * N});
      g.add_op(OP_SET_INDEX_INPLACE, {r, mean_r}, r, {i + t * N});
    }
  }
  const int ssum = g.add_slot(1, false);
  const int rsum = g.add_slot(1, false);
  const int out = g.add_slot(1, false);
  g.add_op(OP_SUM_VEC, {s}, ssum);
  g.add_op(OP_SUM_VEC, {r}, rsum);
  g.add_op(OP_ADD, {ssum, rsum}, out);
  std::vector<int> terms;
  return reroll(g, fills, terms, {out});
}

static void test_sub_min_lanes_linear_and_preserves_fusions() {
  const RerollStats small = alternating_store_fill_stats(200);
  const RerollStats big = alternating_store_fill_stats(400);
  std::printf(
      "  alternating store fill reroll: N=200 %lld lane_steps, N=400 %lld "
      "(%.1fx)\n",
      (long long)small.lane_steps, (long long)big.lane_steps,
      small.lane_steps > 0 ? (double)big.lane_steps / (double)small.lane_steps
                           : 0.0);
  expect("alternating store fill regions==0",
         small.regions == 0 && big.regions == 0);
  expect("alternating store fill lane_steps stay linear",
         big.lane_steps <= 3 * std::max<int64_t>(small.lane_steps, 1));
  expect("alternating store fill lane_steps bounded", big.lane_steps < 500000);

  // Stores into extra_roots (write_array views) cannot fuse and must exit
  // immediately without scanning lanes.
  {
    Graph g;
    Fills fills;
    const int z = g.add_slot(1, false);
    fills.emplace_back(z, std::vector<double>{0.0});
    const int n = 400;
    const int a = g.add_slot(n, false);
    const int b = g.add_slot(n, false);
    fills.emplace_back(a, std::vector<double>((size_t)n, 0.0));
    fills.emplace_back(b, std::vector<double>((size_t)n, 0.0));
    for (int i = 0; i < n; ++i) {
      g.add_op(OP_SET_INDEX_INPLACE, {a, z}, a, {i});
      g.add_op(OP_SET_INDEX_INPLACE, {b, z}, b, {i});
    }
    std::vector<int> terms;
    const RerollStats st = reroll(g, fills, terms, {a, b});
    expect("extra_roots element stores skip lane scan",
           st.regions == 0 && st.lane_steps == 0);
  }

  // Twelve consecutive sub-kMinLanes (2-lane) store blocks followed by a
  // legitimate 12-lane store block of the exact same op signature: the trailing
  // 12-lane block must still fuse with exact gradients.
  {
    Graph g;
    Fills fills;
    const int theta = g.add_slot(1, true);
    const int x = g.add_slot(40, false);
    std::vector<double> xvals(40);
    for (int k = 0; k < 40; ++k) xvals[(size_t)k] = 0.1 * (k + 1);
    fills.emplace_back(x, xvals);
    const int short_vec = g.add_slot(4, false);
    fills.emplace_back(short_vec, std::vector<double>(4, 0.0));
    for (int blk = 0; blk < 12; ++blk) {
      for (int k = 0; k < 2; ++k) {
        const int idx = g.add_slot(1, false);
        const int prod = g.add_slot(1, false);
        g.add_op(OP_INDEX, {x}, idx, {blk * 2 + k});
        g.add_op(OP_MUL, {idx, theta}, prod);
        // Alternating stride 2 then wrap back: never reaches kMinLanes.
        g.add_op(OP_SET_INDEX_INPLACE, {short_vec, prod}, short_vec,
                 {(blk % 2 == 0) ? k : (2 - k)});
      }
    }
    const int good_len = 12;
    const int good_vec = g.add_slot(good_len, false);
    fills.emplace_back(good_vec, std::vector<double>((size_t)good_len, 0.0));
    for (int k = 0; k < good_len; ++k) {
      const int idx = g.add_slot(1, false);
      const int prod = g.add_slot(1, false);
      g.add_op(OP_INDEX, {x}, idx, {24 + k});
      g.add_op(OP_MUL, {idx, theta}, prod);
      g.add_op(OP_SET_INDEX_INPLACE, {good_vec, prod}, good_vec, {k});
    }
    const int s1 = g.add_slot(1, false);
    const int s2 = g.add_slot(1, false);
    const int out = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {short_vec}, s1);
    g.add_op(OP_SUM_VEC, {good_vec}, s2);
    g.add_op(OP_ADD, {s1, s2}, out);
    g.result_slot = out;

    Graph ref = g;
    const std::vector<double> want = run_grad(std::move(ref), fills);
    std::vector<int> terms;
    Fills f2 = fills;
    const RerollStats st = reroll(g, f2, terms, {out});
    expect("valid store block after 12 sub-kMinLanes blocks still fuses",
           st.regions == 1 && st.element_store == 1);
    const std::vector<double> got = run_grad(std::move(g), f2);
    expect("post-short-blocks gradient size", got.size() == want.size());
    for (size_t k = 0; k < want.size() && k < got.size(); ++k)
      expect_close(("post-short-blocks v" + std::to_string(k)).c_str(), got[k],
                   want[k]);
  }
}

int main() {
  test_ordered_probit_reroll();
  test_column_fill_cost();
  test_sub_min_lanes_linear_and_preserves_fusions();
  test_reject_between_lanes_stays();
  test_fast_prices_shared_density_duplicates();
  test_shared_row_reads_fuse_in_both_modes();
  test_fast_fuses_shared_parameter();
  test_shared_gradient_source_order();
  test_opaque_payload_not_hoisted();
  test_lane_plan_boundary();
  test_scalar_density_traits();
  test_scalar_math_widenable_traits();
  test_radon_shape();
  test_ark_shape();
  test_bail_recurrence();
  test_gauss_mix_shape();
  test_unset_variant_survives_elementwise_fusion();
  test_row_mixture_shape();
  test_row_mixture_shape_column_major();
  test_logistic_elt_shape();
  test_elt_lpmf_shape();
  test_elt_scalar_density_hoists();
  test_repeated_terms();
  test_bail_cross_lane_density();
  test_bail_escaping_density();
  test_partial_range_slices();
  test_data_index_gathers();
  test_cost_model_declines_small_gather();
  test_env_disable();
  test_first_lane_anomalous();
  test_block_structured();
  test_bail_extra_root();
  test_bail_categorical_ops();
  test_bail_message_ops();
  test_lda_shape_gradients();
  ldashape::test_lda_shape_refusals();
  test_lda_shape_cost();
  test_no_candidate_cost();
  test_sparse_candidate_cost();
  test_anchor_recurrence_cost();
  test_many_regions_cost();
  test_write_fusion();
  test_select_lanes_widen();
  test_select_compare_traits();
  test_select_kernel();
  test_write_fusion_many_stores();
  test_write_fusion_bails();
  test_read_modify_write_lanes();
  test_read_modify_write_recurrence_stays_scalar();
  test_read_modify_write_working_set_is_linear();
  test_read_modify_write_adjacent_loops();
  test_read_modify_write_loops_after_escaping_lanes();
  test_post_reroll_slice_inplace();
  test_write_fusion_scalar_chain();
  test_pow_widens();
  test_row_density_lanes();
  test_row_store_lanes();
  test_concat_row_store_lanes();
  test_concat_row_major_region_bails();
  test_row_lanes_bail();
  test_read_modify_write_rows();
  test_row_lane_shared_read();
  test_gather_lane_partial_row();
  test_shared_vector_mean_row_major();
  test_data_rows_dot_parameter();
  test_data_rows_with_scalar_gather();
  test_row_gather_dot();
  test_row_gather_written_base_declines();
  test_row_dot_varying_parameter_declines();
  test_partial_row_block_declines();
  test_e2e_fixtures();
  test_read_modify_write_models();
  test_random_effect_loops_fully_rerolled();
  test_row_gather_model();
  test_loglik_write_array();
  test_signature_soundness();
  if (failures) {
    std::printf("%d failures\n", failures);
    return 1;
  }
  std::printf("test_reroll OK\n");
  return 0;
}
