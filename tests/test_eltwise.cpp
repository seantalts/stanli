// Elementwise expression ops vs the stan-math var operations that stanc3's
// C++ backend would emit for the same MIR node. lp = sum(op(args)).
#include "expect.hpp"
#include "oplist.hpp"

#include <stanli/adjoint_rules.hpp>
#include <stanli/mir.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stan/math.hpp>
#include <stan/model/indexing.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

using stan::math::var;
using VecV = Eigen::Matrix<var, -1, 1>;

static const std::vector<double> A{0.5, -1.2, 2.0, 0.3};
static const std::vector<double> B{1.5, 0.7, -0.4, 2.2};
static const double S = 0.8, T = -1.7;

static VecV mkv(const std::vector<double>& v) {
  VecV x(v.size());
  for (size_t i = 0; i < v.size(); ++i) x(i) = v[i];
  return x;
}

static void test_matrix_transpose_add() {
  using MatV = Eigen::Matrix<var, -1, -1>;
  for (int n : {1, 3, 7}) {
    for (bool left : {false, true}) {
      stan::math::nested_rev_autodiff scope;
      MatV a(n, n);
      std::vector<double> x(n * n), transposed(n * n), seeds(n * n),
          gradient(n * n), other(n * n, 0), output(n * n);
      for (int i = 0; i < n * n; ++i) {
        x[i] = .13 * (i + 1);
        a.data()[i] = x[i];
        seeds[i] = i % 3 == 0 ? 1e16 : (i % 3 == 1 ? -1e16 : 1.0);
        gradient[i] = .7;
      }
      for (int i = 0; i < n * n; ++i) transposed[i] = x[(i % n) * n + i / n];
      MatV result = left ? MatV(stan::math::add(stan::math::transpose(a), a))
                         : MatV(stan::math::add(a, stan::math::transpose(a)));
      var total = 0;
      for (int i = 0; i < n * n; ++i) total += result.data()[i] * seeds[i];
      for (int i = 0; i < n * n; ++i) a.data()[i].adj() = gradient[i];
      stan::math::grad(total.vi_);
      stanli::KernelCtx ctx;
      ctx.n_in = 2;
      ctx.in[0] = {left ? transposed.data() : x.data(), n * n};
      ctx.in[1] = {left ? x.data() : transposed.data(), n * n};
      ctx.in_adj[0] = {left ? other.data() : gradient.data(), n * n};
      ctx.in_adj[1] = {left ? gradient.data() : other.data(), n * n};
      ctx.out = {output.data(), n * n};
      ctx.out_adj_vec = {seeds.data(), n * n};
      ctx.out_adj = seeds[0];
      ctx.variant =
          left ? stanli::kAddTransposeLeft : stanli::kAddTransposeRight;
      ctx.idata = &n;
      ctx.n_idata = 1;
      const auto* kernel = stanli::find_kernel(stanli::OP_ADD);
      kernel->forward(ctx);
      kernel->backward(ctx);
      for (int i = 0; i < n * n; ++i) {
        expect_eq_or_both_nan("matrix transpose add value", output[i],
                              result.data()[i].val());
        expect_eq_or_both_nan("matrix transpose add gradient", gradient[i],
                              a.data()[i].adj());
        expect_eq_or_both_nan("matrix transpose add direct accumulation",
                              other[i], 0);
      }
    }
  }
}

// `params` marks which inputs the graph makes parameters; the rest reach the
// kernel with no adjoint, the way a data slot does. `ref_fn` gets every input
// as a var and is expected to read the data ones through `.val()`, so the
// reference picks stan-math's non-var overload for them.
template <typename F>
static void check_case_params(const std::string& tag, uint16_t opcode,
                              int64_t out_len,
                              const std::vector<std::vector<double>>& vals,
                              const std::vector<bool>& params, F&& ref_fn,
                              int lp_ulp = 0, uint8_t variant = 0) {
  auto r =
      stanli::testutil::run_op_sum(opcode, out_len, vals, params, {}, variant);
  std::vector<VecV> vs;
  for (const auto& v : vals) vs.push_back(mkv(v));
  var lp = ref_fn(vs);
  lp.grad();
  // OP_LOGV takes Eigen's packet log, a ulp off libm on some arguments. The
  // gradients are 1/x and stay bitwise; only lp carries the difference, and a
  // sum that cancels reports it as several ulps of the result.
  expect_ulp_of(tag + " lp", r.value, lp.val(), lp.val(), lp_ulp);
  size_t gi = 0;
  for (size_t k = 0; k < vs.size(); ++k) {
    if (!params[k]) continue;
    for (int i = 0; i < vs[k].size(); ++i)
      expect_eq_or_both_nan(tag + " g" + std::to_string(gi), r.grad[gi],
                            vs[k](i).adj()),
          ++gi;
  }
  stan::math::recover_memory();
}

template <typename F>
static void check_case(const std::string& tag, uint16_t opcode, int64_t out_len,
                       const std::vector<std::vector<double>>& vals, F&& ref_fn,
                       int lp_ulp = 0) {
  check_case_params(tag, opcode, out_len, vals,
                    std::vector<bool>(vals.size(), true),
                    std::forward<F>(ref_fn), lp_ulp);
}

// inv_logit's value is Stan Math's, bit for bit, in both shapes; its
// derivative is stanli's logistic_slope (optable.hpp), which keeps the digits
// that Stan Math's y * (1 - y) loses, so it is held to the true slope, computed
// with mpmath at 60 digits. The bound is the distance that we measured on macOS
// arm64.
static void check_inv_logit(const std::string& tag, int64_t out_len,
                            const std::vector<double>& x,
                            const std::vector<double>& true_slope) {
  constexpr uint64_t kSlopeUlp = 1;
  auto r = stanli::testutil::run_op_sum(stanli::OP_INV_LOGIT, out_len, {x},
                                        {true}, {}, 0);
  VecV v = mkv(x);
  var lp = out_len == 1 ? stan::math::inv_logit(v(0))
                        : stan::math::sum(stan::math::inv_logit(v));
  expect_ulp_of(tag + " lp", r.value, lp.val(), lp.val(), 0);
  stan::math::recover_memory();
  uint64_t worst = 0;
  for (size_t i = 0; i < x.size(); ++i) {
    worst = std::max(worst, ulp_distance(r.grad[i], true_slope[i]));
    expect_ulp(tag + " g" + std::to_string(i), r.grad[i], true_slope[i],
               kSlopeUlp);
  }
  std::printf("ULP_MEASURE test_eltwise %s measured=%llu bound=%llu\n",
              (tag == "inv_logit v"       ? "inv_logit_v"
               : tag == "inv_logit v ulp" ? "inv_logit_v_ulp"
                                          : "inv_logit_s"),
              (unsigned long long)worst, (unsigned long long)kSlopeUlp);
}

// dot(src[idata], weights) plus, for a parameter source, a second term that
// seeds a nonzero adjoint before the gather's backward runs.
static std::vector<double> run_gather_dot(const std::vector<int>& idx,
                                          const std::vector<double>& weights,
                                          int64_t j, bool param_source) {
  using namespace stanli;
  OpList g;
  const int src = g.add_slot(j, param_source);
  const int weight = g.add_slot((int64_t)weights.size(), false);
  const int gathered = g.add_slot((int64_t)idx.size(), false);
  g.idata_pool.push_back(idx);
  OpListOp gop;
  gop.opcode = OP_GATHER;
  gop.out = gathered;
  gop.in[0] = src;
  gop.n_in = 1;
  gop.idata = g.idata_pool.back().data();
  gop.n_idata = (int64_t)g.idata_pool.back().size();
  g.ops.push_back(gop);
  const int dotv = g.add_slot(1, false);
  g.add_op(OP_DOT, {gathered, weight}, dotv);
  int lp = -1, offsets = -1;
  if (param_source) {
    offsets = g.add_slot(j, false);
    const int shifted = g.add_slot(j, false);
    const int seed_sum = g.add_slot(1, false);
    g.add_op(OP_ADD, {src, offsets}, shifted);
    g.add_op(OP_SUM_VEC, {shifted}, seed_sum);
    lp = g.add_slot(1, false);
    g.add_op(OPLIST_ADD, {dotv, seed_sum}, lp);
  } else {
    const int extra = g.add_slot(1, true);
    lp = g.add_slot(1, false);
    g.add_op(OP_ADD, {dotv, extra}, lp);
  }
  g.result_slot = lp;

  OpListRunner ex(std::move(g));
  double* wp = ex.value_ptr(weight);
  std::copy(weights.begin(), weights.end(), wp);
  if (param_source) {
    double* op = ex.value_ptr(offsets);
    for (int64_t i = 0; i < j; ++i) op[i] = 0.0;
  } else {
    double* sp = ex.value_ptr(src);
    for (int64_t i = 0; i < j; ++i) sp[i] = 0.5 + 0.1 * (double)i;
  }
  std::vector<double> grad((size_t)ex.n_params());
  for (int64_t i = 0; i < ex.n_params(); ++i)
    ex.params_data()[i] = 0.1 + 0.05 * (double)i;
  ex.gradient(grad.data());
  return grad;
}

static void test_pow_int_bwd_range_and_specials() {
  using namespace stanli;
  const Kernel& k = kernel(OP_POW_INT);
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();

  auto run_one = [&](double a, int e0, double dout, uint8_t law, bool ow,
                     bool scalar_e, double init_adj) -> double {
    double a_buf[1] = {a};
    double out_buf[1] = {0.0};
    double adj_buf[1] = {init_adj};
    int idata[1] = {e0};
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = Desc{a_buf, 1};
    ctx.in_adj[0] = Desc{adj_buf, 1};
    ctx.out = Desc{out_buf, 1};
    ctx.out_adj = dout;
    ctx.idata = idata;
    ctx.n_idata = 1;
    ctx.variant =
        static_cast<uint8_t>((scalar_e ? 1u : 0u) | ((law & 0x3u) << 1));
    ctx.unit_seed = ow ? kCtxAdjOverwrite : 0;
    k.forward(ctx);
    k.backward(ctx);
    return adj_buf[0];
  };

  auto check_rel = [&](const std::string& label, double got, double want,
                       double rel_tol = 1e-13) {
    if (!std::isfinite(got) ||
        std::fabs(got - want) > rel_tol * std::fabs(want)) {
      ++failures;
      std::printf("FAIL %s: got %.17g, want %.17g\n", label.c_str(), got, want);
    }
  };

  // 1. Intermediate overflow / underflow cases (Codex #2), both accumulate and
  //    kCtxAdjOverwrite (starting from NaN-poisoned dst in overwrite mode).
  struct RangeCase {
    const char* name;
    double a;
    int e0;
    double dout;
    double want;
  };
  const RangeCase range_cases[] = {
      {"0.1^32 * 1e308", 0.1, 32, 1e308, 3.2e278},
      {"-0.1^32 * 1e308", -0.1, 32, 1e308, -3.2e278},
      {"-0.1^31 * 1e308", -0.1, 31, 1e308, 3.1e279},
      {"1e-100^3 * 1e308", 1e-100, 3, 1e308, 3.0e108},
      {"1e100^3 * 1e-300", 1e100, 3, 1e-300, 3.0e-100},
      {"1e100^5 * 1e-300 (p overflows)", 1e100, 5, 1e-300, 5.0e100},
      {"1e-100^5 * 1e308 (p underflows)", 1e-100, 5, 1e308, 5.0e-92},
      {"1e308^2 * 1e-308 (2a overflows)", 1e308, 2, 1e-308, 2.0},
      {"-1e308^2 * 1e-308", -1e308, 2, 1e-308, -2.0},
      {"1e-308^2 * 1e308", 1e-308, 2, 1e308, 2.0},
      {"-2^3 * 1.5", -2.0, 3, 1.5, 18.0},
  };
  for (const auto& rc : range_cases) {
    for (bool ow : {false, true}) {
      for (bool scalar_e : {false, true}) {
        const double init = ow ? nan : 0.0;
        const double got = run_one(rc.a, rc.e0, rc.dout, kPowZeroBaseGuarded,
                                   ow, scalar_e, init);
        check_rel(std::string("pow_int ") + rc.name + (ow ? " ow" : " acc") +
                      (scalar_e ? " sc" : " vec"),
                  got, rc.want);
      }
    }
  }

  // 2. Zero-base (+0.0 and -0.0) across all 3 PowZeroBaseLaw values and
  //    finite/inf/NaN seeds, and non-finite bases (NaN, +inf, -inf), verified
  //    against pow_rule (Codex #3).
  const double bases[] = {0.0, -0.0, nan, inf, -inf, -2.5, 2.5};
  const double seeds[] = {1.0, -3.0, 0.0, inf, -inf, nan};
  const int exps[] = {0, 1, 2, 3, 4};
  const uint8_t laws[] = {kPowZeroBaseGuarded, kPowZeroBaseScalar,
                          kPowZeroBaseMatrix};
  for (uint8_t law : laws) {
    for (double a : bases) {
      for (int e0 : exps) {
        for (double s : seeds) {
          double ref_a = 0.0, ref_b = 0.0;
          const double vd = std::pow(a, static_cast<double>(e0));
          stanli::pow_rule(law, s, a, static_cast<double>(e0), vd, ref_a,
                           ref_b);
          for (bool ow : {false, true}) {
            const double init = ow ? nan : 0.0;
            const double got = run_one(a, e0, s, law, ow, false, init);
            const std::string tag =
                "pow_int special law=" + std::to_string(law) +
                " e=" + std::to_string(e0) + (ow ? " ow" : " acc");
            // Accumulate mode adds into +0.0 (matching pow_rule bit-for-bit,
            // including +0.0 + (-0.0) = +0.0); overwrite mode stores deriv
            // directly, so signed zero (-0.0 vs +0.0) is 0-ULP equivalent.
            expect_eq_or_both_nan(tag, ow ? (got + 0.0) : got, ref_a);
          }
        }
      }
    }
  }

  // 3. Vector accumulate vs overwrite check (len = 8) verifying accumulation
  //    preserves existing adjoints while kCtxAdjOverwrite replaces poisoned
  //    NaN.
  {
    double a[8] = {0.0, -0.0, 0.1, 1e-100, 1e100, nan, inf, -2.0};
    double dout[8] = {inf, 2.0, 1e308, 1e308, 1e-300, 1.0, 1.0, 3.0};
    int exps_v[8] = {2, 1, 32, 3, 5, 0, 1, 3};
    double out[8]{};
    double dx_acc[8] = {10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0};
    double dx_ow[8] = {nan, nan, nan, nan, nan, nan, nan, nan};
    for (bool ow : {false, true}) {
      KernelCtx ctx;
      ctx.n_in = 1;
      ctx.in[0] = Desc{a, 8};
      ctx.in_adj[0] = Desc{ow ? dx_ow : dx_acc, 8};
      ctx.out = Desc{out, 8};
      ctx.out_adj_vec = Desc{dout, 8};
      ctx.idata = exps_v;
      ctx.n_idata = 8;
      ctx.variant = static_cast<uint8_t>(kPowZeroBaseScalar << 1);
      ctx.unit_seed = ow ? kCtxAdjOverwrite : 0;
      k.forward(ctx);
      k.backward(ctx);
    }
    expect_eq("pow_int vec 0^2*inf acc", dx_acc[0], 10.0);
    expect_eq("pow_int vec 0^2*inf ow", dx_ow[0], 0.0);
    expect_eq("pow_int vec -0^1*2 acc", dx_acc[1], 12.0);
    expect_eq("pow_int vec -0^1*2 ow", dx_ow[1], 2.0);
    check_rel("pow_int vec 0.1^32*1e308 ow", dx_ow[2], 3.2e278);
    check_rel("pow_int vec 1e-100^3*1e308 ow", dx_ow[3], 3.0e108);
    check_rel("pow_int vec 1e100^5*1e-300 ow", dx_ow[4], 5.0e100);
    expect_eq_or_both_nan("pow_int vec NaN^0 ow", dx_ow[5], nan);
    expect_eq_or_both_nan("pow_int vec inf^1 ow", dx_ow[6], nan);
    expect_eq("pow_int vec -2^3*3 acc", dx_acc[7], 46.0);
    expect_eq("pow_int vec -2^3*3 ow", dx_ow[7], 36.0);
  }
}

static void test_gather_bwd_repeated_indices() {
  const int64_t J = 5;
  const std::vector<double> weights_sorted = {1.3, -0.7, 2.1,  0.4, -1.9, 0.05,
                                              3.3, -2.2, 0.11, 1.0, -0.65};
  const std::vector<int> idx_sorted = {0, 0, 0, 1, 1, 2, 3, 3, 3, 3, 4};
  const std::vector<double> weights_unsorted = {0.9,  -1.1, 2.3,   -0.4, 1.7,
                                                -2.9, 0.65, -0.15, 1.05, -0.8};
  const std::vector<int> idx_unsorted = {2, 0, 3, 0, 1, 3, 2, 0, 4, 1};

  auto check = [](const char* tag, const std::vector<int>& idx,
                  const std::vector<double>& weights, int64_t j, int budget) {
    const std::vector<double> got = run_gather_dot(idx, weights, j, true);
    std::vector<double> want(j, 1.0);
    for (size_t k = 0; k < idx.size(); ++k) want[idx[k]] += weights[k];
    for (int64_t i = 0; i < j; ++i)
      expect_ulp(std::string(tag) + " g" + std::to_string(i), got[i], want[i],
                 budget);
  };
  check("gather sorted runs", idx_sorted, weights_sorted, J, 10);
  check("gather unsorted dup", idx_unsorted, weights_unsorted, J, 0);
}

static void test_gather_bwd_null_in_adj() {
  const int64_t J = 3;
  const std::vector<int> idx = {0, 1, 1, 2};
  const std::vector<double> weights = {1.5, -0.5, 2.0, 0.25};
  const std::vector<double> got = run_gather_dot(idx, weights, J, false);
  if (got.size() != 1 || got[0] != 1.0) {
    ++failures;
    std::printf("FAIL gather null in_adj no-op grad0 got %.17g want 1\n",
                got.empty() ? 0.0 : got[0]);
  }
}

// Verify OP_DIV weighted pre-seeded activity combinations, null-numerator
// primal read contract when only numerator is active, and overflow/subnormal
// denominator gradient edge cases.
static void test_div_edge_and_activity() {
  using namespace stanli;
  const Kernel* k = find_kernel(OP_DIV);
  expect_true("OP_DIV kernel registered", k != nullptr);
  if (!k) return;

  // 1. Weighted, pre-seeded activity combinations (active_a x active_b).
  for (int n : {1, 7, 40}) {
    for (bool active_a : {false, true}) {
      for (bool active_b : {false, true}) {
        stan::math::nested_rev_autodiff nested;
        Eigen::VectorXd values(n), seeds(n), out(n), adj(n);
        for (int i = 0; i < n; ++i) {
          values[i] = (i % 2 ? -1.0 : 1.0) * (0.17 + 0.031 * i);
          seeds[i] = 0.23 + 0.073 * ((i * 7) % 11);
          adj[i] = -0.17;
        }
        double divisor = 0.04820923213628131, scalar_adj = -0.17;
        VecV a = values.cast<var>();
        var b = divisor;
        VecV result(n);
        Eigen::VectorXd expected_out(n);
        for (int i = 0; i < n; ++i) {
          if (active_a && active_b)
            result[i] = a[i] / b;
          else if (active_a)
            result[i] = a[i] / divisor;
          else if (active_b)
            result[i] = values[i] / b;
          else
            expected_out[i] = values[i] / divisor;
        }
        if (active_a || active_b) {
          expected_out = result.val();
          a.adj().setConstant(-0.17);
          b.adj() = -0.17;
          result.adj() = seeds;
          stan::math::grad();
        }
        KernelCtx c{};
        c.n_in = 2;
        c.in[0] = {values.data(), n};
        c.in[1] = {&divisor, 1};
        c.out = {out.data(), n};
        c.out_adj = seeds[0];
        c.out_adj_vec = {seeds.data(), n};
        if (active_a) c.in_adj[0] = {adj.data(), n};
        if (active_b) c.in_adj[1] = {&scalar_adj, 1};
        k->forward(c);
        k->backward(c);
        for (int i = 0; i < n; ++i) {
          expect_eq_or_both_nan("div activity value", out[i], expected_out[i]);
          if (active_a)
            expect_eq_or_both_nan("div activity da", adj[i], a[i].adj());
        }
        if (active_b)
          expect_ulp_of("div activity db", scalar_adj, b.adj(), b.adj(), 2);
      }
    }
  }

  // 2. Null-numerator pointer when only numerator is active (matches
  // kernel_primal_reads returning in_mask = 2).
  {
    double b[3] = {2.0, -4.0, 0.5};
    double seed[3] = {1.5, -2.0, 0.25};
    double da[3] = {0.1, 0.2, 0.3};
    KernelCtx c{};
    c.n_in = 2;
    c.in[0] = {nullptr, 3};
    c.in[1] = {b, 3};
    c.in_adj[0] = {da, 3};
    c.in_adj[1] = {nullptr, 0};
    c.out = {nullptr, 3};
    c.out_adj_vec = {seed, 3};
    k->backward(c);
    for (int i = 0; i < 3; ++i)
      expect_eq_or_both_nan("div null-num da", da[i],
                            (0.1 * (i + 1)) + seed[i] / b[i]);
  }

  // 3. Extreme-exponent, overflow, subnormal, Inf, and b = -Inf edge cases.
  {
    const double inf = std::numeric_limits<double>::infinity();
    struct DivEdge {
      const char* name;
      double a;
      double b;
      double seed;
      double want_db;
      int max_ulp;
    };
    const DivEdge edges[] = {
        {"overflow ua", 1e150, 1e150, 1e200, -1e50, 1},
        {"subnormal zero", 0.0, 1e-310, 1.0, 0.0, 0},
        {"tiny a huge b huge u", 1e-170, 1e155, 1e308, -1e-172, 2},
        {"underflow ua", 1e-200, 1e-100, 1e-200, -1e-200, 2},
        {"tiny all", 1e-300, 1e-200, 1e-240, -1e-140, 2},
        {"huge a tiny b tiny u", 1e200, 1e-200, 1e-300, -1e300, 2},
        {"subnormal b2", 1.0, 2e-162, 1e-100, -2.5e223, 2},
        {"inf seed subnormal a", 1e-320, 1e300, inf, -inf, 0},
        {"neg inf b", 1.0, -inf, 1.0, -0.0, 0},
        {"zero seed huge a tiny b", 1e200, 1e-200, +0.0, -0.0, 0},
        {"neg zero a neg seed subnormal b", -0.0, 1e-310, -1.0, -0.0, 0},
    };
    for (const DivEdge& e : edges) {
      double a = e.a, b = e.b, seed = e.seed, out = 0.0, da = 0.0, db = 0.0;
      KernelCtx c{};
      c.n_in = 2;
      c.in[0] = {&a, 1};
      c.in[1] = {&b, 1};
      c.in_adj[0] = {&da, 1};
      c.in_adj[1] = {&db, 1};
      c.out = {&out, 1};
      c.out_adj = seed;
      c.out_adj_vec = {&seed, 1};
      k->forward(c);
      k->backward(c);
      if (std::isinf(e.want_db)) {
        expect_eq_or_both_nan(std::string("div edge ") + e.name + " db", db,
                              e.want_db);
      } else if (e.want_db == 0.0) {
        expect_true(std::string("div edge ") + e.name + " db finite zero",
                    std::isfinite(db) && db == 0.0);
        if (std::signbit(e.want_db)) {
          // Accumulation into -0.0 preserves -0.0 when div_bwd_db returns -0.0.
          double db_neg = -0.0;
          c.in_adj[1] = {&db_neg, 1};
          k->backward(c);
          expect_true(std::string("div edge ") + e.name + " signbit",
                      std::signbit(db_neg));
        }
      } else {
        expect_ulp_of(std::string("div edge ") + e.name + " db", db, e.want_db,
                      e.want_db, e.max_ulp);
      }
    }
  }
}

// Verify OP_POW routes through adjoint_rules.hpp::pow_rule so that when
// |a^b| < DBL_MIN while b * a^(b-1) is normal, the base gradient does not
// spuriously underflow to 0 (or lose subnormal precision).
static void test_pow_subnormal_underflow() {
  using namespace stanli;
  const Kernel* k = find_kernel(OP_POW);
  expect_true("OP_POW kernel registered", k != nullptr);
  if (!k) return;
  struct Case {
    const char* name;
    double a;
    double b;
    double seed;
  };
  const Case cases[] = {
      {"underflow to zero", 1e-160, 2.5, 1.3},
      {"subnormal output", 1e-100, 3.2, -0.75},
  };
  // Scalar (out.len == 1)
  for (const Case& tc : cases) {
    double a = tc.a, b = tc.b, out = 0.0, da = 0.0, db = 0.0;
    double seed = tc.seed;
    KernelCtx ctx{};
    ctx.n_in = 2;
    ctx.in[0] = {&a, 1};
    ctx.in[1] = {&b, 1};
    ctx.in_adj[0] = {&da, 1};
    ctx.in_adj[1] = {&db, 1};
    ctx.out = {&out, 1};
    ctx.out_adj = seed;
    ctx.out_adj_vec = {&seed, 1};
    k->forward(ctx);
    k->backward(ctx);
    const double analytic_da = seed * (b * std::pow(a, b - 1.0));
    const double analytic_db = 0.0 + (seed * out) * std::log(a);
    expect_true(std::string("pow scalar subnormal ") + tc.name + " nonzero da",
                da != 0.0 && std::isfinite(da));
    expect_ulp_of(std::string("pow scalar subnormal ") + tc.name + " da", da,
                  analytic_da, analytic_da, 1);
    expect_eq_or_both_nan(
        std::string("pow scalar subnormal ") + tc.name + " db", db,
        analytic_db);
  }
  // Vector (out.len > 1)
  {
    std::array<double, 2> a = {cases[0].a, cases[1].a};
    std::array<double, 2> b = {cases[0].b, cases[1].b};
    std::array<double, 2> seed = {cases[0].seed, cases[1].seed};
    std::array<double, 2> out = {0.0, 0.0};
    std::array<double, 2> da = {0.0, 0.0};
    std::array<double, 2> db = {0.0, 0.0};
    KernelCtx ctx{};
    ctx.n_in = 2;
    ctx.in[0] = {a.data(), 2};
    ctx.in[1] = {b.data(), 2};
    ctx.in_adj[0] = {da.data(), 2};
    ctx.in_adj[1] = {db.data(), 2};
    ctx.out = {out.data(), 2};
    ctx.out_adj = seed[0];
    ctx.out_adj_vec = {seed.data(), 2};
    k->forward(ctx);
    k->backward(ctx);
    for (int i = 0; i < 2; ++i) {
      const double analytic_da = seed[i] * (b[i] * std::pow(a[i], b[i] - 1.0));
      const double analytic_db = 0.0 + (seed[i] * out[i]) * std::log(a[i]);
      expect_true(
          std::string("pow vec subnormal ") + cases[i].name + " nonzero da",
          da[i] != 0.0 && std::isfinite(da[i]));
      expect_ulp_of(std::string("pow vec subnormal ") + cases[i].name + " da",
                    da[i], analytic_da, analytic_da, 1);
      expect_eq_or_both_nan(
          std::string("pow vec subnormal ") + cases[i].name + " db", db[i],
          analytic_db);
    }
  }
}

static void test_power_seed_grouping() {
  using namespace stanli;
  for (int n : {1, 7, 40}) {
    stan::math::nested_rev_autodiff scope;
    Eigen::VectorXd a(n), b(n), seed(n), output(n), da(n), db(n);
    VecV av(n), bv(n), result(n);
    for (int i = 0; i < n; ++i) {
      a[i] = .17 + .031 * i;
      b[i] = .71 + .043 * i;
      seed[i] = -.29 + .071 * i;
      av[i] = a[i];
      bv[i] = b[i];
      result[i] = stan::math::pow(av[i], bv[i]);
      av[i].adj() = da[i] = .13;
      bv[i].adj() = db[i] = -.11;
      result[i].adj() = seed[i];
    }
    stan::math::grad();
    KernelCtx ctx{};
    ctx.n_in = 2;
    ctx.in[0] = {a.data(), n};
    ctx.in[1] = {b.data(), n};
    ctx.in_adj[0] = {da.data(), n};
    ctx.in_adj[1] = {db.data(), n};
    ctx.out = {output.data(), n};
    ctx.out_adj = seed[0];
    ctx.out_adj_vec = {seed.data(), n};
    const Kernel* implementation = find_kernel(OP_POW);
    implementation->forward(ctx);
    implementation->backward(ctx);
    for (int i = 0; i < n; ++i) {
      expect_eq_or_both_nan("power weighted value", output[i], result[i].val());
      expect_eq_or_both_nan("power weighted base", da[i], av[i].adj());
      expect_eq_or_both_nan("power weighted exponent", db[i], bv[i].adj());
    }
  }
}

static void test_reduction_overloads() {
  using namespace stanli;
  for (int n : {0, 1, 7, 40, 129}) {
    stan::math::nested_rev_autodiff scope;
    Eigen::VectorXd values(n + 1), adj = Eigen::VectorXd::Constant(n, .13);
    VecV active(n);
    for (int i = 0; i <= n; ++i) {
      values[i] = (i % 3 == 0 ? 1e7 : -.3) + .17 * i;
      if (i < n) active[i] = values[i];
    }
    var result = stan::math::dot_self(active);
    active.adj().setConstant(.13);
    result.adj() = -.731;
    stan::math::grad();
    double output;
    KernelCtx ctx{};
    ctx.n_in = 2;
    ctx.in[0] = ctx.in[1] = {values.data(), n};
    ctx.in_adj[0] = ctx.in_adj[1] = {adj.data(), n};
    ctx.out = {&output, 1};
    ctx.out_adj = -.731;
    ctx.variant = 1;  // Matrix<var> dot_self
    const Kernel* dot = find_kernel(OP_DOT);
    dot->forward(ctx);
    dot->backward(ctx);
    expect_eq_or_both_nan("dot_self value grouping", output, result.val());
    for (int i = 0; i < n; ++i)
      expect_eq_or_both_nan("dot_self gradient grouping", adj[i],
                            active[i].adj());

    const Kernel* sum = find_kernel(OP_SUM_VEC);
    ctx.n_in = 1;
    ctx.variant = 0;  // in order
    // Up to kPlainSumMax terms the sum adds in order, bit for bit; a longer
    // one is compensated and held to the exact sum.
    const auto expect_sum = [n](const std::string& what, double got,
                                const auto& terms) {
      if (n <= kPlainSumMax) {
        double in_order = 0.0;
        for (double v : terms) in_order += v;
        expect_eq_or_both_nan(what, got, in_order);
        return;
      }
      ExactSum want;
      for (double v : terms) want.add(v);
      expect_ulp(what, got, want.value(), 1);
    };
    sum->forward(ctx);
    expect_sum("sum owning Eigen", output, values.head(n));
    ctx.in[0] = {values.data() + 1, n};
    sum->forward(ctx);
    expect_sum("sum shifted Eigen", output, values.segment(1, n));
  }
}

static uint64_t reduction_bits(double x) {
  uint64_t out = 0;
  std::memcpy(&out, &x, sizeof(out));
  return out;
}

static bool same_reduction_value(double got, double want) {
  // Eigen deliberately leaves the sign and payload of a propagated NaN
  // unspecified.  Sanitizer instrumentation can therefore change those bits
  // without changing the reduction's value contract.  Everything else --
  // including signed zero and infinity -- remains a bitwise comparison.
  if (std::isnan(got) || std::isnan(want))
    return std::isnan(got) && std::isnan(want);
  return reduction_bits(got) == reduction_bits(want);
}

// A product against Stan Math's: within the default 2 ULP when both are
// finite and nonzero, and otherwise the same value, zero sign and infinity
// included. Stan Math groups the factors in Eigen's packets and stanli
// multiplies them in order, so the two round differently.
static bool same_product(double got, double want) {
  if (std::isfinite(got) && std::isfinite(want) && got != 0.0 && want != 0.0)
    return ulp_distance(got, want) <= 2;
  return same_reduction_value(got, want);
}

// The product of finite nonzero factors in an order that keeps every partial
// product as near 1 as it can: at each step the factor whose exponent best
// cancels the partial's. Where some order keeps every partial in the normal
// range, this is the true product to within one rounding per factor,
// however Eigen's packets group the factors. NaN when a factor is zero,
// infinite or NaN.
static double in_range_product(std::vector<double> factors) {
  double product = 1.0;
  while (!factors.empty()) {
    size_t best = 0;
    int best_exponent = std::numeric_limits<int>::max();
    for (size_t i = 0; i < factors.size(); ++i) {
      if (factors[i] == 0.0 || !std::isfinite(factors[i]))
        return std::numeric_limits<double>::quiet_NaN();
      const int e = std::abs(std::ilogb(product) + std::ilogb(factors[i]));
      if (e < best_exponent) {
        best_exponent = e;
        best = i;
      }
    }
    product *= factors[best];
    factors.erase(factors.begin() + static_cast<std::ptrdiff_t>(best));
  }
  return product;
}

static void test_product_exact_grouping() {
  using namespace stanli;
  // Direct kernel calls need the one-time registration normally performed by
  // Executor construction.
  {
    OpList graph;
    const int in = graph.add_slot(1, true);
    const int out = graph.add_slot(1, false);
    graph.add_op(OP_EXPV, {in}, out);
    graph.result_slot = out;
    OpListRunner warm(std::move(graph));
  }

  const Kernel& product = kernel(OP_PROD_VEC);
  if (product.backward == nullptr || product.scratch_size != nullptr) {
    ++failures;
    std::printf("FAIL product kernel implementation contract\n");
  }

  const double denorm = std::numeric_limits<double>::denorm_min();
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<std::vector<double>> cases = {
      {0.5},
      {-0.0},
      {denorm},
      {inf},
      {nan},
      {0.5, 0.5, 0.5},
      {0.0, inf, 2.0},
      {-0.0, inf, 2.0},
      {inf, 0.0, -2.0},
      {nan, 0.0, inf},
      {1.0 + 0x1p-52, 1.0 - 0x1p-52, 1.0 + 0x1p-51},
      {0.5, 0.5, 0.5, 0.5, 0.5},
      {1e200, 1e200, 1e-200, 1e-200, 3.0},
      {1e200, 1e-200, 1e200, 1e-200, 3.0},
      {1e200, 1e200, 1e-200, 1e-200},
      {1e-300, 1e-20, 1e300},  // a subnormal partial product
      {1e300, 1e300, 1e-300},
      {denorm, 2.0, 2.0, 2.0, 2.0},
      {-0.0, -1.0, -1.0, 1.0, 1.0},
      {inf, -0.0, nan, -inf, 1.0},
  };

  // Exercise every packet boundary on the build host.  Fixed lengths 1/3/5
  // above pin the public contract; these sizes keep the same test meaningful
  // when Eigen is compiled for SSE, AVX2, or AVX-512.
  const int packet_width = std::max(
      1, static_cast<int>(Eigen::internal::packet_traits<double>::size));
  const int packet_lengths[] = {packet_width - 1, packet_width,
                                packet_width + 1, 2 * packet_width + 1};
  const int exponents[] = {500, -500, 400, -400, 300, -300, 0, 0};
  for (int n : packet_lengths) {
    if (n <= 0) continue;  // Scalar-only Eigen has packet width one.
    std::vector<double> values(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      const double mantissa =
          1.0 + static_cast<double>((i * 5 + 1) % 7) * 0x1p-52;
      values[static_cast<size_t>(i)] =
          std::ldexp((i % 3 == 0) ? -mantissa : mantissa, exponents[i % 8]);
    }
    cases.push_back(std::move(values));
  }

  mir::Expr variable;
  variable.kind = mir::Expr::Var;
  variable.name = "x";
  variable.unsized.leaf = mir::UnsizedLeaf::Vector;
  variable.data_only = true;
  mir::Expr call;
  call.kind = mir::Expr::FunApp;
  call.name = "prod";
  call.fn_lib = mir::Expr::Lib::StanLib;
  call.unsized.leaf = mir::UnsizedLeaf::Real;
  call.data_only = true;
  call.args = {variable};

  // Stan Math's product is the reference. Where a plain in-order product
  // would overflow or underflow on the way to a finite result, as with
  // {1e200, 1e200, 1e-200, 1e-200, 3}, stanli's must not. Eigen's packets
  // can do so themselves: Stan Math gives NaN for {1e200, 1e-200, 1e200,
  // 1e-200, 3} (inf times 0 across two lanes), +inf for {1e300, 1e300,
  // 1e-300} and loses digits through a subnormal partial for {1e-300,
  // 1e-20, 1e300}. There stanli's product must instead be within one ULP
  // per factor of in_range_product.
  const auto agrees = [](double got, double want,
                         const std::vector<double>& values) {
    if (same_product(got, want)) return true;
    const double truth = in_range_product(values);
    return std::isfinite(truth) && std::isfinite(got) &&
           ulp_distance(got, truth) <= values.size();
  };
  for (size_t c = 0; c < cases.size(); ++c) {
    const std::vector<double>& values = cases[c];
    Eigen::VectorXd pinned(static_cast<Eigen::Index>(values.size()));
    for (size_t i = 0; i < values.size(); ++i) pinned[i] = values[i];
    const double want = stan::math::prod(pinned);

    ir::EvalExprOptions opts;
    opts.bind_data = [&](const std::string& name, ir::OuterValue* view,
                         std::vector<double>* vals) {
      if (name != "x") return false;
      view->kind = ViewKind::Vector;
      view->len = static_cast<int64_t>(values.size());
      view->active = false;
      view->static_var = false;
      *vals = values;
      return true;
    };
    const ir::EvalExprResult eval_res = ir::eval_mir_expr(call, opts);
    if (!eval_res.ok || eval_res.values.size() != 1 ||
        !agrees(eval_res.values[0], want, values)) {
      ++failures;
      const double got = eval_res.values.empty() ? 0.0 : eval_res.values[0];
      std::printf("FAIL product StanLIR case %zu: got %llx want %llx (%s)\n", c,
                  static_cast<unsigned long long>(reduction_bits(got)),
                  static_cast<unsigned long long>(reduction_bits(want)),
                  eval_res.why.c_str());
    }

    // The product must not depend on the input's address.
    for (int offset = 0; offset < packet_width; ++offset) {
      Eigen::VectorXd storage(static_cast<Eigen::Index>(
          values.size() + static_cast<size_t>(packet_width)));
      storage.setZero();
      std::copy(values.begin(), values.end(), storage.data() + offset);
      double got = 0.0;
      KernelCtx ctx;
      ctx.n_in = 1;
      ctx.in[0] =
          Desc{storage.data() + offset, static_cast<int64_t>(values.size())};
      ctx.out = Desc{&got, 1};
      product.forward(ctx);
      if (!agrees(got, want, values)) {
        ++failures;
        std::printf(
            "FAIL product kernel case %zu offset %d: got %llx want "
            "%llx\n",
            c, offset, static_cast<unsigned long long>(reduction_bits(got)),
            static_cast<unsigned long long>(reduction_bits(want)));
      }
    }
  }
}

static void test_gathered_product_adjoints() {
  using namespace stanli;

  {
    OpList graph;
    const int source = graph.add_slot(3, true);
    const int gathered = graph.add_slot(4, false);
    const int out = graph.add_slot(1, false);
    graph.add_op(OP_GATHER, {source}, gathered, {2, 2, 0, 2});
    const int product_op = graph.add_op(OP_PROD_VEC, {gathered}, out);
    graph.ops[product_op].variant = 0;
    graph.result_slot = out;
    OpListRunner executor(std::move(graph));
    const std::array<double, 3> values = {2.0, 3.0, 5.0};
    std::copy(values.begin(), values.end(), executor.params_data());
    double adj[3] = {};
    const double value = executor.gradient(adj);
    if (value != 250.0 || adj[0] != 125.0 || adj[1] != 0.0 || adj[2] != 150.0) {
      ++failures;
      std::printf("FAIL gathered product adjoints were not accumulated\n");
    }
  }
}

static void test_extrema_empty_containers() {
  using namespace stanli;
  const double inf = std::numeric_limits<double>::infinity();
  // Stan's defined empty-container extrema results/errors must be preserved.
  mir::Expr arg;
  arg.kind = mir::Expr::Var;
  arg.name = "a";
  arg.unsized.leaf = mir::UnsizedLeaf::Real;
  arg.unsized.depth = 1;
  arg.data_only = true;
  mir::Expr call;
  call.kind = mir::Expr::FunApp;
  call.name = "min";
  call.fn_lib = mir::Expr::Lib::StanLib;
  call.unsized.leaf = mir::UnsizedLeaf::Real;
  call.data_only = true;
  call.args = {arg};
  auto eval_empty = [&](const mir::Expr& e, bool is_int) {
    ir::EvalExprOptions opts;
    opts.bind_data = [&](const std::string& name, ir::OuterValue* view,
                         std::vector<double>* vals) {
      if (name != "a") return false;
      view->kind = ViewKind::Array;
      view->leaf = ViewKind::Flat;
      view->dims = {0};
      view->len = 0;
      view->is_int = is_int;
      view->active = false;
      view->static_var = false;
      vals->clear();
      return true;
    };
    return ir::eval_mir_expr(e, opts);
  };
  {
    const auto r = eval_empty(call, false);
    if (!r.ok || r.values.size() != 1 ||
        reduction_bits(r.values[0]) != reduction_bits(inf)) {
      ++failures;
      std::printf("FAIL empty real min is not +infinity\n");
    }
  }
  call.name = "max";
  {
    const auto r = eval_empty(call, false);
    if (!r.ok || r.values.size() != 1 ||
        reduction_bits(r.values[0]) != reduction_bits(-inf)) {
      ++failures;
      std::printf("FAIL empty real max is not -infinity\n");
    }
  }
  arg.unsized.leaf = mir::UnsizedLeaf::Int;
  call.unsized.leaf = mir::UnsizedLeaf::Int;
  call.args = {arg};
  for (const char* name : {"min", "max"}) {
    call.name = name;
    bool invalid = false;
    try {
      (void)eval_empty(call, true);
    } catch (const std::invalid_argument&) {
      invalid = true;
    }
    if (!invalid) {
      ++failures;
      std::printf("FAIL empty int %s did not preserve invalid_argument\n",
                  name);
    }
  }
}

// Contract test: every registered kernel advertising Kernel::adj_overwrite must
// honor kCtxAdjOverwrite by overwriting NaN-poisoned in_adj buffers with exact,
// finite gradients matching a zero-initialized accumulation pass.
void test_kernel_adj_overwrite_contracts() {
  using namespace stanli;
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  auto verify_case = [&](uint16_t opcode, const char* label, uint8_t variant,
                         std::vector<std::vector<double>> inputs,
                         int64_t out_len, std::vector<double> out_adj,
                         std::vector<int> idata, int64_t scratch_len,
                         uint8_t active_mask) {
    const Kernel* k = find_kernel(opcode);
    expect_true(std::string("kernel registered: ") + label,
                k && k->forward && k->backward && k->adj_overwrite);
    if (!k || !k->forward || !k->backward || !k->adj_overwrite) return;
    const int n_in = static_cast<int>(inputs.size());
    int64_t in_lens[6] = {};
    for (int i = 0; i < n_in; ++i)
      in_lens[i] = static_cast<int64_t>(inputs[i].size());
    for (int i = 0; i < n_in; ++i) {
      if (((active_mask >> i) & 1u) == 0) continue;
      int64_t wlen = -1;
      const bool ok = k->adj_overwrite(variant, i, in_lens[i], out_len, in_lens,
                                       n_in, &wlen);
      expect_true(std::string("adj_overwrite true: ") + label,
                  ok && wlen == in_lens[i]);
    }

    std::vector<double> out(static_cast<size_t>(out_len), 0.0);
    std::vector<double> scratch(static_cast<size_t>(scratch_len), 0.0);
    KernelCtx ctx{};
    ctx.n_in = n_in;
    ctx.variant = variant;
    for (int i = 0; i < n_in; ++i)
      ctx.in[i] = Desc{inputs[i].data(), in_lens[i]};
    ctx.out = Desc{out.data(), out_len};
    ctx.idata = idata.empty() ? nullptr : idata.data();
    ctx.n_idata = static_cast<int64_t>(idata.size());
    ctx.scratch = scratch.empty() ? nullptr : scratch.data();
    k->forward(ctx);

    auto run_bwd = [&](double init_val, uint8_t flags) {
      std::vector<std::vector<double>> adj(static_cast<size_t>(n_in));
      KernelCtx b = ctx;
      b.unit_seed = flags;
      b.out_adj = out_adj.empty() ? 0.0 : out_adj[0];
      b.out_adj_vec = Desc{out_adj.empty() ? nullptr : out_adj.data(), out_len};
      for (int i = 0; i < n_in; ++i) {
        if (((active_mask >> i) & 1u) != 0) {
          adj[i].assign(static_cast<size_t>(in_lens[i]), init_val);
          b.in_adj[i] = Desc{adj[i].data(), in_lens[i]};
        } else {
          b.in_adj[i] = Desc{nullptr, 0};
        }
      }
      k->backward(b);
      return adj;
    };

    const auto ref = run_bwd(0.0, 0);
    const auto ow = run_bwd(kNaN, kCtxAdjOverwrite);
    for (int i = 0; i < n_in; ++i) {
      if (((active_mask >> i) & 1u) == 0) continue;
      for (int64_t j = 0; j < in_lens[i]; ++j) {
        expect_true(std::string("finite overwrite adj: ") + label,
                    std::isfinite(ow[i][j]));
        expect_eq_or_both_nan(std::string("exact overwrite adj: ") + label,
                              ow[i][j], ref[i][j]);
      }
    }
  };

  int tested = 0;
  for (uint16_t op = 0; op < OP_COUNT_; ++op) {
    const Kernel* k = find_kernel(op);
    if (!k || !k->adj_overwrite) continue;
    ++tested;
    switch (op) {
      case OP_ADD:
      case OP_SUB:
      case OP_MUL:
        verify_case(op, opcode_name(op), 0, {{1.5}, {-0.75}}, 1, {2.25}, {}, 0,
                    0x3);
        verify_case(op, opcode_name(op), 0,
                    {{1.5, -2.0, 0.5, 3.0}, {-0.75, 1.25, -0.5, 2.0}}, 4,
                    {0.5, -1.5, 2.0, 0.25}, {}, 0, 0x3);
        verify_case(op, opcode_name(op), 0, {{1.5}, {-0.75, 1.25, -0.5, 2.0}},
                    4, {0.5, -1.5, 2.0, 0.25}, {}, 0, 0x3);
        verify_case(op, opcode_name(op), 0, {{1.5, -2.0, 0.5, 3.0}, {-0.75}}, 4,
                    {0.5, -1.5, 2.0, 0.25}, {}, 0, 0x3);
        // Empty-vector scalar broadcast overwrites the 1-element scalar cell.
        verify_case(op, opcode_name(op), 0, {{1.5}, {}}, 0, {}, {}, 0, 0x1);
        verify_case(op, opcode_name(op), 0, {{}, {-0.75}}, 0, {}, {}, 0, 0x2);
        if (op == OP_ADD) {
          int64_t lens[2] = {4, 4};
          int64_t wlen = -1;
          expect_true(
              "OP_ADD transpose-right rejects adj_overwrite",
              !k->adj_overwrite(kAddTransposeRight, 0, 4, 4, lens, 2, &wlen));
          expect_true(
              "OP_ADD transpose-left rejects adj_overwrite",
              !k->adj_overwrite(kAddTransposeLeft, 1, 4, 4, lens, 2, &wlen));
        }
        break;
      case OP_DOT: {
        verify_case(OP_DOT, "OP_DOT v0", 0,
                    {{1.5, -2.0, 0.5, 3.0}, {-0.75, 1.25, -0.5, 2.0}}, 1,
                    {1.75}, {}, 0, 0x3);
        verify_case(OP_DOT, "OP_DOT v1 (dot_self)", 1,
                    {{1.5, -2.0, 0.5, 3.0}, {1.5, -2.0, 0.5, 3.0}}, 1, {1.75},
                    {}, 0, 0x1);
        verify_case(OP_DOT, "OP_DOT kDotEigen", kDotEigen,
                    {{1.5, -2.0, 0.5, 3.0}, {-0.75, 1.25, -0.5, 2.0}}, 1,
                    {1.75}, {}, 0, 0x3);
        int64_t bad_lens[2] = {4, 3};
        int64_t wlen = -1;
        expect_true("OP_DOT mismatched lens rejects adj_overwrite",
                    !k->adj_overwrite(0, 0, 4, 1, bad_lens, 2, &wlen));
        expect_true("OP_DOT dot_self rejects k=1",
                    !k->adj_overwrite(1, 1, 4, 1, bad_lens, 2, &wlen));
        break;
      }
      case OP_NEG:
      case OP_EXPV:
      case OP_LOGV:
      case OP_INV_LOGIT:
      case OP_SQRT:
      case OP_SQUARE:
        verify_case(op, opcode_name(op), 0, {{1.5}}, 1, {2.25}, {}, 0, 0x1);
        verify_case(op, opcode_name(op), 0, {{0.5, 1.5, 2.5, 3.5}}, 4,
                    {0.5, -1.5, 2.0, 0.25}, {}, 0, 0x1);
        if (op == OP_LOGV) {
          verify_case(OP_LOGV, "OP_LOGV packet", kPacketUnaryVariant,
                      {{0.5, 1.5, 2.5, 3.5}}, 4, {0.5, -1.5, 2.0, 0.25}, {2}, 0,
                      0x1);
        }
        if (op == OP_INV_LOGIT) {
          verify_case(OP_INV_LOGIT, "OP_INV_LOGIT scalar-exact vec",
                      kUnaryScalarExact, {{-2.0, 0.5, 1.5, 3.5}}, 4,
                      {0.5, -1.5, 2.0, 0.25}, {}, 0, 0x1);
        }
        break;
      case OP_POW_INT:
        for (uint8_t v = 0; v <= 5; ++v) {
          const bool scalar_e = (v & 1u) != 0;
          verify_case(
              OP_POW_INT,
              scalar_e ? "OP_POW_INT scalar exp" : "OP_POW_INT vec exp", v,
              {{0.5, 1.5, -2.0, 3.0}}, 4, {0.5, -1.5, 2.0, 0.25},
              scalar_e ? std::vector<int>{3} : std::vector<int>{0, 1, 2, 3}, 0,
              0x1);
        }
        break;
      case OP_CATEGORICAL_LOGIT_GLM_LPMF: {
        // 2 rows, 2 cols, 3 classes: X(4), alpha(3), beta(6), scratch(14).
        const std::vector<int> idata = {1, 2, 2, 2, 0};
        const std::vector<std::vector<double>> ins = {
            {0.5, -0.25, 1.0, 0.75},
            {0.1, -0.2, 0.3},
            {0.4, -0.1, 0.2, 0.5, -0.3, 0.6},
        };
        verify_case(OP_CATEGORICAL_LOGIT_GLM_LPMF, "CLGLM connected",
                    DensityMode{7, false, false}.byte(), ins, 1, {1.5}, idata,
                    14, 0x7);
        verify_case(OP_CATEGORICAL_LOGIT_GLM_LPMF, "CLGLM connected propto",
                    DensityMode{7, false, true}.byte(), ins, 1, {1.5}, idata,
                    14, 0x7);
        verify_case(OP_CATEGORICAL_LOGIT_GLM_LPMF, "CLGLM partial active",
                    DensityMode{5, false, false}.byte(), ins, 1, {1.5}, idata,
                    14, 0x5);
        verify_case(OP_CATEGORICAL_LOGIT_GLM_LPMF, "CLGLM disconnected",
                    DensityMode{0, false, true}.byte(), ins, 1, {1.5}, idata,
                    14, 0x7);
        // Large-row compensated path (> kPlainSumMax = 32 rows).
        constexpr int kRows = 36;
        std::vector<int> big_idata;
        big_idata.reserve(kRows + 3);
        for (int r = 0; r < kRows; ++r) big_idata.push_back((r % 3) + 1);
        big_idata.push_back(kRows);
        big_idata.push_back(2);
        big_idata.push_back(0);
        std::vector<double> big_x(static_cast<size_t>(kRows * 2));
        for (int i = 0; i < kRows * 2; ++i)
          big_x[static_cast<size_t>(i)] = 0.05 * ((i % 7) - 3);
        const std::vector<std::vector<double>> big_ins = {
            std::move(big_x),
            {0.1, -0.2, 0.3},
            {0.4, -0.1, 0.2, 0.5, -0.3, 0.6},
        };
        verify_case(OP_CATEGORICAL_LOGIT_GLM_LPMF, "CLGLM large rows",
                    DensityMode{7, false, false}.byte(), big_ins, 1, {1.25},
                    big_idata, kRows * 2 + 3 + 6 + 1, 0x7);
        break;
      }
      default:
        expect_true(
            std::string("untested adj_overwrite kernel: ") + opcode_name(op),
            false);
        break;
    }
  }
  expect_true("tested all adj_overwrite kernels", tested == 12);
}

int main() {
  test_matrix_transpose_add();
  using namespace stanli;
  test_div_edge_and_activity();
  test_pow_subnormal_underflow();
  test_power_seed_grouping();
  test_reduction_overloads();
  test_product_exact_grouping();
  test_gathered_product_adjoints();
  test_extrema_empty_containers();
  const int N = 4;

  // Binary: all shape combos. Scalars are length-1 slots; the var reference
  // uses the scalar overloads (v(0)) exactly as generated C++ would.

  // ADD
  check_case("add vv", OP_ADD, N, {A, B}, [](auto& v) {
    return stan::math::sum(stan::math::add(v[0], v[1]));
  });
  check_case("add vs", OP_ADD, N, {A, {S}}, [](auto& v) {
    return stan::math::sum(stan::math::add(v[0], v[1](0)));
  });
  check_case("add sv", OP_ADD, N, {{S}, B}, [](auto& v) {
    return stan::math::sum(stan::math::add(v[0](0), v[1]));
  });
  check_case("add ss", OP_ADD, 1, {{S}, {T}},
             [](auto& v) { return v[0](0) + v[1](0); });
  // SUB
  check_case("sub vv", OP_SUB, N, {A, B}, [](auto& v) {
    return stan::math::sum(stan::math::subtract(v[0], v[1]));
  });
  check_case("sub vs", OP_SUB, N, {A, {S}}, [](auto& v) {
    return stan::math::sum(stan::math::subtract(v[0], v[1](0)));
  });
  check_case("sub sv", OP_SUB, N, {{S}, B}, [](auto& v) {
    return stan::math::sum(stan::math::subtract(v[0](0), v[1]));
  });
  check_case("sub ss", OP_SUB, 1, {{S}, {T}},
             [](auto& v) { return v[0](0) - v[1](0); });
  // MUL (vv = elt_multiply, matching EltTimes__)
  check_case("mul vv", OP_MUL, N, {A, B}, [](auto& v) {
    return stan::math::sum(stan::math::elt_multiply(v[0], v[1]));
  });
  check_case("mul vs", OP_MUL, N, {A, {S}}, [](auto& v) {
    return stan::math::sum(stan::math::multiply(v[0], v[1](0)));
  });
  check_case("mul sv", OP_MUL, N, {{S}, B}, [](auto& v) {
    return stan::math::sum(stan::math::multiply(v[0](0), v[1]));
  });
  check_case("mul ss", OP_MUL, 1, {{S}, {T}},
             [](auto& v) { return v[0](0) * v[1](0); });
  // DIV (vv, vs, ss)
  check_case("div vv", OP_DIV, N, {A, B}, [](auto& v) {
    VecV out(v[0].size());
    for (int i = 0; i < out.size(); ++i) out[i] = v[0][i] / v[1][i];
    return stan::math::sum(out);
  });
  check_case("div vs", OP_DIV, N, {A, {T}}, [](auto& v) {
    VecV out(v[0].size());
    for (int i = 0; i < out.size(); ++i) out[i] = v[0][i] / v[1][0];
    return stan::math::sum(out);
  });
  check_case("div ss", OP_DIV, 1, {{S}, {T}},
             [](auto& v) { return v[0](0) / v[1](0); });
  // POW: all shape combos, like the binaries above. Bases stay positive so
  // fractional exponents remain in support on both sides of the comparison.
  const std::vector<double> P{0.5, 1.2, 2.0, 0.3};
  check_case("pow vv", OP_POW, N, {P, B}, [](auto& v) {
    return stan::math::sum(stan::math::pow(v[0], v[1]));
  });
  check_case("pow vs", OP_POW, N, {P, {T}}, [](auto& v) {
    return stan::math::sum(stan::math::pow(v[0], v[1](0)));
  });
  check_case("pow sv", OP_POW, N, {{S}, B}, [](auto& v) {
    return stan::math::sum(stan::math::pow(v[0](0), v[1]));
  });
  check_case("pow ss", OP_POW, 1, {{S}, {T}},
             [](auto& v) { return stan::math::pow(v[0](0), v[1](0)); });
  // pow at a base of exactly zero, one shape per guard site. Both partials
  // are nonfinite there -- b*v/a is 0/0, and log(a) is -inf meeting v = 0 --
  // and stan-math answers with a zero contribution instead, in all four of
  // its rev overloads. The bases carrying the zero sit next to nonzero
  // neighbours so the vector shapes cannot pass with a whole-op skip, and
  // the exponents opposite a zero base stay positive so the FORWARD stays
  // finite: this is a gradient bug, and 0^-1.7 = inf would hide it behind a
  // nonfinite lp. stanc3's pow.stan, validate_exponentiation_good.stan and
  // mem_patterns/ad_scalar_data_matrix.stan all reach this at the
  // all-zeros evaluation point, where CmdStan returns 0 and stanli did not.
  const std::vector<double> Z{0.0, 1.2, 2.0, 0.3};
  const std::vector<double> E{1.5, 0.7, 2.4, 2.2};
  const double U = 2.3;
  check_case("pow vv at zero", OP_POW, N, {Z, E}, [](auto& v) {
    return stan::math::sum(stan::math::pow(v[0], v[1]));
  });
  check_case("pow vs at zero", OP_POW, N, {Z, {U}}, [](auto& v) {
    return stan::math::sum(stan::math::pow(v[0], v[1](0)));
  });
  check_case("pow sv at zero", OP_POW, N, {{0.0}, E}, [](auto& v) {
    return stan::math::sum(stan::math::pow(v[0](0), v[1]));
  });
  check_case("pow ss at zero", OP_POW, 1, {{0.0}, {U}},
             [](auto& v) { return stan::math::pow(v[0](0), v[1](0)); });
  // The same zero base with a DATA exponent, where stan-math's non-var
  // dispatch reaches sqrt, the base itself, square, inv_square, inv or
  // inv_sqrt instead of the guard. Which of those three laws applies is the
  // op's variant, from the static types stanc3 emitted. The nonzero lanes
  // are powers of two so std::pow and the redirects agree to the bit there
  // and only the zero lane is under test.
  const std::vector<bool> data_exp{true, false};
  const std::vector<double> ZP{0.0, 4.0, 0.25, 16.0};
  const std::vector<double> DISPATCHED{1.0, 2.0, 0.5, -1.0, -2.0, -0.5, 3.0};
  for (const double y : DISPATCHED) {
    check_case_params(
        "pow ss zero scalar law " + std::to_string(y), OP_POW, 1, {{0.0}, {y}},
        data_exp,
        [](auto& v) { return stan::math::pow(v[0](0), v[1](0).val()); }, 0,
        stanli::kPowZeroBaseScalar);
    // An Eigen base with a scalar exponent takes the matrix redirects, whose
    // inv_square is prim's inv(square(x)) and is NaN rather than -inf at zero.
    check_case_params(
        "pow vs zero matrix law " + std::to_string(y), OP_POW, N, {ZP, {y}},
        data_exp,
        [](auto& v) {
          return stan::math::sum(stan::math::pow(v[0], v[1](0).val()));
        },
        0, stanli::kPowZeroBaseMatrix);
    // A widened lane keeps the scalar law: reroll turns a loop of scalar
    // `pow(param, y)` into a vector base against a vector data exponent, and
    // each of those lanes was its own scalar call.
    check_case_params(
        "pow vv zero scalar law " + std::to_string(y), OP_POW, N,
        {ZP, std::vector<double>(ZP.size(), y)}, data_exp,
        [](auto& v) {
          var s = 0.0;
          for (int i = 0; i < v[0].size(); ++i)
            s += stan::math::pow(v[0](i), v[1](i).val());
          return s;
        },
        0, stanli::kPowZeroBaseScalar);
    // Written as `pow(vector, vector)` it is stan-math's Eigen/Eigen overload,
    // which has no redirect and keeps the guard's zero.
    check_case_params(
        "pow vv zero eigen law " + std::to_string(y), OP_POW, N,
        {ZP, std::vector<double>(ZP.size(), y)}, data_exp,
        [](auto& v) {
          return stan::math::sum(
              stan::math::pow(v[0], stan::math::value_of(v[1]).eval()));
        },
        0, stanli::kPowZeroBaseGuarded);
  }
  check_case_params("pow ss at zero var exp 1", OP_POW, 1, {{0.0}, {1.0}},
                    {true, true},
                    [](auto& v) { return stan::math::pow(v[0](0), v[1](0)); });

  // Unaries, vector + scalar shapes.
  check_case("neg v", OP_NEG, N, {A},
             [](auto& v) { return stan::math::sum(stan::math::minus(v[0])); });
  check_case("exp v", OP_EXPV, N, {A},
             [](auto& v) { return stan::math::sum(stan::math::exp(v[0])); });
  check_case("exp s", OP_EXPV, 1, {{S}},
             [](auto& v) { return stan::math::exp(v[0](0)); });
  check_case(
      "log v", OP_LOGV, N, {{1.5, 0.7, 0.4, 2.2}},
      [](auto& v) { return stan::math::sum(stan::math::log(v[0])); }, 16);
  check_inv_logit("inv_logit v", N, A,
                  {0.2350037122015944890693027, 0.1778944406468057064313372,
                   0.1049935854035065173486242, 0.2444583116907458694700648});
  // inv_logit is the one unary whose container and scalar overloads compute
  // different expressions, so its two shapes need values that separate them.
  // -0.45 and -1.53 are points where Eigen's PACKET exp disagrees with libm's
  // by a ulp -- they fail if the vector shape evaluates over contiguous
  // doubles instead of mirroring the strided (scalar-libm) `.val()` the
  // Matrix<var> overload gets. 1.1 and 2.0 are points where Eigen's logistic
  // functor, `e/(1+e)`, disagrees with stan's scalar `inv_logit`, `1/(1+e^-x)`
  // -- they fail if the vector shape is "simplified" to the scalar function.
  check_inv_logit("inv_logit v ulp", N, {-0.45, 2.0, 1.1, -1.53},
                  {0.2377589599111293240508785, 0.1049935854035065173486242,
                   0.1873698795475205780824091, 0.146311933606473445434527});
  // And the mirror of that last point: at length 1 the reference IS the
  // scalar function, so 1.1 fails here if the two shapes are unified.
  check_inv_logit("inv_logit s", 1, {1.1}, {0.1873698795475205780824091});
  check_case("sqrt v", OP_SQRT, N, {{0.5, 1.2, 2.0, 0.3}},
             [](auto& v) { return stan::math::sum(stan::math::sqrt(v[0])); });
  // sqrt at exactly zero, both shapes. d/dx sqrt(x) is 1/(2 sqrt(x)), which
  // at x = 0 is a division by zero; stan-math's rev overload answers with a
  // zero contribution instead (rev/fun/sqrt.hpp: `if (vi.val() != 0.0)`),
  // and a kernel that divides anyway hands +inf back to whatever produced
  // the zero, where inf * 0 turns into NaN one op later. accel_gp reaches
  // this: its spd_cov_exp_quad underflows exp() to exact zero for the
  // largest Laplacian eigenvalue, and sqrt of that fed NaN into the
  // sdgp/lscale gradients. Nonzero neighbours in the same vector keep the
  // vector branch honest -- the guard has to be elementwise.
  check_case("sqrt v at zero", OP_SQRT, N, {{0.0, 1.2, 2.0, 0.3}},
             [](auto& v) { return stan::math::sum(stan::math::sqrt(v[0])); });
  check_case("sqrt s at zero", OP_SQRT, 1, {{0.0}},
             [](auto& v) { return stan::math::sqrt(v[0](0)); });
  check_case("square v", OP_SQUARE, N, {A},
             [](auto& v) { return stan::math::sum(stan::math::square(v[0])); });
  check_case("log1m v", OP_LOG1M, N, {{0.2, -0.5, 0.7, 0.05}},
             [](auto& v) { return stan::math::sum(stan::math::log1m(v[0])); });
  // DOT
  check_case("dot", OP_DOT, 1, {A, B},
             [](auto& v) { return stan::math::dot_product(v[0], v[1]); });

  test_pow_int_bwd_range_and_specials();
  test_gather_bwd_repeated_indices();
  test_gather_bwd_null_in_adj();

  // Reductions must preserve Stan Math's scalar/owning-Eigen grouping in the
  // value sweep and its exact reverse expression. Short examples do not cross
  // enough coefficients to distinguish prefix/suffix folds.
  std::vector<double> product_values(62);
  uint64_t reduction_state = 0x5052323535524544ULL;
  for (size_t i = 0; i < product_values.size(); ++i) {
    reduction_state =
        reduction_state * 6364136223846793005ULL + 1442695040888963407ULL;
    const double magnitude = 0.5 + static_cast<double>(reduction_state >> 11) /
                                       static_cast<double>(uint64_t{1} << 53);
    product_values[i] = i % 3 == 0 ? -magnitude : magnitude;
  }
  {
    constexpr double seed = 0x1.4bc8f7f1101b4p-1;
    OpList graph;
    const int input = graph.add_slot((int64_t)product_values.size(), true);
    const int product = graph.add_slot(1, false);
    const int weight = graph.add_slot(1, false);
    const int lp = graph.add_slot(1, false);
    graph.add_op(OP_PROD_VEC, {input}, product);
    graph.ops.back().variant = 2;
    graph.add_op(OP_MUL, {product, weight}, lp);
    graph.result_slot = lp;
    OpListRunner ex(std::move(graph));
    std::copy(product_values.begin(), product_values.end(), ex.params_data());
    ex.value_ptr(weight)[0] = seed;
    std::vector<double> got(product_values.size());
    const double got_lp = ex.gradient(got.data());

    VecV reference((Eigen::Index)product_values.size());
    for (size_t i = 0; i < product_values.size(); ++i)
      reference((Eigen::Index)i) = product_values[i];
    var want_lp = seed * stan::math::prod(reference);
    want_lp.grad();
    expect_eq_or_both_nan("prod active reverse lp", got_lp, want_lp.val());
    for (size_t i = 0; i < got.size(); ++i)
      expect_eq_or_both_nan("prod active reverse g" + std::to_string(i), got[i],
                            reference((Eigen::Index)i).adj());
    stan::math::recover_memory();
  }

  // Differential regression tests for OP_PROD_VEC backward pullback against
  // the exact Stan Math var oracle across sizes (0, 1, stack, heap >256),
  // single/multiple zeros, NaN/+/-Inf, overflow/underflow/subnormal edges,
  // ascending vs default variant, non-zero initial adjoint accumulation,
  // multi-call reuse, and zero Stan arena growth on the fast path.
  {
    const double denorm = std::numeric_limits<double>::denorm_min();
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto prod_oracle = [](const std::vector<double>& x, double dout,
                                uint8_t variant) {
      std::vector<double> adj(x.size(), 0.0);
      if (x.empty()) return adj;
      stan::math::nested_rev_autodiff nested;
      VecV input((Eigen::Index)x.size());
      for (size_t i = 0; i < x.size(); ++i) input((Eigen::Index)i) = x[i];
      var prod;
      if (variant & 1u) {
        prod = input(0);
        for (size_t i = 1; i < x.size(); ++i) prod *= input((Eigen::Index)i);
      } else {
        prod = stan::math::prod(input);
      }
      var seeded = prod * dout;
      stan::math::grad(seeded.vi_);
      for (size_t i = 0; i < x.size(); ++i)
        adj[i] = input((Eigen::Index)i).adj();
      return adj;
    };

    const Kernel& prod_k = kernel(OP_PROD_VEC);

    // 0-len backward must be a safe no-op.
    {
      double dummy = 1.0;
      KernelCtx ctx;
      ctx.n_in = 1;
      ctx.in[0] = Desc{&dummy, 0};
      ctx.in_adj[0] = Desc{&dummy, 0};
      ctx.out_adj = 2.5;
      prod_k.backward(ctx);
      expect_eq_or_both_nan("prod bwd 0-len untouched", dummy, 1.0);
    }

    // The fallback's adjoints with no, one and two zeros, by hand. An
    // infinite seed or a partial product that overflows refuses the guarded
    // paths, and the fallback forms the tape's products: prefix p and a
    // suffix s that starts at the seed, adj[i] = s * p[i - 1] from the right
    // and adj[0] = the final s.
    {
      struct Named {
        const char* name;
        std::vector<double> x;
        double dout;
        std::vector<double> want;
      };
      const std::vector<Named> named = {
          // p = {2, 6, 24}: every product is inf times a finite nonzero.
          {"no zero, inf seed", {2.0, 3.0, 4.0}, inf, {inf, inf, inf}},
          // p = {2, 0, 0}: adj[2] = inf * 0, then s = inf * 3, adj[1] =
          // inf * 2, then s = inf * 0 = NaN reaches adj[0].
          {"one zero, inf seed", {2.0, 0.0, 3.0}, inf, {nan, inf, nan}},
          // p = {0, 0, 0}: adj[2] = inf * 0, and every later s is NaN.
          {"two zeros, inf seed", {0.0, 2.0, 0.0}, inf, {nan, nan, nan}},
          // p = {1e200, inf, inf * 0}: adj[2] = 1 * inf, then s = 0.
          {"overflow before a zero", {1e200, 1e200, 0.0}, 1.0, {0.0, 0.0, inf}},
          // p = {1e200, -0, -0, -0}: adj[3] and adj[2] are 0, s overflows
          // to -inf, adj[1] = -inf * 1e200, and s = -inf * -0 = NaN.
          {"signed zero, overflow after it",
           {1e200, -0.0, 1e200, 1e200},
           -2.0,
           {nan, -inf, 0.0, 0.0}},
      };
      for (const Named& c : named) {
        std::vector<double> got(c.x.size(), 0.0);
        KernelCtx ctx;
        ctx.n_in = 1;
        ctx.in[0] = Desc{const_cast<double*>(c.x.data()), (int64_t)c.x.size()};
        ctx.in_adj[0] = Desc{got.data(), (int64_t)got.size()};
        ctx.out_adj = c.dout;
        prod_k.backward(ctx);
        const auto want = prod_oracle(c.x, c.dout, 1);
        for (size_t i = 0; i < c.x.size(); ++i) {
          const std::string tag = std::string("prod bwd fallback ") + c.name +
                                  " i=" + std::to_string(i);
          expect_eq_or_both_nan(tag, got[i], c.want[i]);
          expect_eq_or_both_nan(tag + " vs Stan Math", got[i], want[i]);
        }
      }
    }

    std::vector<std::vector<double>> bwd_cases = {
        {0.5},
        {0.0},
        {-0.0},
        {denorm},
        {inf},
        {-inf},
        {nan},
        {0.5, -1.25},
        {0.0, 2.0, -3.0},
        {2.0, 0.0, -3.0},
        {2.0, -3.0, -0.0},
        {0.0, 2.0, 0.0},
        {0.0, 1e200, 1e200, 1e200, 0.0},
        {0.0, inf, 2.0},
        {-0.0, inf, 2.0},
        {inf, 0.0, -2.0},
        {nan, 1.0, 2.0},
        {1.0, nan, 0.0},
        {1e200, 1e200, 1e-200, 1e-200, 3.0},
        {1e-200, 1e-200, 1e200, 1e200, 3.0},
        {denorm, 2.0, 3.0, 4.0},
        {0.7, -0.9, 1.1, 0.8, -1.3, 0.6, 1.2, -0.5, 0.95, 1.05},
    };
    // Stack boundary (256) and heap fallback (>256, 300 elements).
    for (int sz : {17, 256, 300}) {
      std::vector<double> v((size_t)sz);
      for (int i = 0; i < sz; ++i)
        v[(size_t)i] = (i % 2 == 0 ? 1.0 : -1.0) * (0.99 + 0.0001 * (i % 19));
      bwd_cases.push_back(std::move(v));
    }

    const double seeds[] = {1.0,   -0.37, 0.0,  -0.0, 1e-320,
                            1e308, inf,   -inf, nan};
    for (size_t c = 0; c < bwd_cases.size(); ++c) {
      const auto& x = bwd_cases[c];
      for (uint8_t variant : {uint8_t{0}, uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
        for (double dout : seeds) {
          const double init = 0.19;
          std::vector<double> got(x.size(), init);
          KernelCtx ctx;
          ctx.n_in = 1;
          ctx.variant = variant;
          ctx.in[0] = Desc{const_cast<double*>(x.data()), (int64_t)x.size()};
          ctx.in_adj[0] = Desc{got.data(), (int64_t)got.size()};
          ctx.out_adj = dout;
          prod_k.backward(ctx);
          const auto want = prod_oracle(x, dout, variant);
          for (size_t i = 0; i < x.size(); ++i) {
            const double expected = init + want[i];
            if (std::isnan(expected) || std::isnan(got[i]) ||
                std::isinf(expected) || std::isinf(got[i])) {
              expect_eq_or_both_nan("prod bwd case " + std::to_string(c) +
                                        " v=" + std::to_string(variant) +
                                        " i=" + std::to_string(i),
                                    got[i], expected);
            } else {
              const double scale =
                  std::max({1.0, std::abs(expected), std::abs(got[i])});
              if (!(std::abs(got[i] - expected) <= 1e-12 * scale)) {
                ++failures;
                std::printf(
                    "FAIL prod bwd case %zu v=%u dout=%g i=%zu got %.17g want "
                    "%.17g\n",
                    c, (unsigned)variant, dout, i, got[i], expected);
              }
            }
          }
        }
      }
    }

    // Fast path must not touch Stan Math's rev arena, including on reuse,
    // single/multi-zero finite inputs, and lengths >256.
    for (const auto& x : std::vector<std::vector<double>>{
             {0.5},
             {0.5, -0.7, 1.2, 0.8, 0.9},
             {0.5, 0.0, 1.2, 0.8},
             {0.0, 0.5, 0.0, 0.8},
             std::vector<double>(300, 0.999),
         }) {
      for (uint8_t variant : {uint8_t{0}, uint8_t{1}}) {
        std::vector<double> adj(x.size(), 0.0);
        KernelCtx ctx;
        ctx.n_in = 1;
        ctx.variant = variant;
        ctx.in[0] = Desc{const_cast<double*>(x.data()), (int64_t)x.size()};
        ctx.in_adj[0] = Desc{adj.data(), (int64_t)adj.size()};
        ctx.out_adj = 0.73;
        const size_t bytes_before =
            stan::math::ChainableStack::instance_->memalloc_.bytes_allocated();
        prod_k.backward(ctx);
        prod_k.backward(ctx);
        const size_t bytes_after =
            stan::math::ChainableStack::instance_->memalloc_.bytes_allocated();
        if (bytes_after != bytes_before) {
          ++failures;
          std::printf("FAIL prod bwd fast path grew Stan arena (%zu -> %zu)\n",
                      bytes_before, bytes_after);
        }
        const auto want = prod_oracle(x, 0.73, variant);
        for (size_t i = 0; i < x.size(); ++i)
          expect_eq_or_both_nan("prod bwd reuse i=" + std::to_string(i), adj[i],
                                2.0 * want[i]);
      }
    }
  }

  const std::vector<double> dispersion_values = {
      -0x1.eed17f1e56cfap-1, 0x1.d7236aa8481ap-3,   -0x1.5739d23914f38p-3,
      0x1.f9947b4a8e84cp+0,  -0x1.939f5dd3c17fcp-2, 0x1.ac1c7d9bca5ap-3,
      -0x1.bdaa1148dc42p-5,  -0x1.878a0e048d69ap-1, 0x1.cde266be7caf8p+0,
      0x1.a516e5df7c134p-1,  0x1.fda3afe2a467p-3,   0x1.95f599d080ap-2,
      -0x1.8c365ff5309e8p-2, -0x1.6cc56196b8368p-1};
  check_case("sd packet reduction", OP_SD, 1, {dispersion_values},
             [](auto& v) { return stan::math::sd(v[0]); });

  const std::vector<double> variance_values = {
      -0x1.a1113046c0eb4p+0, 0x1.2b06fc967f838p-1,  -0x1.f1da834a6269p-4,
      0x1.1aff6118016c4p-1,  -0x1.0b5282797d2ep-1,  -0x1.4a8a06f6f264ap+0,
      -0x1.4c8ac5f162b16p-1, 0x1.de0b55a45268p-3,   -0x1.cf3f6d897a2dcp-2,
      -0x1.5e092e1d37172p+0, -0x1.481cade96bbd8p-1, -0x1.16dd852648f3cp-2,
      -0x1.183b2f928f00bp+0, 0x1.74ea191bb084ap+0,  -0x1.524fc26f53946p+0,
      0x1.2f60c1bb19678p-1,  -0x1.ea2fe6af70cbcp-1, 0x1.2ebd281cf3754p-1,
      -0x1.b24b43e8d3206p-1, -0x1.444a2d87e964cp+0, 0x1.cda5412561c6cp-1,
      0x1.367d5c0e9ebfap+0,  -0x1.07431f46256f8p+0, -0x1.99787f870601cp-1,
      0x1.f2244bd31308p-1,   0x1.4b5c2aebb7fap+0,   0x1.1862475d31d1p-3,
      -0x1.eb96cd19916d8p-3, 0x1.057f0309d7d18p-2,  -0x1.3c78760cc3ecp-4,
      -0x1.baf4364aba14dp+0, -0x1.210b1a49ba46p-1,  -0x1.9ad3b4faaf06cp-1,
      0x1.e59fc5c9cabb4p+0,  0x1.94c0e00da58fp-2,   -0x1.1c02689124baap-1,
      -0x1.abb727a329779p+0, 0x1.da16b74b11b6p-3,   -0x1.2cee8b6a8b83p-4,
      -0x1.6c530bf63304ep-1, 0x1.f20db2973a4fp-3,   0x1.6e9b7964687ecp-1,
      -0x1.5464a2a1801ap-4,  0x1.5ee91b82af3a8p-1,  -0x1.1875cb52a1ab3p+0};
  check_case("variance packet reduction", OP_VARIANCE, 1, {variance_values},
             [](auto& v) { return stan::math::variance(v[0]); });

  // OP_LOG_SOFTMAX backward edge cases: cancelling/equal 1e308 seeds,
  // unit-scale cancellation, and tiny 1e-100 residual underflow.
  {
    const Kernel* k = find_kernel(OP_LOG_SOFTMAX);
    expect_true("OP_LOG_SOFTMAX registered", k != nullptr);
    if (k) {
      auto run_case = [&](std::vector<double> x, std::vector<double> dy) {
        std::vector<double> y(x.size(), 0.0);
        std::vector<double> dx(x.size(), 0.0);
        KernelCtx ctx{};
        ctx.n_in = 1;
        ctx.in[0] = Desc{x.data(), static_cast<int64_t>(x.size())};
        ctx.out = Desc{y.data(), static_cast<int64_t>(y.size())};
        k->forward(ctx);
        ctx.in_adj[0] = Desc{dx.data(), static_cast<int64_t>(dx.size())};
        ctx.out_adj_vec = Desc{dy.data(), static_cast<int64_t>(dy.size())};
        k->backward(ctx);
        return dx;
      };
      // Cancelling 1e308 seeds must not overflow sum(dy) to +/-inf.
      {
        const std::vector<double> x = {0.0, 0.0, 0.0, 0.0};
        const std::vector<double> dy = {1e308, 1e308, -1e308, -1e308};
        const auto dx = run_case(x, dy);
        for (size_t i = 0; i < 4; ++i)
          expect_true(
              "log_softmax cancelling 1e308 seeds stay exact and finite",
              dx[i] == dy[i]);
      }
      // Large + small cancelling seeds must preserve unit-seed precision.
      {
        const std::vector<double> x = {0.0, 0.0, 0.0, 0.0};
        const std::vector<double> dy = {1e16, 1.0, -1e16, 1.0};
        const auto dx = run_case(x, dy);
        expect_true(
            "log_softmax [1e16, 1, -1e16, 1] preserves cancellation",
            std::fabs(dx[1] - 0.5) < 1e-15 && std::fabs(dx[3] - 0.5) < 1e-15);
      }
      // Equal 1e308 seeds must multiply by p_i before unscaling so
      // [1e308, 1e308] yields exact 0.0 rather than overflowing sum(dy) to
      // +inf.
      {
        const std::vector<double> x = {0.0, 0.0};
        const std::vector<double> dy = {1e308, 1e308};
        const auto dx = run_case(x, dy);
        expect_true("log_softmax [1e308, 1e308] yields exact 0.0",
                    dx[0] == 0.0 && dx[1] == 0.0);
      }
      // Cancelling 1e308 seeds with a tiny residual 1e-100 must not underflow
      // the residual when scaled by 2^-max_exp.
      {
        const std::vector<double> x = {0.0, 0.0, 0.0, 0.0};
        const std::vector<double> dy = {0.0, 1e308, -1e308, 1e-100};
        const auto dx = run_case(x, dy);
        expect_true(
            "log_softmax [0, 1e308, -1e308, 1e-100] preserves tiny residual",
            std::fabs(dx[0] - (-2.5e-101)) < 1e-115 &&
                std::fabs(dx[3] - 7.5e-101) < 1e-115);
      }
    }
  }

  test_kernel_adj_overwrite_contracts();

  // log1m must propagate NaN on both scalar and vector paths while rejecting
  // finite values > 1.0 and +inf, matching stan::math::log1m.
  {
    const Kernel* k = find_kernel(OP_LOG1M);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    auto run_log1m = [&](std::vector<double> in) {
      std::vector<double> out(in.size(), 0.0);
      KernelCtx ctx{};
      ctx.in[0] = {in.data(), static_cast<int64_t>(in.size())};
      ctx.n_in = 1;
      ctx.out = {out.data(), static_cast<int64_t>(out.size())};
      k->forward(ctx);
      return out;
    };
    expect_true("log1m scalar NaN propagates", std::isnan(run_log1m({nan})[0]));
    expect_true("log1m scalar -inf is +inf", run_log1m({-inf})[0] == inf);
    const auto vout = run_log1m({0.2, nan, -0.5, 0.0});
    expect_true("log1m vector NaN propagates",
                std::isnan(vout[1]) && std::isfinite(vout[0]) &&
                    std::isfinite(vout[2]) && vout[3] == 0.0);
    for (double bad : {1.5, inf}) {
      bool threw = false;
      try {
        (void)run_log1m({bad});
      } catch (const std::domain_error&) {
        threw = true;
      }
      expect_true("log1m rejects > 1 and +inf", threw);
    }
  }

  return finish("test_eltwise");
}
